"""Post hoc checks of the sleep heart-rate rise, on the existing matched sleep pairs.

Could the REM minus NREM rise be a time-of-night effect (REM is concentrated late in the
night), a staging artefact, an apnoea effect or noise, and does the larger sleep than resting
rise reflect different people? None of this rematches: the sleep match is rebuilt with
``pipeline.Pipeline`` (checked against the saved run of scripts/01_match_cohorts.py) and
every analysis works on its 87 pairs.

1. Apnoea. Baseline AHI and ODI by arm; their DiD; the sleep, REM, NREM and REM minus NREM
   DiD adjusted for the pair's DiD in AHI (and, separately, ODI): HC3 regression of the
   heart-rate DiD on the AHI DiD, whose intercept is the rise at no AHI change.
2. Baseline sleep architecture by arm (nights passing the heart-rate quality gate, as in
   scripts/09_additional_analyses.py), AHI and ODI (the outcome loader), and nights per
   visit by arm and visit.
3. Night versus day in the same people: in sleep pairs with clinic pulse at both visits,
   the DiD of clinic pulse, of sleep heart rate, and of sleep heart rate minus clinic pulse;
   the same with resting ECG heart rate.
4. Per-second WatchPAT recordings (read as in scripts/10_sleep_traces.py), pairs whose four
   visits all yield a whole-night REM and NREM heart rate. Per state and night at least
   MIN_STATE_SECONDS of heart rate within 30-140 bpm, as for the outcome; nights averaged
   per visit.
   a. First and second half of each night's sleep period (sleep onset to final awakening,
      split at its midpoint): REM minus NREM within each half, second minus first half sleep
      heart rate, and REM minus NREM within each hour since sleep onset (hours with both
      states), averaged over hours, then nights.
   b. Light (code 13) and deep (code 15) NREM separately: REM minus light, REM minus deep.
   c. REM minus NREM within each night first, then averaged per visit.
   d. Night-to-night reliability among visits with at least 2 usable nights: one-way random
      effects ICC(1) of nightly REM minus NREM and nightly sleep heart rate, from a
      statsmodels random-intercept model (REML), with a visit bootstrap interval.

Every interval is its own pair bootstrap (2,000 resamples, the matching seed, percentile);
HC3 intervals are estimate +/- 1.96 SE. Writes OUTPUT_DIR/sleep_checks/ (aggregate only):
apnoea_baseline.csv, apnoea_did.csv, apnoea_adjusted.csv, baseline_architecture.csv,
nights_per_visit.csv, night_versus_day.csv, per_second_did.csv,
per_second_vs_visit_means.csv, night_reliability.csv, summary.csv, manifest.json.

    python scripts/14_sleep_checks.py
"""

from __future__ import annotations

from hpp_hr import paths

import importlib.util
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

OUT = paths.OUTPUTS / "sleep_checks"
SCRIPTS = paths.PACKAGE.parent / "scripts"
HEART_RATE_BOUNDS = (30, 140)
SECONDS_PER_HOUR = 3600

SLEEP_HR = "heart_rate_mean_during_sleep"
REM, NREM = "heart_rate_mean_during_rem", "heart_rate_mean_during_nrem"
REM_MINUS_NREM = "heart_rate_rem_minus_nrem"
HEART_RATE_OUTCOMES = [SLEEP_HR, REM, NREM, REM_MINUS_NREM]
APNOEA = ["ahi", "odi"]
PULSE = "sitting_blood_pressure_pulse_rate"
ECG_HR = "hr_bpm"
REPORTED = {SLEEP_HR: 4.51, REM: 5.28, NREM: 4.21, REM_MINUS_NREM: 1.06}
SLEEP_PAIRS = 87

REM_CODE, LIGHT_CODE, DEEP_CODE = 12, 13, 15
STATE_CODES = {"rem": (REM_CODE,), "nrem": (LIGHT_CODE, DEEP_CODE), "light": (LIGHT_CODE,),
               "deep": (DEEP_CODE,), "sleep": (REM_CODE, LIGHT_CODE, DEEP_CODE)}
HALF_STATES = ("rem", "nrem", "sleep")
# Per-second contrasts: name -> (minuend, subtrahend), both visit means over nights.
VISIT_MEAN_CONTRASTS = {
    "rem_minus_nrem": ("rem", "nrem"),
    "rem_minus_light": ("rem", "light"),
    "rem_minus_deep": ("rem", "deep"),
    "rem_minus_nrem_first_half": ("rem_first_half", "nrem_first_half"),
    "rem_minus_nrem_second_half": ("rem_second_half", "nrem_second_half"),
    "sleep_second_minus_first_half": ("sleep_second_half", "sleep_first_half"),
}
# Per-second contrasts taken within each night, then averaged per visit.
NIGHTLY_CONTRASTS = ["rem_minus_nrem_within_night", "rem_minus_nrem_hour_matched"]
REFERENCE_CONTRAST = "rem_minus_nrem"
COMPARED_TO_REFERENCE = ["rem_minus_nrem_first_half", "rem_minus_nrem_second_half",
                         "rem_minus_nrem_within_night", "rem_minus_nrem_hour_matched"]
RELIABILITY_MEASURES = {"rem_minus_nrem_within_night": "nightly REM minus NREM",
                        "sleep": "nightly sleep heart rate"}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --- shared statistics ------------------------------------------------------------------------

def bootstrap_mean(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    """Mean and percentile interval over pair resamples."""
    values = values[np.isfinite(values)]
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def did_estimate(rows: pd.DataFrame, measurement: str, n_boot: int, seed: int) -> dict:
    did = rows.loc[rows.measurement.eq(measurement), "did"].dropna().to_numpy(float)
    effect, low, high = bootstrap_mean(did, n_boot, seed)
    return {"measurement": measurement, "n_pairs": len(did), "effect": effect,
            "ci_low": low, "ci_high": high}


def pair_did(rows: pd.DataFrame, measurement: str) -> pd.Series:
    """Pair DiD of one measurement, indexed by pair."""
    return rows[rows.measurement.eq(measurement)].set_index(
        ["treated_id", "control_id"]).did.dropna()


def standardized_difference(treated: np.ndarray, control: np.ndarray) -> float:
    pooled_sd = np.sqrt((treated.var(ddof=1) + control.var(ddof=1)) / 2)
    return float((treated.mean() - control.mean()) / pooled_sd)


def baseline_by_arm(pairs: pd.DataFrame, values: pd.DataFrame, measurement: str) -> dict:
    """Each matched participant's value at the pair's baseline visit, by arm."""
    value = values[values.measurement.eq(measurement)].set_index(
        ["participant_id", "research_stage"]).value
    value = value[~value.index.duplicated()]
    record = {"measurement": measurement}
    arms = {}
    for arm, column in (("initiator", "treated_id"), ("control", "control_id")):
        arms[arm] = value.reindex(list(zip(pairs[column], pairs.pre_stage))).dropna().to_numpy()
        record |= {f"{arm}_n": len(arms[arm]), f"{arm}_mean": arms[arm].mean(),
                   f"{arm}_sd": arms[arm].std(ddof=1)}
    record["smd"] = standardized_difference(arms["initiator"], arms["control"])
    return record


# --- 0. self-check ------------------------------------------------------------------------------

def check_reported_estimates(sleep: dict) -> None:
    result = sleep["result"].set_index("measurement")
    for measurement, reported in REPORTED.items():
        assert round(float(result.loc[measurement, "effect"]), 2) == reported, measurement
    assert len(sleep["pairs"]) == SLEEP_PAIRS


# --- 1. apnoea ----------------------------------------------------------------------------------

def apnoea_adjusted(core, rows: pd.DataFrame, covariate: str) -> list[dict]:
    """HC3 regression of each heart-rate DiD on the pair's DiD in ``covariate``."""
    x = pair_did(rows, covariate)
    records = []
    for outcome in HEART_RATE_OUTCOMES:
        joined = pd.concat({"y": pair_did(rows, outcome), "x": x}, axis=1).dropna()
        design = np.column_stack([np.ones(len(joined)), joined.x.to_numpy(float)])
        beta, se, p = core.fit_hc3(joined.y.to_numpy(float), design)
        records.append({
            "measurement": outcome, "adjusted_for": f"{covariate}_did", "n_pairs": len(joined),
            "unadjusted_did_same_pairs": joined.y.mean(),
            "intercept": beta[0], "intercept_ci_low": beta[0] - 1.96 * se[0],
            "intercept_ci_high": beta[0] + 1.96 * se[0], "intercept_p": p[0],
            "slope_per_unit": beta[1], "slope_ci_low": beta[1] - 1.96 * se[1],
            "slope_ci_high": beta[1] + 1.96 * se[1], "slope_p": p[1]})
    return records


# --- 2. architecture and nights per visit -------------------------------------------------------

def nights_per_visit_values(core) -> pd.DataFrame:
    """Nights per visit whose sleep heart rate is within bounds (the nights the outcome
    averages), as a long frame like the panels."""
    frame, metadata = core.read_snapshot(*core.PANELS["sleep"]["source"], columns=[SLEEP_HR])
    work = core._participant_and_stage(frame, metadata)
    usable = pd.to_numeric(work[SLEEP_HR], errors="coerce").between(*HEART_RATE_BOUNDS)
    counts = usable.groupby([work.participant_id, work.research_stage]).sum()
    return counts.rename("value").reset_index().assign(measurement="nights_per_visit")


def nights_by_arm_and_visit(pairs: pd.DataFrame, nights: pd.DataFrame) -> pd.DataFrame:
    count = nights.set_index(["participant_id", "research_stage"]).value
    records = []
    for arm, column in (("initiator", "treated_id"), ("control", "control_id")):
        for visit, stage in (("baseline", "pre_stage"), ("follow_up", "post_stage")):
            n = count.reindex(list(zip(pairs[column], pairs[stage]))).fillna(0).to_numpy()
            records.append({"arm": arm, "visit": visit, "n_visits": len(n),
                            "mean_nights": n.mean(),
                            **{f"share_{k}_nights": float(np.mean(n == k)) for k in range(4)}})
    return pd.DataFrame(records)


# --- 3. night versus day ------------------------------------------------------------------------

def night_minus_day_values(sleep_values: pd.DataFrame, day_values: pd.DataFrame,
                           day_measurement: str) -> pd.DataFrame:
    """Sleep heart rate, the daytime heart rate and their difference per visit."""
    key = ["participant_id", "research_stage"]
    night = sleep_values[sleep_values.measurement.eq(SLEEP_HR)].groupby(key).value.mean()
    day = day_values[day_values.measurement.eq(day_measurement)].groupby(key).value.mean()
    difference = (night - day).dropna().rename("value").reset_index().assign(
        measurement=f"sleep_minus_{day_measurement}")
    return pd.concat([night.rename("value").reset_index().assign(measurement=SLEEP_HR),
                      day.rename("value").reset_index().assign(measurement=day_measurement),
                      difference], ignore_index=True)


def night_versus_day(pipe, pipeline, sleep: dict, day_modality: str, day_measurement: str,
                     n_boot: int, seed: int) -> list[dict]:
    """DiD of sleep, daytime and sleep-minus-daytime heart rate in the same pairs: those
    with both at both visits for both participants."""
    values = night_minus_day_values(pipe.panel("sleep")[0], pipe.panel(day_modality)[0],
                                    day_measurement)
    rows = pipeline.pair_rows_for(pipe, sleep, values)
    both = pair_did(rows, f"sleep_minus_{day_measurement}").index
    rows = rows.set_index(["treated_id", "control_id"]).loc[both].reset_index()
    return [did_estimate(rows, m, n_boot, seed) | {"daytime_measure": day_measurement}
            for m in (day_measurement, SLEEP_HR, f"sleep_minus_{day_measurement}")]


# --- 4. per-second recordings -------------------------------------------------------------------

def state_mean(heart_rate: np.ndarray, mask: np.ndarray, min_seconds: int) -> float:
    return float(heart_rate[mask].mean()) if mask.sum() >= min_seconds else np.nan


def hour_matched_rem_minus_nrem(stage: np.ndarray, heart_rate: np.ndarray, onset: int,
                                end: int, min_seconds: int) -> tuple[float, int]:
    """REM minus NREM within each hour since sleep onset that holds both states, averaged
    over those hours; and the number of such hours."""
    usable = np.isfinite(heart_rate)
    hour = (np.arange(len(stage)) - onset) // SECONDS_PER_HOUR
    in_period = (np.arange(len(stage)) >= onset) & (np.arange(len(stage)) < end)
    differences = []
    for h in np.unique(hour[in_period]):
        in_hour = in_period & (hour == h) & usable
        rem = state_mean(heart_rate, in_hour & np.isin(stage, STATE_CODES["rem"]), min_seconds)
        nrem = state_mean(heart_rate, in_hour & np.isin(stage, STATE_CODES["nrem"]),
                          min_seconds)
        if np.isfinite(rem) and np.isfinite(nrem):
            differences.append(rem - nrem)
    return (float(np.mean(differences)) if differences else np.nan), len(differences)


def night_features(stage: np.ndarray, heart_rate: np.ndarray, min_seconds: int) -> dict:
    """One night's state means (whole night and per half of the sleep period), its REM
    minus NREM within the night and matched on hour since sleep onset."""
    asleep = np.flatnonzero(np.isin(stage, STATE_CODES["sleep"]))
    if not len(asleep):
        return {}
    onset, end = int(asleep[0]), int(asleep[-1]) + 1
    midpoint = (onset + end) // 2
    seconds = np.arange(len(stage))
    usable = np.isfinite(heart_rate)
    halves = {"first_half": (seconds >= onset) & (seconds < midpoint),
              "second_half": (seconds >= midpoint) & (seconds < end)}
    features = {state: state_mean(heart_rate, np.isin(stage, codes) & usable, min_seconds)
                for state, codes in STATE_CODES.items()}
    for half, in_half in halves.items():
        for state in HALF_STATES:
            features[f"{state}_{half}"] = state_mean(
                heart_rate, np.isin(stage, STATE_CODES[state]) & usable & in_half, min_seconds)
    rem_seconds = np.isin(stage, STATE_CODES["rem"])
    features["rem_share_in_second_half"] = (
        float((rem_seconds & halves["second_half"]).sum() / rem_seconds.sum())
        if rem_seconds.any() else np.nan)
    features["rem_minus_nrem_within_night"] = features["rem"] - features["nrem"]
    features["rem_minus_nrem_hour_matched"], features["matched_hours"] = (
        hour_matched_rem_minus_nrem(stage, heart_rate, onset, end, min_seconds))
    return features


def visit_list(traces, pipe, pairs: pd.DataFrame) -> pd.DataFrame:
    """Every pair visit with its research stage and raw-channel uuid (script 10's link)."""
    visits = traces.visit_uuids(pipe, pairs)
    stages = pairs.set_index("treated_id")[["pre_stage", "post_stage"]]
    visits["research_stage"] = [
        stages.loc[pair, "pre_stage" if visit == "before" else "post_stage"]
        for pair, visit in zip(visits.pair, visits.visit)]
    return visits


def night_table(extract, sleep_timeseries, visits: pd.DataFrame) -> pd.DataFrame:
    """One row per usable night of every pair visit with a recording."""
    records = []
    unique = visits.dropna(subset=["uuid"]).drop_duplicates(["participant", "research_stage"])
    for number, visit in enumerate(unique.itertuples(index=False), start=1):
        for night, (stage, heart_rate) in enumerate(extract.visit_nights(sleep_timeseries,
                                                                         visit.uuid)):
            features = night_features(stage, heart_rate, extract.MIN_STATE_SECONDS)
            if features:
                records.append({"participant_id": visit.participant,
                                "research_stage": visit.research_stage, "night": night,
                                **features})
        if number % 50 == 0:
            logging.info("read %d of %d visits", number, len(unique))
    return pd.DataFrame(records)


def visit_values(nights: pd.DataFrame) -> pd.DataFrame:
    """Visit means over nights, contrasts from those means and from nightly contrasts, long."""
    key = ["participant_id", "research_stage"]
    means = nights.drop(columns=["night", "matched_hours"]).groupby(key).mean()
    contrasts = pd.DataFrame({name: means[a] - means[b]
                              for name, (a, b) in VISIT_MEAN_CONTRASTS.items()})
    wide = pd.concat([means.add_prefix("level_").drop(
        columns=[f"level_{c}" for c in NIGHTLY_CONTRASTS]), means[NIGHTLY_CONTRASTS],
        contrasts], axis=1)
    return wide.reset_index().melt(id_vars=key, var_name="measurement",
                                   value_name="value").dropna(subset=["value"])


def complete_pair_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows of the pairs whose four visits all give a whole-night REM minus NREM."""
    complete = pair_did(rows, REFERENCE_CONTRAST).index
    return rows.set_index(["treated_id", "control_id"]).loc[complete].reset_index()


def per_second_did(rows: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    return pd.DataFrame([did_estimate(rows, m, n_boot, seed)
                         for m in sorted(rows.measurement.unique())])


def compared_to_visit_means(rows: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Pair-level difference between each variant and the whole-night visit-mean REM minus
    NREM DiD in the same pairs, bootstrapped."""
    reference = pair_did(rows, REFERENCE_CONTRAST)
    records = []
    for measurement in COMPARED_TO_REFERENCE:
        joined = pd.concat({"variant": pair_did(rows, measurement), "reference": reference},
                           axis=1).dropna()
        effect, low, high = bootstrap_mean(
            (joined.variant - joined.reference).to_numpy(float), n_boot, seed)
        records.append({"measurement": measurement, "n_pairs": len(joined),
                        "variant_did": joined.variant.mean(),
                        "visit_mean_did": joined.reference.mean(),
                        "difference": effect, "difference_ci_low": low,
                        "difference_ci_high": high})
    return pd.DataFrame(records)


def icc_one_way(frame: pd.DataFrame) -> tuple[float, float, float]:
    """ICC(1) from a random-intercept model (REML): between-visit variance over total;
    also the between-visit and night-to-night SDs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm("value ~ 1", frame, groups=frame["visit"]).fit(reml=True)
    between, within = float(fit.cov_re.iloc[0, 0]), float(fit.scale)
    return between / (between + within), np.sqrt(between), np.sqrt(within)


def night_reliability(nights: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """ICC(1) of nightly values among visits with >= 2 usable nights; visit bootstrap CI;
    Spearman-Brown reliability of a visit mean over the mean number of nights."""
    records = []
    for column, label in RELIABILITY_MEASURES.items():
        frame = nights[["participant_id", "research_stage", column]].dropna().rename(
            columns={column: "value"})
        frame["visit"] = frame.participant_id + "|" + frame.research_stage
        frame = frame[frame.groupby("visit").value.transform("size") >= 2]
        icc, between_sd, within_sd = icc_one_way(frame)
        visits = frame.visit.unique()
        rows_of_visit = [np.flatnonzero(frame.visit.to_numpy() == v) for v in visits]
        values = frame.value.to_numpy(float)
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(n_boot):
            sample = rng.integers(0, len(visits), size=len(visits))
            resampled = pd.DataFrame({
                "value": np.concatenate([values[rows_of_visit[i]] for i in sample]),
                "visit": np.repeat(np.arange(len(sample)),
                                   [len(rows_of_visit[i]) for i in sample])})
            draws.append(icc_one_way(resampled)[0])
        nights_per_visit = frame.groupby("visit").size().mean()
        records.append({
            "measure": label, "n_visits": len(visits), "n_nights": len(frame),
            "mean_nights_per_visit": nights_per_visit, "icc1": icc,
            "icc1_ci_low": float(np.percentile(draws, 2.5)),
            "icc1_ci_high": float(np.percentile(draws, 97.5)),
            "between_visit_sd": between_sd, "night_to_night_sd": within_sd,
            "visit_mean_reliability": nights_per_visit * icc / (1 + (nights_per_visit - 1) * icc)})
    return pd.DataFrame(records)


# --- summary ----------------------------------------------------------------------------------

def summary_rows(analysis: str, frame: pd.DataFrame, outcome: str, estimate: str, low: str,
                 high: str, n: str, note) -> list[dict]:
    return [{"analysis": analysis, "outcome": row[outcome], "estimate": row[estimate],
             "ci_low": row[low] if low else np.nan, "ci_high": row[high] if high else np.nan,
             "n": row[n], "note": note(row) if callable(note) else note}
            for _, row in frame.iterrows()]


def main() -> int:
    started = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = load_module("checks_pipeline", paths.PACKAGE / "pipeline.py")
    credibility = load_module("checks_credibility", paths.PACKAGE / "credibility.py")
    extract = load_module("checks_extract", paths.PACKAGE / "sleep_extract.py")
    additional = load_module("checks_additional", SCRIPTS / "09_additional_analyses.py")
    traces = load_module("checks_traces", SCRIPTS / "10_sleep_traces.py")
    pipe = pipeline.Pipeline()
    core = pipe.core
    seed, n_boot = int(pipe.cohort_builder.SEED), int(credibility.N_BOOT)
    sleep = pipe.rebuild("sleep", "semaglutide", pipeline.FINAL_RUN)
    check_reported_estimates(sleep)
    pairs, rows = sleep["pairs"], sleep["rows"]
    sleep_values = pipe.panel("sleep")[0]
    summary = []

    # 1. apnoea
    apnoea_baseline = pd.DataFrame([baseline_by_arm(pairs, sleep_values, m) for m in APNOEA])
    apnoea_baseline.to_csv(OUT / "apnoea_baseline.csv", index=False)
    apnoea_did = pd.DataFrame([did_estimate(rows, m, n_boot, seed) for m in APNOEA])
    apnoea_did.to_csv(OUT / "apnoea_did.csv", index=False)
    adjusted = pd.DataFrame([r for c in APNOEA for r in apnoea_adjusted(core, rows, c)])
    adjusted.to_csv(OUT / "apnoea_adjusted.csv", index=False)
    summary += summary_rows("apnoea_did", apnoea_did, "measurement", "effect", "ci_low",
                            "ci_high", "n_pairs", "pair DiD, events/h")
    summary += summary_rows(
        "apnoea_adjusted", adjusted, "measurement", "intercept", "intercept_ci_low",
        "intercept_ci_high", "n_pairs",
        lambda r: (f"HC3 intercept adjusted for {r.adjusted_for}; unadjusted same pairs "
                   f"{r.unadjusted_did_same_pairs:.2f}; slope {r.slope_per_unit:.3f} "
                   f"bpm per event/h (p={r.slope_p:.2f})"))

    # 2. baseline architecture and nights per visit
    architecture = additional.load_architecture(core, quality_gate=True)
    nights_values = nights_per_visit_values(core)
    baseline = pd.DataFrame(
        [baseline_by_arm(pairs, architecture, m) | {"source": "nights passing HR quality gate"}
         for m in additional.ARCHITECTURE]
        + [baseline_by_arm(pairs, sleep_values, m) | {"source": "outcome loader"}
           for m in APNOEA]
        + [baseline_by_arm(pairs, nights_values, "nights_per_visit")
           | {"source": "nights with sleep HR 30-140 bpm"}])
    baseline.to_csv(OUT / "baseline_architecture.csv", index=False)
    nights_by_arm_and_visit(pairs, nights_values).to_csv(OUT / "nights_per_visit.csv",
                                                         index=False)
    summary += summary_rows(
        "baseline_architecture", baseline, "measurement", "smd", None, None, "initiator_n",
        lambda r: (f"SMD; initiator {r.initiator_mean:.1f} +/- {r.initiator_sd:.1f}, control "
                   f"{r.control_mean:.1f} +/- {r.control_sd:.1f} (n {r.control_n})"))

    # 3. night versus day
    day = pd.DataFrame(night_versus_day(pipe, pipeline, sleep, "blood_pressure", PULSE,
                                        n_boot, seed)
                       + night_versus_day(pipe, pipeline, sleep, "ecg", ECG_HR, n_boot, seed))
    day.to_csv(OUT / "night_versus_day.csv", index=False)
    summary += summary_rows("night_versus_day", day, "measurement", "effect", "ci_low",
                            "ci_high", "n_pairs",
                            lambda r: f"pairs with sleep HR and {r.daytime_measure} at both visits")

    # 4. per-second recordings
    visits = visit_list(traces, pipe, pairs)
    nights = night_table(extract, extract.load_sleep_timeseries(), visits)
    second_rows = complete_pair_rows(pipeline.pair_rows_for(pipe, sleep, visit_values(nights)))
    n_complete = second_rows[["treated_id", "control_id"]].drop_duplicates().shape[0]
    tabular_same_pairs = rows[rows.measurement.eq(REM_MINUS_NREM)].merge(
        second_rows[["treated_id", "control_id"]].drop_duplicates())
    second = pd.concat([per_second_did(second_rows, n_boot, seed),
                        pd.DataFrame([did_estimate(tabular_same_pairs, REM_MINUS_NREM, n_boot,
                                                   seed)
                                      | {"measurement": "tabular_rem_minus_nrem"}])],
                       ignore_index=True)
    second.to_csv(OUT / "per_second_did.csv", index=False)
    versus = compared_to_visit_means(second_rows, n_boot, seed)
    versus.to_csv(OUT / "per_second_vs_visit_means.csv", index=False)
    complete_visits = {(participant, stage)
                       for column in ("treated_id", "control_id")
                       for visit in ("pre_stage", "post_stage")
                       for participant, stage in zip(second_rows[column], second_rows[visit])}
    in_complete = [v in complete_visits for v in zip(nights.participant_id, nights.research_stage)]
    reliability = night_reliability(nights[in_complete], n_boot, seed)
    reliability.to_csv(OUT / "night_reliability.csv", index=False)
    summary += summary_rows("per_second", second, "measurement", "effect", "ci_low", "ci_high",
                            "n_pairs", f"pair DiD; per-second subset of {n_complete} pairs")
    summary += summary_rows(
        "per_second_minus_visit_mean_contrast", versus, "measurement", "difference",
        "difference_ci_low", "difference_ci_high", "n_pairs",
        lambda r: (f"variant DiD {r.variant_did:.2f} minus whole-night visit-mean "
                   f"REM-NREM DiD {r.visit_mean_did:.2f}, same pairs"))
    summary += summary_rows(
        "night_reliability", reliability, "measure", "icc1", "icc1_ci_low", "icc1_ci_high",
        "n_visits",
        lambda r: (f"ICC(1) REML, {r.n_nights} nights; night-to-night SD "
                   f"{r.night_to_night_sd:.2f}, between-visit SD {r.between_visit_sd:.2f}; "
                   f"reliability of {r.mean_nights_per_visit:.2f}-night mean "
                   f"{r.visit_mean_reliability:.2f}"))
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)

    manifest = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "script_sha256": pipeline.sha256(Path(__file__)),
                "sleep_run": str(pipeline.FINAL_RUN.relative_to(paths.OUTPUTS)),
                "sleep_pairs": int(len(pairs)), "per_second_complete_pairs": int(n_complete),
                "pair_visits_with_recording": int(visits.uuid.notna().sum()),
                "pair_visits": int(len(visits)),
                "n_boot": n_boot, "seed": seed, "ci": "percentile",
                "min_state_seconds": int(extract.MIN_STATE_SECONDS),
                "heart_rate_bounds": list(HEART_RATE_BOUNDS),
                "hour_matching": "hours since sleep onset; each hour needs MIN_STATE_SECONDS "
                                 "of REM and of NREM; simple mean over qualifying hours",
                "icc": "statsmodels MixedLM random intercept per visit (REML); visit bootstrap",
                "hc3_interval": "estimate +/- 1.96 SE",
                "runtime_seconds": round(time.time() - started)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with pd.option_context("display.width", 250, "display.max_colwidth", 140):
        print(pd.read_csv(OUT / "summary.csv").round(3).to_string(index=False))
    print(f"wrote {OUT} in {manifest['runtime_seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
