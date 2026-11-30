"""Further post hoc analyses on the existing matched pairs, with no rematching.

Each rebuilds the saved matches of scripts/01_match_cohorts.py with ``pipeline.Pipeline``
(checked against the saved runs) and works on their pairs.

(a) Timing. Per main match (blood pressure, ECG, sleep): months from the initiator's baseline
    visit to the recorded start, from the start to follow-up, and from baseline to follow-up
    for initiators and controls (median, IQR). The DiD of clinic pulse, ECG heart rate and
    sleep heart rate in pairs whose baseline visit was at most 12 months before the start
    (pair bootstrap), and an HC3 regression of the pair DiD on months from start to follow-up
    and months from baseline to start jointly.
(b) Baseline-adjusted DiD (ANCOVA): follow-up value on arm (initiator = 1) and baseline value,
    OLS with standard errors clustered by pair (t with pairs - 1 df), for the heart-rate and
    ECG outcomes of the semaglutide and statin matches.
(c) Baseline outcome values by arm for the semaglutide ECG match and the three statin matches
    (covariate balance is in each run's balance_*.csv).
(d) Sleep heart rate with the heart-rate quality gate (quality >= 50) that the core loader
    applies to the REM, NREM and wake means but not to the whole-sleep mean: nights below the
    gate set missing, nights averaged per visit, DiD on the same sleep pairs.
(e) Per-protocol DiD for the heart-rate and ECG outcomes scripts/09_additional_analyses.py
    does not cover (nocturnal wake heart rate, PR, QRS, QTc): pairs whose initiator listed
    semaglutide at follow-up.

Every new interval is its own pair bootstrap (2,000 resamples, the matching seed, percentile).
Writes OUTPUT_DIR/revision_analyses/ (aggregate only).

    python scripts/12_revision_analyses.py
"""

from __future__ import annotations

from hpp_hr import paths

import importlib.util
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

OUT = paths.OUTPUTS / "revision_analyses"
ADDITIONAL_SCRIPT = paths.PACKAGE.parent / "scripts" / "09_additional_analyses.py"
DAYS_PER_MONTH = 30.44  # as in the matching's months_on_drug
RECENT_BASELINE_MONTHS = 12
MIN_HEART_RATE_QUALITY = 50
HEART_RATE_BOUNDS = (30, 140)  # the loader's plausibility range for heart-rate columns

PULSE = "sitting_blood_pressure_pulse_rate"
ECG_HR = "hr_bpm"
SLEEP_HR = "heart_rate_mean_during_sleep"
REM, NREM = "heart_rate_mean_during_rem", "heart_rate_mean_during_nrem"
WAKE = "heart_rate_mean_during_wake"
REM_MINUS_NREM = "heart_rate_rem_minus_nrem"
MODALITIES = ("blood_pressure", "ecg", "sleep")
TIMING_OUTCOMES = {"blood_pressure": PULSE, "ecg": ECG_HR, "sleep": SLEEP_HR}
ANCOVA_OUTCOMES = {"blood_pressure": [PULSE], "ecg": [ECG_HR, "pr_ms", "qrs_ms", "qtcf_ms"],
                   "sleep": [SLEEP_HR, REM, NREM, WAKE, REM_MINUS_NREM]}
PER_PROTOCOL_EXTRA = {"sleep": [WAKE], "ecg": ["pr_ms", "qrs_ms", "qtcf_ms"]}
PER_PROTOCOL_DONE = {"sleep": [SLEEP_HR, REM, NREM, REM_MINUS_NREM], "ecg": [ECG_HR]}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator,
                   n_boot: int) -> tuple[float, float, float]:
    """Mean and percentile 95% CI over ``n_boot`` resamples of the pairs."""
    values = values[~np.isnan(values)]
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), *map(float, np.percentile(draws, [2.5, 97.5]))


# --- a. timing -------------------------------------------------------------------------------

def months_between(later: pd.Series, sooner: pd.Series) -> np.ndarray:
    return ((pd.to_datetime(later, utc=True) - pd.to_datetime(sooner, utc=True)).dt.days
            / DAYS_PER_MONTH).to_numpy(float)


def pair_timing(outcome: dict, dates: pd.Series) -> pd.DataFrame:
    """One row per pair: the initiator's months baseline-to-start, start-to-follow-up and
    baseline-to-follow-up, and the control's baseline-to-follow-up over the same stages."""
    pairs = outcome["pairs"][["treated_id", "control_id", "pre_stage", "post_stage"]]
    windows = outcome["windows"].drop_duplicates("RegistrationCode").set_index(
        "RegistrationCode").loc[pairs.treated_id].reset_index()
    assert windows.pre_stage.tolist() == pairs.pre_stage.tolist()
    date = dates[~dates.index.duplicated()]
    control_date = {visit: pd.Series(date.reindex(list(zip(pairs.control_id,
                                                           pairs[f"{visit}_stage"]))).to_numpy())
                    for visit in ("pre", "post")}
    timing = pd.DataFrame({
        "treated_id": pairs.treated_id.to_numpy(),
        "baseline_to_start": months_between(windows.start_date, windows.pre_date),
        "start_to_follow_up": months_between(windows.post_date, windows.start_date),
        "baseline_to_follow_up": months_between(windows.post_date, windows.pre_date),
        "control_baseline_to_follow_up": months_between(control_date["post"],
                                                        control_date["pre"]),
    })
    assert np.allclose(timing.start_to_follow_up, windows.months_on_drug, atol=0.01)
    assert timing.notna().all().all()
    return timing


def timing_distribution(modality: str, timing: pd.DataFrame) -> list[dict]:
    quantities = {"baseline_to_start": "initiator", "start_to_follow_up": "initiator",
                  "baseline_to_follow_up": "initiator",
                  "control_baseline_to_follow_up": "control"}
    records = []
    for column, arm in quantities.items():
        low, median, high = timing[column].quantile([0.25, 0.5, 0.75])
        records.append({"modality": modality, "arm": arm,
                        "interval": column.removeprefix("control_"), "n": len(timing),
                        "median_months": median, "q25_months": low, "q75_months": high})
    return records


def pair_did_with_timing(outcome: dict, measurement: str,
                         timing: pd.DataFrame) -> pd.DataFrame:
    rows = outcome["rows"]
    rows = rows[rows.measurement.eq(measurement)][["treated_id", "did"]]
    return rows.merge(timing, on="treated_id", how="left").dropna(subset=["did"])


def recent_baseline_did(frame: pd.DataFrame, modality: str, measurement: str, seed: int,
                        n_boot: int) -> dict:
    recent = frame[frame.baseline_to_start.le(RECENT_BASELINE_MONTHS)]
    effect, low, high = bootstrap_mean(recent.did.to_numpy(float),
                                       np.random.default_rng(seed), n_boot)
    return {"modality": modality, "measurement": measurement,
            "max_months_baseline_to_start": RECENT_BASELINE_MONTHS,
            "n_pairs": len(recent), "n_pairs_all": len(frame),
            "effect": effect, "ci_low": low, "ci_high": high}


def joint_timing_slopes(core, frame: pd.DataFrame, modality: str, measurement: str) -> dict:
    """HC3 regression of the pair DiD on months start-to-follow-up and baseline-to-start."""
    design = np.column_stack([np.ones(len(frame)), frame.start_to_follow_up.to_numpy(float),
                              frame.baseline_to_start.to_numpy(float)])
    beta, se, p = core.fit_hc3(frame.did.to_numpy(float), design)
    record = {"modality": modality, "measurement": measurement, "n_pairs": len(frame),
              "intercept": beta[0]}
    for index, name in ((1, "start_to_follow_up"), (2, "baseline_to_start")):
        record |= {f"slope_{name}": beta[index],
                   f"slope_{name}_ci_low": beta[index] - 1.96 * se[index],
                   f"slope_{name}_ci_high": beta[index] + 1.96 * se[index],
                   f"slope_{name}_p": p[index]}
    return record


# --- b. ANCOVA -------------------------------------------------------------------------------

def ancova(rows: pd.DataFrame, cohort: str, modality: str, measurement: str) -> dict:
    """Follow-up value on arm and baseline value, SE clustered by pair."""
    group = rows[rows.measurement.eq(measurement)].dropna(
        subset=["treated_pre", "treated_post", "control_pre", "control_post"])
    n = len(group)
    long = pd.DataFrame({
        "follow_up": np.r_[group.treated_post.to_numpy(float), group.control_post.to_numpy(float)],
        "baseline": np.r_[group.treated_pre.to_numpy(float), group.control_pre.to_numpy(float)],
        "initiator": np.r_[np.ones(n), np.zeros(n)],
        "pair": np.r_[np.arange(n), np.arange(n)],
    })
    fit = smf.ols("follow_up ~ initiator + baseline", data=long).fit(
        cov_type="cluster", cov_kwds={"groups": long.pair}, use_t=True)
    low, high = fit.conf_int().loc["initiator"]
    return {"cohort": cohort, "modality": modality, "measurement": measurement,
            "n_pairs": n, "effect": fit.params["initiator"], "ci_low": low, "ci_high": high,
            "p": fit.pvalues["initiator"], "baseline_slope": fit.params["baseline"],
            "unadjusted_did": group.did.mean()}


# --- d. sleep heart rate, quality gated -------------------------------------------------------

def sleep_heart_rate_values(core, quality_gate: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Visit-mean sleep heart rate, as the loader builds it (plausible range, nights averaged
    per visit); with ``quality_gate``, nights whose heart-rate quality is below the gate or
    missing are set missing first. Also returns the visit (participant, stage) of every
    night that fails the gate."""
    columns = [SLEEP_HR, "quality_score_heart_rate"]
    frame, metadata = core.read_snapshot(*core.PANELS["sleep"]["source"], columns=columns)
    work = core._participant_and_stage(frame, metadata)
    work[columns] = work[columns].apply(pd.to_numeric, errors="coerce")
    work.loc[~work[SLEEP_HR].between(*HEART_RATE_BOUNDS), SLEEP_HR] = np.nan
    failing = ~work.quality_score_heart_rate.ge(MIN_HEART_RATE_QUALITY) & work[SLEEP_HR].notna()
    failing_nights = work.loc[failing, ["participant_id", "research_stage"]]
    if quality_gate:
        work.loc[failing, SLEEP_HR] = np.nan
    return core._to_long(work, [SLEEP_HR]), failing_nights


def check_ungated_sleep_heart_rate(pipe, pipeline, sleep: dict) -> None:
    """Ungated, the rebuilt values reproduce the primary sleep heart-rate DiD exactly."""
    values, _ = sleep_heart_rate_values(pipe.core, quality_gate=False)
    rows = pipeline.pair_rows_for(pipe, sleep, values)
    primary = sleep["result"].set_index("measurement").loc[SLEEP_HR]
    assert len(rows.did.dropna()) == primary.n_pairs, (len(rows), primary.n_pairs)
    assert np.isclose(rows.did.mean(), primary.effect, rtol=0, atol=1e-9)


def quality_gated_sleep_heart_rate(pipe, pipeline, sleep: dict) -> pd.DataFrame:
    """Sleep heart-rate DiD on the primary sleep pairs with the quality gate applied, and how
    many nights of the pairs' visits the gate removed."""
    values, failing_nights = sleep_heart_rate_values(pipe.core, quality_gate=True)
    rows = pipeline.pair_rows_for(pipe, sleep, values)
    result = pipe.core.summarize_primary(rows[rows.measurement.eq(SLEEP_HR)], "sleep")
    pairs = sleep["pairs"]
    pair_visits = {(participant, stage)
                   for column in ("treated_id", "control_id")
                   for visit in ("pre_stage", "post_stage")
                   for participant, stage in zip(pairs[column], pairs[visit])}
    gated = [visit in pair_visits for visit in zip(failing_nights.participant_id,
                                                   failing_nights.research_stage)]
    primary = sleep["result"].set_index("measurement").loc[SLEEP_HR]
    return result.assign(pair_visit_nights_gated=int(np.sum(gated)),
                         pair_visits_with_a_gated_night=len(
                             set(zip(failing_nights.participant_id,
                                     failing_nights.research_stage)) & pair_visits),
                         primary_n_pairs=int(primary.n_pairs),
                         primary_effect=float(primary.effect))


# --- e. per-protocol, remaining heart-rate and ECG outcomes --------------------------------------

def per_protocol_rows(outcome: dict, measurements: list[str],
                      records: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Pair rows of initiators who listed semaglutide at their follow-up visit."""
    listed = set(zip(records.loc[records.semaglutide, "participant_id"],
                     records.loc[records.semaglutide, "research_stage"]))
    pairs = outcome["pairs"]
    kept = {t for t, s in zip(pairs.treated_id, pairs.post_stage) if (t, s) in listed}
    rows = outcome["rows"]
    return rows[rows.measurement.isin(measurements) & rows.treated_id.isin(kept)], len(kept)


def check_per_protocol(outcomes: dict, records: pd.DataFrame, saved: Path) -> None:
    """The same selection reproduces the per-protocol estimates of script 09."""
    reference = pd.read_csv(saved).set_index(["modality", "measurement"])
    for modality, measurements in PER_PROTOCOL_DONE.items():
        rows, _ = per_protocol_rows(outcomes[modality], measurements, records)
        for measurement, group in rows.groupby("measurement"):
            saved_row = reference.loc[(modality, measurement)]
            assert len(group.did.dropna()) == saved_row.n_pairs
            assert np.isclose(group.did.mean(), saved_row.effect, rtol=0, atol=1e-9)


def per_protocol_extra(core, outcomes: dict, records: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for modality, measurements in PER_PROTOCOL_EXTRA.items():
        rows, kept = per_protocol_rows(outcomes[modality], measurements, records)
        frames.append(core.summarize_primary(rows, modality).assign(
            initiators_listing=kept, initiators_total=len(outcomes[modality]["pairs"])))
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = load_module("revision_pipeline", paths.PACKAGE / "pipeline.py")
    credibility = load_module("revision_credibility", paths.PACKAGE / "credibility.py")
    additional = load_module("revision_additional", ADDITIONAL_SCRIPT)
    pipe = pipeline.Pipeline()
    core, cohort_builder = pipe.core, pipe.cohort_builder
    core.check_hierarchical_multiplicity()
    seed = cohort_builder.SEED
    reference = {"sleep": pipeline.FINAL_RUN, "blood_pressure": pipeline.FINAL_RUN,
                 "ecg": credibility.ECG_RUN}
    semaglutide = {m: pipe.rebuild(m, "semaglutide", run) for m, run in reference.items()}

    # a. timing
    distribution, recent, joint = [], [], []
    for modality, measurement in TIMING_OUTCOMES.items():
        outcome = semaglutide[modality]
        timing = pair_timing(outcome, pipe.panel(modality)[1])
        distribution += timing_distribution(modality, timing)
        frame = pair_did_with_timing(outcome, measurement, timing)
        recent.append(recent_baseline_did(frame, modality, measurement, seed,
                                          credibility.N_BOOT))
        joint.append(joint_timing_slopes(core, frame, modality, measurement))
    pd.DataFrame(distribution).to_csv(OUT / "timing_distribution.csv", index=False)
    pd.DataFrame(recent).to_csv(OUT / "timing_recent_baseline_did.csv", index=False)
    pd.DataFrame(joint).to_csv(OUT / "timing_joint_slopes.csv", index=False)

    # d. quality-gated sleep heart rate, and e. per-protocol for the remaining outcomes
    check_ungated_sleep_heart_rate(pipe, pipeline, semaglutide["sleep"])
    quality_gated_sleep_heart_rate(pipe, pipeline, semaglutide["sleep"]).to_csv(
        OUT / "sleep_hr_quality_gated.csv", index=False)
    records = credibility.medication_records(cohort_builder, core)
    check_per_protocol(semaglutide, records, additional.OUT / "per_protocol_did.csv")
    per_protocol_extra(core, semaglutide, records).to_csv(OUT / "per_protocol_extra.csv",
                                                          index=False)

    # c. baseline outcomes of the semaglutide ECG match (needs the semaglutide pipeline)
    baseline = [additional.baseline_outcomes(pipe, pipeline, {"ecg": semaglutide["ecg"]})]

    statin_pipe = pipeline.Pipeline(negative_control="statin")
    statin = {m: statin_pipe.rebuild(m, "statin", credibility.STATIN_RUN) for m in MODALITIES}
    baseline.append(additional.baseline_outcomes(
        statin_pipe, pipeline, {f"statin_{m}": statin[m] for m in MODALITIES}))
    pd.concat(baseline, ignore_index=True).to_csv(OUT / "baseline_outcomes.csv", index=False)

    # b. ANCOVA
    estimates = [ancova(outcomes[modality]["rows"], cohort, modality, measurement)
                 for cohort, outcomes in (("semaglutide", semaglutide), ("statin", statin))
                 for modality, measurements in ANCOVA_OUTCOMES.items()
                 for measurement in measurements]
    pd.DataFrame(estimates).to_csv(OUT / "ancova.csv", index=False)

    manifest = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "script_sha256": pipeline.sha256(Path(__file__)),
                "runs": {"semaglutide": str(pipeline.FINAL_RUN.relative_to(paths.OUTPUTS)),
                         "ecg": str(credibility.ECG_RUN.relative_to(paths.OUTPUTS)),
                         "statin": str(credibility.STATIN_RUN.relative_to(paths.OUTPUTS))},
                "n_boot": int(credibility.N_BOOT), "seed": int(seed),
                "recent_baseline_months": RECENT_BASELINE_MONTHS,
                "min_heart_rate_quality": MIN_HEART_RATE_QUALITY,
                "ancova": "OLS follow_up ~ initiator + baseline; SE clustered by pair, t(G-1)"}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
