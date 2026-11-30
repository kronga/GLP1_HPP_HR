"""Post hoc design checks on the three main heart-rate matches.

The main matches (clinic pulse: blood-pressure match; resting ECG heart rate: ECG match; sleep
heart rate: sleep match) are rebuilt with ``pipeline.Pipeline``, checked against the saved
runs of scripts/01_match_cohorts.py and against the reported estimates (2.74, 2.84, 4.51 bpm)
before any variant is computed.

1. Calendar time: each match redrawn with one more exact block, the calendar half-year of
   the baseline (pre) visit, and separately the calendar year (the calendar-aligned match of
   scripts/06_drug_exclusion_calendar.py, generalized from sleep to any modality; propensity
   scores as in the main match, units without a dated pre visit dropped).
2. Heart-rate-modifying drugs. (a) Pairs where either member reports a beta-blocker (C07),
   SSRI/SNRI (N06AB, N06AX16, N06AX21), stimulant (N06BA) or levothyroxine (H03AA) at either
   visit are dropped, without rematching (the rule and drug list of script 06).
   (b) Descriptive: per match and arm, the share who started (absent at baseline, present at
   follow-up) or stopped each of beta-blocker, any antihypertensive (C02, C03, C07, C08,
   C09), SSRI/SNRI, stimulant and levothyroxine between the pair's two visits.
3. Refit-and-rematch bootstrap: the procedure of scripts/02_sleep_robustness.py (resample
   initiators, refit the propensity model, rematch with the same blocks and caliper; 500
   replicates, same seeds) for clinic pulse and ECG heart rate, and for the statin sleep and
   blood-pressure matches. Sleep heart rate already has it (script 02); that result is read,
   not rerun.
4. Statin exposure check: LDL cholesterol (``bt_ldl_cholesterol``, the blood-test panel of
   the phenotype snapshot) DiD in a statin negative-control match drawn on that panel with
   the statin design (lipid covariate out of the propensity model,
   ``plus_diabetes_no_lipids``).
5. E-values for clinic pulse and ECG heart rate, by the method and ``e_value`` of
   scripts/05_e_values.py.
6. Later initiators as controls: each match redrawn with the control pool restricted to
   participants whose first semaglutide report is dated more than 90 days after the control
   window's follow-up visit. All other rules are kept; the propensity model is refit on the
   restricted units, as it is fit on whichever units are matched.

The rematched bootstrap runs its replicates in shards over local worker processes; the
resampling stream is fast-forwarded per shard, so the result equals a sequential run
(checked against script 02's sequential loop before use).

Every new interval is its own pair bootstrap (2,000 resamples, the matching seed of the core
module, percentile), one measurement at a time. Writes OUTPUT_DIR/design_checks/ (aggregate
only): calendar_time.csv, hr_drug_exclusion.csv, hr_drug_changes.csv,
rematched_bootstrap.csv, statin_ldl.csv, e_values.csv, future_initiators.csv, summary.csv,
manifest.json.

    python scripts/13_design_checks.py [--n-bootstrap 500] [--shard-size 25] [--workers 4]
"""

from __future__ import annotations

from hpp_hr import paths

import argparse
import importlib.util
import json
import logging
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = paths.OUTPUTS / "design_checks"
SCRIPTS = paths.PACKAGE.parent / "scripts"
DEFAULT_N_BOOTSTRAP = 500

PULSE = "sitting_blood_pressure_pulse_rate"
ECG_HR = "hr_bpm"
SLEEP_HR = "heart_rate_mean_during_sleep"
REM, NREM = "heart_rate_mean_during_rem", "heart_rate_mean_during_nrem"
REM_MINUS_NREM = "heart_rate_rem_minus_nrem"
LDL = "bt_ldl_cholesterol"
MODALITIES = ("blood_pressure", "ecg", "sleep")
OUTCOMES = {"blood_pressure": [PULSE], "ecg": [ECG_HR],
            "sleep": [SLEEP_HR, REM, NREM, REM_MINUS_NREM]}
REPORTED = {("blood_pressure", PULSE): (2.74, 178), ("ecg", ECG_HR): (2.84, 158),
            ("sleep", SLEEP_HR): (4.51, 86)}
CALENDAR_BLOCK_MONTHS = (6, 12)
ANTIHYPERTENSIVE_ATC = ("C02", "C03", "C07", "C08", "C09")
DRUG_CHANGE_CLASSES = ("beta_blocker", "antihypertensive", "ssri_snri", "stimulant",
                       "levothyroxine")
BOOTSTRAP_OUTCOMES = {"blood_pressure": [PULSE], "ecg": [ECG_HR], "sleep": [SLEEP_HR, REM, NREM]}
# Labels of the `source` column of rematched_bootstrap.csv, kept as in the paper's source data.
BOOTSTRAP_SOURCE_NEW = "this analysis"
BOOTSTRAP_SOURCE_EXISTING = "sleep robustness analyses (existing refit-and-rematch run)"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --- shared ----------------------------------------------------------------------------------

def summarize_measurement(core, rows: pd.DataFrame, measurement: str, label: str) -> dict:
    """The core pair-bootstrap summary of one measurement, with its own seeded stream."""
    result = core.summarize_primary(rows[rows.measurement.eq(measurement)], label)
    if result.empty:
        return {"measurement": measurement, "n_pairs": int(rows.measurement.eq(measurement).sum()),
                "effect": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    row = result.iloc[0]
    return {"measurement": measurement, "n_pairs": int(row.n_pairs), "effect": row.effect,
            "ci_low": row.ci_low, "ci_high": row.ci_high,
            "treated_delta": row.treated_delta, "control_delta": row.control_delta,
            "paired_t_p": row.paired_t_p}


def design_diagnostics(core, units: pd.DataFrame, pairs: pd.DataFrame, label: str) -> dict:
    """Retention, largest |SMD| (and its covariate) and the design gate."""
    eligible = int(units.loc[units.treated.eq(1), "participant_id"].nunique())
    matched = int(pairs.treated_id.nunique()) if len(pairs) else 0
    retention = matched / eligible if eligible else 0.0
    if matched:
        balance = core.balance_table(units, pairs, label)
        worst = balance.loc[balance.smd_after.abs().idxmax()]
        max_abs_smd, worst_covariate = abs(float(worst.smd_after)), worst.covariate
    else:
        max_abs_smd, worst_covariate = np.nan, None
    return {"eligible_initiators": eligible, "matched_initiators": matched,
            "retention": retention, "max_abs_smd": max_abs_smd,
            "worst_covariate": worst_covariate,
            "gate_pass": bool(retention >= core.MIN_MATCH_RETENTION
                              and max_abs_smd < core.MAX_ABS_SMD)}


def match_units(pipe, units: pd.DataFrame, extra_exact: tuple[str, ...] = (),
                refit_propensity: bool = False) -> pd.DataFrame:
    """The main 1:1 optimal match (same covariates, blocks, caliper and seed)."""
    if refit_propensity:
        units = pipe.matching.propensity_score(
            units.drop(columns=["propensity", "ps_logit"]), treatment_col="treated",
            covariate_cols=pipe.core.MATCH_COVARIATES)
    return pipe.matching.optimal_pair_match(
        units, covariate_cols=pipe.core.MATCH_COVARIATES, treatment_col="treated",
        id_col="participant_id", exact_cols=pipe.exact_cols + list(extra_exact),
        caliper_sd=pipe.cohort_builder.CALIPER_SD, seed=pipe.cohort_builder.SEED)


def variant_records(pipe, outcome: dict, units: pd.DataFrame, pairs: pd.DataFrame,
                    modality: str, measurements: list[str], label: str) -> list[dict]:
    """One record per measurement for a redrawn match on `units`."""
    core = pipe.core
    diagnostics = design_diagnostics(core, units, pairs, f"{modality}:{label}")
    rows = (core.pair_effects(pairs, core.unit_deltas(outcome["values"], units))
            if len(pairs) else pd.DataFrame(columns=["measurement", "did"]))
    return [{"modality": modality, "variant": label, **diagnostics,
             **summarize_measurement(core, rows, measurement, label)}
            for measurement in measurements]


def check_main_estimates(semaglutide: dict) -> None:
    for (modality, measurement), (effect, n_pairs) in REPORTED.items():
        row = semaglutide[modality]["result"].set_index("measurement").loc[measurement]
        assert round(float(row.effect), 2) == effect, (modality, row.effect)
        assert int(row.n_pairs) == n_pairs, (modality, row.n_pairs)
        assert bool(row.design_gate_pass), modality


def check_rematch_reproduces_main(pipe, outcome: dict, modality: str) -> None:
    """`match_units` on the main units redraws exactly the main match."""
    pairs = match_units(pipe, outcome["units"])
    key = ["treated_id", "control_id", "pre_stage", "post_stage"]
    assert pairs[key].sort_values(key).reset_index(drop=True).equals(
        outcome["pairs"][key].sort_values(key).reset_index(drop=True)), modality


# --- 1. calendar time ----------------------------------------------------------------------------

def calendar_records(pipe, mechanism, outcome: dict, modality: str, months: int) -> list[dict]:
    """Script 06's calendar-aligned rematch for any modality: extra exact block = the
    calendar period of the pre visit (units without a dated pre visit dropped)."""
    dates = pipe.panel(modality)[1]
    units = outcome["units"]
    pre_dates = pd.Series([dates.get((pid, stage), pd.NaT)
                           for pid, stage in zip(units.participant_id, units.pre_stage)])
    units = units.assign(pre_period=mechanism.calendar_period(pre_dates, months).to_numpy())
    units = units[pre_dates.notna().to_numpy()]
    pairs = match_units(pipe, units, extra_exact=("pre_period",))
    timing = pipe.cohort_builder.timing_diagnostics(modality, pairs, outcome["windows"], dates)
    label = f"calendar {months}-month block"
    return [record | {"block_months": months,
                      "pre_calendar_gap_median_days":
                          timing.get("absolute_pre_calendar_gap_median_days"),
                      "post_calendar_gap_median_days":
                          timing.get("absolute_post_calendar_gap_median_days")}
            for record in variant_records(pipe, outcome, units, pairs, modality,
                                          OUTCOMES[modality], label)]


def main_match_records(pipe, outcome: dict, modality: str) -> list[dict]:
    """The unchanged main match in the same layout (calendar gaps for reference), with the
    estimate and interval of the saved run rather than a new bootstrap."""
    timing = pipe.cohort_builder.timing_diagnostics(modality, outcome["pairs"],
                                                    outcome["windows"], pipe.panel(modality)[1])
    saved = outcome["result"].set_index("measurement")
    return [record | saved.loc[record["measurement"], ["n_pairs", "effect", "ci_low",
                                                       "ci_high"]].to_dict()
            | {"block_months": np.nan,
               "pre_calendar_gap_median_days":
                   timing.get("absolute_pre_calendar_gap_median_days"),
               "post_calendar_gap_median_days":
                   timing.get("absolute_post_calendar_gap_median_days")}
            for record in variant_records(pipe, outcome, outcome["units"], outcome["pairs"],
                                          modality, OUTCOMES[modality], "main match")]


def check_calendar_against_script06(calendar: pd.DataFrame, mechanism) -> None:
    """For REM minus NREM on the sleep match, the generalized rematch equals script 06's."""
    saved = pd.read_csv(mechanism.OUT / "calendar_aligned.csv")
    saved = saved[saved.measurement.eq(REM_MINUS_NREM)]
    for months in CALENDAR_BLOCK_MONTHS:
        reference = saved[saved.modality.str.contains(f"({months}-month", regex=False)].iloc[0]
        mine = calendar[calendar.modality.eq("sleep") & calendar.block_months.eq(months)
                        & calendar.measurement.eq(REM_MINUS_NREM)].iloc[0]
        assert mine.n_pairs == reference.n_pairs, months
        assert np.isclose(mine.effect, reference.effect, rtol=0, atol=1e-9), months
        assert np.isclose(mine.retention, reference.retention, rtol=0, atol=1e-12), months
        assert np.isclose(mine.max_abs_smd, reference.max_abs_smd, rtol=0, atol=1e-12), months


# --- 2. heart-rate-modifying drugs ---------------------------------------------------------------

def medication_classes(cohort_builder, core, mechanism) -> pd.DataFrame:
    """(participant_id, research_stage, drug_class) for every reported class: script 06's
    four heart-rate classes (ATC prefix or name) and any antihypertensive (ATC C02, C03,
    C07, C08, C09, or a beta-blocker by name)."""
    from hpp_hr import inputs
    from hpp_hr.medication_events import prepare_medication_events
    events, meta = prepare_medication_events(inputs.table("medications"))
    events = events.merge(meta[["medication", "ATC", "Generic"]].drop_duplicates("medication"),
                          on="medication", how="left")
    atc = events.ATC.fillna("").astype(str).str.upper()
    name = (events.Generic.fillna("").astype(str) + " "
            + events.medication.fillna("").astype(str)).str.lower()
    flags = {drug_class: atc.str.startswith(prefixes) | name.str.contains(pattern, regex=True)
             for drug_class, (prefixes, pattern) in mechanism.HEART_RATE_DRUGS.items()}
    flags["antihypertensive"] = atc.str.startswith(ANTIHYPERTENSIVE_ATC) | flags["beta_blocker"]
    visit = pd.DataFrame({
        "participant_id": cohort_builder.as_registration_code(events.RegistrationCode,
                                                              core).to_numpy(),
        "research_stage": events.research_stage.map(cohort_builder.canonical_stage).to_numpy()})
    return pd.concat([visit[mask.to_numpy()].assign(drug_class=drug_class)
                      for drug_class, mask in flags.items()]).drop_duplicates()


def check_medication_classes(classes: pd.DataFrame, flags: pd.DataFrame) -> None:
    """The four heart-rate classes together are exactly script 06's flagged visits."""
    four = classes[classes.drug_class.isin(["beta_blocker", "ssri_snri", "stimulant",
                                            "levothyroxine"])]
    assert (set(zip(four.participant_id, four.research_stage))
            == set(zip(flags.participant_id, flags.research_stage)))


def drug_free_pairs(pairs: pd.DataFrame, flags: pd.DataFrame) -> np.ndarray:
    """Script 06's rule: a pair is dropped if either member reports a heart-rate drug at the
    pre or the post visit. Returns the keep mask."""
    on_drug = set(zip(flags.participant_id, flags.research_stage))
    return np.array([not any((member, stage) in on_drug
                             for member in (p.treated_id, p.control_id)
                             for stage in (p.pre_stage, p.post_stage))
                     for p in pairs.itertuples(index=False)], dtype=bool)


def drug_exclusion_records(pipe, outcome: dict, modality: str, flags: pd.DataFrame,
                           measurements: list[str]) -> list[dict]:
    keep = drug_free_pairs(outcome["pairs"], flags)
    kept_pairs = outcome["pairs"][keep]
    return [record | {"pairs_dropped": int((~keep).sum()), "pairs_kept": int(keep.sum())}
            for record in variant_records(pipe, outcome, outcome["units"], kept_pairs,
                                          modality, measurements,
                                          "heart-rate drugs excluded (no rematch)")]


def check_drug_exclusion_against_script06(pipe, mechanism, sleep: dict,
                                          flags: pd.DataFrame) -> None:
    saved = pd.read_csv(mechanism.OUT / "hr_drug_exclusion.csv").set_index("measurement")
    mine = pd.DataFrame(drug_exclusion_records(pipe, sleep, "sleep", flags,
                                               [REM, NREM, REM_MINUS_NREM]))
    for record in mine.itertuples(index=False):
        reference = saved.loc[record.measurement]
        assert record.n_pairs == reference.n_pairs and record.pairs_kept == reference.pairs_kept
        assert np.isclose(record.effect, reference.effect, rtol=0, atol=1e-9)


def drug_change_table(outcome: dict, modality: str, classes: pd.DataFrame,
                      reported_visits: set[tuple[str, str]]) -> list[dict]:
    """Per arm and class: started (absent at pre, present at post) or stopped between the
    pair's two visits. 'Absent' means not reported: the medication record has rows only
    for drugs reported, so a visit with no row is either no medication or no answer, and
    the two cannot be told apart. The number reporting any medication at both visits is
    given for scale."""
    pairs = outcome["pairs"]
    records = []
    for arm, column in (("initiator", "treated_id"), ("control", "control_id")):
        members = list(zip(pairs[column], pairs.pre_stage, pairs.post_stage))
        both_reporting = sum((p, pre) in reported_visits and (p, post) in reported_visits
                             for p, pre, post in members)
        for drug_class in DRUG_CHANGE_CLASSES:
            subset = classes[classes.drug_class.eq(drug_class)]
            on = set(zip(subset.participant_id, subset.research_stage))
            at_pre = np.array([(p, pre) in on for p, pre, _ in members])
            at_post = np.array([(p, post) in on for p, _, post in members])
            records.append({
                "modality": modality, "arm": arm, "drug_class": drug_class, "n": len(members),
                "n_reporting_any_medication_both_visits": int(both_reporting),
                "n_on_at_baseline": int(at_pre.sum()), "n_on_at_follow_up": int(at_post.sum()),
                "n_started": int((~at_pre & at_post).sum()),
                "pct_started": 100 * (~at_pre & at_post).mean(),
                "n_stopped": int((at_pre & ~at_post).sum()),
                "pct_stopped": 100 * (at_pre & ~at_post).mean()})
    return records


# --- 3. refit-and-rematch bootstrap ----------------------------------------------------------

# Filled just before the worker pool forks: job key -> (pipe, outcome, measurements).
BOOTSTRAP_JOBS: dict = {}


def bootstrap_replicates(pipe, pipeline, outcome: dict, measurements: list[str],
                         start: int, stop: int) -> list[dict]:
    """Replicates start..stop-1 of script 02's rematched bootstrap (resample initiators,
    refit the propensity model, rematch with the same blocks and caliper). The resampling
    stream is fast-forwarded past the first `start` replicates, each of which draws one
    vector of `n_treated` indices, so any split of the replicates gives exactly the
    sequential result."""
    core, cohort_builder, matching = pipe.core, pipe.cohort_builder, pipe.matching
    base_units = outcome["units"].drop(columns=["propensity", "ps_logit"])
    n_treated = base_units.loc[base_units.treated.eq(1), "participant_id"].nunique()
    rng = np.random.default_rng(cohort_builder.SEED + pipeline.RESAMPLING_SEED_OFFSET)
    for _ in range(start):
        rng.integers(0, n_treated, size=n_treated)
    records = []
    for replicate in range(start, stop):
        units, deltas = pipe.bootstrap_rematch.resample_treated_units(
            base_units, outcome["deltas"], rng)
        units = matching.propensity_score(
            units, treatment_col="treated", covariate_cols=core.MATCH_COVARIATES)
        pairs = matching.optimal_pair_match(
            units, covariate_cols=core.MATCH_COVARIATES, treatment_col="treated",
            id_col="participant_id", exact_cols=pipe.exact_cols,
            caliper_sd=cohort_builder.CALIPER_SD, seed=cohort_builder.SEED + replicate)
        if pairs.empty:
            continue
        rows = core.pair_effects(pairs, deltas)
        for measurement in measurements:
            group = rows.loc[rows.measurement.eq(measurement), ["treated_id", "did"]].dropna()
            records.append({"replicate": replicate, "estimand_type": "endpoint",
                            "estimand": measurement, "n_pairs": int(group.treated_id.nunique()),
                            "estimate": float(group.did.mean()) if len(group) else np.nan})
    return records


def run_shard(task: tuple) -> tuple:
    key, start, stop = task
    return key, bootstrap_replicates(*BOOTSTRAP_JOBS[key], start, stop)


def bootstrap_summary(pipe, outcome: dict, measurements: list[str], records: list[dict],
                      n_bootstrap: int) -> pd.DataFrame:
    """Percentile summary of ``bootstrap_rematch``, beside the fixed-match interval of the
    main match."""
    observed = outcome["result"].set_index("measurement").loc[measurements]
    observed = pd.DataFrame({
        "estimand_type": "endpoint", "estimand": measurements,
        "observed_estimate": observed.effect.to_numpy(float),
        "observed_n_pairs": observed.n_pairs.to_numpy(int),
        "fixed_match_ci_low": observed.ci_low.to_numpy(float),
        "fixed_match_ci_high": observed.ci_high.to_numpy(float)})
    summary = pipe.bootstrap_rematch.summarize(pd.DataFrame(records), observed, n_bootstrap)
    fixed = observed.set_index("estimand")[["fixed_match_ci_low", "fixed_match_ci_high"]]
    return summary.merge(fixed, left_on="estimand", right_index=True, how="left")


def rematched_bootstraps(pipeline, jobs: dict, n_bootstrap: int, shard_size: int,
                         n_workers: int) -> dict:
    """Every job's rematched bootstrap, its replicates split into shards over forked local
    worker processes. jobs: key -> (pipe, outcome, measurements)."""
    BOOTSTRAP_JOBS.clear()
    BOOTSTRAP_JOBS.update({key: (pipe, pipeline, outcome, measurements)
                           for key, (pipe, outcome, measurements) in jobs.items()})
    tasks = [(key, start, min(start + shard_size, n_bootstrap))
             for key in jobs for start in range(0, n_bootstrap, shard_size)]
    records = {key: [] for key in jobs}
    with multiprocessing.get_context("fork").Pool(n_workers) as pool:
        for done, (key, shard) in enumerate(pool.imap_unordered(run_shard, tasks), start=1):
            records[key] += shard
            logging.info("rematched bootstrap: %d/%d shards", done, len(tasks))
    return {key: bootstrap_summary(pipe, outcome, measurements, records[key], n_bootstrap)
            for key, (pipe, outcome, measurements) in jobs.items()}


def check_bootstrap_against_script02(pipe, pipeline, sleep: dict) -> None:
    """Three replicates, split into shards of one over two workers, equal script 02's own
    sequential loop (identical summaries)."""
    n = 3
    job = {"check": (pipe, sleep, pipeline.SLEEP_HEART_RATE)}
    mine = rematched_bootstraps(pipeline, job, n, shard_size=1, n_workers=2)["check"]
    theirs = pipeline.rematched_bootstrap(pipe, sleep, n)
    columns = ["estimand", "bootstrap_mean", "bootstrap_ci_low", "bootstrap_ci_high",
               "median_matched_pairs"]
    pd.testing.assert_frame_equal(mine[columns].sort_values("estimand").reset_index(drop=True),
                                  theirs[columns].sort_values("estimand").reset_index(drop=True))


def existing_sleep_bootstrap(pipeline) -> pd.DataFrame:
    saved = pd.read_csv(pipeline.OUT / "rematched_bootstrap_summary.csv")
    return saved[saved.estimand.isin(BOOTSTRAP_OUTCOMES["sleep"])]


# --- 4. statin LDL -----------------------------------------------------------------------------

def statin_blood_test_match(statin_pipe) -> dict:
    """The statin negative-control design (statin pipeline) on the blood-test panel; no saved
    run exists for it, so it is drawn here."""
    cohort_builder = statin_pipe.cohort_builder
    values, dates = statin_pipe.panel("hmo")
    outcome, windows, _ = cohort_builder.run_instrument(
        statin_pipe.core, "hmo", values, statin_pipe.exposure("statin"), dates,
        statin_pipe.covariates, statin_pipe.first_use("statin"), cohort_builder.FLOOR_MONTHS,
        statin_pipe.blocking, stages=cohort_builder.MAIN_STAGES)
    if not outcome:
        raise RuntimeError("statin/hmo: no match could be drawn")
    outcome["values"], outcome["windows"] = values, windows
    return outcome


# --- 5. E-values ----------------------------------------------------------------------------------

def e_value_record(e_values_script, result_row: pd.Series, modality: str) -> dict:
    """Script 05's E-value: d = effect / baseline SD, RR = exp(0.91 d), for the estimate and
    the CI bound nearer the null (1 when the interval crosses zero)."""
    baseline_sd = result_row.equivalence_margin_0p2_baseline_sd / 0.2
    d = result_row.effect / baseline_sd
    bound = result_row.ci_low if result_row.effect > 0 else result_row.ci_high
    crosses_null = np.sign(result_row.ci_low) != np.sign(result_row.ci_high)
    d_bound = 0.0 if crosses_null else bound / baseline_sd
    return {"modality": modality, "measurement": result_row.name,
            "n_pairs": int(result_row.n_pairs), "effect": result_row.effect,
            "ci_low": result_row.ci_low, "ci_high": result_row.ci_high,
            "baseline_sd": baseline_sd, "standardized_effect": d,
            "approx_rr": float(np.exp(0.91 * d)),
            "e_value_estimate": e_values_script.e_value(float(np.exp(0.91 * d))),
            "e_value_ci_bound": e_values_script.e_value(float(np.exp(0.91 * d_bound)))}


def check_e_value_against_script05(e_values_script, sleep: dict) -> None:
    saved = pd.read_csv(e_values_script.OUT / "e_values.csv").set_index("outcome")
    reference = saved.loc[e_values_script.OUTCOMES[SLEEP_HR]]
    mine = e_value_record(e_values_script,
                          sleep["result"].set_index("measurement").loc[SLEEP_HR], "sleep")
    assert np.isclose(mine["e_value_estimate"], reference.e_value_estimate, rtol=0, atol=1e-9)
    assert np.isclose(mine["e_value_ci_bound"], reference.e_value_ci_bound, rtol=0, atol=1e-9)


# --- 6. later initiators as controls -------------------------------------------------------------

def first_semaglutide_report(cohort_builder) -> pd.Series:
    """participant_id -> earliest dated semaglutide report (NaT if any report is undated)."""
    reports = cohort_builder.load_all_glp_reports()
    semaglutide = reports.medication.astype(str).str.contains(
        cohort_builder.AGENTS["semaglutide"], case=False, regex=True)
    return cohort_builder.glp_first_use(reports[semaglutide.to_numpy()])


def future_initiator_units(units: pd.DataFrame, dates: pd.Series,
                           first_semaglutide: pd.Series, guard_days: int) -> pd.DataFrame:
    """Initiator units plus control units whose participant's first semaglutide report is
    dated more than `guard_days` after the control window's follow-up visit."""
    first = units.participant_id.map(first_semaglutide)
    post_date = pd.Series([dates.get((pid, stage), pd.NaT)
                           for pid, stage in zip(units.participant_id, units.post_stage)],
                          index=units.index)
    later_initiator = first.notna() & post_date.notna() & (
        first > post_date + pd.Timedelta(days=guard_days))
    return units[units.treated.eq(1) | later_initiator].reset_index(drop=True)


def check_future_initiator_units() -> None:
    units = pd.DataFrame({"participant_id": ["a", "b", "c", "d"], "post_stage": ["s"] * 4,
                          "treated": [1, 0, 0, 0]})
    dates = pd.Series(pd.to_datetime(["2021-01-01"] * 4, utc=True),
                      index=pd.MultiIndex.from_tuples([(p, "s") for p in "abcd"]))
    first = pd.Series(pd.to_datetime(["2020-01-01", "2021-03-01", "2021-05-01", None], utc=True),
                      index=list("abcd"))
    kept = future_initiator_units(units, dates, first, guard_days=90)
    assert kept.participant_id.tolist() == ["a", "c"]   # b inside the guard; d never started


def future_initiator_records(pipe, outcome: dict, modality: str,
                             first_semaglutide: pd.Series) -> list[dict]:
    units = future_initiator_units(outcome["units"], pipe.panel(modality)[1],
                                   first_semaglutide, pipe.cohort_builder.GLP_REPORT_GUARD_DAYS)
    controls = units[units.treated.eq(0)]
    pool = {"control_pool_participants": int(controls.participant_id.nunique()),
            "control_pool_units": len(controls),
            "main_control_pool_participants": int(outcome["units"].loc[
                outcome["units"].treated.eq(0), "participant_id"].nunique())}
    pairs = match_units(pipe, units, refit_propensity=True)
    return [record | pool for record in variant_records(
        pipe, outcome, units, pairs, modality, OUTCOMES[modality],
        "future semaglutide initiators as controls")]


# --- summary -------------------------------------------------------------------------------------

def summary_rows(frame: pd.DataFrame, analysis: str, note) -> list[dict]:
    return [{"analysis": analysis, "outcome": f"{row.modality}:{row.measurement}",
             "estimate": row.effect, "ci_low": row.ci_low, "ci_high": row.ci_high,
             "pairs": int(row.n_pairs), "retention": row.retention, "max_abs_smd": row.max_abs_smd,
             "gate_pass": row.gate_pass, "note": note(row) if callable(note) else note}
            for row in frame.itertuples(index=False)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    parser.add_argument("--shard-size", type=int, default=25)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    check_future_initiator_units()
    pipeline = load_module("design_pipeline", paths.PACKAGE / "pipeline.py")
    credibility = load_module("design_credibility", paths.PACKAGE / "credibility.py")
    e_values_script = load_module("design_e_values", SCRIPTS / "05_e_values.py")
    mechanism = load_module("design_mechanism", SCRIPTS / "06_drug_exclusion_calendar.py")
    mechanism.check_helpers()

    pipe = pipeline.Pipeline()
    core, cohort_builder = pipe.core, pipe.cohort_builder
    reference = {"blood_pressure": pipeline.FINAL_RUN, "ecg": credibility.ECG_RUN,
                 "sleep": pipeline.FINAL_RUN}
    semaglutide = {m: pipe.rebuild(m, "semaglutide", run) for m, run in reference.items()}
    check_main_estimates(semaglutide)
    for modality, outcome in semaglutide.items():
        check_rematch_reproduces_main(pipe, outcome, modality)
    logging.info("main matches reproduce the reported estimates")

    main_frame = pd.DataFrame([r for m in MODALITIES
                               for r in main_match_records(pipe, semaglutide[m], m)])

    # 1. calendar time
    calendar = pd.DataFrame([r for m in MODALITIES for months in CALENDAR_BLOCK_MONTHS
                             for r in calendar_records(pipe, mechanism, semaglutide[m], m,
                                                       months)])
    check_calendar_against_script06(calendar, mechanism)
    pd.concat([main_frame, calendar], ignore_index=True).to_csv(OUT / "calendar_time.csv",
                                                                index=False)

    # 2. heart-rate-modifying drugs
    flags = mechanism.medication_flags(cohort_builder, core)
    classes = medication_classes(cohort_builder, core, mechanism)
    check_medication_classes(classes, flags)
    check_drug_exclusion_against_script06(pipe, mechanism, semaglutide["sleep"], flags)
    exclusion = pd.DataFrame([r for m in MODALITIES for r in drug_exclusion_records(
        pipe, semaglutide[m], m, flags, OUTCOMES[m])])
    exclusion.to_csv(OUT / "hr_drug_exclusion.csv", index=False)
    records = credibility.medication_records(cohort_builder, core)
    reported_visits = set(zip(records.participant_id, records.research_stage))
    pd.DataFrame([r for m in MODALITIES for r in drug_change_table(
        semaglutide[m], m, classes, reported_visits)]).to_csv(OUT / "hr_drug_changes.csv",
                                                               index=False)

    # 5. E-values
    check_e_value_against_script05(e_values_script, semaglutide["sleep"])
    e_values = pd.DataFrame([
        e_value_record(e_values_script,
                       semaglutide[m]["result"].set_index("measurement").loc[x], m)
        for m, x in (("blood_pressure", PULSE), ("ecg", ECG_HR), ("sleep", SLEEP_HR))])
    e_values.to_csv(OUT / "e_values.csv", index=False)

    # 6. later initiators as controls
    first_semaglutide = first_semaglutide_report(cohort_builder)
    future = pd.DataFrame([r for m in MODALITIES for r in future_initiator_records(
        pipe, semaglutide[m], m, first_semaglutide)])
    future["participants_with_dated_semaglutide_report"] = int(first_semaglutide.notna().sum())
    future.to_csv(OUT / "future_initiators.csv", index=False)

    # 3. rematched bootstrap (semaglutide sleep already exists from script 02; read, not rerun)
    check_bootstrap_against_script02(pipe, pipeline, semaglutide["sleep"])
    statin_pipe = pipeline.Pipeline(negative_control="statin")
    statin = {m: statin_pipe.rebuild(m, "statin", credibility.STATIN_RUN)
              for m in ("blood_pressure", "sleep")}
    jobs = {("semaglutide", m): (pipe, semaglutide[m], BOOTSTRAP_OUTCOMES[m])
            for m in ("blood_pressure", "ecg")}
    jobs |= {("statin", m): (statin_pipe, statin[m], BOOTSTRAP_OUTCOMES[m])
             for m in ("blood_pressure", "sleep")}
    summaries = rematched_bootstraps(pipeline, jobs, args.n_bootstrap, args.shard_size,
                                     args.workers)
    bootstrap = [summary.assign(cohort=cohort, modality=m, source=BOOTSTRAP_SOURCE_NEW)
                 for (cohort, m), summary in summaries.items()]
    bootstrap.append(existing_sleep_bootstrap(pipeline).assign(
        cohort="semaglutide", modality="sleep", source=BOOTSTRAP_SOURCE_EXISTING))
    bootstrap = pd.concat(bootstrap, ignore_index=True)
    main_design = {("semaglutide", m): semaglutide[m] for m in MODALITIES} | {
        ("statin", m): statin[m] for m in statin}
    for column in ("retention", "max_abs_smd"):
        bootstrap[column] = [main_design[(c, m)][column]
                             for c, m in zip(bootstrap.cohort, bootstrap.modality)]
    bootstrap.to_csv(OUT / "rematched_bootstrap.csv", index=False)

    # 4. statin LDL
    hmo = statin_blood_test_match(statin_pipe)
    ldl = pd.DataFrame(variant_records(statin_pipe, hmo, hmo["units"], hmo["pairs"], "hmo",
                                       [LDL], "statin initiators vs matched controls"))
    ldl.to_csv(OUT / "statin_ldl.csv", index=False)

    # summary
    summary = summary_rows(main_frame, "main match (reproduced)", "")
    summary += summary_rows(calendar, "calendar time block",
                            lambda r: f"{r.block_months:.0f}-month block of baseline visit; "
                                      f"worst covariate {r.worst_covariate}")
    summary += summary_rows(exclusion, "heart-rate drugs excluded",
                            lambda r: f"no rematch; {r.pairs_dropped} pairs dropped; retention "
                                      "= kept pairs / eligible initiators")
    for row in bootstrap.itertuples(index=False):
        gate = main_design[(row.cohort, row.modality)]["result"].design_gate_pass.iloc[0]
        summary.append({
            "analysis": f"rematched bootstrap ({row.cohort})",
            "outcome": f"{row.modality}:{row.estimand}", "estimate": row.observed_estimate,
            "ci_low": row.bootstrap_ci_low, "ci_high": row.bootstrap_ci_high,
            "pairs": row.observed_n_pairs, "retention": row.retention,
            "max_abs_smd": row.max_abs_smd, "gate_pass": bool(gate),
            "note": f"{row.bootstrap_replicates_estimable} replicates, median "
                    f"{row.median_matched_pairs:.0f} pairs; fixed-match CI "
                    f"{row.fixed_match_ci_low:.2f} to {row.fixed_match_ci_high:.2f}; {row.source}"})
    summary += summary_rows(ldl, "statin LDL exposure check",
                            lambda r: f"LDL mg/dL; statin design on the blood-test panel; "
                                      f"worst covariate {r.worst_covariate}")
    for row in e_values.itertuples(index=False):
        design = semaglutide[row.modality]
        summary.append({
            "analysis": "E-value", "outcome": f"{row.modality}:{row.measurement}",
            "estimate": row.e_value_estimate, "ci_low": np.nan, "ci_high": np.nan,
            "pairs": row.n_pairs, "retention": design["retention"],
            "max_abs_smd": design["max_abs_smd"], "gate_pass": True,
            "note": f"estimate = E-value of the point estimate; E-value of the CI bound "
                    f"nearer the null {row.e_value_ci_bound:.2f}; d = "
                    f"{row.standardized_effect:.3f}"})
    summary += summary_rows(future, "future initiators as controls",
                            lambda r: f"control pool {r.control_pool_participants} participants "
                                      f"(main {r.main_control_pool_participants}); propensity "
                                      f"refit; worst covariate {r.worst_covariate}"
                                      + ("" if r.gate_pass else "; FAILS design gate"))
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)

    files = {
        "calendar_time.csv": "Main matches and rematches with an exact block for the "
                             "calendar half-year or year of the baseline visit",
        "hr_drug_exclusion.csv": "DiD after dropping pairs where either member reports a "
                                 "beta-blocker, SSRI/SNRI, stimulant or levothyroxine at "
                                 "either visit (no rematch)",
        "hr_drug_changes.csv": "Share of initiators and controls starting or stopping each "
                               "heart-rate-relevant drug class between the two visits",
        "rematched_bootstrap.csv": "Refit-and-rematch bootstrap percentile CIs (procedure of "
                                   "scripts/02); semaglutide sleep read from script 02",
        "statin_ldl.csv": "LDL cholesterol DiD in a statin negative-control match on the "
                          "blood-test panel",
        "e_values.csv": "E-values (method of scripts/05) for clinic pulse, ECG and sleep "
                        "heart rate",
        "future_initiators.csv": "Rematches with controls restricted to later semaglutide "
                                 "initiators (first report > 90 days after control follow-up)",
        "summary.csv": "One row per analysis and outcome",
    }
    manifest = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "script_sha256": pipeline.sha256(Path(__file__)),
                "runs": {"semaglutide": str(pipeline.FINAL_RUN.relative_to(paths.OUTPUTS)),
                         "ecg": str(credibility.ECG_RUN.relative_to(paths.OUTPUTS)),
                         "statin": str(credibility.STATIN_RUN.relative_to(paths.OUTPUTS))},
                "pair_bootstrap": {"n": int(core.N_BOOT), "seed": int(core.SEED),
                                   "interval": "percentile, one measurement at a time"},
                "rematched_bootstrap": {"n": args.n_bootstrap,
                                        "seed": int(cohort_builder.SEED
                                                    + pipeline.RESAMPLING_SEED_OFFSET)},
                "runtime_minutes": round((time.time() - started) / 60, 1),
                "files": files}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(pd.DataFrame(summary)[["analysis", "outcome", "estimate", "ci_low", "ci_high",
                                 "pairs"]].round(3).to_string(index=False))
    print(f"wrote {OUT} in {manifest['runtime_minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
