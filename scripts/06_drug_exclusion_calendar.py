"""Post hoc analyses on the primary matched sleep pairs: heart-rate drug exclusion, a
calendar-aligned rematch, and checks on what moves with the sleep heart-rate change.

Pairs where either member reports a beta-blocker, SSRI/SNRI, stimulant or levothyroxine at
the pre or post visit are dropped without rematching. The calendar-aligned match adds the
pre visit's calendar half-year as an exact block (full year if the design gate fails). Also:
daytime pulse and resting-ECG heart rate, REM and NREM HRV (with and without adjustment for
same-state heart rate), breathing indices, and grip strength, activity and haemoglobin, with
Benjamini-Hochberg FDR across the new DiD tests. Writes OUTPUT_DIR/mechanism/ (aggregate only).

    python scripts/06_drug_exclusion_calendar.py
"""

from __future__ import annotations

from hpp_hr import paths
import importlib.util
import logging
import re
import sys
from pathlib import Path


import numpy as np
import pandas as pd

OUT = paths.OUTPUTS / "mechanism"
SNAPSHOT_CSV = paths.SNAPSHOT
# Baseline answers and follow-up answers live in separate files.
LIFESTYLE_CSVS = ("lifestyle_questionnaire", "lifestyle_questionnaire_follow_up")

REM = "heart_rate_mean_during_rem"
NREM = "heart_rate_mean_during_nrem"
REM_MINUS_NREM = "heart_rate_rem_minus_nrem"
PRIMARY = [REM, REM_MINUS_NREM]

DAYTIME_PULSE = "sitting_blood_pressure_pulse_rate"
ECG_HR = "ecg_heart_rate"
HEART_RATE_BOUNDS = (30, 140)

HRV_INDICES = ["frequency_hf", "frequency_lf", "frequency_lfhf", "frequency_lfn",
               "frequency_hfn", "nonlinear_dfa_alpha1", "time_meannn"]
HRV_QUALITY_MIN = 50
# |meanNN - 60000/HR| / (60000/HR) above this marks an HRV window whose NN series does not
# describe the night the device heart rate describes.
MEANNN_HR_TOLERANCE = 0.20

BREATHING = ["ahi", "odi", "ahi_during_rem", "odi_during_rem"]
OSA_AHI_CUT = 15.0

GRIP = "hand_grip_mean"
ACTIVITY = "moderate_activity_minutes_week"
HAEMOGLOBIN = "haemoglobin"

# ATC prefixes first, names as the fallback for rows whose ATC/Generic is empty.
HEART_RATE_DRUGS = {
    "beta_blocker": (("C07",), r"bisoprolol|atenolol|propranolol|metoprolol|carvedilol|"
                               r"nebivolol|labetalol|sotalol|concor|cardiloc|deralin"),
    "ssri_snri": (("N06AB", "N06AX16", "N06AX21"),
                  r"sertraline|escitalopram|citalopram|fluoxetine|paroxetine|fluvoxamine|"
                  r"venlafaxine|duloxetine|cipralex|lustral|prozac|seroxat|efexor|cymbalta"),
    "stimulant": (("N06BA",), r"methylphenidate|ritalin|concerta|lisdexamfetamine|"
                              r"vyvanse|amphetamine|modafinil|atomoxetine"),
    "levothyroxine": (("H03AA",), r"levothyroxine|euthyrox|eltroxin|thyroxine"),
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- panels

def long_panel(frame: pd.DataFrame, participant: pd.Series, stage: pd.Series,
               columns: list[str], core, cohort_builder) -> pd.DataFrame:
    """Wide rows -> the (participant_id, research_stage, measurement, value) panel schema."""
    work = frame[columns].apply(pd.to_numeric, errors="coerce")
    work["participant_id"] = cohort_builder.as_registration_code(
        pd.Series(np.asarray(participant)), core).to_numpy()
    work["research_stage"] = pd.Series(np.asarray(stage)).map(cohort_builder.canonical_stage).to_numpy()
    work = work[work.research_stage.isin(core.SUPPORTED_STAGES)]
    return core._to_long(work, columns)


def ecg_panel(core, cohort_builder) -> pd.DataFrame:
    frame, meta = core.read_snapshot("ECG", "ECG", ["hr_bpm"])
    if "RegistrationCode" in frame.index.names:
        participant = frame.index.get_level_values("RegistrationCode")
    else:
        participant = meta["RegistrationCode"]
    frame = frame.rename(columns={"hr_bpm": ECG_HR})
    frame.loc[~pd.to_numeric(frame[ECG_HR], errors="coerce").between(*HEART_RATE_BOUNDS),
              ECG_HR] = np.nan
    return long_panel(frame, participant, meta["research_stage"], [ECG_HR], core, cohort_builder)


def hrv_panel(core, cohort_builder) -> pd.DataFrame:
    """REM/NREM HRV with the HRV quality-score gate plus the meanNN-vs-device-HR check."""
    columns = []
    for state in ("rem", "nrem"):
        columns += [f"neurokit_hrv_{index}_during_{state}" for index in HRV_INDICES]
        columns += [f"neurokit_hrv_quality_score_during_{state}",
                    f"heart_rate_mean_during_{state}"]
    frame, meta = core.read_snapshot("sleep", "sleep_hrv", columns)
    frame = frame.apply(pd.to_numeric, errors="coerce")
    for state in ("rem", "nrem"):
        hr = frame[f"heart_rate_mean_during_{state}"]
        implied_meannn = 60000.0 / hr.where(hr.between(*HEART_RATE_BOUNDS))
        meannn = frame[f"neurokit_hrv_time_meannn_during_{state}"]
        disagreement = (meannn - implied_meannn).abs() / implied_meannn
        unusable = (frame[f"neurokit_hrv_quality_score_during_{state}"].lt(HRV_QUALITY_MIN)
                    | frame[f"neurokit_hrv_quality_score_during_{state}"].isna()
                    | disagreement.gt(MEANNN_HR_TOLERANCE) | disagreement.isna())
        for index in HRV_INDICES:
            frame.loc[unusable, f"neurokit_hrv_{index}_during_{state}"] = np.nan
    hrv_columns = [f"neurokit_hrv_{index}_during_{state}"
                   for state in ("rem", "nrem") for index in HRV_INDICES]
    if "RegistrationCode" in frame.index.names:
        participant = frame.index.get_level_values("RegistrationCode")
    else:
        participant = meta["RegistrationCode"]
    return long_panel(frame, participant, meta["research_stage"], hrv_columns, core, cohort_builder)


def grip_panel(core, cohort_builder) -> pd.DataFrame:
    frame = pd.read_csv(SNAPSHOT_CSV / "hand_grip" / "hand_grip.csv",
                        usecols=["participant_id", "research_stage", "hand_grip_left",
                                 "hand_grip_right"])
    hands = frame[["hand_grip_left", "hand_grip_right"]].apply(pd.to_numeric, errors="coerce")
    frame[GRIP] = hands.where(hands.gt(0)).mean(axis=1)
    return long_panel(frame, frame.participant_id, frame.research_stage, [GRIP], core, cohort_builder)


def haemoglobin_panel(core, cohort_builder) -> pd.DataFrame:
    frame, meta = core.read_snapshot("cbc", "cbc", ["hgb"])
    if "RegistrationCode" in frame.index.names:
        participant = frame.index.get_level_values("RegistrationCode")
    else:
        participant = meta["RegistrationCode"]
    frame = frame.rename(columns={"hgb": HAEMOGLOBIN})
    frame.loc[~pd.to_numeric(frame[HAEMOGLOBIN], errors="coerce").between(5, 25),
              HAEMOGLOBIN] = np.nan
    return long_panel(frame, participant, meta["research_stage"], [HAEMOGLOBIN],
                      core, cohort_builder)


def activity_panel(core, cohort_builder) -> pd.DataFrame:
    """Weekly moderate activity = minutes per active day x active days per week."""
    questions = {"moderate_activity_minutes": "minutes",
                 "physical_activity_maderate_days_a_week": "days"}
    from hpp_hr import inputs
    frame = pd.concat([
        inputs.file_table(path)
        for path in LIFESTYLE_CSVS], ignore_index=True)
    frame = frame[frame.question_english.isin(questions)]
    frame = frame.assign(answer=pd.to_numeric(frame.AnswerTranslation, errors="coerce"),
                         item=frame.question_english.map(questions))
    wide = frame.pivot_table(index=["RegistrationCode", "research_stage"], columns="item",
                             values="answer", aggfunc="mean").reset_index()
    valid = wide.minutes.between(0, 24 * 60) & wide.days.between(0, 7)
    wide[ACTIVITY] = (wide.minutes * wide.days).where(valid)
    return long_panel(wide, wide.RegistrationCode, wide.research_stage, [ACTIVITY],
                      core, cohort_builder)


# --------------------------------------------------------------------------- estimates

def did_table(core, pipeline, pipe, sleep: dict, values: pd.DataFrame, analysis: str,
              measurements: list[str] | None = None) -> pd.DataFrame:
    rows = pipeline.pair_rows_for(pipe, sleep, values)
    if measurements is not None:
        rows = rows[rows.measurement.isin(measurements)]
    return core.summarize_primary(rows, analysis).assign(analysis=analysis)


def adjusted_models(core, outcome_rows: pd.DataFrame, covariate_rows: pd.DataFrame,
                    pairs: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame([
        core.attenuation_model(outcome_rows, covariate_rows, outcome, covariate,
                                 f"{outcome} adjusted for pairwise change in {covariate}")
        for outcome, covariate in pairs
    ])


def daytime_vs_night(core, pipeline, pipe, sleep: dict, ecg: pd.DataFrame,
                     rng: np.random.Generator) -> pd.DataFrame:
    pulse = pipe.panel("blood_pressure")[0]
    daytime = pd.concat([pulse[pulse.measurement.eq(DAYTIME_PULSE)], ecg])
    estimates = did_table(core, pipeline, pipe, sleep, daytime, "daytime heart rate")

    day_rows = pipeline.pair_rows_for(pipe, sleep, daytime)
    night = sleep["rows"].loc[sleep["rows"].measurement.eq(REM), ["treated_id", "did"]]
    contrasts = []
    for measurement in (DAYTIME_PULSE, ECG_HR):
        day = day_rows.loc[day_rows.measurement.eq(measurement), ["treated_id", "did"]]
        merged = night.merge(day, on="treated_id", suffixes=("_rem", "_day")).dropna()
        difference = (merged.did_rem - merged.did_day).to_numpy(float)
        low, high = core._bootstrap_mean_ci(difference, rng)
        contrasts.append({
            "analysis": "REM minus daytime heart-rate DiD", "measurement": measurement,
            "n_pairs": len(difference), "effect": float(difference.mean()),
            "ci_low": low, "ci_high": high,
            "paired_t_p": float(core.stats.ttest_1samp(difference, 0).pvalue),
        })
    return pd.concat([estimates, pd.DataFrame(contrasts)], ignore_index=True)


def baseline_ahi_strata(subgroups, core, sleep: dict, rng: np.random.Generator) -> pd.DataFrame:
    values = sleep["values"]
    ahi = values[values.measurement.eq("ahi")].set_index(
        ["participant_id", "research_stage"]).value
    rows = sleep["rows"].loc[sleep["rows"].measurement.isin(PRIMARY),
                             ["treated_id", "pre_stage", "measurement", "did"]]
    rows = rows.assign(baseline_ahi=[ahi.get((pid, stage), np.nan)
                                     for pid, stage in zip(rows.treated_id, rows.pre_stage)])
    rows = rows.dropna(subset=["baseline_ahi"])
    definitions = {"baseline_ahi": (f"AHI < {OSA_AHI_CUT:.0f}", f"AHI >= {OSA_AHI_CUT:.0f}",
                                    lambda f: f.baseline_ahi.ge(OSA_AHI_CUT))}
    return subgroups.subgroup_estimates(core, rows, definitions, rng)


def medication_flags(cohort_builder, core) -> pd.DataFrame:
    """(participant_id, research_stage) rows reporting any heart-rate drug class."""
    from hpp_hr import inputs
    from hpp_hr.medication_events import prepare_medication_events
    events, meta = prepare_medication_events(
        inputs.table("medications"))
    events = events.merge(meta[["medication", "ATC", "Generic"]].drop_duplicates("medication"),
                          on="medication", how="left")
    atc = events.ATC.fillna("").astype(str).str.upper()
    name = (events.Generic.fillna("").astype(str) + " "
            + events.medication.fillna("").astype(str)).str.lower()
    flagged = pd.Series(False, index=events.index)
    for prefixes, pattern in HEART_RATE_DRUGS.values():
        flagged |= atc.str.startswith(prefixes) | name.str.contains(pattern, regex=True)
    events = events[flagged]
    return pd.DataFrame({
        "participant_id": cohort_builder.as_registration_code(events.RegistrationCode, core).to_numpy(),
        "research_stage": events.research_stage.map(cohort_builder.canonical_stage).to_numpy(),
    }).drop_duplicates()


def heart_rate_drug_exclusion(core, sleep: dict, flags: pd.DataFrame) -> pd.DataFrame:
    on_drug = set(zip(flags.participant_id, flags.research_stage))

    def exposed(participant, pre_stage, post_stage):
        return (participant, pre_stage) in on_drug or (participant, post_stage) in on_drug

    pairs = sleep["pairs"]
    drop = [exposed(p.treated_id, p.pre_stage, p.post_stage)
            or exposed(p.control_id, p.pre_stage, p.post_stage)
            for p in pairs.itertuples(index=False)]
    kept = set(pairs.loc[~np.array(drop), "treated_id"])
    rows = sleep["rows"][sleep["rows"].treated_id.isin(kept)
                         & sleep["rows"].measurement.isin([REM, NREM, REM_MINUS_NREM])]
    return core.summarize_primary(rows, "heart-rate drugs excluded").assign(
        pairs_dropped=int(np.sum(drop)), pairs_kept=len(kept))


def calendar_period(when: pd.Series, months: int) -> pd.Series:
    when = pd.to_datetime(when, utc=True)
    return when.dt.year.astype(str) + "_" + ((when.dt.month - 1) // months).astype(str)


def calendar_aligned_match(pipe, sleep: dict, months: int) -> dict:
    """The primary sleep match with one more exact block: the pre visit's calendar period."""
    core, cohort_builder = pipe.core, pipe.cohort_builder
    values, dates = pipe.panel("sleep")
    units = core.prepare_units(values, sleep["windows"], pipe.covariates,
                                 pipe.exposed_windows("sleep"),
                                 audit_label=f"sleep:calendar_{months}m")
    pre_dates = pd.Series([dates.get((pid, stage), pd.NaT)
                           for pid, stage in zip(units.participant_id, units.pre_stage)])
    units = units.assign(pre_period=calendar_period(pre_dates, months).to_numpy())
    units = units[pre_dates.notna().to_numpy()]
    pairs = pipe.matching.optimal_pair_match(
        units, covariate_cols=core.MATCH_COVARIATES, treatment_col="treated",
        id_col="participant_id", exact_cols=pipe.exact_cols + ["pre_period"],
        caliper_sd=cohort_builder.CALIPER_SD, seed=cohort_builder.SEED)
    rows = core.pair_effects(pairs, core.unit_deltas(values, units))
    rows = rows[rows.measurement.isin([REM, NREM, REM_MINUS_NREM])]
    balance = core.balance_table(units, pairs, f"sleep:calendar_{months}m")
    eligible = int(units.treated.sum())
    retention = len(pairs) / eligible if eligible else 0.0
    max_abs_smd = float(balance.smd_after.abs().max())
    timing = cohort_builder.timing_diagnostics("sleep", pairs, sleep["windows"], dates)
    result = core.summarize_primary(rows, f"calendar-aligned ({months}-month blocks)").assign(
        eligible_initiators=eligible, matched_initiators=len(pairs), retention=retention,
        max_abs_smd=max_abs_smd,
        design_gate_pass=retention >= core.MIN_MATCH_RETENTION
        and max_abs_smd < core.MAX_ABS_SMD,
        absolute_pre_calendar_gap_median_days=timing.get("absolute_pre_calendar_gap_median_days"),
        absolute_post_calendar_gap_median_days=timing.get(
            "absolute_post_calendar_gap_median_days"))
    return {"result": result, "balance": balance.assign(block_months=months)}


# --------------------------------------------------------------------------- checks

def check_helpers() -> None:
    sample = pd.Series(["2021-01-15", "2021-06-30", "2021-07-01", "2022-12-31"])
    assert calendar_period(sample, 6).tolist() == ["2021_0", "2021_0", "2021_1", "2022_1"]
    assert calendar_period(sample, 12).tolist() == ["2021_0", "2021_0", "2021_0", "2022_0"]
    names = pd.Series(["bisoprolol", "cipralex", "ritalin", "euthyrox", "ozempic", "mounjaro"])
    hits = [any(re.search(pattern, name) for _, pattern in HEART_RATE_DRUGS.values())
            for name in names]
    assert hits == [True, True, True, True, False, False], hits


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    check_helpers()
    pipeline = load_module("mechanism_pipeline", paths.PACKAGE / "pipeline.py")
    subgroups = load_module("mechanism_subgroups", paths.PACKAGE / "subgroups.py")
    pipe = pipeline.Pipeline()
    core, cohort_builder = pipe.core, pipe.cohort_builder
    sleep = pipe.rebuild("sleep", "semaglutide", pipeline.FINAL_RUN)
    rng = np.random.default_rng(core.SEED)

    ecg = ecg_panel(core, cohort_builder)
    day_night = daytime_vs_night(core, pipeline, pipe, sleep, ecg, rng)

    hrv = hrv_panel(core, cohort_builder)
    hrv_estimates = did_table(core, pipeline, pipe, sleep, hrv, "autonomic HRV")
    hrv_rows = pipeline.pair_rows_for(pipe, sleep, hrv)
    rate_pairs = [(f"neurokit_hrv_{index}_during_{state}", f"heart_rate_mean_during_{state}")
                  for state in ("rem", "nrem") for index in HRV_INDICES
                  if index != "time_meannn"]
    hrv_adjusted = adjusted_models(core, hrv_rows, sleep["rows"], rate_pairs)

    breathing_by_arm = sleep["result"][sleep["result"].measurement.isin(BREATHING)].assign(
        analysis="breathing (primary sleep pairs)")
    breathing_adjusted = adjusted_models(core, sleep["rows"], sleep["rows"], [
        (outcome, covariate) for outcome in PRIMARY
        for covariate in ("ahi_during_rem", "odi")])
    osa_strata = baseline_ahi_strata(subgroups, core, sleep, rng)

    determinants = pd.concat([grip_panel(core, cohort_builder), activity_panel(core, cohort_builder),
                              haemoglobin_panel(core, cohort_builder)])
    determinant_estimates = did_table(core, pipeline, pipe, sleep, determinants,
                                      "other heart-rate determinants")
    determinant_rows = pipeline.pair_rows_for(pipe, sleep, determinants)
    determinants_adjusted = adjusted_models(core, sleep["rows"], determinant_rows, [
        (REM, covariate) for covariate in (GRIP, ACTIVITY, HAEMOGLOBIN)])

    drug_free = heart_rate_drug_exclusion(core, sleep, medication_flags(cohort_builder, core))

    calendar = [calendar_aligned_match(pipe, sleep, 6)]
    if not calendar[0]["result"].design_gate_pass.iloc[0]:
        calendar.append(calendar_aligned_match(pipe, sleep, 12))

    new_tests = pd.concat([day_night, hrv_estimates, determinant_estimates], ignore_index=True)
    new_tests["fdr_new_tests"] = core.bh_fdr(new_tests.paired_t_p.to_numpy(float))

    new_tests[new_tests.analysis.str.contains("daytime")].to_csv(
        OUT / "daytime_vs_night.csv", index=False)
    new_tests[new_tests.analysis.eq("autonomic HRV")].to_csv(OUT / "autonomic_hrv.csv",
                                                             index=False)
    hrv_adjusted.to_csv(OUT / "autonomic_rate_adjusted.csv", index=False)
    breathing_by_arm.to_csv(OUT / "breathing_by_arm.csv", index=False)
    breathing_adjusted.to_csv(OUT / "breathing_adjusted.csv", index=False)
    osa_strata.to_csv(OUT / "breathing_osa_strata.csv", index=False)
    new_tests[new_tests.analysis.eq("other heart-rate determinants")].to_csv(
        OUT / "other_determinants.csv", index=False)
    determinants_adjusted.to_csv(OUT / "other_determinants_adjusted.csv", index=False)
    drug_free.to_csv(OUT / "hr_drug_exclusion.csv", index=False)
    pd.concat([c["result"] for c in calendar]).to_csv(OUT / "calendar_aligned.csv", index=False)
    pd.concat([c["balance"] for c in calendar]).to_csv(OUT / "calendar_aligned_balance.csv",
                                                       index=False)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
