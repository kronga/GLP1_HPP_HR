"""Additional post hoc analyses on the existing matched pairs, with no rematching.

(a) Sleep-architecture DiD, since WatchPAT stages sleep from pulse and arterial tone, which
the drug changes; (b) HC3 regression of the pair's REM minus NREM DiD on its change in REM
share or wake-to-REM transitions; (c) REM minus NREM on a log scale, 100 x (ln REM - ln NREM);
(d) baseline outcome values by arm; (e) per-protocol pairs whose initiator listed semaglutide
at follow-up; (f) brand of the start report, the only stand-in for dose and route.
Writes OUTPUT_DIR/additional_analyses/ (aggregate only).

    python scripts/09_additional_analyses.py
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

OUT = paths.OUTPUTS / "additional_analyses"
MIN_HEART_RATE_QUALITY = 50
SECONDS_PER_MINUTE = 60.0
ARCHITECTURE_SECONDS = ["total_sleep_time", "total_rem_sleep_time", "total_deep_sleep_time",
                        "total_light_sleep_time", "total_wake_time_after_sleep_onset",
                        "rem_latency"]
ARCHITECTURE_COUNTS = ["number_of_transitions_nrem_to_rem", "number_of_transitions_wake_to_rem"]
ARCHITECTURE = ["percent_rem_of_sleep", "rem_minutes", "percent_deep_of_sleep",
                "percent_light_of_sleep", "total_sleep_minutes", "waso_minutes",
                "rem_latency_minutes", "rem_entries", "wake_to_rem_transitions",
                "sleep_efficiency"]
REM = "heart_rate_mean_during_rem"
NREM = "heart_rate_mean_during_nrem"
REM_MINUS_NREM = "heart_rate_rem_minus_nrem"
LOG_REM_MINUS_NREM = "log_rem_minus_nrem_percent"
SLEEP_HEART_RATE = ["heart_rate_mean_during_sleep", REM, NREM, REM_MINUS_NREM]
PULSE = "sitting_blood_pressure_pulse_rate"
SBP = "sitting_blood_pressure_systolic"
ECG_HR = "hr_bpm"
PER_PROTOCOL = {"sleep": SLEEP_HEART_RATE, "blood_pressure": [PULSE], "ecg": [ECG_HR]}
BASELINE = {"blood_pressure": [PULSE, SBP], "anthropometrics": ["weight"], "ecg": [ECG_HR],
            "sleep": SLEEP_HEART_RATE}
BRANDS = {"ozempic": "Ozempic", "wegovy": "Wegovy", "rybelsus": "Rybelsus"}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --- a. sleep architecture ------------------------------------------------------------------

def load_architecture(core, quality_gate: bool) -> pd.DataFrame:
    """Long frame of architecture measures, visit means over nights. With ``quality_gate``,
    only nights whose heart-rate quality passes the heart-rate outcomes' gate."""
    columns = ARCHITECTURE_SECONDS + ARCHITECTURE_COUNTS + ["sleep_efficiency",
                                                            "quality_score_heart_rate"]
    frame, metadata = core.read_snapshot("sleep", "sleep_hrv", columns=columns)
    work = core._participant_and_stage(frame, metadata)
    work[columns] = work[columns].apply(pd.to_numeric, errors="coerce")
    if quality_gate:
        work = work[work.quality_score_heart_rate.ge(MIN_HEART_RATE_QUALITY)]
    asleep = work.total_sleep_time.where(work.total_sleep_time > 0)
    work["percent_rem_of_sleep"] = 100 * work.total_rem_sleep_time / asleep
    work["percent_deep_of_sleep"] = 100 * work.total_deep_sleep_time / asleep
    work["percent_light_of_sleep"] = 100 * work.total_light_sleep_time / asleep
    work["rem_minutes"] = work.total_rem_sleep_time / SECONDS_PER_MINUTE
    work["total_sleep_minutes"] = work.total_sleep_time / SECONDS_PER_MINUTE
    work["waso_minutes"] = work.total_wake_time_after_sleep_onset / SECONDS_PER_MINUTE
    work["rem_latency_minutes"] = work.rem_latency / SECONDS_PER_MINUTE
    work["rem_entries"] = (work.number_of_transitions_nrem_to_rem
                           + work.number_of_transitions_wake_to_rem)
    work["wake_to_rem_transitions"] = work.number_of_transitions_wake_to_rem
    return core._to_long(work, ARCHITECTURE)


def check_loader(pipe, pipeline, sleep: dict) -> None:
    """Ungated, the loader's sleep efficiency must reproduce the primary run's DiD exactly."""
    ungated = pipeline.pair_rows_for(pipe, sleep, load_architecture(pipe.core, False))
    mine = pipe.core.summarize_primary(ungated[ungated.measurement.eq("sleep_efficiency")],
                                         "sleep").effect.iloc[0]
    reference = pd.read_csv(pipeline.FINAL_RUN / "did_sleep.csv").set_index(
        "measurement").loc["sleep_efficiency", "effect"]
    assert np.isclose(mine, reference, atol=1e-9), (mine, reference)


def tracking(core, contrast_rows: pd.DataFrame, measure_rows: pd.DataFrame) -> pd.DataFrame:
    """HC3 regression of the pair's REM minus NREM DiD on its DiD in each measure."""
    contrast = contrast_rows[contrast_rows.measurement.eq(REM_MINUS_NREM)].set_index(
        ["treated_id", "control_id"]).did
    records = []
    for measure in ("percent_rem_of_sleep", "wake_to_rem_transitions"):
        x = measure_rows[measure_rows.measurement.eq(measure)].set_index(
            ["treated_id", "control_id"]).did
        joined = pd.concat({"y": contrast, "x": x}, axis=1).dropna()
        design = np.column_stack([np.ones(len(joined)), joined.x.to_numpy(float)])
        beta, se, p = core.fit_hc3(joined.y.to_numpy(float), design)
        records.append({
            "measure": measure, "n_pairs": len(joined),
            "intercept": beta[0], "intercept_ci_low": beta[0] - 1.96 * se[0],
            "intercept_ci_high": beta[0] + 1.96 * se[0], "intercept_p": p[0],
            "slope": beta[1], "slope_ci_low": beta[1] - 1.96 * se[1],
            "slope_ci_high": beta[1] + 1.96 * se[1], "slope_p": p[1]})
    return pd.DataFrame(records)


# --- c. log scale ----------------------------------------------------------------------------

def log_contrast_values(values: pd.DataFrame) -> pd.DataFrame:
    """100 x (ln REM - ln NREM) per participant and visit, from the visit means."""
    wide = values[values.measurement.isin([REM, NREM])].pivot_table(
        index=["participant_id", "research_stage"], columns="measurement", values="value")
    contrast = 100 * (np.log(wide[REM]) - np.log(wide[NREM]))
    return contrast.rename("value").dropna().reset_index().assign(
        measurement=LOG_REM_MINUS_NREM)


# --- d. baseline outcomes --------------------------------------------------------------------

def baseline_outcomes(pipe, pipeline, cohorts: dict[str, dict]) -> pd.DataFrame:
    """Pre-visit value of each outcome by arm, on each cohort's own pairs."""
    records = []
    for cohort, outcome in cohorts.items():
        for modality, measurements in BASELINE.items():
            rows = pipeline.pair_rows_for(pipe, outcome, pipe.panel(modality)[0])
            for measurement in measurements:
                group = rows[rows.measurement.eq(measurement)]
                treated = group.treated_pre.dropna().to_numpy(float)
                control = group.control_pre.dropna().to_numpy(float)
                pooled_sd = np.sqrt((treated.var(ddof=1) + control.var(ddof=1)) / 2)
                records.append({
                    "cohort": cohort, "measurement": measurement,
                    "n_treated": len(treated), "treated_mean": treated.mean(),
                    "treated_sd": treated.std(ddof=1), "n_control": len(control),
                    "control_mean": control.mean(), "control_sd": control.std(ddof=1),
                    "smd": (treated.mean() - control.mean()) / pooled_sd})
    return pd.DataFrame(records)


# --- e. per-protocol -------------------------------------------------------------------------

def per_protocol(core, outcomes: dict[str, dict], records: pd.DataFrame) -> pd.DataFrame:
    """DiD in pairs whose initiator listed semaglutide at the follow-up visit."""
    listed = set(zip(records.loc[records.semaglutide, "participant_id"],
                     records.loc[records.semaglutide, "research_stage"]))
    frames = []
    for modality, measurements in PER_PROTOCOL.items():
        outcome = outcomes[modality]
        pairs = outcome["pairs"]
        keep = [(t, s) in listed for t, s in zip(pairs.treated_id, pairs.post_stage)]
        kept = set(pairs.loc[keep, "treated_id"])
        rows = outcome["rows"]
        rows = rows[rows.measurement.isin(measurements) & rows.treated_id.isin(kept)]
        frames.append(core.summarize_primary(rows, modality).assign(
            initiators_listing=len(kept), initiators_total=len(pairs)))
    return pd.concat(frames, ignore_index=True)


# --- f. brand --------------------------------------------------------------------------------

def brand_split(cohort_builder, core, outcomes: dict[str, dict]) -> pd.DataFrame:
    """Brand of the semaglutide report that sets each matched initiator's start date."""
    reports = cohort_builder.load_all_glp_reports()
    reports = reports[reports.medication.astype(str).str.contains(
        cohort_builder.AGENTS["semaglutide"], case=False, regex=True)].copy()
    reports["participant_id"] = cohort_builder.as_registration_code(reports.participant, core).to_numpy()
    reports["brand"] = reports.medication.astype(str).str.lower().map(
        lambda name: next((label for key, label in BRANDS.items() if key in name), "Generic name"))
    records = []
    for modality, outcome in outcomes.items():
        windows = outcome["windows"].drop_duplicates("RegistrationCode").set_index(
            "RegistrationCode")
        starts = windows.loc[outcome["pairs"].treated_id, "start_date"]
        at_start = reports.merge(starts.rename("start_date").rename_axis("participant_id")
                                 .reset_index(), on="participant_id")
        at_start = at_start[at_start.report_date.eq(at_start.start_date)]
        brand = at_start.groupby("participant_id").brand.agg(
            lambda b: " and ".join(sorted(set(b))))
        assert len(brand) == len(starts), (modality, len(brand), len(starts))
        for label, n in brand.value_counts().items():
            records.append({"modality": modality, "brand": label, "n_initiators": int(n),
                            "n_total": len(starts)})
    return pd.DataFrame(records)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = load_module("additional_pipeline", paths.PACKAGE / "pipeline.py")
    credibility = load_module("additional_credibility", paths.PACKAGE / "credibility.py")
    pipe = pipeline.Pipeline()
    core, cohort_builder = pipe.core, pipe.cohort_builder
    reference = {"sleep": pipeline.FINAL_RUN, "blood_pressure": pipeline.FINAL_RUN,
                 "ecg": credibility.ECG_RUN}
    outcomes = {m: pipe.rebuild(m, "semaglutide", run) for m, run in reference.items()}
    sleep = outcomes["sleep"]

    check_loader(pipe, pipeline, sleep)
    architecture_rows = pipeline.pair_rows_for(pipe, sleep, load_architecture(core, True))
    core.summarize_primary(architecture_rows, "sleep_architecture").to_csv(
        OUT / "sleep_architecture_did.csv", index=False)
    tracking(core, sleep["rows"], architecture_rows).to_csv(
        OUT / "rem_contrast_vs_architecture.csv", index=False)

    sleep_values = pipe.panel("sleep")[0]
    log_rows = pipeline.pair_rows_for(pipe, sleep, log_contrast_values(sleep_values))
    core.summarize_primary(log_rows, "sleep").to_csv(OUT / "log_rem_minus_nrem_did.csv",
                                                      index=False)

    cohorts = {"sleep": sleep, "blood_pressure": outcomes["blood_pressure"]}
    baseline_outcomes(pipe, pipeline, cohorts).to_csv(OUT / "baseline_outcomes.csv", index=False)

    records = credibility.medication_records(cohort_builder, core)
    protocol = per_protocol(core, outcomes, records)
    expected = pd.read_csv(credibility.OUT / "exposure_at_follow_up.csv").set_index("modality")
    for r in protocol.drop_duplicates("modality").itertuples():
        assert r.initiators_listing == expected.loc[r.modality,
                                                    "n_reporting_semaglutide_at_follow_up"], r
    protocol.to_csv(OUT / "per_protocol_did.csv", index=False)

    brand_split(cohort_builder, core, outcomes).to_csv(OUT / "brand_split.csv", index=False)

    manifest = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "script_sha256": pipeline.sha256(Path(__file__)),
                "sleep_run": str(pipeline.FINAL_RUN.relative_to(paths.OUTPUTS)),
                "ecg_run": str(credibility.ECG_RUN.relative_to(paths.OUTPUTS)),
                "min_heart_rate_quality": MIN_HEART_RATE_QUALITY}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
