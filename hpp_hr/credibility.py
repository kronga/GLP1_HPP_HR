"""Negative-control, replication and dose-response analyses for the heart-rate estimates.

Run by scripts/08_negative_control_dose.py.

1. ECG match and 3. liraglutide/dulaglutide match: their own matching runs of
   scripts/01_match_cohorts.py, read here only to put them beside the primary estimates.
2. Statin negative control: semaglutide minus statin pair DiD, independent pair bootstrap of
   each cohort.
4. Dependence on weight change and time since initiation: heart-rate pair DiD on the pair's
   % weight-change difference (HC3) and on months on drug.
5. Exposure at follow-up (descriptive): of each match's initiators, how many reported
   semaglutide in the medication record of their post visit.

Every rebuilt match is checked against its saved run. Outputs go to OUTPUT_DIR/credibility/;
all are aggregate except ``pairs_dose_response.csv`` and ``statin_sleep_per_pair.csv``,
which hold pair-level values without identifiers.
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

OUT = paths.OUTPUTS / "credibility"
RUNS = paths.OUTPUTS / "unified_cohort/runs"
SUFFIX = "floor_3m__stages_main__blocks_plus_diabetes"
ECG_RUN = RUNS / f"semaglutide__{SUFFIX}__modalities_ecg__tabular"
STATIN_RUN = (RUNS / "statin__floor_3m__stages_main__blocks_plus_diabetes_no_lipids"
              "__modalities_sleep-blood_pressure-ecg-anthropometrics__tabular")
CLASS_RUN = RUNS / f"liraglutide_dulaglutide__{SUFFIX}__modalities_sleep-blood_pressure-ecg__tabular"

REM = "heart_rate_mean_during_rem"
REM_MINUS_NREM = "heart_rate_rem_minus_nrem"
SLEEP_HR = "heart_rate_mean_during_sleep"
HEART_RATE = {
    "sleep": [REM, "heart_rate_mean_during_nrem", SLEEP_HR,
              "heart_rate_rem_minus_nrem"],
    "blood_pressure": ["sitting_blood_pressure_pulse_rate"],
    "ecg": ["hr_bpm"],
}
N_BOOT = 2000


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --- 2. semaglutide vs statin ----------------------------------------------------------------

def difference_of_cohorts(first: np.ndarray, second: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    first, second = first[~np.isnan(first)], second[~np.isnan(second)]
    draws = (rng.choice(first, (N_BOOT, len(first))).mean(axis=1)
             - rng.choice(second, (N_BOOT, len(second))).mean(axis=1))
    low, high = np.percentile(draws, [2.5, 97.5])
    two_sided = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return {"difference": float(first.mean() - second.mean()), "ci_low": float(low),
            "ci_high": float(high), "bootstrap_p": float(max(two_sided, 1 / N_BOOT))}


def run_summary(run: Path, label: str) -> pd.DataFrame:
    gates = pd.read_csv(run / "design_gates.csv")
    rows = []
    for modality, measurements in HEART_RATE.items():
        path = run / f"did_{modality}.csv"
        if not path.exists():
            continue
        result = pd.read_csv(path)
        result = result[result.measurement.isin(measurements)]
        rows.append(result.assign(cohort=label, modality=modality))
    out = pd.concat(rows, ignore_index=True)
    return out.merge(gates[["modality", "retention", "max_abs_smd"]], on="modality")[
        ["cohort", "modality", "measurement", "n_pairs", "effect", "ci_low", "ci_high",
         "paired_t_p", "retention", "max_abs_smd", "design_gate_pass"]]


# --- 4. dose-response ------------------------------------------------------------------------

DOSE_OUTCOMES = [("sleep", SLEEP_HR), ("sleep", REM), ("sleep", REM_MINUS_NREM),
                 ("blood_pressure", "sitting_blood_pressure_pulse_rate"), ("ecg", "hr_bpm")]
DOSE_REGRESSORS = {"pct_weight_did": "pair % weight-change difference",
                   "months_on_drug": "months on drug"}


def hc3_slope(core, y: np.ndarray, x: np.ndarray) -> dict:
    design = np.column_stack([np.ones(len(x)), x])
    beta, standard_error, p_value = core.fit_hc3(y, design)
    return {"n_pairs": len(y), "slope": float(beta[1]),
            "slope_ci_low": float(beta[1] - 1.96 * standard_error[1]),
            "slope_ci_high": float(beta[1] + 1.96 * standard_error[1]),
            "slope_p": float(p_value[1]), "intercept": float(beta[0])}


def dose_response(pipe, weight_loss, outcomes: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """HC3 slope of each heart-rate pair DiD on the pair's % weight-change difference and on
    the initiator's months on drug at follow-up (the same fit as ``pipeline.duration_slopes``)."""
    anthropometrics = pipe.panel("anthropometrics")[0]
    slopes, pairs = [], []
    for modality, measurement in DOSE_OUTCOMES:
        outcome = outcomes[modality]
        weight = weight_loss.percent_weight_change(pipe.core, anthropometrics, outcome["units"])
        weight_pairs = weight_loss.pair_weight_change(outcome, weight)
        months = outcome["windows"].set_index("RegistrationCode").months_on_drug
        rows = outcome["rows"][outcome["rows"].measurement.eq(measurement)]
        frame = rows[["treated_id", "did"]].merge(
            weight_pairs[["treated_id", "did"]].rename(columns={"did": "pct_weight_did"}),
            on="treated_id", how="left").assign(
            months_on_drug=lambda f: f.treated_id.map(months),
            modality=modality, measurement=measurement)
        for column, label in DOSE_REGRESSORS.items():
            fit = frame.dropna(subset=["did", column])
            slopes.append({"modality": modality, "measurement": measurement, "regressor": label,
                           **hc3_slope(pipe.core, fit.did.to_numpy(float),
                                       fit[column].to_numpy(float))})
        pairs.append(frame)
    return pd.DataFrame(slopes), pd.concat(pairs, ignore_index=True)


def check_dose_response(pipe, pipeline, weight_loss, outcomes: dict, slopes: pd.DataFrame) -> None:
    """The slopes agree with ``pipeline.duration_slopes`` and with ``core.attenuation_model``
    on the % weight-change difference."""
    months = pipeline.duration_slopes(pipe, outcomes, {"sleep": [REM]})
    mine = slopes.set_index(["measurement", "regressor"])
    assert np.isclose(mine.loc[(REM, "months on drug"), "slope"],
                      months.slope_per_month.iloc[0], atol=1e-9)
    weight = weight_loss.percent_weight_change(pipe.core, pipe.panel("anthropometrics")[0],
                                          outcomes["sleep"]["units"])
    fit = pipe.core.attenuation_model(outcomes["sleep"]["rows"],
                                        weight_loss.pair_weight_change(outcomes["sleep"], weight),
                                        REM, weight_loss.WEIGHT_CHANGE, "check")
    assert np.isclose(mine.loc[(REM, "pair % weight-change difference"), "slope"],
                      fit["covariate_slope"], atol=1e-9)


# --- 5. exposure at follow-up ----------------------------------------------------------------

def medication_records(cohort_builder, core) -> pd.DataFrame:
    """One row per medication report: participant, canonical stage of the visit or call at
    which it was recorded, and whether it names semaglutide. Same loader and stage mapping as
    ``medication_flags`` in scripts/06_drug_exclusion_calendar.py, so stages match the matched
    windows."""
    from hpp_hr import inputs
    from hpp_hr.medication_events import prepare_medication_events
    events, _ = prepare_medication_events(
        inputs.table("medications"))
    semaglutide = events.medication.astype(str).str.contains(
        cohort_builder.AGENTS["semaglutide"], case=False, regex=True)
    # No end-date count is possible: the loader leaves end_month/end_year empty on every
    # semaglutide report. Fail loudly if that changes, so the count is added, not missed.
    assert events.loc[semaglutide, ["end_month", "end_year"]].isna().all().all()
    return pd.DataFrame({
        "participant_id": cohort_builder.as_registration_code(events.RegistrationCode, core).to_numpy(),
        "research_stage": events.research_stage.map(cohort_builder.canonical_stage).to_numpy(),
        "semaglutide": semaglutide.to_numpy(),
    }).drop_duplicates()


def exposure_at_follow_up(outcomes: dict, records: pd.DataFrame) -> pd.DataFrame:
    """Per match, of the matched initiators: how many filled the medication record at their
    post visit at all, and how many reported semaglutide there (evidence of still being on
    drug at follow-up)."""
    any_report = set(zip(records.participant_id, records.research_stage))
    semaglutide = records[records.semaglutide]
    semaglutide_report = set(zip(semaglutide.participant_id, semaglutide.research_stage))
    rows = []
    for modality, outcome in outcomes.items():
        initiators = outcome["pairs"][["treated_id", "post_stage"]]
        windows = outcome["windows"].set_index("RegistrationCode").post_stage
        assert initiators.post_stage.equals(initiators.treated_id.map(windows))
        visits = list(zip(initiators.treated_id, initiators.post_stage))
        rows.append({
            "modality": modality,
            "n_initiators": len(visits),
            "n_with_any_medication_report_at_follow_up": sum(v in any_report for v in visits),
            "n_reporting_semaglutide_at_follow_up": sum(v in semaglutide_report for v in visits),
        })
    return pd.DataFrame(rows)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = load_module("cred_pipeline", paths.PACKAGE / "pipeline.py")
    weight_loss = load_module("cred_weight_loss", paths.PACKAGE / "weight_loss.py")
    pipe = pipeline.Pipeline()
    cohort_builder = pipe.cohort_builder
    reference = {"sleep": pipeline.FINAL_RUN, "blood_pressure": pipeline.FINAL_RUN, "ecg": ECG_RUN}
    outcomes = {m: pipe.rebuild(m, "semaglutide", run) for m, run in reference.items()}
    exposure = exposure_at_follow_up(outcomes, medication_records(cohort_builder, pipe.core))
    exposure.to_csv(OUT / "exposure_at_follow_up.csv", index=False)

    # The negative control needs its own Pipeline: it drops the statin's defining covariates
    # from the matching model, which must not change the semaglutide pipeline.
    statin_pipe = pipeline.Pipeline(negative_control="statin")
    statin = {m: statin_pipe.rebuild(m, "statin", STATIN_RUN) for m in HEART_RATE}
    contrast = []
    for modality, measurements in HEART_RATE.items():
        for measurement in measurements:
            pick = lambda o: o["rows"].loc[o["rows"].measurement.eq(measurement), "did"]
            contrast.append({"modality": modality, "measurement": measurement,
                             "semaglutide_n": int(pick(outcomes[modality]).notna().sum()),
                             "statin_n": int(pick(statin[modality]).notna().sum()),
                             **difference_of_cohorts(pick(outcomes[modality]).to_numpy(float),
                                                     pick(statin[modality]).to_numpy(float),
                                                     cohort_builder.SEED)})
    pd.DataFrame(contrast).to_csv(OUT / "semaglutide_minus_statin.csv", index=False)
    statin_rows = statin["sleep"]["rows"]
    (statin_rows.loc[statin_rows.measurement.isin([SLEEP_HR, REM_MINUS_NREM]),
                     ["measurement", "did"]].dropna().sort_values(["measurement", "did"])
     .to_csv(OUT / "statin_sleep_per_pair.csv", index=False))

    summary = pd.concat([run_summary(pipeline.FINAL_RUN, "semaglutide"),
                         run_summary(ECG_RUN, "semaglutide"),
                         run_summary(STATIN_RUN, "statin (negative control)"),
                         run_summary(CLASS_RUN, "liraglutide or dulaglutide")],
                        ignore_index=True)
    summary.to_csv(OUT / "replication_summary.csv", index=False)

    slopes, pairs = dose_response(pipe, weight_loss, outcomes)
    check_dose_response(pipe, pipeline, weight_loss, outcomes, slopes)
    slopes.to_csv(OUT / "dose_response.csv", index=False)
    pairs.drop(columns="treated_id").to_csv(OUT / "pairs_dose_response.csv", index=False)

    (OUT / "manifest.json").write_text(json.dumps({
        "runs": {"primary": str(pipeline.FINAL_RUN.name), "ecg": ECG_RUN.name,
                 "statin": STATIN_RUN.name, "class": CLASS_RUN.name},
        "n_boot": N_BOOT, "seed": cohort_builder.SEED,
    }, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(pd.DataFrame(contrast).round(3).to_string(index=False))
        print(slopes.round(3).to_string(index=False))
        print(exposure.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
