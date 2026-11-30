"""Diabetes sensitivity analyses for the primary sleep heart-rate outcomes.

The primary match defines diabetes as self-report or any HbA1c >= 6.5% at or before the pre
visit (``confounders.glycaemic_status``) and matches on it exactly. Two analyses redraw the
sleep match to test that choice: (1) self-reported diabetes only, in the exact block and the
propensity model; (2) every participant diabetic at any analyzed visit removed from both arms.
Matched-pair diabetes counts are reported under both definitions. Writes estimates, counts
and balance (aggregate only) to OUTPUT_DIR/diabetes_sensitivity/.

    python scripts/04_diabetes_definitions.py
"""

from __future__ import annotations

from hpp_hr import paths
import importlib.util
import logging
import sys
from pathlib import Path


import pandas as pd

OUT = paths.OUTPUTS / "diabetes_sensitivity"

OUTCOMES = {
    "heart_rate_mean_during_rem": "REM sleep heart rate",
    "heart_rate_rem_minus_nrem": "REM minus NREM heart rate",
    "heart_rate_mean_during_nrem": "NREM sleep heart rate",
    "heart_rate_mean_during_sleep": "Sleep heart rate (overall)",
    "heart_rate_mean_during_wake": "Nocturnal wake heart rate",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def diabetes_definitions(pipe) -> pd.DataFrame:
    """Per (participant_id, research_stage): self-reported diabetes and the primary flag."""
    covariates = pipe.covariates
    keys = covariates[["participant_id", "research_stage"]].rename(
        columns={"participant_id": "RegistrationCode"})
    self_report = pipe.core.confounders.diabetes_flags(keys, timing="pre_stage").rename(
        columns={"RegistrationCode": "participant_id", "diabetic": "self_report"})
    return covariates[["participant_id", "research_stage", "diabetic"]].merge(
        self_report, on=["participant_id", "research_stage"], how="left").fillna(
        {"self_report": 0.0})


def matched_diabetes_counts(outcome: dict, definitions: pd.DataFrame, label: str) -> list[dict]:
    """Diabetes counts at the baseline visit among matched initiators and controls."""
    flags = definitions.rename(columns={"research_stage": "pre_stage"})
    pairs = outcome["pairs"]
    records = []
    for arm, column in [("initiators", "treated_id"), ("controls", "control_id")]:
        members = pairs[[column, "pre_stage"]].rename(columns={column: "participant_id"})
        members = members.merge(flags, on=["participant_id", "pre_stage"], how="left")
        records.append({
            "analysis": label, "arm": arm, "n": len(members),
            "self_report": int(members.self_report.eq(1).sum()),
            "self_report_or_hba1c": int(members.diabetic.eq(1).sum()),
        })
    return records


def summarize(core, outcome: dict, label: str) -> pd.DataFrame:
    result = outcome["result"].set_index("measurement").loc[list(OUTCOMES)]
    return pd.DataFrame({
        "analysis": label,
        "outcome": [OUTCOMES[m] for m in result.index],
        "n_pairs": result.n_pairs.astype(int).to_numpy(),
        "effect": result.effect.to_numpy(),
        "ci_low": result.ci_low.to_numpy(),
        "ci_high": result.ci_high.to_numpy(),
        "eligible_initiators": len(outcome["eligible"]),
        "matched_initiators": len(outcome["matched"]),
        "retention": outcome["retention"],
        "max_abs_smd": outcome["max_abs_smd"],
        # Design gate: retention and post-match balance.
        "design_gate_pass": bool(outcome["retention"] >= core.MIN_MATCH_RETENTION
                                 and outcome["max_abs_smd"] < core.MAX_ABS_SMD),
    })


def rematch(pipe, cohort_builder, covariates: pd.DataFrame, exposure: pd.DataFrame,
            glp_first: pd.Series) -> dict:
    values, dates = pipe.panel("sleep")
    outcome, _, _ = cohort_builder.run_instrument(
        pipe.core, "sleep", values, exposure, dates,
        covariates, glp_first, cohort_builder.FLOOR_MONTHS, cohort_builder.DEFAULT_BLOCKING,
        stages=cohort_builder.MAIN_STAGES)
    if not outcome:
        raise RuntimeError("sleep match could not be drawn")
    return outcome


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = load_module("diabetes_pipeline", paths.PACKAGE / "pipeline.py")
    pipe = pipeline.Pipeline()
    cohort_builder = pipe.cohort_builder

    primary = pipe.rebuild("sleep", "semaglutide", pipeline.FINAL_RUN)
    definitions = diabetes_definitions(pipe)
    exposure = pipe.exposure("semaglutide")
    counts = matched_diabetes_counts(primary, definitions, "primary match")

    self_report_covariates = pipe.covariates.drop(columns="diabetic").merge(
        definitions[["participant_id", "research_stage", "self_report"]].rename(
            columns={"self_report": "diabetic"}),
        on=["participant_id", "research_stage"], how="left")
    self_report_match = rematch(pipe, cohort_builder, self_report_covariates, exposure, pipe.glp_first)
    counts += matched_diabetes_counts(self_report_match, definitions, "self-reported diabetes only")

    diabetic_ever = set(definitions.loc[definitions.diabetic.eq(1), "participant_id"])
    non_diabetic_exposure = exposure[~exposure.participant_id.isin(diabetic_ever)]
    excluded_match = rematch(pipe, cohort_builder, pipe.covariates, non_diabetic_exposure,
                             cohort_builder.exclude_at_every_visit(pipe.glp_first, diabetic_ever))
    counts += matched_diabetes_counts(excluded_match, definitions, "diabetes excluded")

    estimates = pd.concat([
        summarize(pipe.core, primary, "primary match (self-report or HbA1c >= 6.5%)"),
        summarize(pipe.core, self_report_match, "self-reported diabetes only"),
        summarize(pipe.core, excluded_match, "diabetes excluded from both arms"),
    ])
    estimates.to_csv(OUT / "diabetes_sensitivity_estimates.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "matched_diabetes_counts.csv", index=False)
    pd.concat([
        outcome["balance"].assign(analysis=label) for label, outcome in [
            ("primary match", primary), ("self-reported diabetes only", self_report_match),
            ("diabetes excluded", excluded_match)]
    ]).to_csv(OUT / "balance.csv", index=False)

    initiator_ids = set(exposure.participant_id)
    pd.DataFrame([{
        "hba1c_threshold_percent": pipe.core.confounders.HBA1C_DIABETES,
        "participants_diabetic_any_visit": len(diabetic_ever),
        "initiators_diabetic_any_visit": len(initiator_ids & diabetic_ever),
        "initiators_kept_after_exclusion": len(non_diabetic_exposure),
    }]).to_csv(OUT / "diabetes_definition_summary.csv", index=False)
    print(estimates.round(3).to_string(index=False))
    print(pd.DataFrame(counts).to_string(index=False))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
