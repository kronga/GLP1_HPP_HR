"""Heart-rate and secondary estimates adjusted for weight change, run by
scripts/07_weight_adjustment.py.

On the gate-passing primary pairs (every initiator, diabetics included), each pair's DiD is
regressed on the pair's difference in percentage weight change (``core.attenuation_model``,
HC3 standard errors). The intercept is the estimate at equal weight change. It conditions on
a post-treatment variable, so it is a mediation-type estimate, not a total effect.

Percentage weight change per unit comes from the anthropometrics panel at the unit's own
pre and post stages (``percent_weight_change``); ``credibility`` reuses it for the slope of
heart-rate change on weight change.

Output (aggregate only): OUTPUT_DIR/weight_adjustment/weight_adjusted_main_match.csv.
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

OUT = paths.OUTPUTS / "weight_adjustment"

WEIGHT_CHANGE = "pct_weight_change"
KEYS = ["participant_id", "pre_stage", "post_stage"]

# (modality, measurement) for the weight-change-adjusted estimates in the main match.
WEIGHT_ADJUSTED_OUTCOMES = [
    ("sleep", "heart_rate_mean_during_rem"),
    ("sleep", "heart_rate_mean_during_sleep"),
    ("sleep", "heart_rate_rem_minus_nrem"),
    ("blood_pressure", "sitting_blood_pressure_pulse_rate"),
    ("blood_pressure", "sitting_blood_pressure_systolic"),
    ("dxa", "body_comp_total_lean_mass"),
    ("dxa", "body_comp_total_fat_mass"),
]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def percent_weight_change(core, anthropometrics: pd.DataFrame,
                          units: pd.DataFrame) -> pd.DataFrame:
    """KEYS + weight delta (kg) + percent change, for every unit with weight at both stages."""
    weight = anthropometrics[anthropometrics.measurement.eq("weight")]
    deltas = core.unit_deltas(weight, units)
    deltas[WEIGHT_CHANGE] = 100.0 * deltas.delta / deltas.pre_value
    return deltas[KEYS + ["delta", WEIGHT_CHANGE]].rename(columns={"delta": "weight_delta_kg"})


def pair_weight_change(outcome: dict, weight: pd.DataFrame) -> pd.DataFrame:
    """Per main-match pair, the difference in percentage weight change, in attenuation form."""
    lookup = weight.set_index(KEYS)[WEIGHT_CHANGE]
    pairs = outcome["pairs"]

    def side(id_column: str) -> np.ndarray:
        return lookup.reindex(pd.MultiIndex.from_frame(
            pairs[[id_column, "pre_stage", "post_stage"]].set_axis(KEYS, axis=1))).to_numpy(float)

    return pd.DataFrame({"treated_id": pairs.treated_id.to_numpy(),
                         "measurement": WEIGHT_CHANGE,
                         "did": side("treated_id") - side("control_id")})


def weight_adjusted_main_match(core, outcomes: dict, weights: dict) -> pd.DataFrame:
    """The gate-passing primary pairs (all initiators, diabetics included), each outcome
    adjusted for the pair's own difference in percentage weight change. Conditions on a
    post-treatment variable: a mediation-type, controlled-for-weight-change estimate."""
    return pd.DataFrame([
        {"modality": modality, "measurement": measurement,
         **core.attenuation_model(outcomes[modality]["rows"],
                                    pair_weight_change(outcomes[modality], weights[modality]),
                                    measurement, WEIGHT_CHANGE,
                                    f"{modality}:{measurement} adjusted for pairwise % weight change")}
        for modality, measurement in WEIGHT_ADJUSTED_OUTCOMES])


def check_against_pipeline(pipe, pipeline, outcomes: dict) -> None:
    """The kg-weight version reproduces the REM weight attenuation of ``pipeline``."""
    sleep = outcomes["sleep"]
    kg_rows = pipeline.pair_rows_for(pipe, sleep, pipe.panel("anthropometrics")[0])
    mine = pipe.core.attenuation_model(sleep["rows"], kg_rows, "heart_rate_mean_during_rem",
                                         "weight", "check")["covariate_adjusted_intercept"]
    saved = pd.read_csv(paths.OUTPUTS / "unified_cohort/sleep_robustness/weight_attenuation.csv")
    expected = saved.loc[saved.model.str.startswith("sleep:heart_rate_mean_during_rem"),
                         "covariate_adjusted_intercept"].iloc[0]
    if not np.isclose(mine, expected, rtol=0, atol=1e-9):
        raise AssertionError(f"REM weight attenuation {mine} differs from the sleep-robustness estimate {expected}")


def check_weight_change(outcome: dict, weight: pd.DataFrame) -> None:
    """Percent change is built from the same deltas the primary match reports for weight."""
    rows = outcome["rows"][outcome["rows"].measurement.eq("weight")]
    mine = weight.set_index(KEYS).weight_delta_kg.reindex(pd.MultiIndex.from_frame(
        rows[["treated_id", "pre_stage", "post_stage"]].set_axis(KEYS, axis=1)))
    if not np.allclose(mine.to_numpy(float), rows.treated_delta.to_numpy(float),
                       rtol=0, atol=1e-9):
        raise AssertionError("weight change does not reproduce the matched-cohort anthropometric deltas")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = load_module("loss_pipeline", paths.PACKAGE / "pipeline.py")
    pipe = pipeline.Pipeline()
    anthropometrics = pipe.panel("anthropometrics")[0]

    modalities = ["anthropometrics", *dict.fromkeys(m for m, _ in WEIGHT_ADJUSTED_OUTCOMES)]
    outcomes, weights = {}, {}
    for modality in modalities:
        outcomes[modality] = pipe.rebuild(modality, "semaglutide", pipeline.FINAL_RUN)
        weights[modality] = percent_weight_change(
            pipe.core, anthropometrics, outcomes[modality]["units"])
    check_weight_change(outcomes["anthropometrics"], weights["anthropometrics"])
    check_against_pipeline(pipe, pipeline, outcomes)

    weight_adjusted_main_match(pipe.core, outcomes, weights).to_csv(
        OUT / "weight_adjusted_main_match.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({
        "reference_run": str(pipeline.FINAL_RUN.relative_to(paths.OUTPUTS)),
        "reference_manifest_sha256": pipeline.sha256(pipeline.FINAL_RUN / "run_manifest.json"),
        "outcomes": [f"{m}:{x}" for m, x in WEIGHT_ADJUSTED_OUTCOMES],
    }, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
