"""Helpers for the rematched bootstrap of the sleep heart-rate estimates.

The fixed-match bootstrap conditions on one match. The rematched bootstrap repeats the
design inside every replicate: resample treated participants with replacement, keep the full
eligible control pool, refit the propensity model, redo the 1:1 no-reuse caliper match and
re-estimate the sleep-state effects and contrasts. Resampling treated participants targets
the ATT while the control pool stays fixed. Duplicate treated draws get bootstrap ids, so
each draw is matched independently without control reuse. hpp_hr/pipeline.py runs the loop
(scripts/02_sleep_robustness.py); no participant identifiers are written to the outputs.
"""
from __future__ import annotations


import numpy as np
import pandas as pd



DEFAULT_N_BOOTSTRAP = 500




def resample_treated_units(
    units: pd.DataFrame,
    deltas: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resample treated participants and give each draw an in-memory bootstrap id."""
    treated = units[units["treated"].eq(1)].drop_duplicates("participant_id").copy()
    controls = units[units["treated"].eq(0)].copy()
    draw_indices = rng.integers(0, len(treated), size=len(treated))
    draws = treated.iloc[draw_indices].copy().reset_index(drop=True)
    draws["source_participant_id"] = draws["participant_id"].astype(str)
    draws["participant_id"] = [f"bootstrap_treated_{index}" for index in range(len(draws))]

    treated_deltas = deltas.merge(
        draws[["participant_id", "source_participant_id", "pre_stage", "post_stage"]],
        left_on=["participant_id", "pre_stage", "post_stage"],
        right_on=["source_participant_id", "pre_stage", "post_stage"],
        how="inner",
        suffixes=("_source", ""),
    )
    treated_deltas = treated_deltas.drop(
        columns=["participant_id_source", "source_participant_id"]
    )
    treated_deltas = treated_deltas[
        [
            "participant_id",
            "pre_stage",
            "post_stage",
            "measurement",
            "pre_value",
            "post_value",
            "delta",
        ]
    ]
    control_deltas = deltas[
        deltas["participant_id"].isin(controls["participant_id"])
    ].copy()
    bootstrap_units = pd.concat(
        [draws.drop(columns="source_participant_id"), controls],
        ignore_index=True,
    )
    bootstrap_deltas = pd.concat(
        [treated_deltas, control_deltas],
        ignore_index=True,
    )
    return bootstrap_units, bootstrap_deltas



def summarize(
    replicates: pd.DataFrame,
    observed: pd.DataFrame,
    n_requested: int,
) -> pd.DataFrame:
    """Percentile 95% interval, mean and two-sided bootstrap p per estimand."""
    records: list[dict] = []
    observed_lookup = observed.set_index(["estimand_type", "estimand"])
    for (estimand_type, estimand), group in replicates.groupby(
        ["estimand_type", "estimand"]
    ):
        estimates = group["estimate"].dropna().to_numpy(float)
        observed_row = observed_lookup.loc[(estimand_type, estimand)]
        if len(estimates):
            lower = float(np.quantile(estimates, 0.025))
            upper = float(np.quantile(estimates, 0.975))
            p_lower = (np.sum(estimates <= 0) + 1) / (len(estimates) + 1)
            p_upper = (np.sum(estimates >= 0) + 1) / (len(estimates) + 1)
            bootstrap_p = min(1.0, 2 * min(p_lower, p_upper))
        else:
            lower = upper = bootstrap_p = np.nan
        records.append(
            {
                "estimand_type": estimand_type,
                "estimand": estimand,
                "observed_estimate": observed_row["observed_estimate"],
                "observed_n_pairs": int(observed_row["observed_n_pairs"]),
                "bootstrap_replicates_requested": n_requested,
                "bootstrap_replicates_estimable": len(estimates),
                "bootstrap_mean": np.mean(estimates) if len(estimates) else np.nan,
                "bootstrap_ci_low": lower,
                "bootstrap_ci_high": upper,
                "bootstrap_two_sided_p": bootstrap_p,
                "median_matched_pairs": group["n_pairs"].median(),
                "minimum_matched_pairs": group["n_pairs"].min(),
            }
        )
    return pd.DataFrame(records)
