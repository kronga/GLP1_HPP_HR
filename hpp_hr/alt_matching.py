"""Alternative matching designs used as sensitivity analyses for the primary 1:1 match.

``pipeline`` (scripts/02_sleep_robustness.py) uses these estimators beside the primary match
of ``cohort_builder``:

1. variable-ratio (up to 1:3) caliper matching, with control reuse capped at two;
2. overlap weighting estimated separately inside the exact blocks
   (pre stage, post stage, sex, lipid-lowering therapy).

The design hierarchy is fixed without looking at outcomes: retain the primary design when
it passes the design gate; otherwise prefer capped matching if it passes, because its
treated-population estimand is closest to the primary analysis; otherwise use exact-stratum
overlap weighting as a sensitivity estimate if it passes. Effect direction and P values
never enter design selection, and an alternative design never replaces the primary analysis.
"""

from __future__ import annotations

from hpp_hr import paths


import numpy as np
import pandas as pd
from scipy import stats


OUT = paths.OUTPUTS / "unified_cohort" / "alternative_matching"






DESIGN_PRIMARY = "primary_optimal_1to1"
DESIGN_CAPPED = "capped_1to3_reuse2"
DESIGN_OVERLAP = "exact_stratum_overlap"



def effective_sample_size(weights: pd.Series) -> float:
    values = pd.to_numeric(weights, errors="coerce").dropna().to_numpy(float)
    denominator = np.square(values).sum()
    return float(values.sum() ** 2 / denominator) if denominator > 0 else 0.0


def weighted_moments(values: pd.Series, weights: pd.Series) -> tuple[float, float]:
    values = pd.to_numeric(values, errors="coerce").to_numpy(float)
    weights = pd.to_numeric(weights, errors="coerce").to_numpy(float)
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[keep], weights[keep]
    if not len(values) or weights.sum() <= 0:
        return np.nan, np.nan
    mean = float(np.average(values, weights=weights))
    variance = float(np.average(np.square(values - mean), weights=weights))
    return mean, variance


def weighted_smd(
    treated_values: pd.Series,
    treated_weights: pd.Series,
    control_values: pd.Series,
    control_weights: pd.Series,
) -> float:
    treated_mean, treated_variance = weighted_moments(treated_values, treated_weights)
    control_mean, control_variance = weighted_moments(control_values, control_weights)
    denominator = np.sqrt((treated_variance + control_variance) / 2)
    if not np.isfinite(denominator):
        return np.nan
    return float((treated_mean - control_mean) / denominator) if denominator > 0 else 0.0


def balance_from_pairs(
    core,
    units: pd.DataFrame,
    pairs: pd.DataFrame,
    modality: str,
    design: str,
) -> pd.DataFrame:
    """Weighted balance; each treated participant has total pair weight one."""
    records = []
    pair_weights = pairs.get("match_weight", pd.Series(1.0, index=pairs.index)).astype(float)
    treated_units = units.loc[units.treated.eq(1)]
    control_units = units.loc[units.treated.eq(0)]
    for covariate in core.MATCH_COVARIATES:
        before = weighted_smd(
            treated_units[covariate],
            pd.Series(1.0, index=treated_units.index),
            control_units[covariate],
            pd.Series(1.0, index=control_units.index),
        )
        after = weighted_smd(
            pairs[f"treated_{covariate}"],
            pair_weights,
            pairs[f"control_{covariate}"],
            pair_weights,
        )
        records.append(
            {
                "modality": modality,
                "design": design,
                "covariate": covariate,
                "smd_before": before,
                "smd_after": after,
            }
        )
    return pd.DataFrame(records)


def exact_stratum_overlap(
    matching,
    core,
    units: pd.DataFrame,
    exact_cols: list[str],
) -> pd.DataFrame:
    """Estimate overlap weights independently inside each exact-matching stratum.

    Separate intercepts make the overlap target respect the stage/sex/lipid blocks.  The
    tiny final calibration sets treated and control mass exactly equal inside each stratum;
    with a fitted logistic intercept this is already true up to numerical tolerance.
    """
    frames = []
    grouped = units.groupby(exact_cols, dropna=False, sort=True)
    for block_number, (block_key, block) in enumerate(grouped, start=1):
        if block.treated.nunique() < 2:
            continue
        scored = matching.propensity_score(
            block,
            treatment_col="treated",
            covariate_cols=core.MATCH_COVARIATES,
            propensity_col="overlap_propensity",
            logit_col="overlap_logit",
        )
        scored["weight"] = np.where(
            scored.treated.eq(1),
            1.0 - scored.overlap_propensity,
            scored.overlap_propensity,
        )
        arm_mass = scored.groupby("treated").weight.sum()
        if 0 not in arm_mass.index or 1 not in arm_mass.index:
            continue
        common_mass = float((arm_mass.loc[0] + arm_mass.loc[1]) / 2)
        for arm in (0, 1):
            scored.loc[scored.treated.eq(arm), "weight"] *= (
                common_mass / float(arm_mass.loc[arm])
            )
        scored["overlap_block"] = block_number
        scored["overlap_block_key"] = repr(block_key)
        frames.append(scored)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)



def block_distribution_difference(
    frame: pd.DataFrame,
    exact_cols: list[str],
    *,
    treated_weight: str,
    control_weight: str | None = None,
) -> float:
    """Largest absolute treated-control difference in exact-stratum proportions."""
    if frame.empty:
        return np.nan
    control_weight = control_weight or treated_weight
    treated = frame.loc[frame.treated.eq(1), [*exact_cols, treated_weight]].copy()
    control = frame.loc[frame.treated.eq(0), [*exact_cols, control_weight]].copy()
    treated = treated.rename(columns={treated_weight: "weight"})
    control = control.rename(columns={control_weight: "weight"})
    treated_mass = treated.groupby(exact_cols, dropna=False).weight.sum()
    control_mass = control.groupby(exact_cols, dropna=False).weight.sum()
    treated_prop = treated_mass / treated_mass.sum()
    control_prop = control_mass / control_mass.sum()
    comparison = pd.concat(
        [treated_prop.rename("treated"), control_prop.rename("control")], axis=1
    ).fillna(0.0)
    return float((comparison.treated - comparison.control).abs().max())


def pair_block_distribution_difference(
    pairs: pd.DataFrame,
    exact_cols: list[str],
) -> float:
    if pairs.empty:
        return np.nan
    weights = pairs.get("match_weight", pd.Series(1.0, index=pairs.index)).astype(float)
    treated = pairs[[*exact_cols]].copy()
    treated["treated"] = 1
    treated["weight"] = weights
    control = pairs[[*exact_cols]].copy()
    control["treated"] = 0
    control["weight"] = weights
    return block_distribution_difference(
        pd.concat([treated, control], ignore_index=True),
        exact_cols,
        treated_weight="weight",
    )


def pair_ess(pairs: pd.DataFrame) -> tuple[float, float]:
    if pairs.empty:
        return 0.0, 0.0
    work = pairs[["treated_id", "control_id"]].copy()
    work["weight"] = pairs.get(
        "match_weight", pd.Series(1.0, index=pairs.index)
    ).astype(float)
    treated_weights = work.groupby("treated_id").weight.sum()
    control_weights = work.groupby("control_id").weight.sum()
    return effective_sample_size(treated_weights), effective_sample_size(control_weights)



def overlap_effects(
    core,
    weighted_units: pd.DataFrame,
    deltas: pd.DataFrame,
    modality: str,
) -> pd.DataFrame:
    """Weighted DiD with SEs clustered by participant across eligible visit windows."""
    keys = ["participant_id", "pre_stage", "post_stage"]
    covariate_columns = list(core.MATCH_COVARIATES)
    exact_cols = ["pre_stage", "post_stage", "gender", "on_lipid_lowering"]
    columns = list(dict.fromkeys(
        [*keys, "treated", "weight", "overlap_block", *covariate_columns, *exact_cols]
    ))
    merged = deltas.merge(
        weighted_units[columns].drop_duplicates(keys),
        on=keys,
        how="inner",
    )
    records = []
    for measurement, group in merged.groupby("measurement"):
        group = group.dropna(subset=["delta", "weight"]).copy()
        # Endpoint missingness can disturb the arm equality obtained in the modality-wide
        # overlap population. Recalibrate by observed endpoint availability inside each
        # exact stratum, without using the endpoint value. Strata missing either arm cannot
        # identify a contrast and are excluded for that endpoint.
        calibrated = []
        for _block, stratum in group.groupby("overlap_block", sort=False):
            arm_mass = stratum.groupby("treated").weight.sum()
            if 0 not in arm_mass.index or 1 not in arm_mass.index:
                continue
            common_mass = float((arm_mass.loc[0] + arm_mass.loc[1]) / 2)
            stratum = stratum.copy()
            for arm in (0, 1):
                stratum.loc[stratum.treated.eq(arm), "weight"] *= (
                    common_mass / float(arm_mass.loc[arm])
                )
            calibrated.append(stratum)
        if not calibrated:
            continue
        group = pd.concat(calibrated, ignore_index=True)
        n_treated = group.loc[group.treated.eq(1), "participant_id"].nunique()
        n_controls = group.loc[group.treated.eq(0), "participant_id"].nunique()
        if n_treated < core.MIN_N or n_controls < core.MIN_N:
            continue
        endpoint_smds = [
            weighted_smd(
                group.loc[group.treated.eq(1), covariate],
                group.loc[group.treated.eq(1), "weight"],
                group.loc[group.treated.eq(0), covariate],
                group.loc[group.treated.eq(0), "weight"],
            )
            for covariate in covariate_columns
        ]
        participant_weights = (
            group.groupby(["participant_id", "treated"], as_index=False).weight.sum()
        )
        endpoint_ess_t = effective_sample_size(
            participant_weights.loc[participant_weights.treated.eq(1), "weight"]
        )
        endpoint_ess_c = effective_sample_size(
            participant_weights.loc[participant_weights.treated.eq(0), "weight"]
        )
        endpoint_block_difference = block_distribution_difference(
            group, exact_cols, treated_weight="weight"
        )
        endpoint_max_abs_smd = float(np.nanmax(np.abs(endpoint_smds)))
        # One-way cluster-robust WLS sandwich, written out for this two-column model. The
        # overlap weights enter both the WLS normal equations and the participant-cluster
        # score contributions.
        y = group.delta.to_numpy(float)
        x = np.column_stack([np.ones(len(group)), group.treated.to_numpy(float)])
        weights = group.weight.to_numpy(float)
        bread = np.linalg.pinv(x.T @ (weights[:, None] * x))
        beta = bread @ (x.T @ (weights * y))
        residual = y - x @ beta
        score_rows = weights[:, None] * x * residual[:, None]
        score_frame = pd.DataFrame(score_rows, columns=["intercept", "treated"])
        score_frame["participant_id"] = group.participant_id.to_numpy()
        cluster_scores = score_frame.groupby("participant_id")[[
            "intercept", "treated"
        ]].sum().to_numpy(float)
        meat = cluster_scores.T @ cluster_scores
        n_clusters = len(cluster_scores)
        n_rows, n_parameters = x.shape
        correction = (
            n_clusters / (n_clusters - 1) * (n_rows - 1) / (n_rows - n_parameters)
            if n_clusters > 1 and n_rows > n_parameters
            else 1.0
        )
        covariance = correction * bread @ meat @ bread
        estimate = float(beta[1])
        standard_error = float(np.sqrt(max(covariance[1, 1], 0.0)))
        degrees_freedom = max(n_clusters - 1, 1)
        t_statistic = estimate / standard_error if standard_error > 0 else np.nan
        p_value = (
            float(2 * stats.t.sf(abs(t_statistic), degrees_freedom))
            if np.isfinite(t_statistic)
            else np.nan
        )
        critical = float(stats.t.ppf(0.975, degrees_freedom))
        records.append(
            {
                "design": DESIGN_OVERLAP,
                "modality": modality,
                "measurement": measurement,
                "n_treated": n_treated,
                "n_controls": n_controls,
                "effect": estimate,
                "ci_low": estimate - critical * standard_error,
                "ci_high": estimate + critical * standard_error,
                "p": p_value,
                "endpoint_ess_treated": endpoint_ess_t,
                "endpoint_ess_controls": endpoint_ess_c,
                "endpoint_max_abs_smd": endpoint_max_abs_smd,
                "endpoint_exact_block_difference": endpoint_block_difference,
                "endpoint_balance_pass": bool(
                    endpoint_max_abs_smd < 0.10
                    and endpoint_block_difference < 1e-8
                    and min(endpoint_ess_t, endpoint_ess_c) >= core.MIN_N
                ),
            }
        )
    result = pd.DataFrame(records)
    if not result.empty:
        result["fdr_within_modality"] = core.bh_fdr(result.p.to_numpy(float))
    return result


def add_pair_endpoint_balance(
    core,
    pairs: pd.DataFrame,
    deltas: pd.DataFrame,
    effects: pd.DataFrame,
) -> pd.DataFrame:
    """Attach balance of the actual complete links used for each matched endpoint."""
    if effects.empty:
        return effects
    links = core.pair_effects(pairs, deltas)
    records = []
    for measurement, group in links.groupby("measurement"):
        weights = group.get("match_weight", pd.Series(1.0, index=group.index)).astype(float)
        smds = [
            weighted_smd(
                group[f"treated_{covariate}"],
                weights,
                group[f"control_{covariate}"],
                weights,
            )
            for covariate in core.MATCH_COVARIATES
        ]
        link_weights = group[["treated_id", "control_id"]].copy()
        link_weights["weight"] = weights.to_numpy()
        treated_weights = link_weights.groupby("treated_id").weight.sum()
        control_weights = link_weights.groupby("control_id").weight.sum()
        maximum = float(np.nanmax(np.abs(smds)))
        records.append(
            {
                "measurement": measurement,
                "endpoint_ess_treated": effective_sample_size(treated_weights),
                "endpoint_ess_controls": effective_sample_size(control_weights),
                "endpoint_max_abs_smd": maximum,
                "endpoint_exact_block_difference": 0.0,
                "endpoint_balance_pass": bool(
                    maximum < 0.10
                    and min(
                        effective_sample_size(treated_weights),
                        effective_sample_size(control_weights),
                    )
                    >= core.MIN_N
                ),
            }
        )
    return effects.merge(pd.DataFrame(records), on="measurement", how="left")


def primary_effects(result: pd.DataFrame) -> pd.DataFrame:
    return result.rename(
        columns={"n_pairs": "n_treated", "paired_t_p": "p"}
    )[
        [
            "modality",
            "measurement",
            "n_treated",
            "effect",
            "ci_low",
            "ci_high",
            "p",
            "fdr_within_modality",
        ]
    ].assign(design=DESIGN_PRIMARY, n_controls=lambda x: x.n_treated)


def diagnostic_row(
    *,
    modality: str,
    design: str,
    eligible_treated: int,
    matched_treated: int,
    unique_controls: int,
    ess_treated: float,
    ess_controls: float,
    max_control_reuse: int | float,
    max_abs_smd: float,
    block_difference: float,
    estimand: str,
) -> dict:
    retention = matched_treated / eligible_treated if eligible_treated else 0.0
    gate = bool(
        retention >= 0.85
        and max_abs_smd < 0.10
        and block_difference < 1e-8
        and min(ess_treated, ess_controls) >= 8
    )
    return {
        "modality": modality,
        "design": design,
        "estimand": estimand,
        "eligible_treated": eligible_treated,
        "matched_or_weighted_treated": matched_treated,
        "retention": retention,
        "unique_controls": unique_controls,
        "ess_treated": ess_treated,
        "ess_controls": ess_controls,
        "max_control_reuse": max_control_reuse,
        "max_abs_smd": max_abs_smd,
        "max_exact_block_proportion_difference": block_difference,
        "design_gate_pass": gate,
    }
