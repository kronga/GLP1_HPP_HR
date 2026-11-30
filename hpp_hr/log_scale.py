"""Relative-scale (log) sensitivity for the sleep heart-rate DiDs and state contrasts.

The primary estimates are absolute, ``did = treated_delta - control_delta`` in bpm. REM heart
rate is higher than pooled non-REM, so a purely multiplicative effect with no state
selectivity would still widen REM minus non-REM in bpm. Per matched pair ``i`` this module
computes ``r_i = [log(treated_post) - log(treated_pre)] - [log(control_post) - log(control_pre)]``;
``exp(mean(r)) - 1`` is the proportional rise, and ``r_i(REM) - r_i(non-REM)`` is the DiD of
``log(HR_rem / HR_nrem)``, a per-participant test of the proportional-scaling null. It also
provides the baseline-dependence, systemic-rise and sleep-composition checks. hpp_hr/pipeline.py
applies it to the primary sleep pairs (scripts/02_sleep_robustness.py). The absolute scale
stays primary.
"""
from __future__ import annotations

from hpp_hr import paths
import logging

import numpy as np
import pandas as pd
from scipy import stats

OUT = paths.OUTPUTS / "relative_scale_sleep"

STATES = ["sleep", "rem", "nrem", "wake"]
STATE_LABEL = {
    "sleep": "whole sleep",
    "rem": "REM",
    "nrem": "pooled non-REM",
    "wake": "in-study wake",
}
CONTRAST_PAIRS = [("rem", "nrem"), ("rem", "wake"), ("nrem", "wake")]
CONTRAST_FAMILY = "heart_rate_state_specificity"
# The absolute-scale REM minus non-REM contrast. Used in the baseline-dependence
# diagnostic, but excluded from the log scale because a bpm difference is not
# sign-constrained.
ABSOLUTE_CONTRAST_ENDPOINT = "heart_rate_rem_minus_nrem"
PAIR_VALUE_COLUMNS = ["treated_pre", "treated_post", "control_pre", "control_post"]


def heart_rate_endpoint(state: str) -> str:
    return f"heart_rate_mean_during_{state}"



def log_scale_pair_rows(pair_rows: pd.DataFrame) -> pd.DataFrame:
    """Per-pair log-scale DiD for the four state heart-rate endpoints."""
    endpoints = [heart_rate_endpoint(state) for state in STATES]
    work = pair_rows[pair_rows["measurement"].isin(endpoints)].copy()
    for column in PAIR_VALUE_COLUMNS:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work.dropna(subset=PAIR_VALUE_COLUMNS)
    nonpositive = work[PAIR_VALUE_COLUMNS].le(0).any(axis=1)
    if nonpositive.any():
        raise ValueError(
            "Non-positive heart rate reached the log scale; quality control bounds "
            f"heart rate to [30, 140] bpm:\n{work.loc[nonpositive, PAIR_VALUE_COLUMNS]}"
        )
    work["treated_log_delta"] = np.log(work["treated_post"]) - np.log(work["treated_pre"])
    work["control_log_delta"] = np.log(work["control_post"]) - np.log(work["control_pre"])
    work["log_did"] = work["treated_log_delta"] - work["control_log_delta"]
    return work


def as_percent(log_value: float) -> float:
    return 100.0 * (np.expm1(log_value))



def relative_contrasts(log_rows: pd.DataFrame, *, contrast_model, bh_fdr) -> pd.DataFrame:
    """State contrasts on the log scale, using the absolute-scale contrast estimator.

    ``contrast_model`` reads a ``did`` column, so the log-scale DiD is presented
    under that name: the paired t-interval and MIN_N gate are then identical to
    those of the absolute-scale contrasts.
    """
    scaled = log_rows.assign(did=log_rows["log_did"])
    records = []
    for state_a, state_b in CONTRAST_PAIRS:
        label = f"{STATE_LABEL[state_a]} minus {STATE_LABEL[state_b]} relative heart-rate DiD"
        record = contrast_model(
            scaled,
            heart_rate_endpoint(state_a),
            heart_rate_endpoint(state_b),
            label,
        )
        record["state_a"] = state_a
        record["state_b"] = state_b
        record["multiplicity_family"] = CONTRAST_FAMILY
        records.append(record)
    frame = pd.DataFrame(records)
    if frame.empty or "difference" not in frame.columns:
        return frame
    frame = frame.rename(
        columns={
            "effect_a": "mean_log_did_a",
            "effect_b": "mean_log_did_b",
            "difference": "difference_log",
            "ci_low": "difference_log_ci_low",
            "ci_high": "difference_log_ci_high",
        }
    )
    frame["relative_did_a_pct"] = frame["mean_log_did_a"].map(as_percent)
    frame["relative_did_b_pct"] = frame["mean_log_did_b"].map(as_percent)
    # exp(difference) is the ratio of the two states' proportional rises: 1.0 is
    # the proportional-scaling null.
    frame["excess_rise_ratio"] = np.exp(frame["difference_log"])
    frame["excess_rise_ratio_ci_low"] = np.exp(frame["difference_log_ci_low"])
    frame["excess_rise_ratio_ci_high"] = np.exp(frame["difference_log_ci_high"])
    frame["excess_rise_pct"] = frame["difference_log"].map(as_percent)
    frame["excess_rise_pct_ci_low"] = frame["difference_log_ci_low"].map(as_percent)
    frame["excess_rise_pct_ci_high"] = frame["difference_log_ci_high"].map(as_percent)
    frame["fdr_within_contrast_family"] = np.nan
    finite = frame["p"].notna()
    if finite.any():
        frame.loc[frame.index[finite], "fdr_within_contrast_family"] = bh_fdr(
            frame.loc[finite, "p"].to_numpy(float)
        )
    return frame


def baseline_dependence(pair_rows: pd.DataFrame, *, fit_hc3, min_n: int) -> pd.DataFrame:
    """Does the per-pair absolute DiD depend on the participant's own baseline?

    Two slopes, because the naive one is not interpretable. Regressing a change
    score on its own pre value induces a negative slope even when the true effect
    is uniform, because ``cov(post - pre, pre) = rho*sd_post*sd_pre - sd_pre^2``
    is negative whenever ``rho < sd_post/sd_pre``. ``coupling_null_slope`` is that
    induced value, ``rho*sd_post/sd_pre - 1``, so ``naive_baseline_slope`` can be
    read against what pure regression to the mean would already produce.

    ``oldham_slope`` is the decoupled version: the same regression against the
    treated participant's own pre/post **average** instead of the pre value
    (Oldham's method), which removes the shared ``pre`` term. Only this slope
    supports a claim about effect modification by level. The control arm's delta
    carries no ``treated_pre`` term, so it needs no correction.

    Oldham's method is itself unbiased only when the pre and post error variances
    are equal: unequal variances leave a residual slope proportional to
    ``var(e_post) - var(e_pre)``. ``post_pre_sd_ratio`` is reported so that
    residual can be judged rather than assumed away; a ratio below 1 biases
    ``oldham_slope`` negative.
    """
    endpoints = [heart_rate_endpoint(state) for state in STATES] + [
        ABSOLUTE_CONTRAST_ENDPOINT
    ]
    records = []
    for measurement in endpoints:
        group = pair_rows[pair_rows["measurement"].eq(measurement)].dropna(
            subset=["did", "treated_pre", "treated_post"]
        )
        if len(group) < min_n:
            continue
        difference = group["did"].to_numpy(float)
        pre = group["treated_pre"].to_numpy(float)
        post = group["treated_post"].to_numpy(float)
        naive, naive_se, naive_p = fit_hc3(
            difference, np.column_stack([np.ones(len(group)), pre])
        )
        oldham, oldham_se, oldham_p = fit_hc3(
            difference, np.column_stack([np.ones(len(group)), 0.5 * (pre + post)])
        )
        sd_pre = float(pre.std(ddof=1))
        sd_post = float(post.std(ddof=1))
        correlation = float(np.corrcoef(pre, post)[0, 1])
        records.append(
            {
                "measurement": measurement,
                "n_pairs": len(group),
                "treated_pre_mean_bpm": float(pre.mean()),
                "treated_pre_sd_bpm": sd_pre,
                "treated_post_sd_bpm": sd_post,
                "post_pre_sd_ratio": sd_post / sd_pre if sd_pre > 0 else np.nan,
                "pre_post_correlation": correlation,
                "naive_baseline_slope": float(naive[1]),
                "naive_baseline_slope_ci_low": float(naive[1] - 1.96 * naive_se[1]),
                "naive_baseline_slope_ci_high": float(naive[1] + 1.96 * naive_se[1]),
                "naive_baseline_slope_p": float(naive_p[1]),
                "coupling_null_slope": correlation * sd_post / sd_pre - 1.0
                if sd_pre > 0
                else np.nan,
                "oldham_slope": float(oldham[1]),
                "oldham_slope_ci_low": float(oldham[1] - 1.96 * oldham_se[1]),
                "oldham_slope_ci_high": float(oldham[1] + 1.96 * oldham_se[1]),
                "oldham_slope_p": float(oldham_p[1]),
                "did_change_per_10bpm_higher_level_oldham": float(10.0 * oldham[1]),
            }
        )
    return pd.DataFrame(records)


def _gap_frame(log_rows: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Per-treated REM-minus-non-REM gap alongside candidate systemic-rise regressors."""
    wide = log_rows.pivot_table(
        index="treated_id", columns="measurement", values=value_col
    )
    columns = {state: heart_rate_endpoint(state) for state in STATES}
    missing = [
        columns[state] for state in ("rem", "nrem", "wake") if columns[state] not in wide
    ]
    if missing:
        raise ValueError(f"Missing endpoints for the systemic-rise adjustment: {missing}")
    return pd.DataFrame(
        {
            "gap": wide[columns["rem"]] - wide[columns["nrem"]],
            # Wake is scored on epochs disjoint from both REM and non-REM, so it
            # measures the systemic rise without sharing a term with the gap.
            "wake": wide[columns["wake"]],
            "rem_nrem_mean": 0.5 * (wide[columns["rem"]] + wide[columns["nrem"]]),
            # Shares the subtracted term, so its slope is downward-coupled. Kept
            # so the coupling is visible rather than hidden.
            "nrem": wide[columns["nrem"]],
        }
    )


SYSTEMIC_RISE_REGRESSORS = [
    ("wake", "in-study wake DiD (disjoint epochs, no shared term)", "primary"),
    ("rem_nrem_mean", "mean of REM and non-REM DiD (Oldham-decoupled)", "secondary"),
    ("nrem", "non-REM DiD (shares the subtracted term; downward-coupled)", "diagnostic"),
]


def _adjust_gap(
    gap: pd.Series, regressor: pd.Series, *, fit_hc3, min_n: int, labels: dict
) -> dict | None:
    """Regress the REM-minus-non-REM gap on one candidate explanatory quantity.

    The slope is how much of the gap tracks that quantity; the intercept is the gap
    at zero, i.e. what is left when the quantity explains nothing. Shared by the
    systemic-rise and sleep-composition checks so both report the same columns and
    the same interpretation.
    """
    usable = pd.concat([gap.rename("gap"), regressor.rename("x")], axis=1).dropna()
    if len(usable) < min_n:
        return None
    y = usable["gap"].to_numpy(float)
    x = usable["x"].to_numpy(float)
    beta, standard_error, p_value = fit_hc3(y, np.column_stack([np.ones(len(x)), x]))
    return {
        **labels,
        "n": len(usable),
        "unadjusted_gap": float(y.mean()),
        "correlation_gap_regressor": float(np.corrcoef(x, y)[0, 1]),
        "regressor_mean": float(x.mean()),
        "regressor_min": float(x.min()),
        "regressor_max": float(x.max()),
        "zero_within_regressor_range": bool(x.min() < 0.0 < x.max()),
        "amplification_slope": float(beta[1]),
        "amplification_slope_ci_low": float(beta[1] - 1.96 * standard_error[1]),
        "amplification_slope_ci_high": float(beta[1] + 1.96 * standard_error[1]),
        "amplification_slope_p": float(p_value[1]),
        "gap_at_zero_systemic_rise": float(beta[0]),
        "gap_at_zero_ci_low": float(beta[0] - 1.96 * standard_error[0]),
        "gap_at_zero_ci_high": float(beta[0] + 1.96 * standard_error[0]),
        "gap_at_zero_p": float(p_value[0]),
    }


# Sleep-architecture columns. The sleep panel uses them only to require >= 5 minutes
# in a state before keeping that state's heart rate, then drops them, so they are
# reloaded here.
COMPOSITION_SOURCE = ("sleep", "sleep_hrv")
COMPOSITION_RAW_COLUMNS = ["total_sleep_time", "total_rem_sleep_time", "total_wake_time"]
COMPOSITION_MEASURES = [
    "percent_rem_of_sleep",
    "rem_minutes",
    "nrem_minutes",
    "total_sleep_minutes",
    "wake_minutes",
]
# The REM-share change is the one that could move REM heart rate for compositional
# rather than physiological reasons, so it leads.
COMPOSITION_PRIMARY = "percent_rem_of_sleep"


def load_sleep_composition(core) -> pd.DataFrame:
    """Long frame of sleep-architecture measures, keyed by participant and stage."""
    frame, metadata = core.read_snapshot(
        *COMPOSITION_SOURCE, columns=COMPOSITION_RAW_COLUMNS
    )
    work = core._participant_and_stage(frame, metadata)
    seconds = {
        column: pd.to_numeric(work[column], errors="coerce")
        for column in COMPOSITION_RAW_COLUMNS
    }
    sleep_seconds = seconds["total_sleep_time"]
    rem_seconds = seconds["total_rem_sleep_time"]
    work["total_sleep_minutes"] = sleep_seconds / 60.0
    work["rem_minutes"] = rem_seconds / 60.0
    work["nrem_minutes"] = (sleep_seconds - rem_seconds) / 60.0
    work["wake_minutes"] = seconds["total_wake_time"] / 60.0
    share = 100.0 * rem_seconds.where(sleep_seconds > 0) / sleep_seconds.where(
        sleep_seconds > 0
    )
    work["percent_rem_of_sleep"] = share.where(share.between(0.0, 100.0))
    return core._to_long(work, COMPOSITION_MEASURES)


def rem_composition_check(
    log_rows: pd.DataFrame,
    composition_rows: pd.DataFrame,
    *,
    fit_hc3,
    min_n: int,
) -> pd.DataFrame:
    """Could the REM excess be compositional rather than physiological?

    REM heart rate is averaged over epochs *labelled* REM, so a treatment-induced
    shift in sleep architecture would change which epochs contribute. Two questions
    per measure, on the matched pairs the contrast is estimated from:

    1. Did the measure itself move under treatment? (``measure_did``, paired t.)
    2. Does the REM-minus-non-REM gap track each participant's own change in it,
       and what is left when it does not? (slope and intercept, as in
       :func:`systemic_rise_adjustment`.)
    """
    records = []
    composition = composition_rows.pivot_table(
        index="treated_id", columns="measurement", values="did"
    )
    for scale, value_col in [("absolute_bpm", "did"), ("relative_log", "log_did")]:
        gap = _gap_frame(log_rows, value_col)["gap"]
        for measure in COMPOSITION_MEASURES:
            if measure not in composition:
                logging.warning("Composition measure %s unavailable", measure)
                continue
            record = _adjust_gap(
                gap,
                composition[measure],
                fit_hc3=fit_hc3,
                min_n=min_n,
                labels={
                    "scale": scale,
                    "composition_measure": measure,
                    "role": "primary" if measure == COMPOSITION_PRIMARY else "secondary",
                },
            )
            if record is None:
                continue
            # Did the measure itself change under treatment? Restricted to exactly
            # the pairs the regression above used, so the two are comparable.
            values = (
                pd.concat([gap.rename("gap"), composition[measure].rename("x")], axis=1)
                .dropna()["x"]
                .to_numpy(float)
            )
            interval = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(
                len(values)
            )
            record["measure_did"] = float(values.mean())
            record["measure_did_ci_low"] = float(values.mean() - interval)
            record["measure_did_ci_high"] = float(values.mean() + interval)
            record["measure_did_p"] = float(stats.ttest_1samp(values, 0.0).pvalue)
            records.append(record)
    return pd.DataFrame(records)


def systemic_rise_adjustment(
    log_rows: pd.DataFrame, *, fit_hc3, min_n: int
) -> pd.DataFrame:
    """Is the REM excess a scaled reflection of the systemic GLP-1 heart-rate rise?

    A purely *additive* global rise cancels exactly in ``REM - non-REM``, and a
    purely *proportional* one cancels on the log scale, so neither can by itself
    produce the contrast. The open question is different: whether the REM excess
    is a fixed amplification of *how large* each participant's systemic rise was,
    in which case there is no REM-specific mechanism, only gain.

    That is a slope-versus-intercept question. The slope on a systemic-rise
    measure is the amplification; the **intercept is the REM excess at zero
    systemic rise**. An intercept indistinguishable from zero with a positive
    slope means pure gain. An intercept that survives means a state-specific
    component that scaling does not explain.

    ``regressor_min`` / ``regressor_max`` are reported so the intercept can be
    confirmed as interpolation rather than extrapolation beyond the observed data.
    """
    records = []
    for scale, value_col in [("absolute_bpm", "did"), ("relative_log", "log_did")]:
        frame = _gap_frame(log_rows, value_col)
        for name, description, role in SYSTEMIC_RISE_REGRESSORS:
            record = _adjust_gap(
                frame["gap"],
                frame[name],
                fit_hc3=fit_hc3,
                min_n=min_n,
                labels={
                    "scale": scale,
                    "regressor": name,
                    "regressor_description": description,
                    "role": role,
                },
            )
            if record is not None:
                records.append(record)
    return pd.DataFrame(records)
