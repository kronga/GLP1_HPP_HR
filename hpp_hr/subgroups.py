"""Subgroup estimates for the primary sleep heart-rate outcomes on the primary matched pairs.

``subgroup_estimates`` splits the matched pairs in two by a rule on the initiator's baseline
value; scripts/06_drug_exclusion_calendar.py uses it for baseline AHI strata. For REM sleep
heart rate and the REM minus NREM contrast, each subgroup's DiD has the primary
pair-bootstrap interval (``core._bootstrap_mean_ci``), and the difference between the two
subgroups is the coefficient of an HC3 regression of the pair DiD on the subgroup indicator
(``core.fit_hc3``). Outputs are aggregate only, with no identifiers.
"""

from __future__ import annotations

from hpp_hr import paths


import numpy as np
import pandas as pd


OUT = paths.OUTPUTS / "sleep_subgroups"

MEASUREMENTS = {
    "heart_rate_mean_during_rem": "REM sleep heart rate",
    "heart_rate_rem_minus_nrem": "REM minus NREM heart rate",
}
SEED = 20261018



def subgroup_estimates(core, rows: pd.DataFrame, definitions: dict,
                       rng: np.random.Generator) -> pd.DataFrame:
    """`definitions` maps a subgroup variable to (reference label, comparison label, rule),
    where the rule returns True for pairs in the comparison level."""
    records = []
    for measurement, label in MEASUREMENTS.items():
        group = rows[rows.measurement.eq(measurement)].dropna(subset=["did"])
        for variable, (reference, comparison, rule) in definitions.items():
            indicator = rule(group).astype(float).to_numpy()
            did = group.did.to_numpy(float)
            design = np.column_stack([np.ones(len(did)), indicator])
            beta, se, p = core.fit_hc3(did, design)
            for level, mask in [(reference, indicator == 0), (comparison, indicator == 1)]:
                low, high = core._bootstrap_mean_ci(did[mask], rng)
                records.append({
                    "measurement": measurement, "outcome": label,
                    "subgroup_variable": variable, "level": level,
                    "is_reference": level == reference,
                    "n_pairs": int(mask.sum()), "estimate": float(did[mask].mean()),
                    "ci_low": low, "ci_high": high,
                    "difference_vs_reference": float(beta[1]),
                    "difference_ci_low": float(beta[1] - 1.96 * se[1]),
                    "difference_ci_high": float(beta[1] + 1.96 * se[1]),
                    "difference_p": float(p[1]),
                })
    return pd.DataFrame(records)
