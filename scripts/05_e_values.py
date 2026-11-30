"""E-values for the primary sleep heart-rate estimates.

E-values (VanderWeele and Ding 2017): each mean difference is standardized by the outcome's
baseline SD, converted to an approximate risk ratio RR = exp(0.91 d), and E = RR +
sqrt(RR (RR - 1)), for the estimate and for the CI bound nearer the null. Writes
OUTPUT_DIR/causal_robustness/ (aggregate only).

    python scripts/05_e_values.py
"""

from __future__ import annotations

from hpp_hr import paths
import importlib.util
import logging
import sys
from pathlib import Path


import numpy as np
import pandas as pd

OUT = paths.OUTPUTS / "causal_robustness"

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


# --------------------------------------------------------------------------- E-values

def e_value(rr: float) -> float:
    rr = max(rr, 1.0 / rr)
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def e_values(primary_result: pd.DataFrame) -> pd.DataFrame:
    result = primary_result.set_index("measurement").loc[list(OUTCOMES)]
    # The equivalence margin is 0.2 baseline SD, so dividing by 0.2 gives the SD.
    baseline_sd = result.equivalence_margin_0p2_baseline_sd / 0.2
    records = []
    for measurement, row in result.iterrows():
        sd = float(baseline_sd[measurement])
        d = row.effect / sd
        bound = row.ci_low if row.effect > 0 else row.ci_high
        crosses_null = np.sign(row.ci_low) != np.sign(row.ci_high)
        d_bound = 0.0 if crosses_null else bound / sd
        records.append({
            "outcome": OUTCOMES[measurement], "n_pairs": int(row.n_pairs),
            "effect": row.effect, "ci_low": row.ci_low, "ci_high": row.ci_high,
            "baseline_sd": sd, "standardized_effect": d,
            "approx_rr": float(np.exp(0.91 * d)),
            "e_value_estimate": e_value(float(np.exp(0.91 * d))),
            "e_value_ci_bound": e_value(float(np.exp(0.91 * d_bound))),
        })
    return pd.DataFrame(records)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = load_module("causal_pipeline", paths.PACKAGE / "pipeline.py")
    pipe = pipeline.Pipeline()
    primary = pipe.rebuild("sleep", "semaglutide", pipeline.FINAL_RUN)

    evalues = e_values(primary["result"])
    evalues.to_csv(OUT / "e_values.csv", index=False)

    print(evalues.round(3).to_string(index=False))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
