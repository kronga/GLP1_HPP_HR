"""Layout, QC constants and a channel reader for per-second WatchPAT sleep recordings.

Each recording is a folder under paths.SLEEP_TIMESERIES (in HPP_DATA_DIR) with one
`night_*/` subfolder per night holding per-second sleep-stage and heart-rate parquet files.
`_values` reads one channel. STAGE_CODES, HR_BOUNDS and MIN_STATE_SECONDS define the stage
codes, the plausible heart-rate range and the minimum usable seconds per state.
hpp_hr/sleep_extract.py builds the REM-locked traces on top of this module.
"""

from __future__ import annotations

from hpp_hr import paths
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if not hasattr(pd.DataFrame, "applymap"):
    pd.DataFrame.applymap = (  # type: ignore[attr-defined]
        lambda self, func, na_action=None, **kw: self.map(func, na_action=na_action, **kw)
    )

TIMESERIES = paths.SLEEP_TIMESERIES
LINK_TABLE = paths.SLEEP_RECORDINGS
SNAPSHOT = paths.SNAPSHOT


NREM_CODES = (13, 15)
STATES = ["rem", "nrem", "light", "deep", "wake"]

MIN_STATE_SECONDS = 300
HR_BOUNDS = (30.0, 140.0)
CALIPER_SD = 0.2
SEED = 20260728


_RAW_CACHE: dict[str, dict | None] = {}


def _values(path: Path) -> np.ndarray:
    return np.asarray(pq.read_table(path, columns=["values"]).column("values"))

