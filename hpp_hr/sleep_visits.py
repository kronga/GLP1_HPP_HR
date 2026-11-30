"""Per-second WatchPAT sleep recordings available on disk, and shared sleep-state constants.

`load_sleep_visits` lists the sleep recordings (paths.SLEEP_RECORDINGS) that have a
per-second folder under paths.SLEEP_TIMESERIES and a usable study date. Inputs come from the
folder in HPP_DATA_DIR (hpp_hr/paths.py); scripts/10_sleep_traces.py uses it to locate the
nights behind the sleep heart-rate traces.
"""

from __future__ import annotations

from hpp_hr import paths
import os

import pandas as pd
import pyarrow.parquet as pq


# Keep the pandas-1.x name `applymap` available for code that still calls it.
if not hasattr(pd.DataFrame, "applymap"):
    pd.DataFrame.applymap = (  # type: ignore[attr-defined]
        lambda self, func, na_action=None, **kw: self.map(func, na_action=na_action, **kw)
    )

TIMESERIES = paths.SLEEP_TIMESERIES
LINK_TABLE = paths.SLEEP_RECORDINGS


NREM_CODES = (13, 15)
MIN_STATE_SECONDS = 300
HR_BOUNDS = (30.0, 140.0)
SEED = 20260728
STATES = ["rem", "nrem", "light", "deep", "wake"]


# ------------------------------------------------------------------- input data


def load_sleep_visits() -> pd.DataFrame:
    """Sleep visits with per-second channels on disk and a usable study date."""
    table = pq.read_table(
        LINK_TABLE, columns=["participant_id", "research_stage", "uuid", "study_date"]
    ).to_pandas(ignore_metadata=True)
    available = set(os.listdir(TIMESERIES))
    table = table[table.uuid.isin(available)].copy()
    table["participant"] = table.participant_id.astype("int64").astype(str)
    table["study_date"] = pd.to_datetime(table.study_date, errors="coerce", utc=True)
    return table.dropna(subset=["study_date"]).drop_duplicates("uuid")



