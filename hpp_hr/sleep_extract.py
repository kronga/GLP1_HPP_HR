"""Per-night channels and REM-locked heart-rate curves from per-second WatchPAT recordings.

`visit_nights` returns the stage codes and range-filtered heart rate for each night of a
recording under paths.SLEEP_TIMESERIES (in HPP_DATA_DIR). `visit_rem_locked` aligns every
REM bout of at least MIN_BOUT_SECONDS, from all nights, at REM onset, averages the bouts to
one curve per visit and bins it to BIN_SECONDS. Each participant therefore contributes one
pre and one post curve regardless of how many nights or bouts they have, so a figure built
on these curves weights participants rather than bouts. scripts/10_sleep_traces.py uses it.
"""

from __future__ import annotations

from hpp_hr import paths
import importlib.util
from pathlib import Path

import numpy as np


REM_CODE = 12
NREM_CODES = (13, 15)
STATE_CODES = {"rem": (12,), "nrem": NREM_CODES, "light": (13,), "deep": (15,), "wake": (11,)}
MIN_STATE_SECONDS = 300

# REM-locked window in seconds from REM onset, minimum REM bout length and bin width.
LOCK_PRE, LOCK_POST = -300, 600
MIN_BOUT_SECONDS = 180
BIN_SECONDS = 5

# Seed for the stage-composition control subsample.
SEED = 20260728


def load_sleep_timeseries():
    spec = importlib.util.spec_from_file_location(
        "sleep_timeseries", paths.PACKAGE / "sleep_timeseries.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------- per-second channels


def night_channels(sleep_timeseries, night_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Stage codes and range-filtered heart rate per second for one night."""
    stage_path, hr_path = night_dir / "sleep_stage.parquet", night_dir / "heart_rate.parquet"
    if not stage_path.exists() or not hr_path.exists():
        return None
    try:
        stage, heart_rate = sleep_timeseries._values(stage_path), sleep_timeseries._values(hr_path)
    except Exception:
        return None
    if len(stage) != len(heart_rate) or not len(stage):
        return None
    heart_rate = heart_rate.astype(float)
    bounds = sleep_timeseries.HR_BOUNDS
    heart_rate[~((heart_rate >= bounds[0]) & (heart_rate <= bounds[1]))] = np.nan
    return stage, heart_rate


def visit_nights(sleep_timeseries, uuid: str) -> list[tuple[np.ndarray, np.ndarray]]:
    visit = sleep_timeseries.TIMESERIES / uuid
    if not visit.is_dir():
        return []
    nights = [night_channels(sleep_timeseries, p) for p in sorted(visit.glob("night_*"))]
    return [n for n in nights if n is not None]


# ------------------------------------------------------------------ REM-locked


def bout_bounds(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(mask.astype(int))
    starts = list(np.flatnonzero(edges == 1) + 1)
    ends = list(np.flatnonzero(edges == -1) + 1)
    if mask.size and mask[0]:
        starts.insert(0, 0)
    if mask.size and mask[-1]:
        ends.append(mask.size)
    return list(zip(starts, ends))


# Stage codes of the per-second sleep-stage channel.
STAGE_NAMES = {11: "wake", 12: "rem", 13: "light", 15: "deep"}


def visit_rem_locked(sleep_timeseries, uuid: str,
                     with_stages: bool = False):
    """One bout-averaged, BIN_SECONDS-binned REM-locked curve for a visit.

    With `with_stages`, also returns the stage composition at each offset: the
    fraction of contributing bout-seconds scored as each stage. This shows whether the
    pre-onset window is representative non-REM or REM-adjacent transitional sleep.
    """
    offsets = np.arange(LOCK_PRE, LOCK_POST + 1)
    rows, stage_rows = [], []
    for stage, heart_rate in visit_nights(sleep_timeseries, uuid):
        for start, end in bout_bounds(stage == REM_CODE):
            if end - start < MIN_BOUT_SECONDS:
                continue
            index = start + offsets
            keep = (index >= 0) & (index < len(heart_rate))
            row = np.full(len(offsets), np.nan)
            row[keep] = heart_rate[index[keep]]
            rows.append(row)
            if with_stages:
                codes = np.full(len(offsets), -1, dtype=int)
                codes[keep] = stage[index[keep]]
                stage_rows.append(codes)
    if not rows:
        return None
    with np.errstate(invalid="ignore"):
        curve = np.nanmean(np.vstack(rows), axis=0)
    # Bin after bout-averaging: a participant's curve is the unit of analysis, and
    # binning first would let a long bout dominate a short one within the bin.
    usable = (len(curve) // BIN_SECONDS) * BIN_SECONDS
    binned = np.nanmean(curve[:usable].reshape(-1, BIN_SECONDS), axis=1)
    if not with_stages:
        return binned, len(rows)

    codes = np.vstack(stage_rows)
    scored = codes >= 0
    fractions = {}
    for code, name in STAGE_NAMES.items():
        # Fraction of scored bout-seconds in this stage, at each offset, then binned
        # the same way the heart rate is.
        with np.errstate(invalid="ignore"):
            share = np.where(scored, codes == code, np.nan).astype(float)
            per_offset = np.nanmean(share, axis=0)
        fractions[name] = np.nanmean(per_offset[:usable].reshape(-1, BIN_SECONDS), axis=1)
    return binned, len(rows), fractions
