"""Where the analysis reads its inputs and writes its outputs.

Set ``HPP_DATA_DIR`` to the folder that holds the input tables listed in the README, and
optionally ``OUTPUT_DIR`` (default ``./outputs``) to where results are written.
"""

from __future__ import annotations

import os
from pathlib import Path


def _input_folder() -> Path:
    value = os.environ.get("HPP_DATA_DIR")
    if not value:
        raise RuntimeError("Set HPP_DATA_DIR to the folder holding the HPP input tables "
                           "(see README.md).")
    return Path(value)


PACKAGE = Path(__file__).resolve().parent
STYLE = PACKAGE / "style.mplstyle"

DATA = _input_folder()
SNAPSHOT = DATA / "pheno_snapshot"
TABLES = DATA / "tables"
FILES = DATA / "files"
DIET = DATA / "diet_per_visit.parquet"
MICROBIOME_PATHWAYS = DATA / "microbiome_pathways.parquet"
SLEEP_TIMESERIES = DATA / "sleep_timeseries"
SLEEP_RECORDINGS = DATA / "sleep_recordings.parquet"

OUTPUTS = Path(os.environ.get("OUTPUT_DIR", "outputs")).resolve()
RUNS = OUTPUTS / "unified_cohort" / "runs"
