"""Readers for the input tables that are not part of the phenotype snapshot.

Each table is a frozen pickle in ``HPP_DATA_DIR``: ``tables/<name>/`` holds a frame
``df.pkl`` with its ``df_metadata.pkl`` (and, for some, ``df_columns_metadata.pkl``);
``files/<name>.pkl`` holds a single frame. Pickle keeps the mixed-type columns exactly as
they were frozen, so every run reads identical data.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from hpp_hr import paths

TABLE_PARTS = ("df", "df_metadata", "df_columns_metadata")


def table(name: str) -> SimpleNamespace:
    """A frozen table with its metadata: medications, dxa, lifestyle, visit_timeline,
    ultrasound."""
    folder = paths.TABLES / name
    if not (folder / "df.pkl").exists():
        raise FileNotFoundError(folder / "df.pkl")
    return SimpleNamespace(**{
        part: pd.read_pickle(folder / f"{part}.pkl")
        for part in TABLE_PARTS if (folder / f"{part}.pkl").exists()
    })


def file_table(name: str) -> pd.DataFrame:
    """A frozen single-frame input: baseline_conditions, follow_up_conditions,
    lifestyle_questionnaire, lifestyle_questionnaire_follow_up."""
    return pd.read_pickle(paths.FILES / f"{name}.pkl")
