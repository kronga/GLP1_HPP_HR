#!/usr/bin/env python
"""Helpers for the HPP medication table.

`prepare_medication_events` joins each medication record to its metadata (research stage,
collection method, start and end dates), labels its stage, and returns the records with
the per-medication column metadata (including ATC codes). The module also holds the name
pattern and ATC codes that identify supplements, and the ATC anatomical group labels.
"""

from __future__ import annotations

import re


import pandas as pd

if not hasattr(pd.DataFrame, "applymap"):
    pd.DataFrame.applymap = pd.DataFrame.map






def normalize_stage(stage: object) -> str:
    if pd.isna(stage):
        return "unknown"
    stage_text = str(stage)
    return "baseline" if stage_text == "baseline" else "follow_up"


def normalize_specific_stage(stage: object) -> str:
    if pd.isna(stage):
        return "unknown"
    stage_text = str(stage)
    if stage_text == "baseline":
        return "baseline"

    match = re.match(r"^(\d{2})_(\d{2})_(call|visit)$", stage_text)
    if not match:
        return stage_text

    visit_number, subvisit_number, stage_type = match.groups()
    if subvisit_number == "00":
        return f"{visit_number} {stage_type}"
    return f"{visit_number}.{subvisit_number} {stage_type}"



def prepare_medication_events(data) -> tuple[pd.DataFrame, pd.DataFrame]:
    events = data.df.reset_index()

    metadata = data.df_metadata.reset_index()
    metadata_key = ["RegistrationCode", "Date", "medication"]
    metadata_cols = [
        col
        for col in [
            "research_stage",
            "created_at",
            "updated_at",
            "source_updated_at",
            "source_id",
            "collection_method",
            "start_month",
            "start_year",
            "end_month",
            "end_year",
        ]
        if col in metadata.columns
    ]
    events = events.merge(metadata[metadata_key + metadata_cols], on=metadata_key, how="left")
    events["stage_group"] = events.get("research_stage", pd.Series(index=events.index)).map(normalize_stage)
    events["specific_stage"] = events.get("research_stage", pd.Series(index=events.index)).map(normalize_specific_stage)
    events["Start"] = events["Start"].astype("boolean")

    columns_metadata = data.df_columns_metadata.rename(columns={"column_name": "medication"})
    return events, columns_metadata
