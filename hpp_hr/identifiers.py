#!/usr/bin/env python
"""Identifiers, visit stages and snapshot table names shared across the analysis.

Provides the location of the HPP (Human Phenotype Project) phenotype snapshot in
HPP_DATA_DIR, the snapshot table for each outcome modality, the mapping from
medication-transition visit labels to snapshot research stages, and `normalize_reg`,
which puts participant codes in one spelling. The snapshot holds one folder per dataset,
with tables stored as `<dataset>/<table>/df.parquet` plus `df_metadata.parquet`; the two
share a (RegistrationCode, date) index and are aligned positionally.
"""

from __future__ import annotations



import pandas as pd








# Transition visit labels -> snapshot research_stage codes (baseline is 00_00_visit).
STAGE_TO_RESEARCH_STAGE = {
    "baseline": "00_00_visit",
    "02 visit": "02_00_visit",
    "04 visit": "04_00_visit",
    "06 visit": "06_00_visit",
}
SUPPORTED_STAGES = set(STAGE_TO_RESEARCH_STAGE.values())

DAYS_PER_YEAR = 365.25




def normalize_reg(values) -> pd.Series:
    """Upper-case participant codes: the snapshot spells them '10k_...', the medication
    transitions '10K_...'."""
    return pd.Series(values, dtype="string").str.upper()



