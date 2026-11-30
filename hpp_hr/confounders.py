#!/usr/bin/env python
"""Pre-treatment confounders, each taken from information filed at or before a unit's stage.

- Self-reported diabetes from the HPP baseline and follow-up conditions tables
  (`Consolidated name`), counted from the first stage reported. It also has an `ever`
  timing mode as a sensitivity, because self-reported diagnosis can lag.
  Prediabetes is excluded unless INCLUDE_PREDIABETES is set.
- Diabetes, prediabetes and a missing-HbA1c indicator from self-report and the latest HbA1c.
- Current smoking from the latest lifestyle assessment.
Inputs are read from the folder in HPP_DATA_DIR.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from hpp_hr.identifiers import normalize_reg
from hpp_hr import inputs

CONDITION_FILES = ["baseline_conditions", "follow_up_conditions"]
DIABETES_LABELS = ("Diabetes",)          # lenient self-report; excludes prediabetes/gestational
INCLUDE_PREDIABETES = False


def _regs(index) -> pd.Series:
    return normalize_reg(index.get_level_values("RegistrationCode"))


def _stage_order(values: pd.Series) -> pd.Series:
    """Map HPP research-stage labels to their leading chronological stage number."""
    text = values.astype("string").str.lower()
    order = pd.to_numeric(text.str.extract(r"^(\d+)", expand=False), errors="coerce")
    return order.mask(text.eq("baseline"), 0.0)


@lru_cache(maxsize=None)
def condition_report_orders(labels: tuple[str, ...]) -> pd.DataFrame:
    """Unique (RegistrationCode, report_order) rows where any of `labels` was self-reported."""
    frames = []
    for fname in CONDITION_FILES:
        df = inputs.file_table(fname)
        hit = df["Consolidated name"].astype(str).str.strip().isin(labels)
        events = df.loc[hit, ["RegistrationCode", "research_stage"]].copy()
        events["RegistrationCode"] = normalize_reg(events["RegistrationCode"]).to_numpy()
        events["report_order"] = _stage_order(events["research_stage"])
        frames.append(events[["RegistrationCode", "report_order"]])
    return pd.concat(frames, ignore_index=True).dropna().drop_duplicates()


def self_reported_diabetes_events() -> pd.DataFrame:
    """Unique participant/stage rows where Diabetes was self-reported."""
    labels = set(DIABETES_LABELS) | ({"Prediabetes"} if INCLUDE_PREDIABETES else set())
    return condition_report_orders(tuple(sorted(labels))).rename(
        columns={"report_order": "diabetes_stage_order"})


def diabetes_flags(covariates: pd.DataFrame, timing: str = "pre_stage") -> pd.DataFrame:
    """Diabetes indicator per participant/stage using pre-stage or ever information."""
    if timing not in {"pre_stage", "ever"}:
        raise ValueError(f"unknown diabetes timing: {timing}")
    keys = covariates[["RegistrationCode", "research_stage"]].drop_duplicates().copy()
    events = self_reported_diabetes_events()
    if timing == "ever":
        diabetic = set(events["RegistrationCode"])
        keys["diabetic"] = keys["RegistrationCode"].isin(diabetic).astype(float)
        return keys

    keys["pre_stage_order"] = _stage_order(keys["research_stage"])
    first_report = events.groupby("RegistrationCode", as_index=False)["diabetes_stage_order"].min()
    keys = keys.merge(first_report, on="RegistrationCode", how="left")
    keys["diabetic"] = (
        keys["diabetes_stage_order"].notna()
        & keys["pre_stage_order"].notna()
        & keys["diabetes_stage_order"].le(keys["pre_stage_order"])
    ).astype(float)
    return keys[["RegistrationCode", "research_stage", "diabetic"]]


def latest_at_or_before(keys: pd.DataFrame, measurements: pd.DataFrame) -> pd.Series:
    """For each (participant_id, research_stage) key, the latest measurement `value` filed at
    or before that stage (stage order: leading digits, baseline = 0, calls included); NaN if
    none. Aligned to `keys`' index. This is what keeps a covariate pre-treatment."""
    unit = keys[["participant_id", "research_stage"]].assign(
        unit_order=_stage_order(keys["research_stage"]), key_row=np.arange(len(keys)))
    tests = pd.DataFrame({
        "participant_id": measurements["participant_id"].to_numpy(),
        "test_order": _stage_order(measurements["research_stage"]).to_numpy(),
        "value": pd.to_numeric(measurements["value"], errors="coerce").to_numpy(),
    }).dropna()
    candidates = unit.merge(tests, on="participant_id", how="inner")
    candidates = candidates[candidates.test_order.le(candidates.unit_order)]
    latest = candidates.sort_values("test_order").groupby("key_row").value.last()
    return pd.Series(latest.reindex(np.arange(len(keys))).to_numpy(), index=keys.index)


def smoking_at_stage(keys: pd.DataFrame) -> pd.DataFrame:
    """Current-smoker flag per (participant_id, research_stage) from the latest lifestyle
    assessment at or before that stage; 0 when there is none.

    Taking the maximum over all assessments would include ones after a drug start and put
    post-treatment information into a matching covariate. A participant is a smoker when
    int(smoke_tobacco_now) > 0.
    """
    d = inputs.table("lifestyle")
    raw = pd.to_numeric(d.df["smoke_tobacco_now"].to_numpy(), errors="coerce")
    assessments = pd.DataFrame({
        "participant_id": _regs(d.df.index).to_numpy(),
        "research_stage": d.df_metadata["research_stage"].astype(str).to_numpy(),
        "value": (np.nan_to_num(raw, nan=0.0).astype(int) > 0).astype(float),
    })
    out = keys[["participant_id", "research_stage"]].drop_duplicates().copy()
    out["smoking"] = latest_at_or_before(out, assessments).fillna(0.0)
    return out


def check_latest_at_or_before() -> None:
    keys = pd.DataFrame({"participant_id": ["a", "a", "b"],
                         "research_stage": ["00_00_visit", "04_00_visit", "02_00_visit"]})
    values = pd.DataFrame({"participant_id": ["a", "a", "a", "b"],
                           "research_stage": ["baseline", "03_00_call", "06_00_visit", "04_00_visit"],
                           "value": [1.0, 0.0, 5.0, 9.0]})
    result = latest_at_or_before(keys, values)
    assert result.iloc[0] == 1.0 and result.iloc[1] == 0.0 and np.isnan(result.iloc[2]), result


HBA1C_DIABETES = 6.5
HBA1C_PREDIABETES = 5.7


def glycaemic_status(units: pd.DataFrame, hba1c: pd.DataFrame) -> pd.DataFrame:
    """Diabetes / prediabetes at each (participant_id, research_stage), from pre-stage data only.

    `units` carries participant_id, research_stage and the self-reported `diabetic` flag;
    `hba1c` is a long HbA1c panel (participant_id, research_stage, value) in percent.
    The HbA1c used is the latest one filed at or before the unit's stage, so nothing
    measured after that visit, and so nothing after a drug start, can enter.

    diabetic      self-reported by this stage, or HbA1c >= 6.5%
    prediabetic   not diabetic and HbA1c in [5.7, 6.5)
    hba1c_missing no HbA1c at or before this stage (missing-indicator for the propensity model)
    """
    keys = units[["participant_id", "research_stage", "diabetic"]].drop_duplicates(
        ["participant_id", "research_stage"]).copy()
    keys["hba1c"] = latest_at_or_before(keys, hba1c)
    self_reported = pd.to_numeric(keys["diabetic"], errors="coerce").fillna(0.0).eq(1.0)
    diabetic = self_reported | keys["hba1c"].ge(HBA1C_DIABETES)
    keys["diabetic"] = diabetic.astype(float)
    keys["prediabetic"] = (~diabetic & keys["hba1c"].ge(HBA1C_PREDIABETES)).astype(float)
    keys["hba1c_missing"] = keys["hba1c"].isna().astype(float)
    return keys[["participant_id", "research_stage", "diabetic", "prediabetic", "hba1c_missing"]]


def check_glycaemic_status() -> None:
    units = pd.DataFrame({
        "participant_id": ["self", "high", "pre", "later", "none"],
        "research_stage": ["02_00_visit"] * 5,
        "diabetic": [1.0, 0.0, 0.0, 0.0, 0.0],
    })
    hba1c = pd.DataFrame({
        "participant_id": ["high", "pre", "pre", "later"],
        "research_stage": ["00_00_visit", "00_00_visit", "02_00_visit", "04_00_visit"],
        "value": [6.7, 5.2, 6.0, 7.5],
    })
    columns = ["diabetic", "prediabetic", "hba1c_missing"]
    status = glycaemic_status(units, hba1c).set_index("participant_id")[columns]
    expected = {"self": [1.0, 0.0, 1.0], "high": [1.0, 0.0, 0.0], "pre": [0.0, 1.0, 0.0],
                "later": [0.0, 0.0, 1.0], "none": [0.0, 0.0, 1.0]}
    for participant, flags in expected.items():
        assert status.loc[participant].tolist() == flags, (participant, status.loc[participant])


