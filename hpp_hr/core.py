"""Shared building blocks for the matched difference-in-differences analysis.

Defines the design constants (matching covariates, exact blocks, 0.2-SD propensity-logit
caliper) and loads covariates and outcome panels as long tables (participant_id,
research_stage, measurement, value) from the HPP (Human Phenotype Project) phenotype snapshot
and the other input tables in HPP_DATA_DIR. Builds treated and control units per visit
window, computes matched-pair differences in change, and summarizes them with bootstrap CIs,
equivalence tests, BH FDR, untreated drift, balance, contrast and attenuation models.
Outputs go under OUTPUT_DIR.
"""
from __future__ import annotations

from hpp_hr import paths
import logging
from typing import Iterable


import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import WLS

if hasattr(pd.DataFrame, "map"):
    # Keep the pandas-1.x name `applymap` available for code that still calls it.
    pd.DataFrame.applymap = pd.DataFrame.map


from hpp_hr.identifiers import (  # noqa: E402
    STAGE_TO_RESEARCH_STAGE,
    normalize_reg,
)
from hpp_hr import confounders  # noqa: E402
from hpp_hr import inputs  # noqa: E402
from hpp_hr.matching_stats import propensity_score  # noqa: E402
from functools import partial  # noqa: E402

from hpp_hr.matching_stats.stats import bh_fdr as _bh_fdr  # noqa: E402

# Standard step-up Benjamini-Hochberg (monotonic q), as the Methods state. The helper's
# default is the simpler, slightly conservative p*m/rank form, which this analysis does not use.
bh_fdr = partial(_bh_fdr, monotonic=True)

SNAPSHOT = paths.SNAPSHOT

HUMANN_PATHWAYS = paths.MICROBIOME_PATHWAYS
SEED = 20260727
N_BOOT = 2000
CALIPER_SD = 0.2
MIN_N = 8
MIN_MATCH_RETENTION = 0.85
MAX_ABS_SMD = 0.10
MIN_HEART_RATE_STAGE_SECONDS = 300
SUPPORTED_STAGES = {"00_00_visit", "02_00_visit", "04_00_visit", "06_00_visit"}
STAGE_NORMALIZE = {"baseline": "00_00_visit", **STAGE_TO_RESEARCH_STAGE}

# Hip circumference and DXA visceral fat are not matched on. With BMI and waist already in
# the model they are redundant adiposity proxies that strongly predict treatment with no
# separate path to the outcomes. Adjusting for them is overmatching, which costs balance and
# can amplify residual bias. VAT is also missing for about a third of participants and comes
# from the DXA table, which is itself an outcome.
CONTINUOUS_COVARIATES = [
    "age",
    "bmi",
    "waist_circumference",
]
BINARY_COVARIATES = [
    "gender",
    "diabetic",
    "prediabetic",
    "hba1c_missing",
    "smoking",
    "on_antihypertensive",
    "on_lipid_lowering",
]
MATCH_COVARIATES = CONTINUOUS_COVARIATES + BINARY_COVARIATES
# Filled by prepare_units(); exported so the Methods can state how many units
# the covariate-completeness requirement removes, and why.
COVARIATE_ELIGIBILITY_AUDIT: list[dict] = []

PANELS = {
    "anthropometrics": {
        "source": ("anthropometrics", "anthropometrics"),
        "columns": ["weight", "bmi", "waist_circumference", "hip_circumference"],
    },
    "blood_pressure": {
        "source": ("blood_pressure", "blood_pressure"),
        "columns": [
            "sitting_blood_pressure_systolic",
            "sitting_blood_pressure_diastolic",
            "sitting_blood_pressure_pulse_rate",
        ],
    },
    # Resting 12-lead ECG summary. QT and R-R are read only to derive QTcF (see
    # `ecg_quality_controlled`); the device's own QTc uses Bazett, which over-corrects at
    # the higher heart rates a drug that raises heart rate produces.
    "ecg": {
        "source": ("ECG", "ECG"),
        "columns": ["hr_bpm", "pr_ms", "qrs_ms", "qt_ms", "r_r_ms"],
    },
    "sleep": {
        "source": ("sleep", "sleep_hrv"),
        "columns": [
            "heart_rate_mean_during_sleep",
            "heart_rate_mean_during_rem",
            "heart_rate_mean_during_nrem",
            "heart_rate_mean_during_wake",
            "total_sleep_time",
            "total_rem_sleep_time",
            "total_wake_time",
            "quality_score_heart_rate",
            "ahi",
            "odi",
            "ahi_4_percent",
            "ahi_during_rem",
            "odi_during_rem",
            "rdi_during_rem",
            "sleep_efficiency",
            "neurokit_hrv_time_rmssd_during_rem",
            "neurokit_hrv_time_rmssd_during_nrem",
            "neurokit_hrv_time_sdnn_during_rem",
            "neurokit_hrv_time_sdnn_during_nrem",
            "neurokit_hrv_time_pnn20_during_rem",
            "neurokit_hrv_time_pnn20_during_nrem",
            "neurokit_hrv_quality_score_during_rem",
            "neurokit_hrv_quality_score_during_nrem",
        ],
    },
    "cgm": {
        "source": ("CGM", "CGM"),
        "columns": [
            "iglu_mean",
            "iglu_cv",
            "iglu_sd",
            "iglu_mage",
            "iglu_gmi",
            "iglu_in_range_70_180",
            "iglu_above_140",
        ],
    },
    "hmo": {
        "source": ("HMO_blood_tests", "HMO_blood_tests"),
        "columns": [
            "bt_glucose",
            "bt_hba1c",
            "bt_fructosamine",
            "bt_hdl_cholesterol",
            "bt_ldl_cholesterol",
            "bt_non_hdl_cholesterol",
            "bt_total_cholesterol",
            "bt_triglycerides",
        ],
    },
}

MICROBIOME_GENERA = [
    "Bifidobacterium",
    "Blautia",
    "Dorea",
    "Megasphaera",
    "Roseburia",
    "Desulfovibrio",
]



def baseline_medication_flags() -> pd.DataFrame:
    """Baseline antihypertensive and lipid-lowering flags per participant from the medication
    table (ATC C02/C03/C07/C08/C09 and C10)."""
    data = inputs.table("medications")
    frame = data.df.reset_index()
    frame["research_stage"] = data.df_metadata["research_stage"].to_numpy()
    dictionary = data.df_columns_metadata[["column_name", "ATC"]].drop_duplicates(
        "column_name"
    )
    frame = frame.merge(
        dictionary,
        left_on="medication",
        right_on="column_name",
        how="left",
    )
    frame = frame[
        frame["Start"].fillna(False).astype(bool)
        & frame["research_stage"].astype(str).eq("baseline")
    ].copy()
    frame["participant_id"] = normalize_reg(frame["RegistrationCode"]).to_numpy()
    atc = frame["ATC"].fillna("").astype(str).str.upper()
    frame["on_antihypertensive"] = atc.str.startswith(
        ("C02", "C03", "C07", "C08", "C09")
    )
    frame["on_lipid_lowering"] = atc.str.startswith("C10")
    return (
        frame.groupby("participant_id", as_index=False)[
            ["on_antihypertensive", "on_lipid_lowering"]
        ]
        .max()
        .astype(
            {
                "on_antihypertensive": float,
                "on_lipid_lowering": float,
            }
        )
    )


def read_snapshot(
    dataset: str,
    table: str,
    columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    table_dir = SNAPSHOT / dataset / table
    frame = pd.read_parquet(table_dir / "df.parquet", columns=list(columns) if columns else None)
    metadata = pd.read_parquet(table_dir / "df_metadata.parquet")
    if len(frame) != len(metadata):
        metadata = metadata.reindex(frame.index)
        if len(frame) != len(metadata):
            raise ValueError(f"Could not align {dataset}/{table} data and metadata")
    return frame, metadata


def load_covariates() -> pd.DataFrame:
    frame, meta = read_snapshot(
        "anthropometrics",
        "anthropometrics",
        ["bmi", "waist_circumference", "hip_circumference"],
    )
    cov = pd.DataFrame(
        {
            "participant_id": normalize_reg(
                frame.index.get_level_values("RegistrationCode")
            ).to_numpy(),
            "research_stage": meta["research_stage"].replace(STAGE_NORMALIZE).to_numpy(),
            "age": pd.to_numeric(meta["age"], errors="coerce").to_numpy() / 365.25,
            "gender": (
                meta["gender"]
                .astype("string")
                .str.lower()
                .map({"female": 1.0, "f": 1.0, "male": 0.0, "m": 0.0})
                .to_numpy()
            ),
            "bmi": pd.to_numeric(frame["bmi"], errors="coerce").to_numpy(),
            "waist_circumference": pd.to_numeric(
                frame["waist_circumference"], errors="coerce"
            ).to_numpy(),
            "hip_circumference": pd.to_numeric(
                frame["hip_circumference"], errors="coerce"
            ).to_numpy(),
        }
    )
    cov = (
        cov[cov["research_stage"].isin(SUPPORTED_STAGES)]
        .groupby(["participant_id", "research_stage"], as_index=False)
        .mean(numeric_only=True)
    )
    legacy = cov.rename(columns={"participant_id": "RegistrationCode"})
    diabetes = confounders.diabetes_flags(legacy, timing="pre_stage")
    medications = baseline_medication_flags()
    cov = cov.merge(
        diabetes.rename(columns={"RegistrationCode": "participant_id"}),
        on=["participant_id", "research_stage"],
        how="left",
    )
    cov = cov.merge(confounders.smoking_at_stage(cov),
                    on=["participant_id", "research_stage"], how="left")
    cov = cov.merge(medications, on="participant_id", how="left")
    for col in ["diabetic", "smoking", "on_antihypertensive", "on_lipid_lowering"]:
        cov[col] = pd.to_numeric(cov[col], errors="coerce").fillna(0.0)
    # Diabetes = self-report OR HbA1c >= 6.5%; prediabetes among the rest; both from tests
    # filed at or before the stage, so they stay pre-treatment for every pre visit.
    hmo = load_snapshot_panel("hmo")
    glycaemic = confounders.glycaemic_status(cov, hmo[hmo.measurement.eq("bt_hba1c")])
    return cov.drop(columns="diabetic").merge(
        glycaemic, on=["participant_id", "research_stage"], how="left")


def _participant_and_stage(frame: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["research_stage"] = metadata["research_stage"].replace(STAGE_NORMALIZE).to_numpy()
    if "RegistrationCode" in out.index.names:
        out["participant_id"] = normalize_reg(
            out.index.get_level_values("RegistrationCode")
        ).to_numpy()
    else:
        out["participant_id"] = normalize_reg(metadata["RegistrationCode"]).to_numpy()
    return out[out["research_stage"].isin(SUPPORTED_STAGES)].copy()


def _to_long(frame: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    per_stage = (
        frame.groupby(["participant_id", "research_stage"], as_index=False)[value_cols]
        .mean(numeric_only=True)
    )
    return per_stage.melt(
        id_vars=["participant_id", "research_stage"],
        value_vars=value_cols,
        var_name="measurement",
        value_name="value",
    ).dropna(subset=["value"])


ECG_OUTCOMES = ["hr_bpm", "pr_ms", "qrs_ms", "qtcf_ms"]


def ecg_quality_controlled(frame: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Rows the device flagged as invalid input lose every value; heart rate outside 30-140
    bpm (the sleep panel's bounds) and a non-positive R-R interval are set missing.
    QTcF = QT / RR^(1/3), with RR in seconds."""
    out = frame.apply(pd.to_numeric, errors="coerce")
    out.loc[~metadata["valid_input"].eq(True).to_numpy(), :] = np.nan
    out.loc[~out["hr_bpm"].between(30, 140), "hr_bpm"] = np.nan
    rr_seconds = out["r_r_ms"].where(out["r_r_ms"].gt(0)) / 1000.0
    out["qtcf_ms"] = out["qt_ms"] / np.cbrt(rr_seconds)
    return out[ECG_OUTCOMES]



def load_snapshot_panel(modality: str) -> pd.DataFrame:
    spec = PANELS[modality]
    frame, metadata = read_snapshot(*spec["source"], columns=spec["columns"])
    columns = list(spec["columns"])
    if modality == "ecg":
        frame = ecg_quality_controlled(frame, metadata)
        columns = list(ECG_OUTCOMES)
    work = _participant_and_stage(frame, metadata)
    if modality == "sleep":
        # Require at least five minutes in each state before interpreting its
        # mean heart rate. The WatchPAT summary exposes REM, pooled NREM, and
        # in-study wake; light (N1+N2) and deep (N3) heart-rate means require
        # inaccessible raw channel streams and are not imputed from durations.
        heart_rate_quality = pd.to_numeric(
            work["quality_score_heart_rate"], errors="coerce"
        )
        stage_duration = {
            "rem": pd.to_numeric(work["total_rem_sleep_time"], errors="coerce"),
            "nrem": (
                pd.to_numeric(work["total_sleep_time"], errors="coerce")
                - pd.to_numeric(work["total_rem_sleep_time"], errors="coerce")
            ),
            "wake": pd.to_numeric(work["total_wake_time"], errors="coerce"),
        }
        for segment, duration in stage_duration.items():
            work.loc[
                duration.lt(MIN_HEART_RATE_STAGE_SECONDS)
                | duration.isna()
                | heart_rate_quality.lt(50)
                | heart_rate_quality.isna(),
                f"heart_rate_mean_during_{segment}",
            ] = np.nan
        # Standard per-segment HRV gate. Heart-rate and respiratory features
        # remain available regardless of HRV quality.
        for segment in ("rem", "nrem"):
            quality = pd.to_numeric(
                work[f"neurokit_hrv_quality_score_during_{segment}"], errors="coerce"
            )
            for col in [c for c in columns if c.startswith("neurokit_hrv") and c.endswith(segment)]:
                if "quality_score" not in col:
                    work.loc[quality.lt(50) | quality.isna(), col] = np.nan
        for col in [c for c in columns if c.startswith("heart_rate_")]:
            numeric = pd.to_numeric(work[col], errors="coerce")
            work.loc[~numeric.between(30, 140), col] = np.nan
        for col in [c for c in columns if "_rmssd_" in c or "_sdnn_" in c]:
            numeric = pd.to_numeric(work[col], errors="coerce")
            work.loc[~numeric.between(0, 500), col] = np.nan
        for col in [c for c in columns if "_pnn20_" in c]:
            numeric = pd.to_numeric(work[col], errors="coerce")
            work.loc[~numeric.between(0, 100), col] = np.nan
        # The contrast is taken from the visit-level means, after repeat studies at one stage
        # are averaged. Differencing each study first and then averaging disagrees whenever a
        # repeat study has only one of the two states usable, so the contrast would not equal
        # the REM DiD minus the NREM DiD.
        numeric = [c for c in columns if c != "heart_rate_rem_minus_nrem"]
        work[numeric] = work[numeric].apply(pd.to_numeric, errors="coerce")
        work = work.groupby(["participant_id", "research_stage"], as_index=False)[numeric].mean()
        work["heart_rate_rem_minus_nrem"] = (
            work["heart_rate_mean_during_rem"] - work["heart_rate_mean_during_nrem"]
        )
        columns = [
            c
            for c in columns
            if "quality_score" not in c
            and c
            not in {
                "total_sleep_time",
                "total_rem_sleep_time",
                "total_wake_time",
            }
        ] + ["heart_rate_rem_minus_nrem"]
    return _to_long(work, columns)


def load_dxa_panel() -> pd.DataFrame:
    data = inputs.table("dxa")
    columns = [
        "body_comp_total_fat_mass",
        "body_comp_total_lean_mass",
        "body_comp_android_fat_mass",
        "body_comp_gynoid_fat_mass",
        "total_scan_vat_area",
        "total_scan_vat_volume",
    ]
    frame = data.df[columns].copy()
    metadata = data.df_metadata
    work = pd.DataFrame(
        {col: pd.to_numeric(frame[col], errors="coerce").to_numpy() for col in columns}
    )
    work["participant_id"] = normalize_reg(
        pd.Series(frame.index.get_level_values("RegistrationCode"))
    ).to_numpy()
    work["research_stage"] = (
        metadata["research_stage"].replace(STAGE_NORMALIZE).to_numpy()
    )
    work = work[work["research_stage"].isin(SUPPORTED_STAGES)]
    # Known failed scans encode mass outcomes as zero.
    for col in columns:
        work.loc[work[col].eq(0), col] = np.nan
    return _to_long(work, columns)


def load_microbiome_panel() -> pd.DataFrame:
    frame, metadata = read_snapshot("gut_microbiome", "gut_mb_metaphlan_genus")
    work = _participant_and_stage(frame, metadata)
    numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    matrix = work[numeric].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    prevalence = matrix.gt(0).mean()
    reference_cols = prevalence[prevalence.ge(0.10)].index.tolist()
    selected: dict[str, str] = {}
    for genus in MICROBIOME_GENERA:
        hits = [col for col in reference_cols if col.endswith(f"|g__{genus}")]
        if hits:
            selected[genus] = hits[0]
    reference = matrix[reference_cols]
    nonzero = reference.to_numpy()[reference.to_numpy() > 0]
    pseudocount = float(np.quantile(nonzero, 0.01) / 2) if nonzero.size else 1e-6
    log_reference = np.log(reference + pseudocount)
    center = log_reference.mean(axis=1)
    derived = pd.DataFrame(index=work.index)
    for genus, col in selected.items():
        derived[f"microbiome_clr::{genus}"] = log_reference[col] - center
    proportions = reference.div(reference.sum(axis=1).replace(0, np.nan), axis=0)
    derived["microbiome_shannon"] = -(proportions * np.log(proportions.replace(0, np.nan))).sum(
        axis=1
    )
    derived["participant_id"] = work["participant_id"].to_numpy()
    derived["research_stage"] = work["research_stage"].to_numpy()
    logging.info(
        "Microbiome subcomposition: %d prevalence-filtered genera; selected %s; pseudocount %.3g",
        len(reference_cols),
        sorted(selected),
        pseudocount,
    )
    return _to_long(
        derived,
        [c for c in derived.columns if c not in {"participant_id", "research_stage"}],
    )


def load_humann_panel() -> pd.DataFrame:
    """Load the HUMAnN pathway table and return CLR-transformed abundances of the pathways
    present in at least 10% of samples (zeros replaced by half the smallest positive value)."""
    if not HUMANN_PATHWAYS.exists():
        raise FileNotFoundError(
            f"Previously used HUMAnN aggregate is unavailable: {HUMANN_PATHWAYS}"
        )
    raw = pd.read_parquet(HUMANN_PATHWAYS)
    required = {"RegistrationCode", "research_stage"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"HUMAnN aggregate missing identifier columns: {sorted(missing)}")
    pathway_columns = [col for col in raw.columns if col not in required]
    matrix = raw[pathway_columns].apply(pd.to_numeric, errors="coerce")
    prevalence = matrix.gt(0).mean(axis=0)
    retained = prevalence[prevalence.ge(0.10)].index.tolist()
    matrix = matrix[retained]
    values = matrix.to_numpy(dtype=float)
    positive = values[np.isfinite(values) & (values > 0)]
    pseudocount = float(positive.min() / 2.0) if positive.size else 1e-6
    values = np.where(np.isfinite(values) & (values > 0), values, pseudocount)
    logged = np.log(values)
    clr = logged - logged.mean(axis=1, keepdims=True)
    work = pd.DataFrame(
        clr,
        columns=[f"humann_clr::{col}" for col in retained],
    )
    work["participant_id"] = normalize_reg(
        pd.Series(raw["RegistrationCode"].to_numpy(), dtype="string")
    ).to_numpy()
    work["research_stage"] = (
        raw["research_stage"].astype(str).replace(STAGE_NORMALIZE).to_numpy()
    )
    work = work[work["research_stage"].isin(SUPPORTED_STAGES)].copy()
    logging.info(
        "HUMAnN functional pathways: source=%s; retained=%d/%d at >=10%% "
        "prevalence; pseudocount=%.3g",
        HUMANN_PATHWAYS,
        len(retained),
        len(pathway_columns),
        pseudocount,
    )
    return _to_long(
        work,
        [col for col in work.columns if col.startswith("humann_clr::")],
    )



def load_diet_panel(windows: pd.DataFrame) -> pd.DataFrame:
    return pd.read_parquet(paths.DIET)


def outcome_availability(values: pd.DataFrame) -> pd.Series:
    return values.groupby("participant_id")["research_stage"].apply(set)


def prepare_units(
    values: pd.DataFrame,
    treated: pd.DataFrame,
    covariates: pd.DataFrame,
    exposed_control_windows: set[tuple[str, str]],
    audit_label: str | None = None,
) -> pd.DataFrame:
    """`exposed_control_windows`: (participant, stage) visits at which a would-be control
    may already be on a GLP-1 drug. A control window is ineligible when its post visit is
    one of them, so a participant who starts a GLP-1 later still serves as a control for
    earlier windows: eligibility uses only information up to the end of the window."""
    availability = outcome_availability(values)
    treated_ids = set(treated["RegistrationCode"])
    treated_windows = set(
        map(tuple, treated[["RegistrationCode", "pre_stage", "post_stage"]].to_numpy())
    )
    rows = []
    for pre, post in treated[["pre_stage", "post_stage"]].drop_duplicates().itertuples(index=False):
        eligible = [
            participant
            for participant, stages in availability.items()
            if pre in stages and post in stages
        ]
        for participant in eligible:
            if participant in treated_ids:
                if (participant, pre, post) not in treated_windows:
                    continue
                arm = 1
            else:
                if (participant, post) in exposed_control_windows:
                    continue
                arm = 0
            rows.append(
                {
                    "participant_id": participant,
                    "pre_stage": pre,
                    "post_stage": post,
                    "treated": arm,
                }
            )
    units = pd.DataFrame(rows)
    pre_cov = covariates.rename(columns={"research_stage": "pre_stage"})
    units = units.merge(pre_cov, on=["participant_id", "pre_stage"], how="left")
    required = ["age", "gender", "bmi", "waist_circumference"]
    missing_sex = units["gender"].isna()
    missing_other = units[required].isna().any(axis=1) & ~missing_sex
    audit = {
        "label": audit_label or "unlabelled",
        "unit_rows_before": int(len(units)),
        "participants_before": int(units["participant_id"].nunique()),
        "unit_rows_dropped_missing_sex": int(missing_sex.sum()),
        "participants_dropped_missing_sex": int(
            units.loc[missing_sex, "participant_id"].nunique()
        ),
        "treated_rows_dropped_missing_sex": int(
            units.loc[missing_sex, "treated"].sum()
        ),
        "unit_rows_dropped_other_covariate": int(missing_other.sum()),
    }
    units = units.dropna(subset=required).copy()
    audit["unit_rows_after"] = int(len(units))
    audit["participants_after"] = int(units["participant_id"].nunique())
    COVARIATE_ELIGIBILITY_AUDIT.append(audit)
    units = units.dropna(subset=MATCH_COVARIATES).reset_index(drop=True)
    if units["treated"].nunique() < 2:
        return units
    return propensity_score(
        units,
        treatment_col="treated",
        covariate_cols=MATCH_COVARIATES,
    )


def unit_deltas(values: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    wide = values.pivot_table(
        index=["participant_id", "measurement"],
        columns="research_stage",
        values="value",
        aggfunc="mean",
    )
    records = []
    for unit in units[
        ["participant_id", "pre_stage", "post_stage"]
    ].drop_duplicates().itertuples(index=False):
        try:
            participant = wide.loc[unit.participant_id]
        except KeyError:
            continue
        for measurement, row in participant.iterrows():
            pre_value = row.get(unit.pre_stage, np.nan)
            post_value = row.get(unit.post_stage, np.nan)
            if pd.isna(pre_value) or pd.isna(post_value):
                continue
            records.append(
                {
                    "participant_id": unit.participant_id,
                    "pre_stage": unit.pre_stage,
                    "post_stage": unit.post_stage,
                    "measurement": measurement,
                    "pre_value": float(pre_value),
                    "post_value": float(post_value),
                    "delta": float(post_value - pre_value),
                }
            )
    return pd.DataFrame(records)


def pair_effects(pairs: pd.DataFrame, deltas: pd.DataFrame) -> pd.DataFrame:
    treated = deltas.rename(
        columns={
            "participant_id": "treated_id",
            "pre_value": "treated_pre",
            "post_value": "treated_post",
            "delta": "treated_delta",
        }
    )
    control = deltas.rename(
        columns={
            "participant_id": "control_id",
            "pre_value": "control_pre",
            "post_value": "control_post",
            "delta": "control_delta",
        }
    )
    out = pairs.merge(
        treated,
        on=["treated_id", "pre_stage", "post_stage"],
        how="inner",
    )
    out = out.merge(
        control,
        on=["control_id", "pre_stage", "post_stage", "measurement"],
        how="inner",
    )
    out["did"] = out["treated_delta"] - out["control_delta"]
    return out


def _tost(differences: np.ndarray, margin: float) -> float:
    differences = differences[np.isfinite(differences)]
    if len(differences) < 3 or not np.isfinite(margin) or margin <= 0:
        return np.nan
    se = differences.std(ddof=1) / np.sqrt(len(differences))
    if se == 0:
        return 0.0 if abs(differences.mean()) < margin else 1.0
    dof = len(differences) - 1
    p_lower = stats.t.sf((differences.mean() + margin) / se, dof)
    p_upper = stats.t.cdf((differences.mean() - margin) / se, dof)
    return float(max(p_lower, p_upper))


def fit_hc3(
    y: Iterable[float],
    x: np.ndarray,
    weights: Iterable[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least squares with an HC3 sandwich covariance (statsmodels OLS/WLS, t-based p).

    ``x`` must include any intercept column. Frequency/precision weights go to WLS.
    Rows with a non-finite value or a non-positive weight are dropped first.
    """
    outcome = np.asarray(y, dtype=float)
    design = np.asarray(x, dtype=float)
    weight = (
        np.ones(len(outcome), dtype=float)
        if weights is None
        else np.asarray(weights, dtype=float)
    )
    valid = (
        np.isfinite(outcome)
        & np.isfinite(weight)
        & (weight > 0)
        & np.isfinite(design).all(axis=1)
    )
    outcome, design, weight = outcome[valid], design[valid], weight[valid]
    if len(outcome) <= design.shape[1]:
        nan = np.full(design.shape[1], np.nan)
        return nan, nan, nan
    fit = WLS(outcome, design, weights=weight).fit(cov_type="HC3", use_t=True)
    return np.asarray(fit.params), np.asarray(fit.bse), np.asarray(fit.pvalues)


def _bootstrap_mean_ci(
    values: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Percentile bootstrap interval for a mean, matching the contrast's method."""
    values = values[np.isfinite(values)]
    if len(values) < MIN_N:
        return float("nan"), float("nan")
    draws = rng.choice(values, size=(N_BOOT, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def summarize_primary(pair_rows: pd.DataFrame, modality: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    # A separate stream for the per-arm intervals, so they do not change the draws of the
    # contrast bootstrap.
    arm_rng = np.random.default_rng(SEED + 1)
    records = []
    for measurement, group in pair_rows.groupby("measurement"):
        differences = group["did"].to_numpy(float)
        differences = differences[np.isfinite(differences)]
        if len(differences) < MIN_N:
            continue
        bootstrap = rng.choice(
            differences,
            size=(N_BOOT, len(differences)),
            replace=True,
        ).mean(axis=1)
        treated_pre = group["treated_pre"].to_numpy(float)
        control_pre = group["control_pre"].to_numpy(float)
        baseline = np.r_[treated_pre, control_pre]
        margin = 0.2 * np.nanstd(baseline, ddof=1)
        # Pre-treatment balance on the outcome itself. The covariate balance table does not
        # carry it because an outcome is not a matching covariate.
        pooled_sd = np.sqrt(
            (np.nanvar(treated_pre, ddof=1) + np.nanvar(control_pre, ddof=1)) / 2
        )
        baseline_smd = (
            float((np.nanmean(treated_pre) - np.nanmean(control_pre)) / pooled_sd)
            if pooled_sd > 0
            else 0.0
        )
        try:
            wilcoxon_p = float(stats.wilcoxon(differences).pvalue)
        except ValueError:
            wilcoxon_p = np.nan
        # Each arm's own change gets the same percentile bootstrap interval as the contrast.
        arm_intervals = {
            column: _bootstrap_mean_ci(group[column].to_numpy(float), arm_rng)
            for column in ("treated_delta", "control_delta")
        }
        records.append(
            {
                "modality": modality,
                "measurement": measurement,
                "n_pairs": len(differences),
                "treated_pre_mean": float(np.nanmean(treated_pre)),
                "control_pre_mean": float(np.nanmean(control_pre)),
                "baseline_smd": baseline_smd,
                "treated_delta": group["treated_delta"].mean(),
                "treated_delta_ci_low": arm_intervals["treated_delta"][0],
                "treated_delta_ci_high": arm_intervals["treated_delta"][1],
                "control_delta": group["control_delta"].mean(),
                "control_delta_ci_low": arm_intervals["control_delta"][0],
                "control_delta_ci_high": arm_intervals["control_delta"][1],
                "effect": differences.mean(),
                "ci_low": np.quantile(bootstrap, 0.025),
                "ci_high": np.quantile(bootstrap, 0.975),
                "paired_t_p": stats.ttest_1samp(differences, 0).pvalue,
                "wilcoxon_p": wilcoxon_p,
                "equivalence_margin_0p2_baseline_sd": margin,
                "equivalence_p": _tost(differences, margin),
                "equivalent_small_effect": _tost(differences, margin) < 0.05,
            }
        )
    result = pd.DataFrame(records)
    if not result.empty:
        result["fdr_within_modality"] = bh_fdr(result["paired_t_p"].to_numpy())
    return result


STAGE_YEAR = {
    "00_00_visit": 0.0,
    "02_00_visit": 2.0,
    "04_00_visit": 4.0,
    "06_00_visit": 6.0,
}


def untreated_drift(
    deltas: pd.DataFrame,
    units: pd.DataFrame,
    pairs: pd.DataFrame,
    modality: str,
) -> pd.DataFrame:
    """How much every never-GLP-1 participant changes over the same visit windows.

    The matched control arm is small. Asking whether its change is what happens over the
    same interval without treatment needs a reference the design does not already condition
    on, so this takes the whole eligible control pool (same modality, same instrument) and
    reweights it to the (pre_stage, post_stage) distribution the matched pairs used. Without
    that reweighting the pool average would mix intervals the matched pairs never spanned.

    Intervals are the nominal visit spacing encoded in the stage label (02_00_visit is
    the two-year visit), not per-participant elapsed days, which the unit table does not
    carry. `interval_years` is reported so the figure can state it rather than imply it.
    """
    if pairs.empty or deltas.empty:
        return pd.DataFrame()
    window_weight = (
        pairs.groupby(["pre_stage", "post_stage"]).size().rename("window_weight")
    )
    window_weight = window_weight / window_weight.sum()
    controls = set(units.loc[units["treated"].eq(0), "participant_id"])
    pool = deltas[deltas["participant_id"].isin(controls)].merge(
        window_weight, left_on=["pre_stage", "post_stage"], right_index=True, how="inner"
    )
    if pool.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(SEED + 2)
    records = []
    for measurement, group in pool.groupby("measurement"):
        # Every participant in a window carries that window's weight, so the estimator
        # is a weighted sum of per-window means. Resampling participants within each
        # window and recombining gives the same interval as resampling the pooled
        # sample, at a fraction of the memory.
        windows, means, weights = [], [], []
        for (pre, post), block in group.groupby(["pre_stage", "post_stage"]):
            values = (
                block.groupby("participant_id")["delta"].mean().to_numpy(float)
            )
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            windows.append((values, STAGE_YEAR[post] - STAGE_YEAR[pre]))
            means.append(values.mean())
            weights.append(float(block["window_weight"].iloc[0]))
        if not windows:
            continue
        n_participants = int(group["participant_id"].nunique())
        if n_participants < MIN_N:
            continue
        weights = np.array(weights) / np.sum(weights)
        drift = float(np.dot(weights, means))
        bootstrap = np.zeros(N_BOOT)
        for weight, (values, _) in zip(weights, windows, strict=True):
            draws = rng.choice(values, size=(N_BOOT, len(values)), replace=True)
            bootstrap += weight * draws.mean(axis=1)
        years = float(np.dot(weights, [span for _, span in windows]))
        records.append(
            {
                "modality": modality,
                "measurement": measurement,
                "n_participants": n_participants,
                "interval_years": years,
                "drift": drift,
                "drift_ci_low": float(np.quantile(bootstrap, 0.025)),
                "drift_ci_high": float(np.quantile(bootstrap, 0.975)),
                "drift_per_year": drift / years if years else np.nan,
            }
        )
    return pd.DataFrame(records)


HIERARCHICAL_ALPHA = 0.05


def add_hierarchical_multiplicity(
    results: pd.DataFrame,
    *,
    p_column: str,
    alpha: float = HIERARCHICAL_ALPHA,
) -> pd.DataFrame:
    """Benjamini-Bogomolov selective inference over modality families.

    Each modality is a family. Its Simes p value tests the family's global null; BH across
    the m families with a Simes p selects R of them at ``alpha``. Within each selected family,
    outcomes are discoveries at BH level ``alpha * R / m`` (the within-family q value
    ``fdr_within_modality`` at most that level), which controls the expected average FDR over
    the selected families at ``alpha`` (Benjamini and Bogomolov, JRSS-B 2014).
    """
    if results.empty:
        return results
    result = results.copy()
    gate_p: dict[str, float] = {}
    for modality, group in result.groupby("modality"):
        values = group[p_column].dropna().sort_values().to_numpy(float)
        if len(values):
            ranks = np.arange(1, len(values) + 1)
            gate_p[modality] = float(np.minimum(1, np.min(len(values) * values / ranks)))
        else:
            gate_p[modality] = np.nan
    valid_modalities = [key for key, value in gate_p.items() if np.isfinite(value)]
    gate_fdr = dict.fromkeys(gate_p, np.nan)
    if valid_modalities:
        adjusted = bh_fdr(np.array([gate_p[key] for key in valid_modalities]))
        gate_fdr.update(dict(zip(valid_modalities, adjusted, strict=True)))
    families_tested = len(valid_modalities)
    selected = {key for key in valid_modalities if gate_fdr[key] <= alpha}
    within_family_level = (
        alpha * len(selected) / families_tested if families_tested else np.nan
    )
    result["modality_gate_p"] = result["modality"].map(gate_p)
    result["modality_gate_fdr"] = result["modality"].map(gate_fdr)
    result["families_tested"] = families_tested
    result["families_selected"] = len(selected)
    result["within_family_level"] = within_family_level
    result["hierarchical_significant"] = (
        result["modality"].isin(selected)
        & result["fdr_within_modality"].le(within_family_level)
    )
    return result


def check_hierarchical_multiplicity() -> None:
    """Two of four families selected: within them, BH runs at 0.05 * 2 / 4 = 0.025."""
    frame = pd.DataFrame({
        "modality": ["a", "a", "b", "b", "c", "d"],
        "p": [0.001, 0.03, 0.002, 0.02, 0.6, 0.9],
    })
    frame["fdr_within_modality"] = frame.groupby("modality").p.transform(
        lambda p: bh_fdr(p.to_numpy(float)))
    out = add_hierarchical_multiplicity(frame, p_column="p")
    assert out.families_tested.iloc[0] == 4 and out.families_selected.iloc[0] == 2
    assert np.isclose(out.within_family_level.iloc[0], 0.025)
    assert out.hierarchical_significant.tolist() == [True, False, True, True, False, False]


def weighted_effect(
    pairs: pd.DataFrame,
    deltas: pd.DataFrame,
    *,
    design: str,
    modality: str,
) -> pd.DataFrame:
    links = pair_effects(pairs, deltas)
    records = []
    for measurement, group in links.groupby("measurement"):
        treated = (
            group[["treated_id", "treated_delta"]]
            .drop_duplicates("treated_id")
            .rename(columns={"treated_id": "participant_id", "treated_delta": "outcome"})
        )
        treated["treated"] = 1.0
        treated["weight"] = 1.0
        group = group.copy()
        group["link_weight"] = group.get("match_weight", 1.0)
        controls = (
            group.groupby("control_id")
            .apply(
                lambda x: pd.Series(
                    {
                        "outcome": np.average(x["control_delta"], weights=x["link_weight"]),
                        "weight": x["link_weight"].sum(),
                    }
                )
            )
            .reset_index()
            .rename(columns={"control_id": "participant_id"})
        )
        controls["treated"] = 0.0
        sample = pd.concat([treated, controls], ignore_index=True).dropna()
        if treated.shape[0] < MIN_N or controls.shape[0] < MIN_N:
            continue
        design_matrix = np.column_stack([np.ones(len(sample)), sample["treated"]])
        beta, standard_error, p_value = fit_hc3(
            sample["outcome"], design_matrix, sample["weight"]
        )
        estimate = float(beta[1])
        se = float(standard_error[1])
        records.append(
            {
                "design": design,
                "modality": modality,
                "measurement": measurement,
                "n_treated": treated.shape[0],
                "n_controls": controls.shape[0],
                "effect": estimate,
                "ci_low": estimate - 1.96 * se,
                "ci_high": estimate + 1.96 * se,
                "p": float(p_value[1]),
            }
        )
    result = pd.DataFrame(records)
    if not result.empty:
        result["fdr_within_modality"] = bh_fdr(result["p"].to_numpy())
    return result



def balance_table(units: pd.DataFrame, pairs: pd.DataFrame, modality: str) -> pd.DataFrame:
    records = []
    for covariate in MATCH_COVARIATES:
        before_t = units.loc[units["treated"].eq(1), covariate]
        before_c = units.loc[units["treated"].eq(0), covariate]
        after_t = pairs[f"treated_{covariate}"]
        after_c = pairs[f"control_{covariate}"]

        def smd(a: pd.Series, b: pd.Series) -> float:
            denominator = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            return float((a.mean() - b.mean()) / denominator) if denominator > 0 else 0.0

        records.append(
            {
                "modality": modality,
                "covariate": covariate,
                "smd_before": smd(before_t, before_c),
                "smd_after": smd(after_t, after_c),
                # Arm-level summaries so the paper can carry a baseline
                # characteristics table, not just standardized differences.
                "n_before_treated": int(before_t.notna().sum()),
                "n_before_control": int(before_c.notna().sum()),
                "before_treated_mean": float(before_t.mean()),
                "before_treated_sd": float(before_t.std(ddof=1)),
                "before_control_mean": float(before_c.mean()),
                "before_control_sd": float(before_c.std(ddof=1)),
                "n_after_treated": int(after_t.notna().sum()),
                "n_after_control": int(after_c.notna().sum()),
                "after_treated_mean": float(after_t.mean()),
                "after_treated_sd": float(after_t.std(ddof=1)),
                "after_control_mean": float(after_c.mean()),
                "after_control_sd": float(after_c.std(ddof=1)),
            }
        )
    return pd.DataFrame(records)



def contrast_model(
    pair_rows: pd.DataFrame,
    measurement_a: str,
    measurement_b: str,
    label: str,
) -> dict:
    a = pair_rows[pair_rows["measurement"].eq(measurement_a)][["treated_id", "did"]].rename(
        columns={"did": "a"}
    )
    b = pair_rows[pair_rows["measurement"].eq(measurement_b)][["treated_id", "did"]].rename(
        columns={"did": "b"}
    )
    merged = a.merge(b, on="treated_id", how="inner").dropna()
    difference = merged["a"] - merged["b"]
    if len(difference) < MIN_N:
        return {"contrast": label, "n": len(difference)}
    se = difference.std(ddof=1) / np.sqrt(len(difference))
    tcrit = stats.t.ppf(0.975, len(difference) - 1)
    return {
        "contrast": label,
        "n": len(difference),
        "effect_a": merged["a"].mean(),
        "effect_b": merged["b"].mean(),
        "difference": difference.mean(),
        "ci_low": difference.mean() - tcrit * se,
        "ci_high": difference.mean() + tcrit * se,
        "p": stats.ttest_1samp(difference, 0).pvalue,
    }


def attenuation_model(
    outcome_pairs: pd.DataFrame,
    covariate_pairs: pd.DataFrame,
    outcome: str,
    covariate: str,
    label: str,
) -> dict:
    y = outcome_pairs[outcome_pairs["measurement"].eq(outcome)][
        ["treated_id", "did"]
    ].rename(columns={"did": "outcome_did"})
    x = covariate_pairs[covariate_pairs["measurement"].eq(covariate)][
        ["treated_id", "did"]
    ].rename(columns={"did": "covariate_did"})
    merged = y.merge(x, on="treated_id", how="inner").dropna()
    if len(merged) < 12 or merged["covariate_did"].std(ddof=1) == 0:
        return {"model": label, "n": len(merged)}
    design_matrix = np.column_stack([np.ones(len(merged)), merged["covariate_did"]])
    beta, standard_error, p_value = fit_hc3(merged["outcome_did"], design_matrix)
    intercept = float(beta[0])
    unadjusted = float(merged["outcome_did"].mean())
    return {
        "model": label,
        "n": len(merged),
        "unadjusted_pair_did": unadjusted,
        "covariate_adjusted_intercept": intercept,
        "intercept_ci_low": intercept - 1.96 * float(standard_error[0]),
        "intercept_ci_high": intercept + 1.96 * float(standard_error[0]),
        "intercept_p": float(p_value[0]),
        "covariate_slope": float(beta[1]),
        "covariate_slope_p": float(p_value[1]),
        "descriptive_change_after_adjustment": intercept - unadjusted,
    }
