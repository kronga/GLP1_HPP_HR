"""Imaging outcome panels: liver and carotid ultrasound, and retinal fundus.

Each panel has the long schema of the other modalities (participant_id, research_stage,
measurement, value), and each modality is dated by its own scan date, not the visit calendar.
Ultrasound is not in the phenotype snapshot; it is read from the ultrasound table in
HPP_DATA_DIR, as DXA is. Fundus is read from the snapshot.

Choices, all made on the raw tables before any outcome was estimated:
- Liver stiffness: shear-wave Q-box medians (kPa), a box kept only at stability index >= 90
  (the SuperSonic recommendation), the endpoint the median of >= 3 kept boxes.
- Carotid IMT: the four `intima_media_th_mm_*` measurements (median 0.58 mm), bounded to
  0.3-2.0 mm. The `imt_tool_mm_*` columns are not IMT (values ~5.3 mm) and are unused.
- Fundus: AutoMorph vessel metrics from images graded good or usable (prediction 0 or 1),
  averaged over eyes and fields per visit. Cup and disc sizes are unusable (the -1 sentinel
  fills most rows) and are not endpoints.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hpp_hr import inputs

MIN_QBOX_STABILITY = 90.0
MIN_VALID_QBOXES = 3
IMT_BOUNDS_MM = (0.3, 2.0)
FUNDUS_USABLE_GRADES = (0.0, 1.0)

ATTENUATION_COLUMNS = [f"att_plus_ssp_plus_db_cm_mhz_{box}_att_plus" for box in range(1, 6)]
SPEED_OF_SOUND_COLUMNS = [f"att_plus_ssp_plus_m_s_{box}_ssp_plus" for box in range(1, 6)]
QBOX_STIFFNESS_COLUMNS = [f"q_box_kpa_{box}_median_elasticity" for box in range(1, 6)]
QBOX_STABILITY_COLUMNS = [f"q_box_{box}_stability_index" for box in range(1, 6)]
IMT_COLUMNS = [f"intima_media_th_mm_{site}_intima_media_thickness" for site in range(1, 5)]
FUNDUS_MEASUREMENTS = [
    "automorph_fractal_dimension",
    "automorph_vessel_density",
    "automorph_artery_fractal_dimension",
    "automorph_vein_fractal_dimension",
    "automorph_distance_tortuosity",
]
FUNDUS_QUALITY = "automorph_image_quality_prediction"

IMAGING_MODALITIES = ("liver_ultrasound", "carotid_ultrasound", "fundus")


# --------------------------------------------------------------------------- pure QC helpers

def stiffness_from_qboxes(stiffness: pd.DataFrame, stability: pd.DataFrame) -> pd.Series:
    """Median kPa over the Q-boxes with stability >= 90; NaN when fewer than 3 boxes qualify."""
    kept = stiffness.where(stability.to_numpy() >= MIN_QBOX_STABILITY)
    enough = kept.notna().sum(axis=1) >= MIN_VALID_QBOXES
    return kept.median(axis=1).where(enough)


def bounded_mean(values: pd.DataFrame, low: float, high: float) -> pd.Series:
    """Row mean over the values inside [low, high]."""
    return values.where(values.ge(low) & values.le(high)).mean(axis=1)


def fundus_quality_mask(grade: pd.Series) -> pd.Series:
    """True for images graded good or usable; an image with no grade is not usable."""
    return grade.isin(FUNDUS_USABLE_GRADES)


def check_helpers() -> None:
    stiffness = pd.DataFrame([[5.0, 6.0, 7.0, 50.0, 4.0], [5.0, 6.0, 7.0, 8.0, 9.0]])
    stability = pd.DataFrame([[95, 95, 95, 40, 95], [95, 95, 50, 50, 50]])
    result = stiffness_from_qboxes(stiffness, stability)
    assert result.iloc[0] == 5.5 and np.isnan(result.iloc[1]), result
    imt = bounded_mean(pd.DataFrame([[0.5, 0.7, 5.3], [0.1, np.nan, 3.0]]), *IMT_BOUNDS_MM)
    assert np.isclose(imt.iloc[0], 0.6) and np.isnan(imt.iloc[1]), imt
    mask = fundus_quality_mask(pd.Series([0.0, 1.0, 2.0, np.nan]))
    assert mask.tolist() == [True, True, False, False], mask


# --------------------------------------------------------------------------- sources

def _numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame[columns].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)


def _keyed(core, participant, stage, date) -> pd.DataFrame:
    """participant_id / research_stage / date in the spelling every other panel uses."""
    return pd.DataFrame({
        "participant_id": core.normalize_reg(pd.Series(np.asarray(participant))).to_numpy(),
        "research_stage": pd.Series(np.asarray(stage)).replace(core.STAGE_NORMALIZE).to_numpy(),
        "date": pd.to_datetime(np.asarray(date), utc=True, errors="coerce"),
    })


def ultrasound_frame(core) -> pd.DataFrame:
    data = inputs.table("ultrasound")
    keys = _keyed(core, data.df.index.get_level_values("RegistrationCode"),
                  data.df_metadata["research_stage"].astype(str),
                  data.df.index.get_level_values("Date"))
    measures = pd.DataFrame({
        "liver_attenuation": _numeric(data.df, ATTENUATION_COLUMNS).mean(axis=1),
        "liver_speed_of_sound": _numeric(data.df, SPEED_OF_SOUND_COLUMNS).mean(axis=1),
        "liver_stiffness_kpa": stiffness_from_qboxes(
            _numeric(data.df, QBOX_STIFFNESS_COLUMNS), _numeric(data.df, QBOX_STABILITY_COLUMNS)),
        "carotid_imt": bounded_mean(_numeric(data.df, IMT_COLUMNS), *IMT_BOUNDS_MM),
    })
    return pd.concat([keys, measures], axis=1)


def fundus_frame(core) -> pd.DataFrame:
    frame, metadata = core.read_snapshot(
        "fundus", "fundus", [FUNDUS_QUALITY] + FUNDUS_MEASUREMENTS)
    keys = _keyed(core, frame.index.get_level_values("RegistrationCode"),
                  metadata["research_stage"].astype(str), frame.index.get_level_values("date"))
    measures = _numeric(frame, FUNDUS_MEASUREMENTS)
    usable = fundus_quality_mask(_numeric(frame, [FUNDUS_QUALITY])[FUNDUS_QUALITY])
    return pd.concat([keys, measures], axis=1)[usable.to_numpy()]


MODALITY_SOURCES = {
    "liver_ultrasound": (ultrasound_frame,
                         ["liver_attenuation", "liver_speed_of_sound", "liver_stiffness_kpa"]),
    "carotid_ultrasound": (ultrasound_frame, ["carotid_imt"]),
    "fundus": (fundus_frame, FUNDUS_MEASUREMENTS),
}


def _measured(core, modality: str) -> pd.DataFrame:
    """The modality's rows at supported stages that carry at least one of its endpoints."""
    source, measurements = MODALITY_SOURCES[modality]
    frame = source(core)
    frame = frame[frame.research_stage.isin(core.SUPPORTED_STAGES)]
    return frame.dropna(subset=measurements, how="all")[
        ["participant_id", "research_stage", "date"] + measurements]


# --------------------------------------------------------------------------- public API

def panel(core, modality: str) -> pd.DataFrame:
    measurements = MODALITY_SOURCES[modality][1]
    return core._to_long(_measured(core, modality), measurements)


def measurement_dates(core, modality: str) -> pd.Series:
    """Earliest scan date per (participant_id, stage), from the scans that carry an endpoint."""
    frame = _measured(core, modality).dropna(subset=["date"])
    return frame.rename(columns={"research_stage": "stage"}).groupby(
        ["participant_id", "stage"]).date.min()
