"""Per-second sleep traces for the descriptive panels of Figure 2 and Supplementary Figure
S2, on the primary semaglutide sleep match (the same pairs as the estimates). Computes one exemplar initiator's representative
night before and after initiation (hypnogram and heart rate), mean heart rate locked to REM
onset (REM bouts of at least 3 minutes, 5-second bins), and whole-REM-episode profiles
stretched to a common length; for both arms, both visits and the change between visits.
The exemplar is chosen without regard to the sign of any outcome: among initiators at least
six months on drug and inside the arm's 10th-90th percentile of BMI and waist, the one whose
sleep heart-rate change is closest to the initiator arm's mean change; for each visit, the
night whose mean sleep heart rate is closest to the visit's mean over nights.
Writes curve CSVs (aggregate), an exemplar night without identifier and a manifest to
OUTPUT_DIR/unified_cohort/sleep_traces/. No estimate is computed here.

    python scripts/10_sleep_traces.py
"""

from __future__ import annotations

from hpp_hr import paths
import importlib.util
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

OUT = paths.OUTPUTS / "unified_cohort/sleep_traces"
WAKE_CODE = 11
STAGE_NAMES = {11: "wake", 12: "rem", 13: "light", 15: "deep"}
EXEMPLAR_MIN_MONTHS = 6.0
EXEMPLAR_BIN_SECONDS = 30
SLEEP_HR = "heart_rate_mean_during_sleep"
# Whole-episode profile: each REM episode stretched onto EPISODE_BINS equal parts of its own
# duration, with FLANK_SECONDS of the recording before and after it in FLANK_BIN_SECONDS bins.
EPISODE_BINS = 20
FLANK_SECONDS, FLANK_BIN_SECONDS = 300, 30
FLANK_BINS = FLANK_SECONDS // FLANK_BIN_SECONDS


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def visit_uuids(pipe, pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per matched participant and visit, with the raw-channel uuid when available."""
    link = pipe.sleep_visits.load_sleep_visits()
    link["participant_id"] = pipe.cohort_builder.as_registration_code(
        link.participant, pipe.core).to_numpy()
    link["research_stage"] = link.research_stage.map(pipe.cohort_builder.canonical_stage)
    uuid_of = link.drop_duplicates(["participant_id", "research_stage"]).set_index(
        ["participant_id", "research_stage"]).uuid
    rows = []
    for pair in pairs.itertuples(index=False):
        for participant, arm in ((pair.treated_id, "initiator"), (pair.control_id, "control")):
            for visit, stage in (("before", pair.pre_stage), ("after", pair.post_stage)):
                rows.append({"pair": pair.treated_id, "participant": participant, "arm": arm,
                             "visit": visit, "uuid": uuid_of.get((participant, stage))})
    return pd.DataFrame(rows)


def participant_curves(extract, sleep_timeseries, visits: pd.DataFrame) -> dict:
    """REM-locked 5-second heart-rate curve per (participant, visit), where recordings allow."""
    curves = {}
    for row in visits.dropna(subset=["uuid"]).itertuples(index=False):
        result = extract.visit_rem_locked(sleep_timeseries, row.uuid)
        if result is not None:
            curves[(row.participant, row.visit)] = result[0]
    return curves


def flank(heart_rate: np.ndarray, start: int) -> np.ndarray:
    """FLANK_BINS bin means of the FLANK_SECONDS from ``start``; NaN beyond the recording."""
    index = np.arange(start, start + FLANK_SECONDS)
    keep = (index >= 0) & (index < len(heart_rate))
    window = np.full(FLANK_SECONDS, np.nan)
    window[keep] = heart_rate[index[keep]]
    return np.nanmean(window.reshape(FLANK_BINS, FLANK_BIN_SECONDS), axis=1)


def episode_profile(heart_rate: np.ndarray, start: int, end: int) -> np.ndarray:
    """One REM episode: the flank before, the episode in EPISODE_BINS equal parts, the flank
    after. Stretching to a common length lets every episode contribute to every bin, so late
    bins neither mix in the sleep after short episodes nor come only from long ones."""
    episode = [np.nanmean(part) for part in np.array_split(heart_rate[start:end], EPISODE_BINS)]
    return np.concatenate([flank(heart_rate, start - FLANK_SECONDS), episode,
                           flank(heart_rate, end)])


def visit_episode_profile(extract, sleep_timeseries, uuid: str) -> np.ndarray | None:
    """Mean profile over a visit's REM episodes of at least the REM-lock bout floor."""
    profiles = [episode_profile(heart_rate, start, end)
                for stage, heart_rate in extract.visit_nights(sleep_timeseries, uuid)
                for start, end in extract.bout_bounds(stage == extract.REM_CODE)
                if end - start >= extract.MIN_BOUT_SECONDS]
    return np.nanmean(np.vstack(profiles), axis=0) if profiles else None


def participant_episode_profiles(extract, sleep_timeseries, visits: pd.DataFrame) -> dict:
    profiles = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # empty bins of all-NaN heart rate
        for row in visits.dropna(subset=["uuid"]).itertuples(index=False):
            profile = visit_episode_profile(extract, sleep_timeseries, row.uuid)
            if profile is not None:
                profiles[(row.participant, row.visit)] = profile
    return profiles


def episode_axis() -> pd.DataFrame:
    """Plot position of each profile bin: before onset -1..0, the episode 0..2 (twice the
    flank's width), after the end 2..3; ``position`` in minutes or % of the episode."""
    flank_centres = (np.arange(FLANK_BINS) + 0.5) / FLANK_BINS
    episode_centres = (np.arange(EPISODE_BINS) + 0.5) / EPISODE_BINS
    minutes = FLANK_SECONDS / 60
    return pd.DataFrame({
        "segment": ["before"] * FLANK_BINS + ["rem"] * EPISODE_BINS + ["after"] * FLANK_BINS,
        "x": np.concatenate([flank_centres - 1, 2 * episode_centres, 2 + flank_centres]),
        "position": np.concatenate([(flank_centres - 1) * minutes, 100 * episode_centres,
                                    flank_centres * minutes])})


def episode_curves(profiles: dict, kept: pd.DataFrame) -> pd.DataFrame:
    axis = episode_axis()
    records = []
    for (arm, visit), group in kept.groupby(["arm", "visit"]):
        mean, sem = mean_and_sem(np.vstack([profiles[(p, visit)] for p in group.participant]))
        records.append(axis.assign(arm=arm, visit=visit, mean=mean, sem=sem,
                                   n_participants=len(group)))
    return pd.concat(records, ignore_index=True)


def episode_change_curves(profiles: dict, kept: pd.DataFrame) -> pd.DataFrame:
    """Per arm: each participant's after-minus-before profile, less its own pre-onset mean,
    as for the REM-onset change curves."""
    axis = episode_axis()
    before_onset = axis.segment.eq("before").to_numpy()
    records = []
    for arm, group in kept.groupby("arm"):
        changes = []
        for participant in group.participant.unique():
            change = profiles[(participant, "after")] - profiles[(participant, "before")]
            changes.append(change - np.nanmean(change[before_onset]))
        mean, sem = mean_and_sem(np.vstack(changes))
        records.append(axis.assign(arm=arm, mean=mean, sem=sem, n_participants=len(changes)))
    return pd.concat(records, ignore_index=True)


def complete_pair_visits(curves: dict, visits: pd.DataFrame) -> pd.DataFrame:
    """Visits of the pairs whose two participants have curves at both visits."""
    complete = [pair for pair, group in visits.groupby("pair")
                if all((r.participant, r.visit) in curves for r in group.itertuples())]
    return visits[visits.pair.isin(complete)]


def binned_offsets(extract) -> np.ndarray:
    offsets = np.arange(extract.LOCK_PRE, extract.LOCK_POST + 1)
    usable = (len(offsets) // extract.BIN_SECONDS) * extract.BIN_SECONDS
    return offsets[:usable].reshape(-1, extract.BIN_SECONDS).mean(axis=1)


def mean_and_sem(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(stack, axis=0)
        sem = np.nanstd(stack, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(stack), axis=0))
    return mean, sem


def remlock_curves(curves: dict, kept: pd.DataFrame, offsets: np.ndarray) -> pd.DataFrame:
    """Mean and SEM over participants per arm and visit."""
    records = []
    for (arm, visit), group in kept.groupby(["arm", "visit"]):
        mean, sem = mean_and_sem(np.vstack([curves[(p, visit)] for p in group.participant]))
        records.append(pd.DataFrame({"arm": arm, "visit": visit, "offset_s": offsets,
                                     "mean": mean, "sem": sem,
                                     "n_participants": len(group)}))
    return pd.concat(records, ignore_index=True)


def remlock_change_curves(curves: dict, kept: pd.DataFrame,
                          offsets: np.ndarray) -> pd.DataFrame:
    """Per arm: each participant's after-minus-before curve, less its own pre-onset mean.

    Subtracting the pre-onset mean removes the whole-night level change, so what remains is
    how the heart-rate response to REM onset changed between visits.
    """
    before_onset = offsets < 0
    records = []
    for arm, group in kept.groupby("arm"):
        changes = []
        for participant in group.participant.unique():
            change = curves[(participant, "after")] - curves[(participant, "before")]
            changes.append(change - np.nanmean(change[before_onset]))
        mean, sem = mean_and_sem(np.vstack(changes))
        records.append(pd.DataFrame({"arm": arm, "offset_s": offsets, "mean": mean,
                                     "sem": sem, "n_participants": len(changes)}))
    return pd.concat(records, ignore_index=True)


def exemplar_candidates(sleep: dict) -> pd.DataFrame:
    """Initiators ranked by how typical their sleep heart-rate change is.

    No condition on the sign of any outcome. Kept: at least six months on drug, and inside
    the initiator arm's 10th-90th percentile of BMI and waist. Ordered by closeness of their
    own sleep heart-rate change to the initiator arm's mean change (over the matched pairs
    with the outcome), so the drawn night is typical rather than extreme.
    """
    rows = sleep["rows"]
    change = rows[rows.measurement.eq(SLEEP_HR)].set_index("treated_id").treated_delta
    months = sleep["windows"].set_index("RegistrationCode").months_on_drug
    units = sleep["units"][sleep["units"].treated.eq(1)].set_index("participant_id")
    frame = pd.DataFrame({"sleep_hr_change": change})
    frame["months"] = months.reindex(frame.index)
    frame = frame.join(units[["bmi", "waist_circumference"]]).dropna()
    arm_mean = change.mean()
    frame["arm_mean_sleep_hr_change"] = arm_mean
    frame["sleep_hr_change_percentile"] = frame.sleep_hr_change.rank(pct=True) * 100
    keep = frame[frame.months >= EXEMPLAR_MIN_MONTHS]
    for column in ("bmi", "waist_circumference"):
        low, high = frame[column].quantile([0.10, 0.90])
        keep = keep[keep[column].between(low, high)]
    return keep.assign(typicality=(keep.sleep_hr_change - arm_mean).abs()).sort_values(
        "typicality")


def night_sleep_heart_rate(extract, stage: np.ndarray, heart_rate: np.ndarray) -> float:
    """One night's mean heart rate while asleep (REM and NREM epochs with usable heart rate);
    a night with less than MIN_STATE_SECONDS of it has none."""
    asleep = np.isin(stage, extract.STATE_CODES["rem"] + extract.STATE_CODES["nrem"])
    usable = asleep & np.isfinite(heart_rate)
    if usable.sum() < extract.MIN_STATE_SECONDS:
        return np.nan
    return float(heart_rate[usable].mean())


def representative_night(extract, sleep_timeseries, uuid: str) -> pd.DataFrame | None:
    """The visit's night whose mean sleep heart rate is closest to the visit's mean over
    nights, from sleep onset, in EXEMPLAR_BIN_SECONDS bins."""
    nights = extract.visit_nights(sleep_timeseries, uuid)
    night_means = np.array([night_sleep_heart_rate(extract, *night) for night in nights])
    if not np.isfinite(night_means).any():
        return None
    distance = np.abs(night_means - np.nanmean(night_means))
    stage, heart_rate = nights[int(np.nanargmin(distance))]
    asleep = np.flatnonzero((stage != WAKE_CODE) & np.isin(stage, list(STAGE_NAMES)))
    if not len(asleep):
        return None
    onset = asleep[0]
    seconds = np.arange(len(stage)) - onset
    frame = pd.DataFrame({"bin": seconds // EXEMPLAR_BIN_SECONDS, "stage": stage,
                          "heart_rate": heart_rate})
    frame = frame[frame.stage.isin(list(STAGE_NAMES))]
    binned = frame.groupby("bin").agg(
        stage=("stage", lambda s: s.mode().iloc[0]), heart_rate=("heart_rate", "mean"))
    return pd.DataFrame({"hours": binned.index * EXEMPLAR_BIN_SECONDS / 3600,
                         "stage": binned.stage.map(STAGE_NAMES).to_numpy(),
                         "heart_rate": binned.heart_rate.to_numpy()})


def exemplar_night(extract, sleep_timeseries, candidates: pd.DataFrame,
                   visits: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """The first candidate whose two visits both have a night with REM."""
    uuid = visits.set_index(["participant", "visit"]).uuid
    for participant, candidate in candidates.iterrows():
        nights = {visit: representative_night(extract, sleep_timeseries, uuid.get((participant, visit)))
                  for visit in ("before", "after")
                  if isinstance(uuid.get((participant, visit)), str)}
        if len(nights) == 2 and all(n is not None and n.stage.eq("rem").any()
                                    for n in nights.values()):
            frame = pd.concat([n.assign(visit=v) for v, n in nights.items()], ignore_index=True)
            return frame[["visit", "hours", "stage", "heart_rate"]], candidate
    raise RuntimeError("no exemplar candidate has REM-scored nights at both visits")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = load_module("traces_pipeline", paths.PACKAGE / "pipeline.py")
    extract = load_module("traces_extract", paths.PACKAGE / "sleep_extract.py")
    sleep_timeseries = extract.load_sleep_timeseries()

    pipe = pipeline.Pipeline()
    sleep = pipe.rebuild("sleep", "semaglutide", pipeline.FINAL_RUN)
    pairs = sleep["pairs"]
    visits = visit_uuids(pipe, pairs)
    logging.info("%d pairs; %d of %d visits have raw channels", len(pairs),
                 visits.uuid.notna().sum(), len(visits))

    curves = participant_curves(extract, sleep_timeseries, visits)
    kept = complete_pair_visits(curves, visits)
    n_curve_pairs = kept.pair.nunique()
    offsets = binned_offsets(extract)
    remlock_curves(curves, kept, offsets).to_csv(OUT / "remlock_curves.csv", index=False)
    remlock_change_curves(curves, kept, offsets).to_csv(OUT / "remlock_change_curves.csv",
                                                        index=False)

    profiles = participant_episode_profiles(extract, sleep_timeseries, visits)
    episode_kept = complete_pair_visits(profiles, visits)
    if set(episode_kept.pair) != set(kept.pair):
        raise AssertionError("whole-episode profiles cover different pairs than the REM lock")
    episode_curves(profiles, episode_kept).to_csv(OUT / "rem_episode_curves.csv", index=False)
    episode_change_curves(profiles, episode_kept).to_csv(
        OUT / "rem_episode_change_curves.csv", index=False)

    night, chosen = exemplar_night(extract, sleep_timeseries, exemplar_candidates(sleep), visits)
    night.to_csv(OUT / "exemplar_night.csv", index=False)

    manifest = {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "script_sha256": pipeline.sha256(Path(__file__)),
        "final_tabular_run": str(pipeline.FINAL_RUN.relative_to(paths.OUTPUTS)),
        "final_tabular_manifest_sha256": pipeline.sha256(pipeline.FINAL_RUN / "run_manifest.json"),
        "sleep_pairs": int(len(pairs)),
        "remlock_pairs": int(n_curve_pairs),
        "remlock_min_bout_seconds": int(extract.MIN_BOUT_SECONDS),
        "episode_bins": EPISODE_BINS, "episode_flank_seconds": FLANK_SECONDS,
        "exemplar_months_on_drug": round(float(chosen.months), 1),
        "exemplar_sleep_hr_change": round(float(chosen.sleep_hr_change), 2),
        "exemplar_sleep_hr_change_percentile": round(float(chosen.sleep_hr_change_percentile)),
        "initiator_mean_sleep_hr_change": round(float(chosen.arm_mean_sleep_hr_change), 2),
        "match_covariates": list(pipe.core.MATCH_COVARIATES),
        "exact_blocks": list(pipe.exact_cols),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT}: {n_curve_pairs} REM-lock pairs of {len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
