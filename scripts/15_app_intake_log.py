"""Post hoc check of the study app's medication intake log against the existing matched pairs.

The visit medication record gives use at follow-up, but some initiators have no record at
that visit. The app log (``app_logs/medication_taking.csv`` of the phenotype snapshot) holds
timestamped intake entries: one drug per row, no dose. Nothing here rematches: the pairs are
rebuilt with ``pipeline.Pipeline`` and checked against the saved runs of
scripts/01_match_cohorts.py.

a. Initiators with a semaglutide entry within 30 days of the follow-up measurement, by what
   the follow-up medication record says (lists it, does not list it, no record).
b. Initiators with a semaglutide entry before the baseline measurement, or before the
   recorded start.
c. Controls with an entry for any GLP-1 drug or tirzepatide up to 90 days after follow-up.
d. The heart-rate DiD in pairs with use at follow-up confirmed by record or log, and after
   removing the pairs flagged in b or c (and, where at least 5 more pairs are affected, those
   whose initiator logged another GLP-1 drug by follow-up).

No entry is never read as discontinuation: most participants log rarely or not at all.
Intervals are the pair bootstrap of the main analysis (2,000 resamples). Counts of 1 to 4 are
written "<5". Reads the per-protocol output of scripts/09_additional_analyses.py as a check.
Writes OUTPUT_DIR/app_intake_log/ (aggregate only): extract.csv, counts.csv, did.csv,
manifest.json.

    python scripts/15_app_intake_log.py
"""

from __future__ import annotations

from hpp_hr import paths

import importlib.util
import json
import logging
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = paths.OUTPUTS / "app_intake_log"
SCRIPTS = paths.PACKAGE.parent / "scripts"
LOG_PATH = paths.SNAPSHOT / "app_logs" / "medication_taking.csv"
FOLLOW_UP_WINDOW = pd.Timedelta(days=30)
CONTROL_GUARD = pd.Timedelta(days=90)
MIN_CELL = 5
MODALITIES = ("blood_pressure", "ecg", "sleep")

PIPE = CREDIBILITY = ADDITIONAL = LOG = RECORDS = None  # set in main() before the workers fork


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def suppress(count: int) -> str:
    return f"<{MIN_CELL}" if 0 < count < MIN_CELL else str(int(count))


# --- the log -------------------------------------------------------------------------------

def load_log(cohort_builder) -> pd.DataFrame:
    """One row per entry: participant, local calendar day, and the drug flags."""
    raw = pd.read_csv(LOG_PATH, usecols=["participant_id", "medication", "taken_at_local"])
    name = raw.medication.astype(str)
    flags = {agent: name.str.contains(pattern, case=False, regex=True)
             for agent, pattern in cohort_builder.AGENTS.items()}
    # The column is the local wall clock, mislabelled "+00:00" (it runs 2-3 h ahead of UTC).
    local = pd.to_datetime(raw.taken_at_local).dt.tz_localize(None)
    return pd.DataFrame({
        "participant_id": cohort_builder.as_registration_code(
            raw.participant_id.astype(str)).to_numpy(),
        "day": local.dt.normalize(),
        "semaglutide": flags["semaglutide"],
        "any_glp1": np.logical_or.reduce(list(flags.values())),
    })


def extract_summary(log: pd.DataFrame) -> pd.DataFrame:
    records = []
    for label, entries in (("all drugs", log), ("semaglutide", log[log.semaglutide]),
                           ("any GLP-1 drug or tirzepatide", log[log.any_glp1])):
        days = entries.groupby("participant_id").day.nunique()
        records.append({
            "entries_for": label, "entries": len(entries), "participants": len(days),
            "first_year": entries.day.dt.year.min(), "last_month": f"{entries.day.max():%Y-%m}",
            "median_logged_days": days.median(), "q1": days.quantile(.25),
            "q3": days.quantile(.75), "participants_4_or_more_days": int(days.ge(4).sum())})
    return pd.DataFrame(records)


def has_entry(entries: pd.DataFrame, people: pd.Series, start=None, end=None) -> np.ndarray:
    """For each person, any entry with start <= day <= end (either bound may be omitted)."""
    people = people.reset_index(drop=True)
    merged = people.rename("participant_id").rename_axis("row").reset_index().merge(
        entries[["participant_id", "day"]], on="participant_id")
    keep = pd.Series(True, index=merged.index)
    if start is not None:
        keep &= merged.day.ge(merged.row.map(start.reset_index(drop=True)))
    if end is not None:
        keep &= merged.day.le(merged.row.map(end.reset_index(drop=True)))
    return people.index.isin(merged.loc[keep, "row"])


def check_has_entry() -> None:
    day = pd.Timestamp("2024-06-15")
    entries = pd.DataFrame({"participant_id": ["a", "b"], "day": [day, day]})
    people, bound = pd.Series(["a", "b", "c"]), pd.Series([day, day + pd.Timedelta(days=1), day])
    assert has_entry(entries, people, start=bound).tolist() == [True, False, False]
    assert has_entry(entries, people, end=bound).tolist() == [True, True, False]


# --- pairs ---------------------------------------------------------------------------------

def visit_days(dates: pd.Series, people: pd.Series, stages: pd.Series) -> pd.Series:
    days = pd.to_datetime(pd.Series([dates.get(key, pd.NaT) for key in zip(people, stages)]),
                          utc=True)
    return days.dt.tz_localize(None).dt.normalize()


def annotate_pairs(outcome: dict, dates: pd.Series) -> pd.DataFrame:
    pairs = outcome["pairs"].reset_index(drop=True)
    starts = outcome["windows"].drop_duplicates("RegistrationCode").set_index(
        "RegistrationCode").start_date
    frame = pairs[["treated_id", "control_id"]].copy()
    frame["start"] = pd.to_datetime(pairs.treated_id.map(starts),
                                    utc=True).dt.tz_localize(None).dt.normalize()
    frame["pre"] = visit_days(dates, pairs.treated_id, pairs.pre_stage)
    frame["post"] = visit_days(dates, pairs.treated_id, pairs.post_stage)
    frame["control_post"] = visit_days(dates, pairs.control_id, pairs.post_stage)
    assert frame.notna().all().all()

    visits = list(zip(pairs.treated_id, pairs.post_stage))
    recorded = set(zip(RECORDS.participant_id, RECORDS.research_stage))
    listing = RECORDS[RECORDS.semaglutide]
    listed = set(zip(listing.participant_id, listing.research_stage))
    frame["record"] = ["lists semaglutide" if v in listed else
                       "does not list it" if v in recorded else "no record" for v in visits]

    one_day = pd.Timedelta(days=1)
    semaglutide, glp1 = LOG[LOG.semaglutide], LOG[LOG.any_glp1]
    other_glp1 = LOG[LOG.any_glp1 & ~LOG.semaglutide]
    window = {"start": frame.post - FOLLOW_UP_WINDOW, "end": frame.post + FOLLOW_UP_WINDOW}
    frame["logged_at_follow_up"] = has_entry(semaglutide, frame.treated_id, **window)
    frame["any_drug_logged_at_follow_up"] = has_entry(LOG, frame.treated_id, **window)
    frame["window_past_extract_end"] = window["end"].gt(LOG.day.max())
    frame["logged_before_baseline"] = has_entry(semaglutide, frame.treated_id,
                                                end=frame.pre - one_day)
    frame["logged_before_start"] = has_entry(semaglutide, frame.treated_id,
                                             end=frame.start - one_day)
    logged_other_glp1 = has_entry(other_glp1, frame.treated_id, end=frame.post)
    frame["control_logged_glp1"] = has_entry(glp1, frame.control_id,
                                             end=frame.control_post + CONTROL_GUARD)
    frame["control_used_log"] = has_entry(LOG, frame.control_id)
    frame["control_guard_past_extract_end"] = (frame.control_post + CONTROL_GUARD).gt(
        LOG.day.max())
    frame["confirmed"] = frame.record.eq("lists semaglutide") | frame.logged_at_follow_up
    frame["flagged"] = (frame.logged_before_baseline | frame.logged_before_start
                        | frame.control_logged_glp1)
    frame["other_glp1_by_follow_up_not_flagged"] = logged_other_glp1 & ~frame.flagged
    return frame


def count_records(modality: str, frame: pd.DataFrame) -> list[dict]:
    """Counts under a-d. A cell under 5 must not follow from the totals either, so visits
    without a semaglutide listing are given only together when one of their two groups is
    small, and b and c only together when either is small."""
    records = []
    listed = frame.record.eq("lists semaglutide")
    groups = {"all": frame, "lists semaglutide": frame[listed],
              "does not list it, or no record": frame[~listed]}
    for column in ("logged_at_follow_up", "any_drug_logged_at_follow_up",
                   "window_past_extract_end"):
        by_record = frame.groupby("record")[column].sum()
        split = {} if by_record.drop("lists semaglutide").between(1, MIN_CELL - 1).any() else {
            name: frame[frame.record.eq(name)] for name in ("does not list it", "no record")}
        shown = groups | split
        if any(0 < subset[column].sum() < MIN_CELL for subset in groups.values()):
            shown = {"all": frame}
        for group, subset in shown.items():
            records.append({"question": "a", "modality": modality, "visit_record": group,
                            "measure": column, "n": suppress(subset[column].sum()),
                            "of": suppress(len(subset))})
    before_start = frame.logged_before_baseline | frame.logged_before_start
    combined_only = any(0 < flag.sum() < MIN_CELL
                        for flag in (before_start, frame.control_logged_glp1))
    for question, columns in {
            "b": ["logged_before_baseline", "logged_before_start",
                  "other_glp1_by_follow_up_not_flagged"],
            "c": ["control_logged_glp1", "control_used_log", "control_guard_past_extract_end"],
            "d": ["confirmed", "flagged"]}.items():
        records += [{"question": question, "modality": modality, "visit_record": "all",
                     "measure": c,
                     "n": ("given only within flagged" if combined_only and c in (
                         "logged_before_baseline", "logged_before_start",
                         "control_logged_glp1")
                         else suppress(frame[c].sum())),
                     "of": suppress(len(frame))}
                    for c in columns]
    return records


def did_records(modality: str, outcome: dict, frame: pd.DataFrame) -> pd.DataFrame:
    measurements = ADDITIONAL.PER_PROTOCOL[modality]
    published = outcome["result"].set_index("measurement").loc[measurements].reset_index()
    subsets = {"listed in visit record": frame.record.eq("lists semaglutide"),
               "confirmed by record or log": frame.confirmed,
               "flagged pairs removed": ~frame.flagged,
               "confirmed and flagged pairs removed": frame.confirmed & ~frame.flagged}
    # Beyond the request: the paper excludes initiators with any other GLP-1 drug on record.
    other_glp1 = frame.other_glp1_by_follow_up_not_flagged
    if other_glp1.sum() >= MIN_CELL:
        subsets["flagged and other-GLP-1 initiators removed"] = ~frame.flagged & ~other_glp1
    frames = [published.assign(pairs="all (published)", initiators_removed="0")]
    rows = outcome["rows"][outcome["rows"].measurement.isin(measurements)]
    for label, keep in subsets.items():
        subset = rows[rows.treated_id.isin(frame.loc[keep, "treated_id"])]
        frames.append(PIPE.core.summarize_primary(subset, modality).assign(
            pairs=label, initiators_removed=suppress((~keep).sum())))
    result = pd.concat(frames, ignore_index=True).assign(modality=modality)
    return result[["modality", "measurement", "pairs", "n_pairs", "initiators_removed", "effect",
                   "ci_low", "ci_high", "treated_delta", "control_delta"]]


def check_against_per_protocol(did: pd.DataFrame) -> None:
    """The visit-record subset must reproduce the published per-protocol estimates."""
    saved = pd.read_csv(paths.OUTPUTS / "additional_analyses/per_protocol_did.csv")
    mine = did[did.pairs.eq("listed in visit record")].merge(
        saved, on=["modality", "measurement"], suffixes=("", "_saved"))
    assert len(mine) == len(saved)
    for column in ("n_pairs", "effect", "ci_low", "ci_high"):
        assert np.allclose(mine[column], mine[f"{column}_saved"], atol=1e-9), column


def analyse(modality: str) -> tuple[list[dict], pd.DataFrame]:
    pipeline = sys.modules["intake_pipeline"]
    run = CREDIBILITY.ECG_RUN if modality == "ecg" else pipeline.FINAL_RUN
    outcome = PIPE.rebuild(modality, "semaglutide", run)
    frame = annotate_pairs(outcome, PIPE.panel(modality)[1])
    return count_records(modality, frame), did_records(modality, outcome, frame)


def main() -> int:
    global PIPE, CREDIBILITY, ADDITIONAL, LOG, RECORDS
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    check_has_entry()
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = load_module("intake_pipeline", paths.PACKAGE / "pipeline.py")
    CREDIBILITY = load_module("intake_credibility", paths.PACKAGE / "credibility.py")
    ADDITIONAL = load_module("intake_additional", SCRIPTS / "09_additional_analyses.py")
    PIPE = pipeline.Pipeline()
    PIPE.exposure("semaglutide")
    LOG = load_log(PIPE.cohort_builder)
    RECORDS = CREDIBILITY.medication_records(PIPE.cohort_builder, PIPE.core)

    with multiprocessing.get_context("fork").Pool(len(MODALITIES)) as pool:
        results = pool.map(analyse, MODALITIES)
    did = pd.concat([r[1] for r in results], ignore_index=True)
    check_against_per_protocol(did)

    extract_summary(LOG).to_csv(OUT / "extract.csv", index=False)
    pd.DataFrame([row for r in results for row in r[0]]).to_csv(OUT / "counts.csv", index=False)
    did.to_csv(OUT / "did.csv", index=False)
    manifest = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "script_sha256": pipeline.sha256(Path(__file__)),
                "log_sha256": pipeline.sha256(LOG_PATH),
                "sleep_run": str(pipeline.FINAL_RUN.relative_to(paths.OUTPUTS)),
                "ecg_run": str(CREDIBILITY.ECG_RUN.relative_to(paths.OUTPUTS))}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
