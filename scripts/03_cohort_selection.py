"""Cohort selection for the sleep analysis: the initiator funnel, the control funnel, and
initiators with versus without paired sleep studies.

The primary semaglutide sleep match is rebuilt with ``hpp_hr.pipeline`` and each step of the
exposure funnel is recounted with the rules of ``cohort_builder.build_exposure``. Writes
initiator and control funnels, sleep-pairing losses by reason, and baseline characteristics
of paired versus unpaired initiators (aggregate only) to OUTPUT_DIR/cohort_selection/.

    python scripts/03_cohort_selection.py
"""

from __future__ import annotations

from hpp_hr import paths
import importlib.util
import logging
import sys
from pathlib import Path


import numpy as np
import pandas as pd


OUT = paths.OUTPUTS / "cohort_selection"

# Pairing-audit outcome -> wording in the paper, in the order the audit tests them.
PAIRING_LOSSES = {
    "no usable sleep visit": "no usable sleep study at any visit",
    "no visit before the start date": "no sleep study before the start",
    "no visit after the start date": "no sleep study after the start",
    "post visit under 3 months": "follow-up sleep study <3 months after the start",
}
CONTINUOUS = {"age": "Age, years", "bmi": "Body-mass index, kg/m²",
              "waist_circumference": "Waist circumference, cm",
              "start_year": "Year of recorded start"}
BINARY = {"gender": "Female sex", "diabetic": "Diabetes", "smoking": "Current smoking",
          "on_antihypertensive": "Antihypertensive therapy",
          "on_lipid_lowering": "Lipid-lowering therapy"}
REQUIRED = ["age", "gender", "bmi"]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def initiator_funnel(pipe, sleep: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each step of the semaglutide exposure funnel, recounted with build_exposure's rules."""
    cohort_builder = pipe.cohort_builder
    reports = cohort_builder.load_all_glp_reports()
    reports["participant_id"] = cohort_builder.as_registration_code(reports.participant).to_numpy()
    name = reports.medication.astype(str)
    is_semaglutide = name.str.contains(cohort_builder.AGENTS["semaglutide"], case=False, regex=True)
    is_other = pd.Series(False, index=reports.index)
    for agent, pattern in cohort_builder.AGENTS.items():
        if agent != "semaglutide":
            is_other |= name.str.contains(pattern, case=False, regex=True)

    any_semaglutide = set(reports.loc[is_semaglutide, "participant_id"])
    single_agent = any_semaglutide - set(reports.loc[is_other, "participant_id"])
    starts = reports[is_semaglutide & reports.participant_id.isin(single_agent)]
    if "Start" in starts.columns:
        starts = starts[starts.Start.fillna(True).astype(bool)]
    floor = cohort_builder.AGENT_PLAUSIBILITY_FLOORS["semaglutide"]
    dated = starts[starts.report_date.notna() & starts.report_date.ge(floor)]
    initiators = set(dated.participant_id)

    expected = set(pipe.exposure("semaglutide").participant_id)
    if initiators != expected:
        raise AssertionError(f"recounted initiators ({len(initiators)}) differ from the matched-cohort run "
                             f"({len(expected)})")
    audit = sleep["audit"]
    if len(audit) != len(expected):
        raise AssertionError("the pairing audit does not cover every initiator")
    paired = int(audit.outcome.eq("paired").sum())
    if paired != len(sleep["windows"]):
        raise AssertionError("pairing audit and sleep windows disagree")

    rows = [
        {"step": "any_semaglutide", "label": "participants with any semaglutide record",
         "n": len(any_semaglutide)},
        {"step": "single_agent", "label": "with no record of another GLP-1 receptor agonist",
         "n": len(single_agent), "removed_reason": "record of another GLP-1 receptor agonist"},
        {"step": "initiators", "label": "with a plausible recorded start date",
         "n": len(initiators), "removed_reason": "no start date, or one before 2018"},
        {"step": "sleep_paired",
         "label": "with a sleep study before and ≥3 months after the start",
         "n": paired, "removed_reason": "no paired sleep studies"},
    ]
    funnel = pd.DataFrame(rows)
    funnel["removed"] = (funnel.n.shift(1) - funnel.n).astype("Int64")

    losses = audit.loc[audit.outcome.ne("paired"), "outcome"].value_counts()
    unknown = set(losses.index) - set(PAIRING_LOSSES)
    if unknown:
        raise AssertionError(f"unexpected pairing-audit outcomes: {sorted(unknown)}")
    pairing_losses = pd.DataFrame([
        {"audit_outcome": outcome, "reason": label, "n": int(losses.get(outcome, 0))}
        for outcome, label in PAIRING_LOSSES.items()
    ])
    if pairing_losses.n.sum() != len(initiators) - paired:
        raise AssertionError("pairing losses do not add up")
    return funnel, pairing_losses


def control_funnel(pipe, visit_participants: set[str], sleep: dict) -> pd.DataFrame:
    first_use = pipe.glp_first
    always_excluded = set(first_use.index[first_use.isna()])
    later_users = set(first_use.index[first_use.notna()])
    candidates = visit_participants - always_excluded
    units = sleep["units"]
    controls = units[units.treated.eq(0)]
    exposed = pipe.exposed_windows("sleep")
    if any((row.participant_id, row.post_stage) in exposed for row in controls.itertuples()):
        raise AssertionError("a control window ends after the participant's GLP-1 use began")
    pool = set(controls.participant_id)
    if not pool <= candidates:
        raise AssertionError("the control pool holds an undated GLP-1 reporter")
    matched = set(sleep["pairs"].control_id)
    funnel = pd.DataFrame([
        {"step": "visit", "label": "HPP participants with a dated study visit",
         "n": len(visit_participants)},
        {"step": "glp1_placeable", "label": "never a GLP-1 user, or a user whose first report is dated",
         "n": len(candidates), "removed_reason": "undated GLP-1 record"},
        {"step": "sleep_pool",
         "label": "with sleep studies at both visits of an initiator's visit pair, GLP-1 free "
                  "through the follow-up visit, and complete matching covariates",
         "n": len(pool),
         "removed_reason": "no GLP-1-free sleep studies at an initiator's visit pair, "
                           "or incomplete covariates"},
        {"step": "matched", "label": "matched controls", "n": len(matched),
         "removed_reason": "not selected by the match"},
        {"step": "matched_later_users", "label": "of which later started a GLP-1 (after follow-up)",
         "n": len(matched & later_users)},
    ])
    funnel["removed"] = (funnel.n.shift(1) - funnel.n).astype("Int64")
    funnel.loc[funnel.step.eq("matched_later_users"), "removed"] = pd.NA
    return funnel


def baseline_characteristics(pipe, sleep: dict) -> pd.DataFrame:
    """Initiators with vs without paired sleep studies, at the last pre-start visit."""
    exposure = pipe.exposure("semaglutide")[["participant_id", "start_date"]]
    covariates = pipe.covariates.dropna(subset=REQUIRED)
    dates = pipe.canonical_dates.rename("visit_date").reset_index()
    dates.columns = ["participant_id", "research_stage", "visit_date"]
    visits = covariates.merge(dates, on=["participant_id", "research_stage"], how="inner")
    visits = visits.merge(exposure, on="participant_id", how="inner")
    baseline = (visits[visits.visit_date < visits.start_date]
                .sort_values("visit_date").groupby("participant_id").tail(1))
    baseline = exposure.merge(baseline.drop(columns="start_date"), on="participant_id",
                              how="left")
    baseline["start_year"] = baseline.start_date.dt.year + baseline.start_date.dt.dayofyear / 366
    baseline["paired"] = baseline.participant_id.isin(set(sleep["windows"].RegistrationCode))

    records = [{"characteristic": "Initiators", "paired_value": int(baseline.paired.sum()),
                "unpaired_value": int((~baseline.paired).sum()), "smd": np.nan}]
    measured = baseline.dropna(subset=REQUIRED)
    groups = {True: measured[measured.paired], False: measured[~measured.paired]}
    records.append({"characteristic": "With covariates measured before the start",
                    "paired_value": len(groups[True]), "unpaired_value": len(groups[False]),
                    "smd": np.nan})
    for column, label in CONTINUOUS.items():
        a, b = groups[True][column].dropna(), groups[False][column].dropna()
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        records.append({"characteristic": label, "kind": "continuous",
                        "paired_mean": a.mean(), "paired_sd": a.std(ddof=1),
                        "unpaired_mean": b.mean(), "unpaired_sd": b.std(ddof=1),
                        "smd": (a.mean() - b.mean()) / pooled})
    for column, label in BINARY.items():
        a, b = groups[True][column].fillna(0).eq(1), groups[False][column].fillna(0).eq(1)
        pa, pb = a.mean(), b.mean()
        spread = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2)
        records.append({"characteristic": label, "kind": "binary",
                        "paired_n": int(a.sum()), "paired_pct": 100 * pa,
                        "unpaired_n": int(b.sum()), "unpaired_pct": 100 * pb,
                        "smd": (pa - pb) / spread if spread > 0 else 0.0})
    return pd.DataFrame(records)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = load_module("selection_pipeline", paths.PACKAGE / "pipeline.py")
    pipe = pipeline.Pipeline()
    sleep = pipe.rebuild("sleep", "semaglutide", pipeline.FINAL_RUN)
    visit_participants = set(pipe.canonical_dates.index.get_level_values(0))

    funnel, pairing_losses = initiator_funnel(pipe, sleep)
    controls = control_funnel(pipe, visit_participants, sleep)
    characteristics = baseline_characteristics(pipe, sleep)
    if int(controls.set_index("step").n["matched"]) != len(sleep["pairs"]):
        raise AssertionError("matched controls differ from matched pairs")

    funnel.to_csv(OUT / "initiator_funnel.csv", index=False)
    pairing_losses.to_csv(OUT / "sleep_pairing_losses.csv", index=False)
    controls.to_csv(OUT / "control_funnel.csv", index=False)
    characteristics.to_csv(OUT / "paired_vs_unpaired_initiators.csv", index=False)
    for frame in (funnel, pairing_losses, controls):
        logging.info("\n%s", frame.to_string(index=False))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
