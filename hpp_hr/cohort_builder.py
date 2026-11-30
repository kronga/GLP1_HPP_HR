"""Matched initiator/control cohorts and before/after estimates for each outcome modality.

Initiators are HPP (Human Phenotype Project) participants with a dated report of the exposure
drug and, for a GLP-1 exposure, no report of another GLP-1 agent. For each initiator the PRE visit is the last measurement strictly before
the start date and the POST visit the first at least FLOOR_MONTHS after it. Each initiator is
matched 1:1 without replacement to a GLP-1-free control window with the same visit pair, sex,
lipid-lowering therapy and diabetes status, within a caliper of 0.2 SD of the propensity-score
logit. The assignment is optimal: it first maximizes the number of matched initiators, then
minimizes the Mahalanobis distance on the matching covariates. A modality passes the design
gate when matching keeps >= 85% of eligible initiators and max |SMD| < 0.10; multiplicity is
corrected hierarchically over passing modalities (Benjamini-Bogomolov;
``core.add_hierarchical_multiplicity``).

Inputs come from the folder in HPP_DATA_DIR (hpp_hr/paths.py, hpp_hr/inputs.py); results go
to OUTPUT_DIR/unified_cohort/runs/. scripts/01_match_cohorts.py runs `main`, for example:

    python scripts/01_match_cohorts.py --exposure semaglutide --modalities paper
    python scripts/01_match_cohorts.py --exposure statin --blocking plus_diabetes_no_lipids --modalities sleep
    python scripts/01_match_cohorts.py --sweep        # sleep at 0/2/3/4/6-month floors
"""

from __future__ import annotations

from hpp_hr import paths
import argparse
import hashlib
import importlib.util
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


import numpy as np
import pandas as pd

OUT = paths.OUTPUTS / "unified_cohort"
from hpp_hr import confounders as glp_confounders  # noqa: E402
from hpp_hr import imaging as imaging_panels  # noqa: E402
from hpp_hr import inputs  # noqa: E402

imaging_panels.check_helpers()
glp_confounders.check_glycaemic_status()
glp_confounders.check_latest_at_or_before()

# Minimum time on drug at the POST visit. It is set from the titration schedule, not chosen
# from the results: by 3 months Ozempic has reached its maintenance dose (0.25 -> 0.5 -> 1.0 mg
# over about 8 weeks), while Wegovy (2.4 mg over 16 weeks) is still titrating.
FLOOR_MONTHS = 3.0
MAIN_STAGES = ("00_00_visit", "02_00_visit", "04_00_visit", "06_00_visit")
# Interim visits also hold measurements, and the date-based rule only asks whether a
# measurement falls before the start date or far enough after it. `--stages all` admits them.
# The visit pair is an exact-blocking key, so more stages means more strata and thinner
# matching.
INTERIM_STAGES = ("01_01_visit", "03_01_visit", "05_01_visit", "00_01_visit",
                  "02_02_visit", "04_01_visit")
STAGE_SETS = {"main": MAIN_STAGES, "all": MAIN_STAGES + INTERIM_STAGES}
SEED = 20260917
CALIPER_SD = 0.2
# Exact-blocking sets. The visit pair fixes the cohort follow-up wave, not calendar time;
# calendar dates anchor each participant's exposure window. Covariates that are not blocked
# enter the propensity model, which balances them without splitting the control pool into
# thin strata. Lipid-lowering therapy is blocked because it starts out balanced, so the
# propensity model has no incentive to keep it balanced.
EXACT_BLOCKS = {
    "relaxed": ["pre_stage", "post_stage", "gender"],
    "plus_lipids": ["pre_stage", "post_stage", "gender", "on_lipid_lowering"],
    # Default. Diabetes (self-report or HbA1c >= 6.5%) is blocked because propensity
    # matching alone leaves it imbalanced in most modalities.
    "plus_diabetes": ["pre_stage", "post_stage", "gender", "on_lipid_lowering", "diabetic"],
    # For an exposure that IS lipid-lowering therapy (the statin negative control).
    "plus_diabetes_no_lipids": ["pre_stage", "post_stage", "gender", "diabetic"],
    "plus_age_band": ["pre_stage", "post_stage", "gender", "on_lipid_lowering", "age_band"],
    "core": ["pre_stage", "post_stage", "gender", "diabetic", "on_lipid_lowering",
               "smoking"],
}
DEFAULT_BLOCKING = "plus_diabetes"
# Width of the age bands used by the `plus_age_band` blocking set.
AGE_BAND_YEARS = 5

# Sleep heart-rate measurements, keyed by sleep state.
RAW_TO_MEASUREMENT = {
    "rem": "heart_rate_mean_during_rem",
    "nrem": "heart_rate_mean_during_nrem",
    "wake": "heart_rate_mean_during_wake",
    "sleep": "heart_rate_mean_during_sleep",
    "rem_minus_nrem": "heart_rate_rem_minus_nrem",
}
MEASUREMENTS = tuple(RAW_TO_MEASUREMENT.values())



def as_registration_code(values, core=None) -> pd.Series:
    """Participant ids in any of '10k_...', '10K_...' or bare digits -> the '10K_...' form.

    Upper-casing alone would leave bare-digit ids unjoinable, and the failure would look like
    an empty cohort rather than an error. `core` is accepted and ignored.
    """
    text = pd.Series(values, dtype="string").str.strip()
    bare = text.str.fullmatch(r"\d+").fillna(False)
    return text.mask(bare, "10K_" + text).str.upper()


def canonical_stage(stage: str) -> str:
    """Canonical stage name: 'baseline' and 'NN visit' become 'NN_00_visit'.

    Names already in 'NN_NN_visit' form pass through unchanged, so interim visits such as
    '03_01_visit' are kept distinct from the main visit.
    """
    text = str(stage).strip().lower()
    if text == "baseline":
        return "00_00_visit"
    if re.fullmatch(r"\d{2}_\d{2}_visit", text):
        return text
    match = re.fullmatch(r"(\d{2})[ _]visit", text)
    return f"{match.group(1)}_00_visit" if match else text


def canonical_visit_dates(core) -> pd.Series:
    """One date per (participant, research_stage): the date of the visit itself.

    Modalities keyed by (participant, stage) without a measurement date (`dxa`,
    `microbiome_function`, `diet`) take the visit's date so they can be ordered against a
    drug start date. The date comes from the visit timeline; visits missing from it take the
    anthropometry or blood-pressure date, both measured at the visit. Health-fund lab tests
    are not used: they are filed under a stage but can be drawn long before the visit.
    """
    timeline = inputs.table("visit_timeline").df.reset_index()
    table = pd.DataFrame({
        "participant_id": as_registration_code(timeline.RegistrationCode, core).to_numpy(),
        "stage": timeline.stage.map(canonical_stage).to_numpy(),
        "date": pd.to_datetime(timeline.Date, utc=True),
    })
    timeline_dates = table.dropna(subset=["date"]).groupby(["participant_id", "stage"]).date.min()
    measured_at_visit = pd.concat(
        [visit_dates_for(core, "anthropometrics"), visit_dates_for(core, "blood_pressure")],
        axis=1,
    ).min(axis=1)
    return timeline_dates.combine_first(measured_at_visit)


def load_panel(core, modality: str, exposure: pd.DataFrame) -> pd.DataFrame:
    """The outcome panel for any modality, snapshot-backed or not."""
    if modality in core.PANELS:
        return core.load_snapshot_panel(modality)
    if modality == "dxa":
        return core.load_dxa_panel()
    if modality in imaging_panels.IMAGING_MODALITIES:
        return imaging_panels.panel(core, modality)
    if modality == "microbiome":
        return core.load_microbiome_panel()
    if modality == "microbiome_function":
        return core.load_humann_panel()
    if modality == "diet":
        return core.load_diet_panel(exposure.rename(
            columns={"participant_id": "RegistrationCode"}))
    raise ValueError(f"unknown modality {modality!r}")


def dates_for(core, modality: str, canonical: pd.Series) -> pd.Series:
    """The modality's own measurement dates when it has them, the visit calendar otherwise."""
    if modality in core.PANELS:
        return visit_dates_for(core, modality)
    if modality in imaging_panels.IMAGING_MODALITIES:
        return imaging_panels.measurement_dates(core, modality)
    if modality in ("dxa", "microbiome"):
        try:
            return visit_dates_for(core, modality)
        except Exception as error:                   # noqa: BLE001
            logging.warning("%s: no own dates (%s); using the visit calendar", modality, error)
    return canonical


def visit_dates_for(core, modality: str) -> pd.Series:
    """Earliest measurement date per (participant, stage), for the modality being paired.

    The date that matters is the one the outcome was measured on: pairing a blood-pressure
    reading by the date of a sleep study could put the wrong visit on either side of the
    drug start. So dates are taken per modality rather than from one shared calendar.
    """
    if modality in core.PANELS:
        spec = core.PANELS[modality]
        source, columns = spec["source"], list(spec["columns"])[:1]
    elif modality == "microbiome":
        source, columns = ("gut_microbiome", "gut_mb_metaphlan_genus"), None
    else:
        raise ValueError(f"{modality}: no snapshot source for dates")
    frame, meta = core.read_snapshot(*source, columns=columns)
    stage = pd.Series(meta["research_stage"].to_numpy()).map(canonical_stage)
    if "RegistrationCode" in frame.index.names:
        participant = frame.index.get_level_values("RegistrationCode")
    else:
        participant = meta["RegistrationCode"]
    participant = as_registration_code(pd.Series(np.asarray(participant)), core)

    when = None
    for level in frame.index.names:
        if level and "date" in str(level).lower():
            when = pd.to_datetime(frame.index.get_level_values(level), utc=True, errors="coerce")
            break
    if when is None:
        for column in ("Date", "date", "created_at", "collection_date"):
            if column in meta.columns:
                when = pd.to_datetime(meta[column], utc=True, errors="coerce")
                break
    if when is None:
        raise ValueError(f"{modality}: no measurement date in index or metadata")
    table = pd.DataFrame({"participant_id": np.asarray(participant),
                          "stage": stage.to_numpy(), "date": np.asarray(when)})
    return table.dropna(subset=["date"]).groupby(["participant_id", "stage"]).date.min()


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, paths.PACKAGE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# GLP-1 receptor agonists present in this cohort, by agent. Tirzepatide is a dual GIP/GLP-1
# agonist, so it is listed as its own agent.
AGENTS = {
    "semaglutide": r"ozempic|wegovy|rybelsus|semaglutide|אוזמפיק|ריבלסוס|וויגובי",
    "liraglutide": r"saxenda|victoza|liraglutide|סקסנדה|ויקטוזה",
    "dulaglutide": r"trulicity|dulaglutide|טרוליסיטי",
    "tirzepatide": r"mounjaro|tirzepatide|מאונג",
}
# Conservative calendar plausibility floors for a recorded treatment start. These are not
# used to infer availability in a particular country; they only prevent plainly impossible
# dates (for example, semaglutide in 2002) from entering the exposure funnel. They precede or
# coincide with broad clinical availability of each agent.
AGENT_PLAUSIBILITY_FLOORS = {
    "semaglutide": pd.Timestamp("2018-01-01", tz="UTC"),
    "liraglutide": pd.Timestamp("2010-01-01", tz="UTC"),
    "dulaglutide": pd.Timestamp("2014-01-01", tz="UTC"),
    "tirzepatide": pd.Timestamp("2022-01-01", tz="UTC"),
}
EXPOSURE_SETS = {
    "semaglutide": ("semaglutide",),
    # Class replication without the dual agonist.
    "liraglutide_dulaglutide": ("liraglutide", "dulaglutide"),
}


@dataclass(frozen=True)
class NegativeControlDrug:
    """A drug started for reasons unrelated to heart rate, run through the same design to
    test whether initiating a new drug (and the care contact around it) moves the outcomes.

    `defining_covariates` are matching covariates that describe the exposure itself; they
    are dropped from the propensity model and must not be exact blocks.
    """
    atc_prefixes: tuple[str, ...]
    name_pattern: str
    floor: pd.Timestamp
    defining_covariates: tuple[str, ...]


NEGATIVE_CONTROLS = {
    "statin": NegativeControlDrug(
        atc_prefixes=("C10AA", "C10BA", "C10BX"),
        name_pattern=r"(?:atorva|rosuva|simva|prava|fluva|pitava|lova)statin",
        floor=pd.Timestamp("2018-01-01", tz="UTC"),
        defining_covariates=("on_lipid_lowering",),
    ),
}


# Taxonomic levels MetaPhlAn provides. Every level is carried because a compositional shift
# can be invisible at one rank and clear at another; a phylum-level move is a different
# claim from a single genus moving, and neither implies the other.
MICROBIOME_LEVELS = ("phylum", "class", "order", "family", "genus", "species")

# The manuscript modality family (`--modalities paper`). Taxonomic-rank expansions are
# kept out because hundreds of overlapping rank-level outcomes would change the multiplicity
# family. CGM is not included: it is recorded essentially at baseline only, so it cannot
# support a before/after comparison.
PAPER_MODALITIES = [
    "anthropometrics", "blood_pressure", "sleep", "hmo", "dxa",
    "microbiome", "microbiome_function", "diet",
    "liver_ultrasound", "carotid_ultrasound", "fundus",
]



# A GLP-1 report dated within this many days after a control's follow-up visit still
# disqualifies that window: the report may describe use that began before the visit's
# own measurement (a sleep study or scan can precede the questionnaire by weeks).
GLP_REPORT_GUARD_DAYS = 90


def glp_first_use(reports: pd.DataFrame) -> pd.Series:
    """participant_id -> date of the earliest GLP-1 report; NaT for anyone with an undated
    report, whose use cannot be placed in time and who is therefore never a control."""
    frame = pd.DataFrame({
        "participant_id": as_registration_code(reports.participant).to_numpy(),
        "report_date": reports.report_date.to_numpy(),
    })
    undated = set(frame.loc[frame.report_date.isna(), "participant_id"])
    first = frame.dropna(subset=["report_date"]).groupby("participant_id").report_date.min()
    first = first.reindex(sorted(set(first.index) | undated))
    first[list(undated)] = pd.NaT
    return first


def exclude_at_every_visit(first_use: pd.Series, participants: set[str]) -> pd.Series:
    """`first_use` with `participants` added as never eligible as controls."""
    extra = pd.Series(pd.NaT, index=sorted(set(participants) - set(first_use.index)),
                      dtype=first_use.dtype)
    combined = pd.concat([first_use, extra])
    combined[list(participants)] = pd.NaT
    return combined


def glp_exposed_windows(first_use: pd.Series, visit_date: pd.Series,
                        stages: Iterable[str]) -> set[tuple[str, str]]:
    """(participant, stage) visits at which a GLP-1 reporter may already be on the drug.

    A visit is clean only when it is dated and falls more than GLP_REPORT_GUARD_DAYS before
    the participant's first GLP-1 report. Excluding every ever-user from every window would
    condition control eligibility on the future: people who go on to start a GLP-1 are
    heavier and sicker, and dropping their earlier, drug-free windows would tilt the control
    pool toward health.
    """
    guard = pd.Timedelta(days=GLP_REPORT_GUARD_DAYS)
    exposed = set()
    for participant, first_report in first_use.items():
        for stage in stages:
            when = visit_date.get((participant, stage), pd.NaT)
            if pd.isna(first_report) or pd.isna(when) or when + guard >= first_report:
                exposed.add((participant, stage))
    return exposed


def check_glp_windows() -> None:
    reports = pd.DataFrame({"participant": ["1", "1", "2", "3"],
                            "report_date": pd.to_datetime(
                                ["2022-06-01", "2021-06-01", None, "2023-01-01"], utc=True)})
    first_use = glp_first_use(reports)
    assert first_use["10K_1"] == pd.Timestamp("2021-06-01", tz="UTC") and pd.isna(first_use["10K_2"])
    dates = pd.Series(pd.to_datetime(["2019-01-01", "2021-05-01", "2019-01-01", "2022-12-31"],
                                     utc=True),
                      index=pd.MultiIndex.from_tuples([("10K_1", "00_00_visit"), ("10K_1", "02_00_visit"),
                                                       ("10K_2", "00_00_visit"), ("10K_3", "02_00_visit")]))
    exposed = glp_exposed_windows(first_use, dates, ("00_00_visit", "02_00_visit"))
    assert ("10K_1", "00_00_visit") not in exposed                # long before first use
    assert ("10K_1", "02_00_visit") in exposed                    # inside the 90-day guard
    assert ("10K_2", "00_00_visit") in exposed                    # undated reporter
    assert ("10K_3", "00_00_visit") in exposed                    # visit with no date
    assert ("10K_3", "02_00_visit") in exposed
    both = exclude_at_every_visit(first_use, {"10K_1", "10K_9"})
    assert pd.isna(both["10K_1"]) and pd.isna(both["10K_9"]) and len(both) == 4


def load_all_glp_reports() -> pd.DataFrame:
    """Every recognized GLP-1/GIP-GLP-1 row, including undated and generic-name rows."""
    data = inputs.table("medications")
    frame = data.df.reset_index()
    name = frame.medication.astype(str)
    recognized = pd.Series(False, index=frame.index)
    for pattern in AGENTS.values():
        recognized |= name.str.contains(pattern, case=False, regex=True)
    frame = frame[recognized].copy()
    frame["participant"] = frame.RegistrationCode.astype(str).str.replace(
        "10K_", "", case=False, regex=False
    )
    frame["report_date"] = pd.to_datetime(frame.Date, errors="coerce", utc=True)
    return frame


def drug_reports(drug: NegativeControlDrug) -> pd.DataFrame:
    """Every medication row for `drug`, dated or not, matched on ATC code or generic name.

    The name pattern catches rows without an ATC code. Same columns as
    `load_all_glp_reports`.
    """
    data = inputs.table("medications")
    frame = data.df.reset_index()
    dictionary = data.df_columns_metadata.reset_index().drop_duplicates("column_name")
    dictionary = dictionary.set_index("column_name")
    atc = frame.medication.map(dictionary["ATC"]).astype("string").fillna("")
    generic = frame.medication.map(dictionary["Generic"]).astype("string").fillna("")
    text = frame.medication.astype(str) + " " + generic
    matched = (atc.str.startswith(drug.atc_prefixes)
               | text.str.contains(drug.name_pattern, case=False, regex=True))
    frame = frame[matched.to_numpy()].copy()
    frame["participant"] = frame.RegistrationCode.astype(str).str.replace(
        "10K_", "", case=False, regex=False
    )
    frame["report_date"] = pd.to_datetime(frame.Date, errors="coerce", utc=True)
    return frame


def new_users(reports: pd.DataFrame, floor: pd.Timestamp,
              excluded: set[str]) -> pd.DataFrame:
    """Initiators whose earliest report of the drug, of any kind, is dated on or after
    `floor`. Unlike `build_exposure`, an earlier date is not discarded as implausible: for a
    long-marketed drug it is evidence of prior use, so that person is not a new user. Anyone
    with an undated report, or in `excluded`, is dropped."""
    undated = set(reports.loc[reports.report_date.isna(), "participant"])
    first = reports.dropna(subset=["report_date"]).groupby("participant").report_date.min()
    keep = first.ge(floor) & ~first.index.isin(undated | excluded)
    return first[keep].rename("start_date").reset_index()


def check_new_users() -> None:
    reports = pd.DataFrame({
        "participant": ["1", "1", "2", "3", "3", "4"],
        "report_date": pd.to_datetime(["2019-01-01", "2020-01-01", "2016-01-01",
                                       "2021-01-01", None, "2022-01-01"], utc=True)})
    out = new_users(reports, pd.Timestamp("2018-01-01", tz="UTC"), excluded={"4"})
    assert out.participant.tolist() == ["1"]                       # 2: prior use; 3: undated
    assert out.start_date.iloc[0] == pd.Timestamp("2019-01-01", tz="UTC")


def exposure_cohort(key: str) -> tuple[pd.DataFrame, pd.Series]:
    """(initiators, first use of any drug that makes a control window ineligible).

    For a GLP-1 exposure the second is GLP-1 first use. For a negative control it
    is the earlier of GLP-1 and that drug: a control must be free of both, and GLP-1 users
    are never negative-control initiators.
    """
    glp_reports = load_all_glp_reports()
    if key in EXPOSURE_SETS:
        return build_exposure(EXPOSURE_SETS[key]), glp_first_use(glp_reports)
    drug = NEGATIVE_CONTROLS[key]
    reports = drug_reports(drug)
    exposure = new_users(reports, drug.floor, excluded=set(glp_reports.participant))
    first_use = glp_first_use(pd.concat([glp_reports, reports], ignore_index=True))
    return exposure, first_use


def build_exposure(agents: tuple[str, ...] = ("semaglutide",)) -> pd.DataFrame:
    """Initiators: the earliest dated report of the selected agents, one per participant.

    Brand or generic names both count. A participant with any row for a non-selected agent
    is excluded even when that row has no parseable date, so the default is a single-agent
    semaglutide cohort rather than a mixture of initiators and switchers.

    Undated selected-agent reports are ineligible to anchor a pre/post split, but they still
    count when screening for another GLP agent. Selected-agent dates earlier than the
    conservative agent-specific plausibility floor are also excluded.
    """
    all_reports = load_all_glp_reports()
    all_names = all_reports.medication.astype(str)
    # Purity is screened on every row. `Start` is relevant to choosing an index date, not to
    # deciding whether a participant has ever reported a different agent.
    other_rows = pd.Series(False, index=all_reports.index)
    for agent, pattern in AGENTS.items():
        if agent not in agents:
            other_rows |= all_names.str.contains(pattern, case=False, regex=True)
    contaminated = set(all_reports.loc[other_rows, "participant"])

    reports = all_reports
    # `Date` is the self-reported start only on start rows. Anchoring exposure on a
    # continuation row would use a record-creation date as if it were a start date.
    if "Start" in reports.columns:
        reports = reports[reports.Start.fillna(True).astype(bool)]
    name = reports.medication.astype(str)
    wanted = pd.Series(False, index=reports.index)
    plausible = pd.Series(False, index=reports.index)
    for agent in agents:
        agent_row = name.str.contains(AGENTS[agent], case=False, regex=True)
        wanted |= agent_row
        plausible |= agent_row & reports.report_date.ge(AGENT_PLAUSIBILITY_FLOORS[agent])
    # Anyone on a NON-selected GLP-1 is dropped rather than treated as unexposed to it: a
    # participant who takes liraglutide and later semaglutide is not a clean semaglutide
    # initiator, and leaving them in would date exposure from the wrong agent.
    selected = reports[
        wanted & plausible & reports.report_date.notna()
        & ~reports.participant.isin(contaminated)
    ]
    first = selected.groupby("participant").report_date.min().rename("start_date")
    return first.reset_index()


def pair_by_date(exposure: pd.DataFrame, available: dict[str, set],
                 visit_date: pd.Series, floor_months: float,
                 stages: tuple[str, ...] = MAIN_STAGES,
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """pre = last visit before the start; post = first visit at >= floor_months on drug.

    `available` maps each participant to the stages at which the outcome panel has a usable
    value. Returns the paired windows and a per-initiator audit of why pairing failed.
    """
    rows, audit = [], []
    for record in exposure.itertuples(index=False):
        participant = record.participant_id
        start = record.start_date
        entry = {"participant_id": participant, "start_date": start}
        usable = []
        for stage in stages:
            if stage not in available.get(participant, set()):
                continue
            when = visit_date.get((participant, stage))
            if when is not None and pd.notna(when):
                usable.append((stage, when))
        entry["n_usable_visits"] = len(usable)
        if pd.isna(start) or not usable:
            audit.append({**entry, "outcome": "no usable sleep visit"})
            continue
        # Sort on measurement dates, not stage order, so an anomalous or repeated stage
        # cannot make `before[-1]` or `mature[0]` select the wrong visit.
        usable = sorted(usable, key=lambda item: item[1])
        before = [(s, w) for s, w in usable if w < start]
        after = [(s, w, (w - start).days / 30.44) for s, w in usable if w >= start]
        mature = sorted(
            [(s, w, m) for s, w, m in after if m >= floor_months],
            key=lambda item: item[1],
        )
        if not before:
            audit.append({**entry, "outcome": "no visit before the start date"})
            continue
        if not mature:
            audit.append({**entry, "outcome": (
                "no visit after the start date" if not after
                else f"post visit under {floor_months:g} months")})
            continue
        pre_stage, pre_date = before[-1]
        post_stage, post_date, months = mature[0]
        assert pre_date < start <= post_date
        rows.append({"RegistrationCode": participant, "pre_stage": pre_stage,
                     "post_stage": post_stage, "pre_date": pre_date,
                     "post_date": post_date, "start_date": start,
                     "months_on_drug": months})
        audit.append({**entry, "outcome": "paired", "pre_stage": pre_stage,
                      "post_stage": post_stage, "months_on_drug": round(months, 2)})
    return pd.DataFrame(rows), pd.DataFrame(audit)



def available_stages(values: pd.DataFrame) -> dict[str, set]:
    """Stages at which a participant has ANY usable value in this panel.

    Any, not a nominated measurement: `unit_deltas` drops a participant per measurement, so
    a window only has to be readable for something. Keying on one flagship column would
    discard participants whose other outcomes in the same panel are perfectly usable.
    """
    return values.groupby("participant_id").research_stage.apply(set).to_dict()


def estimate(core, values: pd.DataFrame, windows: pd.DataFrame, covariates: pd.DataFrame,
             exposed_windows: set[tuple[str, str]], instrument: str,
             exact_cols: list[str]) -> dict:
    """Eligibility -> propensity -> 1:1 no-reuse match -> per-measurement DiD."""
    from importlib import import_module
    matching = import_module("hpp_hr.matching_stats")

    units = core.prepare_units(values, windows, covariates, exposed_windows,
                                 audit_label=f"{instrument}:{'+'.join(exact_cols)}")
    if units.empty or units.treated.sum() == 0:
        return {}
    if "age_band" in exact_cols:
        units = units.assign(
            age_band=(units.age // AGE_BAND_YEARS * AGE_BAND_YEARS).astype("Int64"))
    pairs = matching.optimal_pair_match(
        units, covariate_cols=core.MATCH_COVARIATES, treatment_col="treated",
        id_col="participant_id", exact_cols=exact_cols, caliper_sd=CALIPER_SD, seed=SEED,
    )
    deltas = core.unit_deltas(values, units)
    rows = core.pair_effects(pairs, deltas)
    result = core.summarize_primary(rows, instrument)
    balance = core.balance_table(units, pairs, instrument)
    eligible = set(units.loc[units.treated.eq(1), "participant_id"])
    matched = set(pairs.treated_id.astype(str)) if len(pairs) else set()
    eligible_treated = len(eligible)
    retention = len(matched) / eligible_treated if eligible_treated else 0.0
    max_abs_smd = (float(balance.smd_after.abs().max())
                   if len(balance) else np.nan)
    payload = {
        "units": units, "pairs": pairs, "rows": rows, "balance": balance,
        "result": result, "eligible": eligible, "matched": matched,
        "retention": retention, "max_abs_smd": max_abs_smd,
    }
    # Every panel keeps all of its own outcomes. `summarize_primary` returns an empty frame
    # when a panel has too few pairs for the bootstrap (MIN_N), so the column may be absent.
    if result.empty or "measurement" not in result.columns:
        logging.warning("%s: no estimable measurements (%d matched pairs)",
                        instrument, len(pairs))
        return payload
    # The design gate: matching retention and maximum |SMD| after matching. It
    # is recorded per modality rather than enforced, so a failing modality is reported as
    # failing instead of being dropped.
    result = result.copy()
    result["design_gate_pass"] = bool(
        retention >= core.MIN_MATCH_RETENTION and max_abs_smd < core.MAX_ABS_SMD)
    payload["result"] = result
    return payload


def funnel_rows(instrument: str, exposure: pd.DataFrame, audit: pd.DataFrame,
                windows: pd.DataFrame, outcome: dict) -> list[dict]:
    reasons = audit.outcome.value_counts().to_dict() if len(audit) else {}
    return [
        {"instrument": instrument, "stage": "1 dated semaglutide report",
         "n": len(exposure), "note": ""},
        {"instrument": instrument, "stage": "2 pairable (pre before start, post past floor)",
         "n": len(windows),
         "note": "; ".join(f"{k}: {v}" for k, v in reasons.items() if k != "paired")},
        {"instrument": instrument, "stage": "3 outcome + covariate eligible",
         "n": len(outcome.get("eligible", ())), "note": "prepare_units"},
        {"instrument": instrument, "stage": "4 matched 1:1",
         "n": len(outcome.get("matched", ())), "note": "optimal_pair_match"},
    ]


def timing_diagnostics(instrument: str, pairs: pd.DataFrame, windows: pd.DataFrame,
                       visit_date: pd.Series) -> dict:
    """Aggregate calendar/follow-up diagnostics without writing participant identifiers."""
    treated_windows = windows.drop_duplicates("RegistrationCode").set_index(
        "RegistrationCode"
    )
    rows = []
    for pair in pairs.itertuples(index=False):
        if pair.treated_id not in treated_windows.index:
            continue
        treated = treated_windows.loc[pair.treated_id]
        control_pre = visit_date.get((pair.control_id, pair.pre_stage))
        control_post = visit_date.get((pair.control_id, pair.post_stage))
        if pd.isna(control_pre) or pd.isna(control_post):
            continue
        treated_pre = pd.Timestamp(treated.pre_date)
        treated_post = pd.Timestamp(treated.post_date)
        start = pd.Timestamp(treated.start_date)
        rows.append({
            "treated_followup_months": (treated_post - treated_pre).days / 30.44,
            "control_followup_months": (control_post - control_pre).days / 30.44,
            "pre_calendar_difference_days": (treated_pre - control_pre).days,
            "post_calendar_difference_days": (treated_post - control_post).days,
            "pre_calendar_gap_days": abs((treated_pre - control_pre).days),
            "post_calendar_gap_days": abs((treated_post - control_post).days),
            "pre_to_start_months": (start - treated_pre).days / 30.44,
            "start_to_post_months": (treated_post - start).days / 30.44,
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"modality": instrument, "n_pairs_with_dates": 0}
    treated_followup = frame.treated_followup_months.to_numpy(float)
    control_followup = frame.control_followup_months.to_numpy(float)
    pooled_sd = np.sqrt(
        (np.var(treated_followup, ddof=1) + np.var(control_followup, ddof=1)) / 2
    )
    followup_smd = (
        (treated_followup.mean() - control_followup.mean()) / pooled_sd
        if np.isfinite(pooled_sd) and pooled_sd > 0 else np.nan
    )
    return {
        "modality": instrument,
        "n_pairs_with_dates": int(len(frame)),
        "treated_followup_median_months": frame.treated_followup_months.median(),
        "control_followup_median_months": frame.control_followup_months.median(),
        "followup_duration_smd": followup_smd,
        "paired_followup_difference_mean_months": (
            frame.treated_followup_months - frame.control_followup_months
        ).mean(),
        "pre_calendar_difference_median_days": (
            frame.pre_calendar_difference_days.median()
        ),
        "post_calendar_difference_median_days": (
            frame.post_calendar_difference_days.median()
        ),
        "absolute_pre_calendar_gap_median_days": frame.pre_calendar_gap_days.median(),
        "absolute_post_calendar_gap_median_days": frame.post_calendar_gap_days.median(),
        "pre_to_start_median_months": frame.pre_to_start_months.median(),
        "start_to_post_median_months": frame.start_to_post_months.median(),
    }


def run_instrument(core, instrument: str, values: pd.DataFrame,
                   exposure: pd.DataFrame, visit_date: pd.Series, covariates: pd.DataFrame,
                   glp_first: pd.Series, floor: float, blocking: str,
                   windows: pd.DataFrame | None = None,
                   stages: tuple[str, ...] = MAIN_STAGES,
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Without `windows`, pre/post visits are derived from dates. With `windows`, those
    # pre/post visits are used as given, kept only where the panel has a value at both.
    if windows is None:
        windows, audit = pair_by_date(
            exposure, available_stages(values), visit_date, floor, stages)
    else:
        have = available_stages(values)
        keep = [
            row.pre_stage in have.get(row.RegistrationCode, set())
            and row.post_stage in have.get(row.RegistrationCode, set())
            for row in windows.itertuples(index=False)
        ]
        audit = pd.DataFrame({
            "participant_id": windows.RegistrationCode,
            "outcome": np.where(keep, "paired", "no usable value at the inherited window"),
        })
        windows = windows[keep]
    logging.info("%s: %d initiators paired", instrument, len(windows))
    if windows.empty:
        return {}, windows, audit
    exposed_windows = glp_exposed_windows(glp_first, visit_date, stages)
    outcome = estimate(core, values, windows, covariates, exposed_windows,
                       instrument, EXACT_BLOCKS[blocking])
    return outcome, windows, audit


def gated_hierarchical_multiplicity(core, results: pd.DataFrame) -> pd.DataFrame:
    """Run outcome multiplicity only over modalities that passed the design gate.

    Retention and balance are outcome-blind design criteria. A failing modality stays in
    the exported result table, but it cannot be called a discovery and must not alter the
    across-family BH correction for the claim-eligible universe.
    """
    result = results.reset_index(drop=True).copy()
    result["modality_gate_p"] = np.nan
    result["modality_gate_fdr"] = np.nan
    result["hierarchical_significant"] = False
    eligible = result.design_gate_pass.fillna(False).astype(bool)
    if eligible.any():
        tested = core.add_hierarchical_multiplicity(
            result.loc[eligible].copy(), p_column="paired_t_p"
        )
        for column in ("modality_gate_p", "modality_gate_fdr", "families_tested",
                       "families_selected", "within_family_level",
                       "hierarchical_significant"):
            result.loc[tested.index, column] = tested[column]
    result["claim_eligible"] = (
        eligible & result.hierarchical_significant.fillna(False).astype(bool)
    )
    return result


def run_directory(args, modality_label: str) -> Path:
    floor = f"{args.floor_months:g}".replace(".", "p")
    raw_label = "tabular"
    key = "__".join([
        args.exposure, f"floor_{floor}m", f"stages_{args.stages}",
        f"blocks_{args.blocking}", f"modalities_{modality_label}", raw_label,
    ])
    return OUT / "runs" / key


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--floor-months", type=float, default=FLOOR_MONTHS)
    parser.add_argument("--blocking", choices=sorted(EXACT_BLOCKS),
                        default=DEFAULT_BLOCKING)
    parser.add_argument("--sweep", action="store_true",
                        help="re-run the tabular arm at 0/2/3/4/6 months")
    parser.add_argument("--exposure", choices=sorted([*EXPOSURE_SETS, *NEGATIVE_CONTROLS]),
                        default="semaglutide")
    parser.add_argument("--stages", choices=sorted(STAGE_SETS), default="main",
                        help="'all' admits interim visits (03_01, 01_01, 05_01, ...)")
    parser.add_argument(
        "--modalities", default="sleep",
        help=("comma-separated; 'paper' for the manuscript family; "
              "or 'all' for the manuscript family plus exploratory microbiome ranks"),
    )
    args = parser.parse_args()
    defining = (NEGATIVE_CONTROLS[args.exposure].defining_covariates
                if args.exposure in NEGATIVE_CONTROLS else ())
    if set(defining) & set(EXACT_BLOCKS[args.blocking]):
        parser.error(f"--blocking {args.blocking} blocks on {defining}, which defines the "
                     f"{args.exposure} exposure; use plus_diabetes_no_lipids")
    check_glp_windows()
    check_new_users()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)

    core = _load("core", "core.py")
    core.check_hierarchical_multiplicity()
    stages = STAGE_SETS[args.stages]
    # `core` filters every panel to SUPPORTED_STAGES when loading. Setting it here selects
    # the stage set while keeping the per-modality QC (duration floors, quality gates) in
    # one loader.
    core.SUPPORTED_STAGES = tuple(stages)

    # A covariate that defines the exposure cannot also be a confounder of it.
    core.MATCH_COVARIATES = [c for c in core.MATCH_COVARIATES if c not in defining]
    exposure, glp_first = exposure_cohort(args.exposure)
    exposure["participant_id"] = as_registration_code(
        exposure.participant, core).to_numpy()
    covariates = core.load_covariates()
    # The sweep runs on sleep only; the per-modality loop below loads its own panels.
    sleep_values = core.load_snapshot_panel("sleep")
    sleep_dates = visit_dates_for(core, "sleep")
    logging.info("initiators with a dated semaglutide report: %d", len(exposure))
    logging.info("GLP-1 reporters (controls only before first use): %d", len(glp_first))

    if args.sweep:
        output_dir = run_directory(args, "sleep_sweep")
        output_dir.mkdir(parents=True, exist_ok=True)
        records = []
        for floor in (0.0, 2.0, 3.0, 4.0, 6.0):
            outcome, windows, _ = run_instrument(
                core, "sleep", sleep_values, exposure,
                sleep_dates, covariates, glp_first, floor, args.blocking, stages=stages)
            rem = outcome["result"].set_index("measurement").loc[
                "heart_rate_mean_during_rem"] if outcome else None
            records.append({
                "floor_months": floor, "paired": len(windows),
                "eligible": len(outcome.get("eligible", ())),
                "matched": len(outcome.get("matched", ())),
                "rem_did": None if rem is None else round(float(rem.effect), 2),
                "rem_ci_low": None if rem is None else round(float(rem.ci_low), 2),
                "rem_ci_high": None if rem is None else round(float(rem.ci_high), 2),
                "max_abs_smd": None if not outcome else round(
                    float(outcome["balance"].smd_after.abs().max()), 3),
            })
        sweep = pd.DataFrame(records)
        sweep.to_csv(output_dir / "floor_sweep.csv", index=False)
        print("\n=== exposure-floor sweep, tabular arm, unified spec ===")
        print(sweep.to_string(index=False))
        print(f"\nwrote {output_dir}")
        return 0

    floor = args.floor_months
    all_modalities = (PAPER_MODALITIES
                      + [f"mb_{level}" for level in MICROBIOME_LEVELS]
                      + ["mb_diversity"])
    if args.modalities == "paper":
        modalities = PAPER_MODALITIES
        modality_label = "paper"
    elif args.modalities == "all":
        modalities = all_modalities
        modality_label = "all"
    else:
        modalities = [m.strip() for m in args.modalities.split(",") if m.strip()]
        readable = "-".join(modalities)
        modality_label = (readable if len(readable) <= 80 else
                          f"custom_{hashlib.sha256(readable.encode()).hexdigest()[:10]}")
    output_dir = run_directory(args, modality_label)
    output_dir.mkdir(parents=True, exist_ok=True)
    canonical = canonical_visit_dates(core)
    logging.info("visit calendar: %d (participant, stage) dates", len(canonical))

    funnel, results, statuses, timing = [], {}, [], []
    for modality in modalities:
        logging.info("---- %s ----", modality)
        try:
            values = load_panel(core, modality, exposure)
            visit_date = dates_for(core, modality, canonical)
        except Exception as error:                   # noqa: BLE001
            logging.warning("%s: unavailable (%s)", modality, error)
            statuses.append({"modality": modality, "status": "unavailable",
                             "pairable": np.nan, "eligible_treated": np.nan,
                             "matched": np.nan, "retention": np.nan,
                             "max_abs_smd": np.nan, "design_gate_pass": False,
                             "detail": str(error)})
            continue
        outcome, windows, audit = run_instrument(
            core, modality, values, exposure,
            visit_date, covariates, glp_first, floor, args.blocking, stages=stages)
        if not outcome:
            logging.warning("%s: no outcome-eligible treated units", modality)
            statuses.append({"modality": modality, "status": "not_eligible",
                             "pairable": len(windows), "eligible_treated": 0,
                             "matched": 0, "retention": 0.0,
                             "max_abs_smd": np.nan, "design_gate_pass": False,
                             "detail": "no outcome-eligible treated units"})
            continue
        if outcome["result"].empty:
            logging.warning("%s: no estimable endpoint", modality)
            funnel += funnel_rows(modality, exposure, audit, windows, outcome)
            timing.append(timing_diagnostics(
                modality, outcome["pairs"], windows, visit_date))
            outcome["balance"].to_csv(
                output_dir / f"balance_{modality}.csv", index=False)
            statuses.append({
                "modality": modality, "status": "not_estimable",
                "pairable": len(windows), "eligible_treated": len(outcome["eligible"]),
                "matched": len(outcome["matched"]),
                "retention": round(outcome["retention"], 3),
                "max_abs_smd": round(outcome["max_abs_smd"], 3),
                "design_gate_pass": False,
                "detail": "fewer than the minimum pairs for endpoint estimation",
            })
            continue
        statuses.append({"modality": modality, "status": "estimated",
                         "pairable": len(windows),
                         "eligible_treated": len(outcome["eligible"]),
                         "matched": len(outcome["matched"]),
                         "retention": round(outcome["retention"], 3),
                         "max_abs_smd": round(outcome["max_abs_smd"], 3),
                         "design_gate_pass": bool(
                             outcome["result"].design_gate_pass.iloc[0]),
                         "detail": ""})
        results[modality] = outcome
        funnel += funnel_rows(modality, exposure, audit, windows, outcome)
        timing.append(timing_diagnostics(
            modality, outcome["pairs"], windows, visit_date))
        outcome["result"].to_csv(output_dir / f"did_{modality}.csv", index=False)
        outcome["balance"].to_csv(output_dir / f"balance_{modality}.csv", index=False)
        if modality == "sleep":
            audit.drop(columns=["participant_id"]).to_csv(
                output_dir / "pairing_audit_sleep.csv", index=False)

    # Cross-modality multiplicity, which only exists once every modality is in one frame:
    # Simes within each modality, BH across modalities selects R of m, then BH within each
    # selected modality at 0.05 x R / m. Running it per modality would not be the same test.
    combined = [outcome["result"] for outcome in results.values()]
    if not combined:
        raise RuntimeError("No modality produced an estimable result")
    primary = gated_hierarchical_multiplicity(
        core, pd.concat(combined, ignore_index=True))
    primary.to_csv(output_dir / "primary_results.csv", index=False)

    gates = pd.DataFrame([
        {"modality": name, "eligible_treated": len(o["eligible"]),
         "matched": len(o["matched"]), "retention": round(o["retention"], 3),
         "max_abs_smd": round(o["max_abs_smd"], 3),
         "design_gate_pass": bool(o["result"].design_gate_pass.iloc[0])}
        for name, o in results.items()
    ])
    gates.to_csv(output_dir / "design_gates.csv", index=False)
    print("\n=== design gates (retention >= 0.85 and max |SMD| < 0.10) ===")
    print(gates.to_string(index=False))
    survivors = primary[primary.claim_eligible]
    print(f"\n=== claim-eligible multiplicity: {len(survivors)} of {len(primary)} endpoints "
          f"pass their modality's design gate and survive hierarchical correction ===")
    if len(survivors):
        print(survivors.groupby("modality").measurement.count().to_string())
    else:
        print("none")

    pd.DataFrame(funnel).to_csv(output_dir / "funnel.csv", index=False)
    pd.DataFrame(statuses).to_csv(output_dir / "modality_status.csv", index=False)
    pd.DataFrame(timing).to_csv(output_dir / "timing_diagnostics.csv", index=False)

    manifest = {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "script": Path(__file__).name,
        "script_sha256": file_sha256(Path(__file__)),
        "arguments": vars(args),
        "requested_modalities": modalities,
        "completed_modalities": list(results),
        "modality_status": statuses,
        "dated_clean_initiators": int(len(exposure)),
        "glp1_reporters": int(len(glp_first)),
        "glp1_reporters_undated": int(glp_first.isna().sum()),
        "glp_report_guard_days": GLP_REPORT_GUARD_DAYS,
        "n_endpoints": int(len(primary)),
        "n_claim_eligible": int(primary.claim_eligible.sum()),
        "design_passing_modalities": gates.loc[gates.design_gate_pass, "modality"].tolist(),
        "design_failing_modalities": gates.loc[~gates.design_gate_pass, "modality"].tolist(),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print(f"\n=== unified spec, {floor:g}-month floor, {args.stages} stages, "
          f"{args.blocking} blocking ===")
    print(pd.DataFrame(funnel)[["instrument", "stage", "n"]].to_string(index=False))
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
