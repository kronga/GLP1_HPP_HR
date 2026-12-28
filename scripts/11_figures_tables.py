"""Figures, tables and source data for the paper, from the aggregate
outputs of scripts 01-14 (plus the one exemplar night without identifier from script 10).

Main: Figure 1 (design; heart rate after semaglutide versus the statin negative control),
Table 1 (baseline characteristics), Figure 2 (sleep heart rate), Figure 3 (heart-rate change
against weight change and time since initiation, and the per-pair clinic pulse and sleep heart
rate against weight change), Table 2 (heart-rate and ECG outcomes: arm changes, DiD,
baseline-adjusted DiD, per-protocol DiD and the statin DiD). Supplement: Figures S1-S2 and
Tables S2 (initiators with and without paired sleep tests), S4 (replication and negative
control, with the statin arm changes), S7 (sleep architecture and log scale), S8 (other
outcomes, with their hierarchical significance), S3 (baseline characteristics of the ECG
match and the statin matches), S9 (timing, baseline-adjusted statin estimates,
quality-gated sleep heart rate), S5 (design checks of script 13: calendar time,
heart-rate-modifying drugs, refit-and-rematch bootstrap, later initiators as controls,
E-values, statin LDL) and S6 (sleep checks of script 14: baseline architecture and apnoea,
apnoea-adjusted DiD, night versus day, per-second recordings, night-to-night reliability).
Pair values are plotted, never exported. Writes figures (PNG
and PDF), tables (Markdown) and source_data/ (CSV) to OUTPUT_DIR/paper/; tables and source
data are rebuilt from scratch on each run.

    python scripts/11_figures_tables.py
"""

from __future__ import annotations

from hpp_hr import paths

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hpp_hr import figure_common as msf

OUTPUTS = msf.OUTPUTS
CREDIBILITY = OUTPUTS / "credibility"
ADDITIONAL = OUTPUTS / "additional_analyses"  # post hoc analyses
REVISION = OUTPUTS / "revision_analyses"  # further post hoc analyses
SLEEP_TRACES = OUTPUTS / "unified_cohort/sleep_traces"
DESIGN_CHECKS = OUTPUTS / "design_checks"  # script 13, post hoc
SLEEP_CHECKS = OUTPUTS / "sleep_checks"  # script 14, post hoc
ECG_RUN = (OUTPUTS / "unified_cohort/runs/"
           "semaglutide__floor_3m__stages_main__blocks_plus_diabetes__modalities_ecg__tabular")
STATIN_RUN = (OUTPUTS / "unified_cohort/runs/statin__floor_3m__stages_main__blocks_plus_diabetes"
              "_no_lipids__modalities_sleep-blood_pressure-ecg-anthropometrics__tabular")
PACKAGE = paths.OUTPUTS / "paper"
FIGURES = PACKAGE / "figures"
TABLES = PACKAGE / "tables"
msf.SOURCE_DATA = PACKAGE / "source_data"  # export() writes here for this package
msf.FIGURES = FIGURES  # save() writes here for this package

REM, SLEEP_HR, REM_MINUS_NREM = ("heart_rate_mean_during_rem", "heart_rate_mean_during_sleep",
                                 "heart_rate_rem_minus_nrem")
PULSE, SBP = "sitting_blood_pressure_pulse_rate", "sitting_blood_pressure_systolic"
NREM, ECG_HR = "heart_rate_mean_during_nrem", "hr_bpm"
WAKE = "heart_rate_mean_during_wake"
HEART_RATE_ROWS = [("blood_pressure", PULSE), ("ecg", ECG_HR), ("sleep", SLEEP_HR),
                   ("sleep", REM), ("sleep", NREM), ("sleep", REM_MINUS_NREM)]
ECG_OUTCOMES = [ECG_HR, "pr_ms", "qrs_ms", "qtcf_ms"]
COHORTS = {"semaglutide": "semaglutide", "statin": "statin (negative control)",
           "class": "liraglutide or dulaglutide"}
TABLE2_ROWS = [("blood_pressure", PULSE), ("ecg", ECG_HR), ("sleep", SLEEP_HR), ("sleep", REM),
               ("sleep", NREM), ("sleep", WAKE), ("sleep", REM_MINUS_NREM), ("ecg", "pr_ms"),
               ("ecg", "qrs_ms"), ("ecg", "qtcf_ms")]
STATIN_MODALITIES = ("sleep", "blood_pressure", "ecg")
FDR_ALPHA = 0.05


def darker(color, black_share: float) -> tuple[float, float, float]:
    """The colour mixed with black, for text in a series colour."""
    return tuple(float(c) for c in (1 - black_share) * np.asarray(color[:3]))


def lighter(color, white_share: float) -> tuple[float, float, float]:
    """The colour mixed with white: share 0 keeps it, share 1 gives white."""
    return tuple(float(c) for c in (1 - white_share) * np.asarray(color[:3]) + white_share)


# One meaning per colour: orange, semaglutide initiators after initiation; teal, before
# initiation; light orange, eligible initiators; blue, statin; grey, controls.
STATIN = msf.PALETTE[2]
BEFORE_DRUG = msf.PALETTE[0]
INITIATOR_LIGHT = lighter(msf.DRUG, 0.45)
BOX_FILL = "0.94"  # neutral boxes of the design schematic
SLEEP_BASELINE_ROWS = [PULSE, SBP, "weight", ECG_HR, SLEEP_HR, REM, NREM, REM_MINUS_NREM]
RESTING_BASELINE_ROWS = [PULSE, SBP, "weight", ECG_HR]
BASELINE_ROWS = {"sleep": SLEEP_BASELINE_ROWS, "blood_pressure": RESTING_BASELINE_ROWS,
                 "ecg": RESTING_BASELINE_ROWS, "statin_sleep": SLEEP_BASELINE_ROWS,
                 "statin_blood_pressure": RESTING_BASELINE_ROWS,
                 "statin_ecg": RESTING_BASELINE_ROWS}
ARCHITECTURE_LABELS = {  # sleep-architecture measure -> label, unit
    "percent_rem_of_sleep": ("REM sleep", "% of sleep"),
    "rem_minutes": ("REM sleep", "minutes"),
    "percent_light_of_sleep": ("Light sleep", "% of sleep"),
    "percent_deep_of_sleep": ("Deep sleep", "% of sleep"),
    "total_sleep_minutes": ("Total sleep", "minutes"),
    "sleep_efficiency": ("Sleep efficiency", "%"),
    "waso_minutes": ("Wake after sleep onset", "minutes"),
    "rem_latency_minutes": ("REM latency", "minutes"),
    "rem_entries": ("REM entries", "per night"),
    "wake_to_rem_transitions": ("Wake to REM transitions", "per night")}
TRACKING_LABELS = {"percent_rem_of_sleep": "REM share of sleep",
                   "wake_to_rem_transitions": "wake to REM transitions"}
KEYS = {PULSE: "pulse", ECG_HR: "ecg_hr", SLEEP_HR: "sleep_hr", REM: "rem", NREM: "nrem",
        REM_MINUS_NREM: "rem_minus_nrem", WAKE: "wake", "pr_ms": "pr", "qrs_ms": "qrs",
        "qtcf_ms": "qtcf"}
TIMING_INTERVALS = {"baseline_to_start": "Baseline visit to start",
                    "start_to_follow_up": "Start to follow-up visit",
                    "baseline_to_follow_up": "Baseline to follow-up visit"}
MATCH_LABELS = {"blood_pressure": "Blood pressure", "ecg": "Resting ECG",
                "sleep": "Home sleep test"}
DESIGN_OUTCOMES = HEART_RATE_ROWS[:3]  # clinic pulse, ECG heart rate, sleep heart rate
CALENDAR_VARIANTS = {"calendar 6-month block": "Controls matched on calendar half-year",
                     "calendar 12-month block": "Controls matched on calendar year"}
DRUG_CLASSES = {"antihypertensive": "Any antihypertensive", "beta_blocker": "Beta-blocker",
                "ssri_snri": "SSRI or SNRI", "stimulant": "Stimulant",
                "levothyroxine": "Levothyroxine"}
SLEEP_BASELINE_LABELS = {**ARCHITECTURE_LABELS,  # script 14 baseline measure -> label, unit
                         "ahi": ("Apnoea-hypopnoea index", "events/h"),
                         "odi": ("Oxygen desaturation index", "events/h"),
                         "nights_per_visit": ("Nights per visit", "n")}
FEW_PER_NIGHT = {"rem_entries", "wake_to_rem_transitions", "nights_per_visit"}  # two decimals
APNOEA_LABELS = {"ahi": "Apnoea-hypopnoea index (AHI)", "odi": "Oxygen desaturation index (ODI)"}
PER_SECOND_ROWS = {  # script 14 per-second contrast -> label
    "rem_minus_nrem": "REM minus NREM, whole night",
    "rem_minus_nrem_hour_matched": "REM minus NREM, matched on hour since sleep onset",
    "rem_minus_nrem_first_half": "REM minus NREM, first half of the night",
    "rem_minus_nrem_second_half": "REM minus NREM, second half of the night",
    "rem_minus_nrem_within_night": "REM minus NREM, computed within each night",
    "rem_minus_light": "REM minus light NREM",
    "rem_minus_deep": "REM minus deep NREM",
    "sleep_second_minus_first_half": "Sleep heart rate, second minus first half of the night",
    "tabular_rem_minus_nrem": "REM minus NREM, main-analysis values in the same pairs"}
RELIABILITY_ROWS = {"nightly REM minus NREM": "REM minus NREM heart rate",
                    "nightly sleep heart rate": "Sleep heart rate"}
TABLE1_ROWS = {
    "age": ("Age, years", False), "bmi": ("Body-mass index, kg/m²", False),
    "waist_circumference": ("Waist circumference, cm", False),
    "gender": ("Female sex", True), "diabetic": ("Diabetes", True),
    "prediabetic": ("Prediabetes", True), "hba1c_missing": ("No HbA1c on record", True),
    "smoking": ("Current smoking", True),
    "on_antihypertensive": ("Antihypertensive therapy", True),
    "on_lipid_lowering": ("Lipid-lowering therapy", True),
}


# --------------------------------------------------------------------------- data

def statin_did() -> pd.DataFrame:
    """Each statin match's DiD rows, with its arm changes and their bootstrap CIs (script 01)."""
    return pd.concat([msf.read(STATIN_RUN / f"did_{m}.csv") for m in STATIN_MODALITIES],
                     ignore_index=True)


def load() -> dict[str, pd.DataFrame]:
    data = msf.load_sources()
    data.update({
        "balance_bp": msf.read(msf.FINAL_RUN / "balance_blood_pressure.csv"),
        "hr_drugs": msf.read(OUTPUTS / "mechanism/hr_drug_exclusion.csv"),
        "calendar": msf.read(OUTPUTS / "mechanism/calendar_aligned.csv"),
        "weight_adjusted": msf.read(msf.WEIGHT_ADJUSTMENT / "weight_adjusted_main_match.csv"),
        "ecg": msf.read(ECG_RUN / "did_ecg.csv"),
        "ecg_gate": msf.read(ECG_RUN / "design_gates.csv"),
        "replication": msf.read(CREDIBILITY / "replication_summary.csv"),
        "statin_contrast": msf.read(CREDIBILITY / "semaglutide_minus_statin.csv"),
        "dose": msf.read(CREDIBILITY / "dose_response.csv"),
        "dose_pairs": msf.read(CREDIBILITY / "pairs_dose_response.csv"),  # no identifiers
        "exposure": msf.read(CREDIBILITY / "exposure_at_follow_up.csv"),
        "baseline_outcomes": msf.read(ADDITIONAL / "baseline_outcomes.csv"),
        "architecture": msf.read(ADDITIONAL / "sleep_architecture_did.csv"),
        "architecture_tracking": msf.read(ADDITIONAL / "rem_contrast_vs_architecture.csv"),
        "log_contrast": msf.read(ADDITIONAL / "log_rem_minus_nrem_did.csv"),
        "per_protocol": msf.read(ADDITIONAL / "per_protocol_did.csv"),
        "brand": msf.read(ADDITIONAL / "brand_split.csv"),
        "initiator_selection": msf.read(OUTPUTS / "cohort_selection/"
                                        "paired_vs_unpaired_initiators.csv"),
        "ecg_balance": msf.read(ECG_RUN / "balance_ecg.csv"),
        "statin_did": statin_did(),
        "statin_balance": pd.concat([msf.read(STATIN_RUN / f"balance_{m}.csv")
                                     for m in STATIN_MODALITIES], ignore_index=True),
        "timing": msf.read(REVISION / "timing_distribution.csv"),
        "recent_baseline": msf.read(REVISION / "timing_recent_baseline_did.csv"),
        "joint_slopes": msf.read(REVISION / "timing_joint_slopes.csv"),
        "ancova": msf.read(REVISION / "ancova.csv"),
        "revision_baseline": msf.read(REVISION / "baseline_outcomes.csv"),
        "quality_gated": msf.read(REVISION / "sleep_hr_quality_gated.csv"),
        "per_protocol_extra": msf.read(REVISION / "per_protocol_extra.csv"),
        **{f"design_{name}": msf.read(DESIGN_CHECKS / f"{name}.csv") for name in (
            "calendar_time", "hr_drug_exclusion", "hr_drug_changes", "rematched_bootstrap",
            "statin_ldl", "e_values", "future_initiators")},
        **{f"sleepcheck_{name}": msf.read(SLEEP_CHECKS / f"{name}.csv") for name in (
            "baseline_architecture", "nights_per_visit", "apnoea_did", "apnoea_adjusted",
            "night_versus_day", "per_second_did", "per_second_vs_visit_means",
            "night_reliability")},
    })
    data["sleepcheck_apnoea_did"] = with_main_intervals(data["sleepcheck_apnoea_did"],
                                                        data["primary"])
    check_design_main_match(data)
    return data


def with_main_intervals(apnoea: pd.DataFrame, primary: pd.DataFrame) -> pd.DataFrame:
    """Script 14 bootstrapped the apnoea DiD again with its own seed; the paper quotes one
    interval per estimate, that of the main analysis."""
    main = primary[primary.modality.eq("sleep")].set_index("measurement").loc[apnoea.measurement]
    if not (np.allclose(apnoea.effect, main.effect, atol=1e-9)
            and np.array_equal(apnoea.n_pairs, main.n_pairs)):
        raise AssertionError("script 14 apnoea DiD differs from the main analysis")
    return apnoea.assign(ci_low=main.ci_low.to_numpy(), ci_high=main.ci_high.to_numpy())


def check_design_main_match(data: dict) -> None:
    """Script 13 rebuilds the main matches; its main rows must equal the paper's."""
    for modality, measurement in HEART_RATE_ROWS:
        rebuilt = one(data["design_calendar_time"], variant="main match", modality=modality,
                      measurement=measurement)
        main = semaglutide_did(data, modality, measurement)
        if not (np.allclose([rebuilt.effect, rebuilt.ci_low, rebuilt.ci_high],
                            [main.effect, main.ci_low, main.ci_high], atol=1e-9)
                and int(rebuilt.n_pairs) == int(main.n_pairs)):
            raise AssertionError(f"script 13 main match differs from the paper: {measurement}")


def one(frame: pd.DataFrame, **match) -> pd.Series:
    mask = np.ones(len(frame), dtype=bool)
    for column, value in match.items():
        mask &= frame[column].eq(value).to_numpy()
    if mask.sum() != 1:
        raise KeyError(f"{match}: {mask.sum()} rows")
    return frame[mask].iloc[0]


P_FLOOR = 0.001  # smaller p and q values print as "<0.001"


def ci_cell(effect: float, low: float, high: float, digits: int = 2) -> str:
    """Estimate and 95% CI for a table cell whose header already says "(95% CI)"."""
    return f"{msf.fixed(effect, digits)} ({msf.fixed(low, digits)} to {msf.fixed(high, digits)})"


def p_text(p: float) -> str:
    return f"<{P_FLOOR}" if p < P_FLOOR else f"{p:.3f}"


# --------------------------------------------------------------------------- tables

def baseline_outcome_rows(baseline: pd.DataFrame, cohort: str) -> list[str]:
    """Pre-visit outcome values by arm (scripts 09 and 12); outcomes were not matched on."""
    rows = baseline[baseline.cohort.eq(cohort)].set_index("measurement")
    lines = ["| *Baseline outcomes, not matched on (pairs)* | | | | |"]
    for measurement in BASELINE_ROWS[cohort]:
        r = rows.loc[measurement]
        label, unit, _ = msf.OUTCOMES[measurement]
        lines.append(f"| {label}, {unit} ({int(r.n_treated)}) | "
                     f"{r.treated_mean:.1f} ± {r.treated_sd:.1f} | "
                     f"{r.control_mean:.1f} ± {r.control_sd:.1f} | {r.smd:.3f} | |")
    return lines


def balance_section(name: str, initiators: str, balance: pd.DataFrame,
                    baseline: pd.DataFrame, cohort: str) -> str:
    """Covariates by arm after matching (mean ± SD or n (%)), SMD after and before matching,
    then the baseline outcomes. A covariate the match left out (the statin match's
    lipid-lowering therapy, which defines that exposure) is marked so."""
    rows = balance.set_index("covariate")
    n = int(rows.n_after_treated.max())
    lines = [f"| {name}, mean ± SD or n (%) | {initiators} (n={n}) | Matched controls (n={n}) | "
             "SMD after matching | SMD before matching |", "|---|---|---|---|---|"]
    for covariate, (label, binary) in TABLE1_ROWS.items():
        if covariate not in rows.index:
            lines.append(f"| {label} | not matched | not matched | | |")
            continue
        r = rows.loc[covariate]
        if binary:
            cells = [f"{round(r[f'after_{a}_mean'] * n)} ({100 * r[f'after_{a}_mean']:.1f}%)"
                     for a in ("treated", "control")]
        else:
            cells = [f"{r[f'after_{a}_mean']:.1f} ± {r[f'after_{a}_sd']:.1f}"
                     for a in ("treated", "control")]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {r.smd_after:.3f} | "
                     f"{r.smd_before:.3f} |")
    return "\n".join(lines + baseline_outcome_rows(baseline, cohort))


def table1(data: dict) -> str:
    sections = [
        balance_section("Sleep cohort", "Semaglutide initiators",
                        data["balance"][data["balance"].modality.eq("sleep")],
                        data["baseline_outcomes"], "sleep"),
        balance_section("Blood-pressure cohort", "Semaglutide initiators", data["balance_bp"],
                        data["baseline_outcomes"], "blood_pressure")]
    msf.export(pd.concat([data["balance"][data["balance"].modality.eq("sleep")],
                          data["balance_bp"]]), "table1_balance")
    msf.export(data["baseline_outcomes"], "table1_baseline_outcomes")
    return "\n\n".join(sections)


def table_s6_baseline(data: dict) -> str:
    """Baseline characteristics of the semaglutide ECG match and the three statin matches."""
    statin = data["statin_balance"]
    baseline = data["revision_baseline"]
    sections = [balance_section("Resting ECG cohort", "Semaglutide initiators",
                                data["ecg_balance"], baseline, "ecg")]
    for modality, name in [("sleep", "Statin, sleep cohort"),
                           ("blood_pressure", "Statin, blood-pressure cohort"),
                           ("ecg", "Statin, resting ECG cohort")]:
        sections.append(balance_section(name, "Statin initiators",
                                        statin[statin.modality.eq(modality)], baseline,
                                        f"statin_{modality}"))
    msf.export(pd.concat([data["ecg_balance"].assign(cohort="semaglutide"),
                          statin.assign(cohort="statin")]), "tableS3_balance")
    msf.export(baseline, "tableS3_baseline_outcomes")
    return "\n\n".join(sections)


def change_cells(r) -> str:
    """Pairs, initiator change, control change and DiD (95% CI) in the outcome's display units,
    unsigned; both changes take the decimals of the difference."""
    _, unit, scale = msf.OUTCOMES[r.measurement]
    digits = msf.native_digits(r.measurement, r.effect, r.ci_low, r.ci_high)
    did = msf.native_text(r.measurement, r.effect, r.ci_low, r.ci_high, signed=False)
    return (f"{r.n_pairs} | {msf.fixed(r.treated_delta * scale, digits)} | "
            f"{msf.fixed(r.control_delta * scale, digits)} | {did.removesuffix(f' {unit}')}")


def table_digits(r) -> int:
    """Two decimals for heart rate in bpm; the outcome's native decimals otherwise."""
    if msf.OUTCOMES[r.measurement][1] == "bpm":
        return 2
    return msf.native_digits(r.measurement, r.effect, r.ci_low, r.ci_high)


def semaglutide_did(data: dict, modality: str, measurement: str) -> pd.Series:
    """The primary DiD row: the main run, or the ECG's own match."""
    if modality == "ecg":
        return one(data["ecg"], measurement=measurement)
    return one(data["primary"], modality=modality, measurement=measurement)


def per_protocol_row(data: dict, modality: str, measurement: str) -> pd.Series:
    """Pairs whose initiator listed semaglutide at follow-up (script 09, and script 12 for the
    outcomes script 09 does not cover)."""
    both = pd.concat([data["per_protocol"], data["per_protocol_extra"]], ignore_index=True)
    return one(both, modality=modality, measurement=measurement)


def statin_row(data: dict, modality: str, measurement: str) -> pd.Series | None:
    statin = data["statin_did"]
    found = statin[statin.modality.eq(modality) & statin.measurement.eq(measurement)]
    return found.iloc[0] if len(found) == 1 else None


def table2_label(measurement: str) -> str:
    label, unit, _ = msf.OUTCOMES[measurement]
    post_hoc = " (post hoc)" if measurement == REM_MINUS_NREM else ""
    return f"{label}{post_hoc}, {unit}"


def table2(data: dict) -> str:
    """Heart-rate and ECG outcomes: arm changes, DiD, baseline-adjusted DiD (ANCOVA, script 12),
    per-protocol DiD and the statin negative control's DiD."""
    lines = ["| Outcome | Pairs | Initiator change | Control change | "
             "Difference-in-differences (95% CI) | Baseline-adjusted (95% CI) | "
             "Initiator listed semaglutide at follow-up (95% CI); pairs | "
             "Statin initiators (95% CI) |", "|---|---|---|---|---|---|---|---|"]
    records = []
    for modality, measurement in TABLE2_ROWS:
        r = semaglutide_did(data, modality, measurement)
        digits = table_digits(r)
        adjusted = one(data["ancova"], cohort="semaglutide", modality=modality,
                       measurement=measurement)
        if not np.isclose(adjusted.unadjusted_did, r.effect, atol=1e-9):
            raise AssertionError(f"{measurement}: ANCOVA pairs differ from the primary DiD")
        protocol = per_protocol_row(data, modality, measurement)
        statin = statin_row(data, modality, measurement)
        statin_cell = ("–" if statin is None
                       else ci_cell(statin.effect, statin.ci_low, statin.ci_high, digits))
        lines.append(f"| {table2_label(measurement)} | {change_cells(r)} | "
                     f"{ci_cell(adjusted.effect, adjusted.ci_low, adjusted.ci_high, digits)} | "
                     f"{ci_cell(protocol.effect, protocol.ci_low, protocol.ci_high, digits)}; "
                     f"{protocol.n_pairs} | {statin_cell} |")
        records.append({
            "modality": modality, "measurement": measurement, "n_pairs": r.n_pairs,
            "treated_delta": r.treated_delta, "control_delta": r.control_delta,
            "effect": r.effect, "ci_low": r.ci_low, "ci_high": r.ci_high,
            "adjusted_effect": adjusted.effect, "adjusted_ci_low": adjusted.ci_low,
            "adjusted_ci_high": adjusted.ci_high,
            "per_protocol_n_pairs": protocol.n_pairs, "per_protocol_effect": protocol.effect,
            "per_protocol_ci_low": protocol.ci_low, "per_protocol_ci_high": protocol.ci_high,
            **({} if statin is None else {
                "statin_n_pairs": statin.n_pairs, "statin_effect": statin.effect,
                "statin_ci_low": statin.ci_low, "statin_ci_high": statin.ci_high})})
    msf.export(pd.DataFrame(records), "table2_heart_rate")
    return "\n".join(lines)


# Screen outcomes other than heart rate that this paper interprets: exposure to the drug and sleep
# HRV. The rest of the screen is reported in the separate phenome-wide manuscript.
SCREEN_OUTCOMES_REPORTED = ["weight", "sitting_blood_pressure_systolic",
                            "neurokit_hrv_time_pnn20_during_rem",
                            "neurokit_hrv_time_pnn20_during_nrem"]


def other_outcomes(data: dict) -> pd.DataFrame:
    """The screen outcomes in SCREEN_OUTCOMES_REPORTED, in that order, with their significance
    under the hierarchical rule."""
    primary = data["primary"]
    listed = primary[primary.design_gate_pass
                     & primary.measurement.isin(SCREEN_OUTCOMES_REPORTED)]
    order = {m: i for i, m in enumerate(SCREEN_OUTCOMES_REPORTED)}
    return (listed.assign(order=listed.measurement.map(order))
            .sort_values("order").drop(columns="order"))


def table_s5_other_outcomes(data: dict) -> str:
    """Weight, systolic blood pressure and sleep pNN20 from the screen."""
    outcomes = other_outcomes(data)
    level = outcomes.within_family_level.iloc[0]
    lines = ["| Modality | Outcome | Pairs | Initiator change | Control change | "
             "Difference-in-differences (95% CI) | q | "
             f"Significant (q ≤ {level:.3f}) |", "|---|---|---|---|---|---|---|---|"]
    for r in outcomes.itertuples():
        label, unit, _ = msf.OUTCOMES[r.measurement]
        lines.append(f"| {msf.MODALITIES[r.modality]} | {label}, {unit} | {change_cells(r)} | "
                     f"{p_text(r.fdr_within_modality)} | "
                     f"{'yes' if r.claim_eligible else 'no'} |")
    msf.export(outcomes, "tableS8_other_outcomes")
    return "\n".join(lines)


def table_s3_replication(data: dict) -> str:
    """Heart-rate DiD by exposure cohort, and semaglutide minus statin."""
    rep = data["replication"]
    lines = ["| Cohort | Outcome | Pairs | Retention | Largest SMD | DiD, bpm (95% CI) |",
             "|---|---|---|---|---|---|"]
    for cohort in COHORTS.values():
        for modality, measurement in HEART_RATE_ROWS:
            r = one(rep, cohort=cohort, modality=modality, measurement=measurement)
            lines.append(f"| {cohort} | {msf.outcome_label(measurement)} | {r.n_pairs} | "
                         f"{r.retention:.2f} | {r.max_abs_smd:.3f} | "
                         f"{ci_cell(r.effect, r.ci_low, r.ci_high)} |")
    lines += ["", "| Outcome | Semaglutide minus statin, bpm (95% CI) | Bootstrap p |",
              "|---|---|---|"]
    for r in data["statin_contrast"].itertuples():
        lines.append(f"| {msf.outcome_label(r.measurement)} | "
                     f"{ci_cell(r.difference, r.ci_low, r.ci_high)} | {p_text(r.bootstrap_p)} |")
    lines += ["", "| Statin match outcome | Pairs | Initiator change, bpm (95% CI) | "
              "Control change, bpm (95% CI) | DiD, bpm (95% CI) |", "|---|---|---|---|---|"]
    arms = []
    for modality, measurement in HEART_RATE_ROWS:
        r = one(data["statin_did"], modality=modality, measurement=measurement)
        summary = one(rep, cohort=COHORTS["statin"], modality=modality, measurement=measurement)
        if not np.isclose(r.effect, summary.effect, atol=1e-9):
            raise AssertionError(f"statin {measurement}: run and replication summary differ")
        lines.append(f"| {msf.outcome_label(measurement)} | {r.n_pairs} | "
                     f"{ci_cell(r.treated_delta, r.treated_delta_ci_low, r.treated_delta_ci_high)} | "
                     f"{ci_cell(r.control_delta, r.control_delta_ci_low, r.control_delta_ci_high)} | "
                     f"{ci_cell(r.effect, r.ci_low, r.ci_high)} |")
        arms.append(r)
    msf.export(rep, "tableS4_replication")
    msf.export(data["statin_contrast"], "tableS4_semaglutide_minus_statin")
    msf.export(pd.DataFrame(arms), "tableS4_statin_arm_changes")
    return "\n".join(lines)


def table_s2_initiators(data: dict) -> str:
    """Initiators with and without paired sleep tests, at the last visit before the start."""
    rows = data["initiator_selection"]
    lines = ["| Characteristic | With paired sleep tests | Without | SMD |", "|---|---|---|---|"]
    for r in rows.itertuples():
        if r.kind == "continuous":
            cells = [f"{r.paired_mean:.1f} ± {r.paired_sd:.1f}",
                     f"{r.unpaired_mean:.1f} ± {r.unpaired_sd:.1f}", f"{r.smd:.2f}"]
        elif r.kind == "binary":
            cells = [f"{int(r.paired_n)} ({r.paired_pct:.1f}%)",
                     f"{int(r.unpaired_n)} ({r.unpaired_pct:.1f}%)", f"{r.smd:.2f}"]
        else:
            cells = [f"{int(r.paired_value)}", f"{int(r.unpaired_value)}", ""]
        lines.append(f"| {r.characteristic} | {' | '.join(cells)} |")
    msf.export(rows, "tableS2_initiators_with_without_sleep_pairs")
    return "\n".join(lines)


def architecture_row(label: str, r) -> str:
    return (f"| {label} | {r.n_pairs} | {msf.fixed(r.treated_delta, 2)} | "
            f"{msf.fixed(r.control_delta, 2)} | {ci_cell(r.effect, r.ci_low, r.ci_high)} | "
            f"{p_text(r.paired_t_p)} |")


def table_s4_sleep_architecture(data: dict) -> str:
    """Change in sleep architecture, the log-scale contrast, and whether the REM minus NREM
    rise tracks the pair's change in REM share or in wake to REM transitions."""
    lines = ["| Outcome | Pairs | Initiator change | Control change | "
             "Difference-in-differences (95% CI) | p |", "|---|---|---|---|---|---|"]
    for measurement, (label, unit) in ARCHITECTURE_LABELS.items():
        lines.append(architecture_row(f"{label}, {unit}",
                                      one(data["architecture"], measurement=measurement)))
    lines.append(architecture_row("REM minus NREM heart rate, log scale, %",
                                  data["log_contrast"].iloc[0]))
    lines += ["", "| REM minus NREM heart rate regressed on the pair's change in | Pairs | "
              "Slope (95% CI) | Intercept, bpm (95% CI) |", "|---|---|---|---|"]
    for r in data["architecture_tracking"].itertuples():
        lines.append(f"| {TRACKING_LABELS[r.measure]} | {r.n_pairs} | "
                     f"{ci_cell(r.slope, r.slope_ci_low, r.slope_ci_high, 3)} | "
                     f"{ci_cell(r.intercept, r.intercept_ci_low, r.intercept_ci_high)} |")
    msf.export(data["architecture"], "tableS7_sleep_architecture")
    msf.export(data["log_contrast"], "tableS7_log_contrast")
    msf.export(data["architecture_tracking"], "tableS7_tracking")
    return "\n".join(lines)


def months_cell(r) -> str:
    return f"{r.median_months:.1f} ({r.q25_months:.1f} to {r.q75_months:.1f})"


def table_s7_additional(data: dict) -> str:
    """Timing of the visits around the start, the DiD in pairs whose baseline visit was at most
    12 months before the start, the joint slopes on both intervals, the statin
    baseline-adjusted DiD and the quality-gated sleep heart rate (script 12, post hoc)."""
    lines = ["| Match | Interval | Initiators, months, median (IQR) | "
             "Controls, months, median (IQR) | Pairs |", "|---|---|---|---|---|"]
    timing = data["timing"]
    for modality, label in MATCH_LABELS.items():
        for interval, interval_label in TIMING_INTERVALS.items():
            initiator = one(timing, modality=modality, arm="initiator", interval=interval)
            control = (months_cell(one(timing, modality=modality, arm="control",
                                       interval=interval))
                       if interval == "baseline_to_follow_up" else "")
            lines.append(f"| {label} | {interval_label} | {months_cell(initiator)} | "
                         f"{control} | {initiator.n} |")
    lines += ["", "| Outcome | Pairs with baseline ≤12 months before the start (of all) | "
              "DiD, bpm (95% CI) | Slope per month, start to follow-up (95% CI) | "
              "Slope per month, baseline to start (95% CI) | Pairs in the joint model |",
              "|---|---|---|---|---|---|"]
    for r in data["recent_baseline"].itertuples():
        j = one(data["joint_slopes"], measurement=r.measurement)
        lines.append(
            f"| {msf.outcome_label(r.measurement)} | {r.n_pairs} (of {r.n_pairs_all}) | "
            f"{ci_cell(r.effect, r.ci_low, r.ci_high)} | "
            f"{ci_cell(j.slope_start_to_follow_up, j.slope_start_to_follow_up_ci_low, j.slope_start_to_follow_up_ci_high, 3)} | "
            f"{ci_cell(j.slope_baseline_to_start, j.slope_baseline_to_start_ci_low, j.slope_baseline_to_start_ci_high, 3)} | "
            f"{j.n_pairs} |")
    lines += ["", "| Statin match outcome | Pairs | DiD (95% CI) | "
              "Baseline-adjusted (95% CI) |", "|---|---|---|---|"]
    for modality, measurement in TABLE2_ROWS:
        r = statin_row(data, modality, measurement)
        adjusted = one(data["ancova"], cohort="statin", modality=modality,
                       measurement=measurement)
        digits = table_digits(r)
        lines.append(f"| {table2_label(measurement)} | {r.n_pairs} | "
                     f"{ci_cell(r.effect, r.ci_low, r.ci_high, digits)} | "
                     f"{ci_cell(adjusted.effect, adjusted.ci_low, adjusted.ci_high, digits)} |")
    gated = data["quality_gated"].iloc[0]
    lines += ["", "| Sleep heart rate | Pairs | DiD, bpm (95% CI) | "
              "Nights of the pairs' visits below the quality gate |", "|---|---|---|---|",
              f"| Main analysis | {int(gated.primary_n_pairs)} | "
              f"{ci_cell(*semaglutide_ci(data, 'sleep', SLEEP_HR))} | |",
              f"| Nights with heart-rate quality <50 excluded | {gated.n_pairs} | "
              f"{ci_cell(gated.effect, gated.ci_low, gated.ci_high)} | "
              f"{int(gated.pair_visit_nights_gated)} |"]
    msf.export(timing, "tableS9_timing")
    msf.export(data["recent_baseline"], "tableS9_recent_baseline")
    msf.export(data["joint_slopes"], "tableS9_joint_timing_slopes")
    msf.export(data["ancova"], "tableS9_baseline_adjusted")
    msf.export(data["quality_gated"], "tableS9_quality_gated_sleep_hr")
    return "\n".join(lines)


def yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


def did_pairs_cell(r) -> str:
    """"estimate (low to high); pairs" in bpm."""
    return f"{ci_cell(r.effect, r.ci_low, r.ci_high)}; {int(r.n_pairs)}"


def matching_text(retention: float, max_abs_smd: float, criteria_met: bool) -> str:
    return f"{retention:.2f}; {max_abs_smd:.3f}; {yes_no(criteria_met)}"


def design_variant_rows(frame: pd.DataFrame, **match) -> list[pd.Series]:
    """One row per design outcome (clinic pulse, ECG, sleep heart rate) of a script 13 file."""
    return [one(frame, modality=modality, measurement=measurement, **match)
            for modality, measurement in DESIGN_OUTCOMES]


def design_row(label: str, rows: list[pd.Series]) -> str:
    cells = " | ".join(did_pairs_cell(r) for r in rows)
    matching = " / ".join(matching_text(r.retention, r.max_abs_smd, r.gate_pass) for r in rows)
    return f"| {label} | {cells} | {matching} |"


def rematched(data: dict, cohort: str, modality: str, measurement: str) -> pd.Series:
    """Refit-and-rematch bootstrap row (script 13; the semaglutide sleep rows from script
    02), checked against the fixed-match estimate it reports."""
    r = one(data["design_rematched_bootstrap"], cohort=cohort, modality=modality,
            estimand=measurement)
    fixed = (semaglutide_did(data, modality, measurement) if cohort == "semaglutide"
             else statin_row(data, modality, measurement))
    if not (np.isclose(r.observed_estimate, fixed.effect, atol=1e-9)
            and int(r.observed_n_pairs) == int(fixed.n_pairs)):
        raise AssertionError(f"rematched bootstrap differs from the {cohort} match: {measurement}")
    return r


def statin_gate(data: dict, modality: str) -> pd.Series:
    rep = data["replication"]
    return rep[rep.cohort.eq(COHORTS["statin"]) & rep.modality.eq(modality)].iloc[0]


def drug_change_cell(r, change: str) -> str:
    return f"{getattr(r, f'pct_{change}'):.1f} ({int(getattr(r, f'n_{change}'))})"


def table_s5_design_checks(data: dict) -> str:
    """Design checks of the resting and sleep heart-rate estimates (script 13, post hoc):
    calendar-time matching, heart-rate-modifying drugs, refit-and-rematch bootstrap, later
    semaglutide initiators as controls, E-values, the statin checks and the drug starts."""
    header = " | ".join(f"{msf.outcome_label(m)}, bpm (95% CI); pairs" for _, m in DESIGN_OUTCOMES)
    lines = [f"| Analysis | {header} | Retention; largest absolute SMD; criteria met "
             "(pulse / ECG / sleep) |", "|---|---|---|---|---|"]
    calendar = data["design_calendar_time"]
    lines.append(design_row("Main analysis", design_variant_rows(calendar, variant="main match")))
    for variant, label in CALENDAR_VARIANTS.items():
        lines.append(design_row(label, design_variant_rows(calendar, variant=variant)))
    lines.append(design_row("Users of heart-rate-modifying drugs excluded (no rematching)",
                            design_variant_rows(data["design_hr_drug_exclusion"])))
    boot = [rematched(data, "semaglutide", modality, measurement)
            for modality, measurement in DESIGN_OUTCOMES]
    cells = " | ".join(f"{msf.fixed(r.bootstrap_ci_low, 2)} to {msf.fixed(r.bootstrap_ci_high, 2)}"
                       for r in boot)
    medians = " / ".join(str(int(r.median_matched_pairs)) for r in boot)
    lines.append(f"| Propensity model refit and rematched in each of "
                 f"{int(boot[0].bootstrap_replicates_estimable)} bootstrap samples (95% CI only) | "
                 f"{cells} | median pairs {medians} |")
    lines.append(design_row("Controls restricted to later semaglutide initiators",
                            design_variant_rows(data["design_future_initiators"])))
    e_values = [one(data["design_e_values"], modality=modality, measurement=measurement)
                for modality, measurement in DESIGN_OUTCOMES]
    cells = " | ".join(f"{r.e_value_estimate:.2f} / {r.e_value_ci_bound:.2f}" for r in e_values)
    lines.append(f"| E-value, point estimate / CI bound nearer the null | {cells} | |")

    ldl = data["design_statin_ldl"].iloc[0]
    lines += ["", "| Statin negative control | Pairs | DiD (95% CI) | "
              "Refit-and-rematch bootstrap 95% CI | Retention; largest absolute SMD; "
              "criteria met |", "|---|---|---|---|---|",
              f"| LDL cholesterol, mg/dL | {int(ldl.n_pairs)} | "
              f"{ci_cell(ldl.effect, ldl.ci_low, ldl.ci_high)} | | "
              f"{matching_text(ldl.retention, ldl.max_abs_smd, ldl.gate_pass)} |"]
    for modality, measurement in [("blood_pressure", PULSE), ("sleep", SLEEP_HR)]:
        r = statin_row(data, modality, measurement)
        boot = rematched(data, "statin", modality, measurement)
        gate = statin_gate(data, modality)
        lines.append(f"| {table2_label(measurement)} | {int(r.n_pairs)} | "
                     f"{ci_cell(r.effect, r.ci_low, r.ci_high)} | "
                     f"{msf.fixed(boot.bootstrap_ci_low, 2)} to "
                     f"{msf.fixed(boot.bootstrap_ci_high, 2)} | "
                     f"{matching_text(gate.retention, gate.max_abs_smd, gate.design_gate_pass)} |")

    changes = data["design_hr_drug_changes"]
    lines += ["", "| Drug class, between the two visits | Started, initiators, % (n) | "
              "Started, controls, % (n) | Stopped, initiators, % (n) | "
              "Stopped, controls, % (n) |", "|---|---|---|---|---|"]
    for modality, measurement in DESIGN_OUTCOMES:
        match = changes[changes.modality.eq(modality)]
        initiators = match[match.arm.eq("initiator")].iloc[0]
        controls = match[match.arm.eq("control")].iloc[0]
        lines.append(f"| *{msf.outcome_label(measurement)} match: {int(initiators.n)} pairs; "
                     "medication record at both visits, "
                     f"{int(initiators.n_reporting_any_medication_both_visits)} initiators and "
                     f"{int(controls.n_reporting_any_medication_both_visits)} controls* "
                     "| | | | |")
        for drug, label in DRUG_CLASSES.items():
            i = one(match, arm="initiator", drug_class=drug)
            c = one(match, arm="control", drug_class=drug)
            lines.append(f"| {label} | {drug_change_cell(i, 'started')} | "
                         f"{drug_change_cell(c, 'started')} | {drug_change_cell(i, 'stopped')} | "
                         f"{drug_change_cell(c, 'stopped')} |")
    for name in ("calendar_time", "hr_drug_exclusion", "rematched_bootstrap",
                 "future_initiators", "e_values", "statin_ldl", "hr_drug_changes"):
        msf.export(data[f"design_{name}"], f"tableS5_{name}")
    return "\n".join(lines)


def mean_sd_cell(mean: float, sd: float, n: int, digits: int) -> str:
    return f"{mean:.{digits}f} ± {sd:.{digits}f} ({int(n)})"


def table_s6_sleep_checks(data: dict) -> str:
    """Sleep checks on the matched sleep pairs (script 14, post hoc): baseline architecture
    and apnoea by arm, the apnoea DiD and the heart-rate DiD adjusted for it, night versus
    day, per-second recordings, and night-to-night reliability."""
    baseline = data["sleepcheck_baseline_architecture"]
    lines = ["| Baseline measure | Initiators, mean ± SD (n) | Controls, mean ± SD (n) | SMD |",
             "|---|---|---|---|"]
    for measurement, (label, unit) in SLEEP_BASELINE_LABELS.items():
        r = one(baseline, measurement=measurement)
        digits = 2 if measurement in FEW_PER_NIGHT else 1
        lines.append(f"| {label}, {unit} | "
                     f"{mean_sd_cell(r.initiator_mean, r.initiator_sd, r.initiator_n, digits)} | "
                     f"{mean_sd_cell(r.control_mean, r.control_sd, r.control_n, digits)} | "
                     f"{r.smd:.3f} |")

    lines += ["", "| Apnoea index, events/h | Pairs | DiD (95% CI) |", "|---|---|---|"]
    for r in data["sleepcheck_apnoea_did"].itertuples():
        lines.append(f"| {APNOEA_LABELS[r.measurement]} | {r.n_pairs} | "
                     f"{ci_cell(r.effect, r.ci_low, r.ci_high)} |")
    adjusted = data["sleepcheck_apnoea_adjusted"]
    lines += ["", "| Outcome, bpm | Pairs | DiD, unadjusted, same pairs | "
              "DiD adjusted for change in AHI (95% CI) | Slope per event/h of AHI change (95% CI) | "
              "DiD adjusted for change in ODI (95% CI) | Slope per event/h of ODI change (95% CI) |",
              "|---|---|---|---|---|---|---|"]
    for measurement in (SLEEP_HR, REM, NREM, REM_MINUS_NREM):
        ahi = one(adjusted, measurement=measurement, adjusted_for="ahi_did")
        odi = one(adjusted, measurement=measurement, adjusted_for="odi_did")
        if ahi.n_pairs != odi.n_pairs:
            raise AssertionError(f"AHI and ODI adjustments use different pairs: {measurement}")
        lines.append(
            f"| {msf.outcome_label(measurement)} | {ahi.n_pairs} | "
            f"{msf.fixed(ahi.unadjusted_did_same_pairs, 2)} | "
            f"{ci_cell(ahi.intercept, ahi.intercept_ci_low, ahi.intercept_ci_high)} | "
            f"{ci_cell(ahi.slope_per_unit, ahi.slope_ci_low, ahi.slope_ci_high, 3)} | "
            f"{ci_cell(odi.intercept, odi.intercept_ci_low, odi.intercept_ci_high)} | "
            f"{ci_cell(odi.slope_per_unit, odi.slope_ci_low, odi.slope_ci_high, 3)} |")

    night_day = data["sleepcheck_night_versus_day"]
    lines += ["", "| Sleep pairs with the daytime measure at both visits | Pairs | "
              "Daytime heart rate DiD, bpm (95% CI) | Sleep heart rate DiD, bpm (95% CI) | "
              "Sleep minus daytime DiD, bpm (95% CI) |", "|---|---|---|---|---|"]
    for daytime in (PULSE, ECG_HR):
        rows = [one(night_day, daytime_measure=daytime, measurement=measurement)
                for measurement in (daytime, SLEEP_HR, f"sleep_minus_{daytime}")]
        if len({r.n_pairs for r in rows}) != 1:
            raise AssertionError(f"night versus day rows use different pairs: {daytime}")
        cells = " | ".join(ci_cell(r.effect, r.ci_low, r.ci_high) for r in rows)
        lines.append(f"| {msf.outcome_label(daytime)} | {rows[0].n_pairs} | {cells} |")

    per_second = data["sleepcheck_per_second_did"]
    versus = data["sleepcheck_per_second_vs_visit_means"]
    lines += ["", "| Per-second recordings | Pairs | DiD, bpm (95% CI) | "
              "Minus whole-night REM minus NREM DiD, same pairs (95% CI) |",
              "|---|---|---|---|"]
    for measurement, label in PER_SECOND_ROWS.items():
        r = one(per_second, measurement=measurement)
        contrast = versus[versus.measurement.eq(measurement)]
        difference = (ci_cell(*contrast[["difference", "difference_ci_low",
                                          "difference_ci_high"]].iloc[0])
                      if len(contrast) else "")
        lines.append(f"| {label} | {r.n_pairs} | {ci_cell(r.effect, r.ci_low, r.ci_high)} | "
                     f"{difference} |")

    lines += ["", "| Nightly measure | Visits | Nights | ICC (95% CI) | Night-to-night SD, bpm | "
              "Between-visit SD, bpm | Reliability of the visit mean (mean nights) |",
              "|---|---|---|---|---|---|---|"]
    for r in data["sleepcheck_night_reliability"].itertuples():
        lines.append(f"| {RELIABILITY_ROWS[r.measure]} | {r.n_visits} | {r.n_nights} | "
                     f"{ci_cell(r.icc1, r.icc1_ci_low, r.icc1_ci_high)} | "
                     f"{r.night_to_night_sd:.2f} | {r.between_visit_sd:.2f} | "
                     f"{r.visit_mean_reliability:.2f} ({r.mean_nights_per_visit:.2f}) |")
    for name in ("baseline_architecture", "nights_per_visit", "apnoea_did", "apnoea_adjusted",
                 "night_versus_day", "per_second_did", "per_second_vs_visit_means",
                 "night_reliability"):
        msf.export(data[f"sleepcheck_{name}"], f"tableS6_{name}")
    return "\n".join(lines)


def semaglutide_ci(data: dict, modality: str, measurement: str) -> tuple[float, float, float]:
    r = semaglutide_did(data, modality, measurement)
    return r.effect, r.ci_low, r.ci_high


# --------------------------------------------------------------------------- figures

COVARIATE_GROUPS = {  # schematic box -> covariates, in display order
    "Demographics": ["age", "gender"],
    "Body size": ["bmi", "waist_circumference"],
    "Clinical history": ["diabetic", "prediabetic", "hba1c_missing", "smoking",
                         "on_antihypertensive", "on_lipid_lowering"],
    "Study design": ["visit_pair"],
}
COVARIATE_LABELS = {**{k: v[0] for k, v in TABLE1_ROWS.items()}, "gender": "Sex",
                    "age": "Age", "bmi": "Body-mass index",
                    "waist_circumference": "Waist circumference",
                    "visit_pair": "Same pair of study visits"}
STAGE_LEVELS = {"wake": 3, "rem": 2, "light": 1, "deep": 0}
NREM_STAGES = ("light", "deep")
# Print sizes at the 7-inch page width: nothing below 7 pt after reproduction.
SMALL_FONT, LABEL_FONT, HEADING_FONT, PANEL_FONT = 7, 8, 9, 10
DOM_TEXT = {"font.size": SMALL_FONT, "axes.labelsize": LABEL_FONT,
            "xtick.labelsize": SMALL_FONT, "ytick.labelsize": SMALL_FONT,
            "legend.fontsize": SMALL_FONT, "legend.title_fontsize": SMALL_FONT}




def panel_label(ax: plt.Axes, text: str, x: float = 0.0, y: float = 1.02) -> None:
    """Bold panel letter: x in figure fraction (labels of one column line up), y in axes."""
    from matplotlib.transforms import blended_transform_factory
    ax.text(x, y, text, transform=blended_transform_factory(ax.figure.transFigure, ax.transAxes),
            fontsize=PANEL_FONT, fontweight="bold", va="bottom", ha="left")


ROBUSTNESS_LABELS = {  # sleep_robustness analysis -> plain figure label
    "Primary match": "Main analysis",
    "Rematched bootstrap (refit and rematch)": "Propensity model refit in each bootstrap",
    "Heart-rate-modifying drugs excluded": "Users of heart-rate-modifying drugs excluded",
    "Calendar-aligned (6-month blocks)": "Controls matched on calendar time (6 mo)",
    "Calendar-aligned (12-month blocks)": "Controls matched on calendar time (12 mo)",
    "Adjusted for weight change": "Adjusted for weight change",
    "Diabetes by self-report only": "Diabetes defined by self-report",
    "Diabetes excluded": "Participants with diabetes excluded",
}


def sleep_traces() -> dict:
    import json
    manifest = json.loads((SLEEP_TRACES / "manifest.json").read_text())
    if manifest["final_tabular_run"] != str(msf.FINAL_RUN.relative_to(paths.OUTPUTS)):
        raise AssertionError("sleep traces were built from a different run than the paper")
    return {"manifest": manifest,
            "night": msf.read(SLEEP_TRACES / "exemplar_night.csv"),
            "curves": msf.read(SLEEP_TRACES / "rem_episode_curves.csv"),
            "episode_change": msf.read(SLEEP_TRACES / "rem_episode_change_curves.csv")}


def per_pair_sleep_did(data: dict, measurement: str) -> dict[str, np.ndarray]:
    """Pair-level sleep DiD per cohort: plotted, never exported (source data carries a
    summary). Each cohort's mean must equal its reported estimate."""
    sources = {"semaglutide": data["dose_pairs"].query("modality == 'sleep'"),
               "statin": msf.read(CREDIBILITY / "statin_sleep_per_pair.csv")}
    estimates = heart_rate_estimates(data).query("measurement == @measurement")
    per_pair = {}
    for cohort, frame in sources.items():
        values = np.sort(frame.loc[frame.measurement.eq(measurement), "did"].dropna()
                         .to_numpy(float))
        reported = estimates.set_index("analysis").loc[cohort]
        if len(values) != reported.n_pairs or not np.isclose(values.mean(), reported.effect):
            raise AssertionError(f"{cohort}: per-pair {measurement} differs from its run")
        per_pair[cohort] = values
    return per_pair


def forest_label(measurement: str) -> str:
    """Outcome label for forest rows; the post hoc contrast says so."""
    label = msf.outcome_label(measurement)
    return f"{label}\n(post hoc)" if measurement == REM_MINUS_NREM else label


# --------------------------------------------------------------------------- figure 1

def covariate_boxes(ax: plt.Axes, manifest: dict) -> None:
    """The matching covariates, read from the run's manifest; squares exact, circles propensity."""
    from matplotlib.patches import FancyBboxPatch
    exact = set(manifest["exact_blocks"]) | ({"visit_pair"} if "pre_stage"
                                             in manifest["exact_blocks"] else set())
    known = set(manifest["match_covariates"]) | {"visit_pair"}
    listed = {c for group in COVARIATE_GROUPS.values() for c in group}
    if known != listed:
        raise AssertionError(f"schematic covariates {listed} differ from the match {known}")
    left, right, width, top, gap, row, header = 6.25, 8.75, 2.35, 3.62, 0.12, 0.33, 0.42
    columns = {left: ["Demographics", "Body size", "Study design"],
               right: ["Clinical history"]}
    column_bottom = top - sum(header + row * len(COVARIATE_GROUPS[g]) + 0.1 + gap
                              for g in columns[left]) + gap
    for x, groups in columns.items():
        y_top = top
        for group in groups:
            items = COVARIATE_GROUPS[group]
            height = (top - column_bottom if x == right
                      else header + row * len(items) + 0.1)
            ax.add_patch(FancyBboxPatch((x, y_top - height), width, height,
                                        boxstyle="round,pad=0,rounding_size=0.12",
                                        facecolor=BOX_FILL, edgecolor="none"))
            ax.text(x + 0.1, y_top - 0.08, group, fontsize=LABEL_FONT, fontweight="bold",
                    va="top")
            for i, covariate in enumerate(items):
                yi = y_top - header - row * (i + 0.5)
                ax.plot(x + 0.19, yi, "s" if covariate in exact else "o", markersize=3.5,
                        color="black",
                        markerfacecolor="black" if covariate in exact else "white",
                        markeredgewidth=0.7)
                ax.text(x + 0.36, yi, COVARIATE_LABELS[covariate], fontsize=SMALL_FONT,
                        va="center")
            y_top -= height + gap
    ax.text(left, 4.5, "Matched covariates", fontsize=HEADING_FONT, fontweight="bold",
            va="top")
    for y, marker, face, meaning in [
            (4.07, "s", "black", "matched exactly (also in the propensity score)"),
            (3.84, "o", "white", "propensity score only")]:
        ax.plot(left + 0.1, y, marker, markersize=3.5, color="black", markerfacecolor=face,
                markeredgewidth=0.7)
        ax.text(left + 0.27, y, meaning, fontsize=SMALL_FONT, va="center")


def design_panel(ax: plt.Axes, manifest: dict) -> None:
    """Panel a: the matched before/after design, the comparisons and the matching covariates."""
    ax.set_xlim(0, 11.1)
    ax.set_ylim(0.0, 4.5)
    ax.axis("off")
    ax.text(0.0, 4.5, "Matched before/after comparison", fontsize=HEADING_FONT,
            fontweight="bold", va="top")
    before_x, start_x, after_x, arrow_from, arrow_to = 2.45, 3.85, 5.25, 1.7, 6.0
    arms = [(3.15, "Semaglutide\ninitiators", "", BEFORE_DRUG, msf.DRUG,
             ("Visit before\ninitiation", "Semaglutide\nstarts", "Visit after\ninitiation")),
            (1.6, "Matched\ncontrols", "(no GLP-1 through\nfollow-up)", msf.NEUTRAL, msf.NEUTRAL,
             ("Visit 1", "No GLP-1\ndrug", "Visit 2"))]
    for y, name, note, before, after, labels in arms:
        ax.text(0.0, y + (0.22 if note else 0.0), name, fontsize=LABEL_FONT, fontweight="bold",
                va="center")
        if note:
            ax.text(0.0, y - 0.2, note, fontsize=SMALL_FONT, va="top")
        ax.annotate("", xy=(arrow_to, y), xytext=(arrow_from, y),
                    arrowprops=dict(arrowstyle="-|>", linewidth=1.0, color=after))
        for x, color, label in [(before_x, before, labels[0]), (after_x, after, labels[2])]:
            ax.plot(x, y, "o", markersize=10, color=color, markeredgewidth=0, zorder=3)
            ax.text(x, y - 0.3, label, fontsize=SMALL_FONT, ha="center", va="top")
        ax.plot(start_x, y, marker="|" if y > 2 else "x", markersize=10 if y > 2 else 6,
                markeredgewidth=1.6, color="black", zorder=4)
        ax.text(start_x, y - 0.3, labels[1], fontsize=SMALL_FONT, ha="center", va="top")
    ax.annotate("", xy=(after_x, 3.6), xytext=(start_x, 3.6),
                arrowprops=dict(arrowstyle="<->", linewidth=0.6))
    ax.text((start_x + after_x) / 2, 3.65, "≥3 months", fontsize=SMALL_FONT, ha="center",
            va="bottom")
    for x in (before_x, after_x):
        ax.plot([x, x], [1.75, 2.3], color="black", linestyle=":", linewidth=0.7)
    ax.text(0.0, 0.35, "Same design, as a check: statin initiators (negative control;\n"
            "lipid-lowering therapy not matched).", fontsize=SMALL_FONT, va="center",
            style="italic")
    covariate_boxes(ax, manifest)


FOREST_ROWS = {PULSE: 6.0, ECG_HR: 5.0, SLEEP_HR: 4.0, REM: 3.0, NREM: 2.0,
               REM_MINUS_NREM: 0.0}  # y position; the gap below NREM holds the band's label
FOREST_COHORTS = {"semaglutide": ("Semaglutide initiators", 0.2, msf.DRUG),
                  "statin": ("Statin initiators (negative control)", -0.2, STATIN)}


def estimate_column(ax: plt.Axes, estimates: pd.DataFrame, top: float) -> None:
    """Estimate, 95% CI and pairs beside each interval, right of the forest."""
    ax.text(1.03, top, "bpm (95% CI); pairs", transform=ax.get_yaxis_transform(),
            va="bottom", fontsize=SMALL_FONT, fontweight="bold")
    for r in estimates.itertuples():
        _, offset, color = FOREST_COHORTS[r.analysis]
        ax.text(1.03, FOREST_ROWS[r.measurement] + offset,
                f"{ci_cell(r.effect, r.ci_low, r.ci_high)}; {r.n_pairs}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=SMALL_FONT,
                color=darker(color, 0.35))


def resting_forest_panel(ax: plt.Axes, estimates: pd.DataFrame) -> None:
    """Panel b: semaglutide and statin DiD for every heart-rate outcome, with the estimates."""
    for r in estimates.itertuples():
        _, offset, color = FOREST_COHORTS[r.analysis]
        msf.interval(ax, FOREST_ROWS[r.measurement] + offset, r.effect, r.ci_low, r.ci_high,
                     color=color, filled=r.design_gate_pass, size=3.2)
    for label, _, color in FOREST_COHORTS.values():
        ax.plot([], [], "o", color=color, markersize=3.2, label=label)
    msf.zero_line(ax)
    ax.set_yticks(list(FOREST_ROWS.values()), [forest_label(m) for m in FOREST_ROWS])
    ax.set_ylim(-0.6, max(FOREST_ROWS.values()) + 0.5)
    estimate_column(ax, estimates, top=max(FOREST_ROWS.values()) + 0.5)
    ax.set_xlabel("Difference-in-differences (bpm, 95% CI)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False,
              handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2)
    msf.despine(ax)


def figure1(data: dict) -> None:
    """Design, and heart rate after semaglutide versus the statin negative control."""
    manifest = sleep_traces()["manifest"]
    estimates = heart_rate_estimates(data)
    msf.export(pd.DataFrame([manifest]).drop(columns=["created_utc", "script_sha256"]),
               "figure1_a_design")
    msf.export(estimates, "figure1_b_semaglutide_statin")

    fig = plt.figure(figsize=(msf.PAGE_WIDTH_IN, 5.2))
    ax = fig.add_axes((0.035, 0.585, 0.965, 0.405))
    design_panel(ax, manifest)
    panel_label(ax, "a", y=0.94)
    # The forest's outcome labels fill the left margin; the estimates sit to its right.
    ax = fig.add_axes((0.29, 0.07, 0.42, 0.41))
    resting_forest_panel(ax, estimates)
    panel_label(ax, "b", y=1.06)
    msf.save(fig, "figure1_heart_rate")


# --------------------------------------------------------------------------- figure 2

def episode_axis(ax: plt.Axes) -> None:
    """x axis of the whole-episode profiles: 5 minutes before onset at -1..0, the
    REM episode stretched over 0..2 (shaded), 5 minutes after its end at 2..3."""
    ax.axvspan(0, 2, color=BOX_FILL, linewidth=0, zorder=0)
    ax.text(1, 0.97, "REM episode", transform=ax.get_xaxis_transform(), ha="center",
            va="top", fontsize=SMALL_FONT)
    ax.set_xlim(-1, 3)
    ax.set_xticks([-1, 0, 1, 2, 3], ["\u22125 min", "Onset", "50%", "End", "+5 min"])
    ax.set_xlabel("Time across the REM episode")


def rem_episode_change_panel(ax: plt.Axes, change: pd.DataFrame, manifest: dict) -> None:
    """Panel a: change between visits in heart rate across the whole REM episode, each episode
    stretched to a common length, with 5 minutes either side; zero before onset."""
    styles = {"initiator": (msf.DRUG, "Semaglutide initiators"),
              "control": (msf.NEUTRAL, "Matched controls")}
    episode_axis(ax)
    for arm, (color, label) in styles.items():
        frame = change[change.arm.eq(arm)].sort_values("x")
        ax.fill_between(frame.x, frame["mean"] - frame["sem"], frame["mean"] + frame["sem"],
                        color=color, alpha=0.2, linewidth=0)
        ax.plot(frame.x, frame["mean"], color=color, linewidth=0.9, label=label)
    msf.zero_line(ax, vertical=False)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.5))
    ax.set_ylabel("Δ heart rate (bpm)")
    ax.set_ylim(-0.75, 1.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1.2,
              borderaxespad=0.2, title=f"{manifest['remlock_pairs']} matched pairs",
              title_fontsize=SMALL_FONT, alignment="left")
    msf.despine(ax)


def sleep_contrast_panel(ax: plt.Axes, per_pair: dict[str, np.ndarray],
                         estimates: pd.DataFrame, measurement: str, xlabel: str) -> None:
    """Per-pair DiD of one sleep measurement, semaglutide and statin, with the estimate and its
    95% CI drawn in black over each cloud and printed to the right."""
    rng = np.random.default_rng(0)
    rows = estimates[estimates.measurement.eq(measurement)].set_index("analysis")
    cohorts = {"semaglutide": ("Semaglutide", msf.DRUG, 1), "statin": ("Statin", STATIN, 0)}
    for cohort, (_, color, y) in cohorts.items():
        values = per_pair[cohort]
        ax.scatter(values, y + rng.uniform(-0.28, 0.28, len(values)), s=5, color=color,
                   alpha=0.5, linewidths=0, zorder=1)
        r = rows.loc[cohort]
        ax.errorbar(r.effect, y, xerr=[[r.effect - r.ci_low], [r.ci_high - r.effect]],
                    fmt="o", markersize=3.5, color="black", elinewidth=1.2, capsize=3,
                    capthick=1.2, zorder=3)
        ax.text(1.03, y, f"{ci_cell(r.effect, r.ci_low, r.ci_high)}\n{r.n_pairs} pairs",
                transform=ax.get_yaxis_transform(), fontsize=SMALL_FONT, va="center")
    msf.zero_line(ax)
    reach = 1.05 * max(np.abs(v).max() for v in per_pair.values())
    ax.set_xlim(-reach, reach)
    ax.set_yticks([1, 0], [cohorts[k][0] for k in cohorts])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel(xlabel)
    msf.despine(ax)


def robustness_panel(ax: plt.Axes, robustness: pd.DataFrame) -> None:
    """Panel c: the primary REM-minus-NREM estimate under alternative designs."""
    y = np.arange(len(robustness))[::-1]
    for yi, r in zip(y, robustness.itertuples()):
        msf.interval(ax, yi, r.effect, r.ci_low, r.ci_high, color=msf.DRUG,
                     filled=bool(r.design_gate_pass))
        ax.text(1.03, yi, f"n = {r.n_pairs}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=SMALL_FONT)
    ax.set_xlim(0, 1.05 * robustness.ci_high.max())
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))
    ax.set_yticks(y, [ROBUSTNESS_LABELS[a] for a in robustness.analysis])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlabel("REM minus NREM heart rate,\ndifference-in-differences (bpm, 95% CI)")
    ax.plot([], [], "o", color=msf.DRUG, markerfacecolor="white", markersize=3.2,
            label="Matching criteria not met")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), handlelength=1,
              handletextpad=0.4, borderaxespad=0.2)
    msf.despine(ax)


def figure2(data: dict) -> None:
    """Heart rate during sleep: one initiator's nights, the per-pair sleep heart-rate DiD
    against the statin control, and the REM-onset curves."""
    traces = sleep_traces()
    per_pair = per_pair_sleep_did(data, SLEEP_HR)
    estimates = heart_rate_estimates(data)
    msf.export(per_pair_summary(per_pair), "figure2_b_per_pair_summary")
    msf.export(estimates[estimates.measurement.eq(SLEEP_HR)], "figure2_b_estimates")
    msf.export(traces["curves"], "figure2_c_rem_episode_curves")

    fig = plt.figure(figsize=(msf.PAGE_WIDTH_IN, 5.4))
    # The left margin holds the hypnogram labels, so the panel letters sit at the figure edge.
    grid = fig.add_gridspec(1, 1, left=0.21, right=0.88, top=0.98, bottom=0.5)
    axes = exemplar_panel(fig, grid[0], traces["night"], traces["manifest"])
    panel_label(axes[0], "a", y=1.0)
    ax = fig.add_axes((0.13, 0.08, 0.22, 0.3))
    sleep_contrast_panel(ax, per_pair, estimates, SLEEP_HR,
                         "Sleep heart rate,\ndifference-in-differences (bpm)")
    panel_label(ax, "b", y=1.06)
    ax = fig.add_axes((0.6, 0.08, 0.25, 0.3))
    remlock_panel(ax, traces["curves"], traces["manifest"])
    panel_label(ax, "c", x=0.5, y=1.06)
    msf.save(fig, "figure2_sleep_heart_rate")


def per_pair_summary(per_pair: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame([{"cohort": cohort, "n_pairs": len(values), "mean": values.mean(),
                          **{f"q{q}": np.quantile(values, q / 100) for q in (5, 25, 50, 75, 95)}}
                         for cohort, values in per_pair.items()])


# --------------------------------------------------------------------------- supplement

def sleep_span(frame: pd.DataFrame) -> pd.DataFrame:
    """The recording from the first to the last sleep (non-wake) epoch: drops the wake
    before sleep onset and after the final awakening, where movement corrupts heart rate."""
    asleep = frame.hours[~frame.stage.eq("wake")]
    return frame[frame.hours.between(asleep.min(), asleep.max())]


def asleep_mean(frame: pd.DataFrame) -> float:
    """The night's mean heart rate while asleep (REM and NREM epochs), the exemplar's rule."""
    return frame.loc[frame.stage.eq("rem") | frame.stage.isin(NREM_STAGES), "heart_rate"].mean()


def stage_means_text(frame: pd.DataFrame) -> str:
    rem = frame.loc[frame.stage.eq("rem"), "heart_rate"].mean()
    nrem = frame.loc[frame.stage.isin(NREM_STAGES), "heart_rate"].mean()
    return f"Asleep {asleep_mean(frame):.0f}\nREM {rem:.0f}\nNREM {nrem:.0f}"


def exemplar_panel(fig: plt.Figure, cell, night: pd.DataFrame, manifest: dict) -> list:
    """One initiator's hypnograms before and after initiation, and the heart-rate trace while
    asleep with the night's mean sleep heart rate (script 10 picks the initiator whose sleep
    heart-rate change is closest to the arm mean, with no condition on its sign)."""
    grid = cell.subgridspec(3, 1, height_ratios=[0.6, 0.6, 1.4], hspace=0.12)
    colors = {"before": BEFORE_DRUG, "after": msf.DRUG}
    names = {"before": "Before",
             "after": f"After ({manifest['exemplar_months_on_drug']:.0f} mo)"}
    axes = [fig.add_subplot(grid[i]) for i in range(3)]
    span = night.hours.max()
    for ax, visit in zip(axes[:2], ("before", "after")):
        frame = night[night.visit.eq(visit)]
        ax.step(frame.hours, frame.stage.map(STAGE_LEVELS), where="post", color="black",
                linewidth=0.5)
        rem = frame.stage.eq("rem").to_numpy()
        ax.fill_between(frame.hours, -0.3, 3.3, where=rem, step="post",
                        color=colors[visit], alpha=0.6, linewidth=0)
        ax.set_yticks(list(STAGE_LEVELS.values()),
                      [s.upper() if s == "rem" else s.capitalize() for s in STAGE_LEVELS],
                      fontsize=SMALL_FONT)
        # Text in black: the light tint is too faint for type; the REM shading carries colour.
        ax.set_ylabel(names[visit], fontsize=LABEL_FONT, fontweight="bold",
                      rotation=0, ha="right", va="center", labelpad=8)
        ax.set_xlim(-0.2, span)
        ax.set_xticks([])
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax = axes[2]
    asleep = {visit: sleep_span(night[night.visit.eq(visit)]) for visit in ("before", "after")}
    night_means = {visit: asleep_mean(frame) for visit, frame in asleep.items()}
    for visit, frame in asleep.items():
        ax.plot(frame.hours, frame.heart_rate, color=colors[visit], linewidth=0.5)
        ax.axhline(night_means[visit], color=colors[visit], linestyle="--", linewidth=0.6)
        # Each night's means sit on the far side of its line from the other night's.
        higher = night_means[visit] == max(night_means.values())
        ax.text(span + 0.08, night_means[visit], stage_means_text(frame), fontsize=SMALL_FONT,
                va="bottom" if higher else "top")
    ax.plot([], [], "--", color="black", linewidth=0.6, label="Night mean heart rate asleep")
    ax.legend(loc="upper left", fontsize=SMALL_FONT)
    ax.set_xlim(-0.2, span)
    ax.set_xlabel("Hours from sleep onset")
    ax.set_ylabel("Heart rate (bpm)")
    msf.despine(ax)
    return axes


def remlock_panel(ax: plt.Axes, curves: pd.DataFrame, manifest: dict) -> None:
    """Cohort mean heart rate across the whole REM episode, both arms, both visits."""
    styles = {("initiator", "before"): (BEFORE_DRUG, "-", "Initiators, before"),
              ("initiator", "after"): (msf.DRUG, "-", "Initiators, after"),
              ("control", "before"): (msf.NEUTRAL, "--", "Controls, visit 1"),
              ("control", "after"): (msf.NEUTRAL, "-", "Controls, visit 2")}
    episode_axis(ax)
    for (arm, visit), (color, style, label) in styles.items():
        frame = curves[curves.arm.eq(arm) & curves.visit.eq(visit)].sort_values("x")
        ax.fill_between(frame.x, frame["mean"] - frame["sem"], frame["mean"] + frame["sem"],
                        color=color, alpha=0.18, linewidth=0)
        ax.plot(frame.x, frame["mean"], color=color, linestyle=style, linewidth=0.8,
                label=label)
    ax.set_ylabel("Heart rate (bpm)")
    ax.yaxis.set_major_locator(plt.MultipleLocator(2))
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.12 * (high - low))  # headroom for the "REM episode" label
    ax.legend(loc="center left", bbox_to_anchor=(1.05, 0.5), ncol=1,
              title=f"{manifest['remlock_pairs']} matched pairs", title_fontsize=SMALL_FONT)
    msf.despine(ax)


CONTROL_FUNNEL_LABELS = {  # step -> shorter figure label
    "sleep_pool": "home sleep tests at an initiator's visit pair, GLP-1 free, "
                  "complete covariates"}


def initiator_funnel(data: dict) -> pd.DataFrame:
    """Initiator selection, then the sleep cohort's eligibility and matching steps."""
    sleep = one(data["gates"], modality="sleep")
    matching_steps = pd.DataFrame([
        {"step": "sleep_eligible", "label": "complete covariates and outcome",
         "n": int(sleep.eligible_treated)},
        {"step": "sleep_matched", "label": "matched", "n": int(sleep.matched)}])
    return pd.concat([data["initiator_funnel"], matching_steps], ignore_index=True)


def control_funnel(data: dict) -> pd.DataFrame:
    funnel = data["control_funnel"]
    return funnel.assign(label=funnel.step.map(CONTROL_FUNNEL_LABELS).fillna(funnel.label))


FLOW_LABELS = {  # funnel step -> (box label, reason for the participants removed before it)
    "any_semaglutide": ("Any semaglutide record", None),
    "single_agent": ("No other GLP-1 receptor agonist", "another GLP-1 receptor agonist recorded"),
    "initiators": ("Plausible recorded start date", "no start date, or one before 2018"),
    "sleep_paired": ("Home sleep test before and ≥3 months after the start",
                     "no paired home sleep tests"),
    "sleep_eligible": ("Complete covariates and outcome", "incomplete covariates or outcome"),
    "sleep_matched": ("Matched initiators", "not matched"),
    "visit": ("HPP participants, dated visit", None),
    "glp1_placeable": ("No undated GLP-1 record", "undated GLP-1 record"),
    "sleep_pool": ("GLP-1-free home sleep tests at an initiator's visit pair, "
                   "complete covariates", "no such sleep tests, or incomplete covariates"),
    "matched": ("Matched controls", "not selected by the match")}
FLOW_LINE, FLOW_PAD = 0.24, 0.2  # data units per text line, and the box's vertical padding


def flow_box(ax: plt.Axes, x: float, y: float, width: float, text: str, fill, wrap: int,
             edge="none") -> float:
    """A rounded box centred at (x, y), sized to its wrapped text; returns its height."""
    from matplotlib.patches import FancyBboxPatch
    lines = "\n".join(msf.textwrap_label(part, wrap) for part in text.split("\n"))
    height = FLOW_PAD + FLOW_LINE * (lines.count("\n") + 1)
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                boxstyle="round,pad=0,rounding_size=0.08", facecolor=fill,
                                edgecolor=edge, linewidth=0.5))
    ax.text(x, y, lines, ha="center", va="center", fontsize=SMALL_FONT, linespacing=1.15)
    return height


def flow_arrow(ax: plt.Axes, start: tuple, end: tuple) -> None:
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", linewidth=0.6, color="black",
                                shrinkA=0, shrinkB=0, mutation_scale=6))


def flow_column(ax: plt.Axes, funnel: pd.DataFrame, rows: dict[str, float], x: float,
                fill, notes: dict[str, str]) -> None:
    """One column of the flow diagram: a box per step at its row, the participants removed
    between steps in a side box, and the arrows between them."""
    width, side_width, gap = 2.6, 1.95, 0.2
    steps = [r for r in funnel.itertuples() if r.step in rows]
    heights = {r.step: flow_box(ax, x, rows[r.step], width,
                                f"{FLOW_LABELS[r.step][0]}\nn = {r.n:,}{notes.get(r.step, '')}",
                                fill, wrap=32)
               for r in steps}
    side_x = x + width / 2 + gap + side_width / 2
    for previous, current in zip(steps, steps[1:]):
        top = rows[previous.step] - heights[previous.step] / 2
        bottom = rows[current.step] + heights[current.step] / 2
        flow_arrow(ax, (x, top), (x, bottom))
        middle = (top + bottom) / 2
        flow_arrow(ax, (x, middle), (side_x - side_width / 2, middle))
        flow_box(ax, side_x, middle, side_width,
                 f"Excluded, n = {previous.n - current.n:,}:\n{FLOW_LABELS[current.step][1]}",
                 "white", wrap=24, edge="0.6")


def flow_panel(ax: plt.Axes, initiators: pd.DataFrame, controls: pd.DataFrame) -> None:
    """Panel a: selection of semaglutide initiators and of controls for the home sleep test."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0.1, 7.5)
    ax.axis("off")
    rows = [6.8, 5.6, 4.4, 3.2, 2.0, 0.8]
    initiator_rows = dict(zip(initiators.step, rows))
    control_rows = dict(zip(controls.step[:4], [rows[0], rows[1], 4.15, rows[5]]))
    later = one(controls, step="matched_later_users").n
    for x, title in ((1.55, "Semaglutide initiators"), (6.45, "Controls")):
        ax.text(x, 7.5, title, ha="center", va="top", fontsize=LABEL_FONT, fontweight="bold")
    flow_column(ax, initiators, initiator_rows, x=1.55, fill=lighter(msf.DRUG, 0.7), notes={})
    flow_column(ax, controls, control_rows, x=6.45, fill=BOX_FILL,
                notes={"matched": f"\n{later} started a GLP-1 receptor agonist "
                                  ">90 days after follow-up"})


def figure_s1(data: dict) -> None:
    """Cohort selection (flow diagram), then retention and balance per modality."""
    initiators, controls = initiator_funnel(data), control_funnel(data)
    rows = msf.modality_matching_rows(data)
    msf.export(initiators.assign(label=initiators.step.map(lambda k: FLOW_LABELS[k][0])),
               "figureS1_a_initiator_flow")
    msf.export(controls.assign(label=controls.step.map(
                   lambda k: FLOW_LABELS[k][0] if k in FLOW_LABELS else None).fillna(
                   controls.label)), "figureS1_a_control_flow")
    msf.export(rows, "figureS1_bc_matching_by_modality")
    fig = plt.figure(figsize=(msf.PAGE_WIDTH_IN, 7.6))
    ax_a = fig.add_axes((0.03, 0.5, 0.96, 0.49))
    ax_b = fig.add_axes((0.20, 0.1, 0.25, 0.32))
    ax_c = fig.add_axes((0.71, 0.1, 0.26, 0.32))
    flow_panel(ax_a, initiators, controls)
    msf.retention_panel(ax_b, rows, count_fontsize=SMALL_FONT, eligible_color=INITIATOR_LIGHT,
                        hatch_failing=True)
    msf.balance_panel(ax_c, rows, failing_color=msf.DRUG, label_failing=True,
                      decimal_ticks=True)
    ax_c.set_xlabel("Largest absolute SMD")
    for ax, letter, x, y in ((ax_a, "a", 0.0, 0.975), (ax_b, "b", 0.0, 1.02),
                             (ax_c, "c", 0.5, 1.02)):
        panel_label(ax, letter, x=x, y=y)
    msf.save(fig, "figureS1_cohort_and_matching")


def figure_s2(data: dict) -> None:
    """REM minus NREM heart rate, post hoc: REM-onset change curves, the per-pair contrast and
    the estimate under alternative designs."""
    traces = sleep_traces()
    change, manifest = traces["episode_change"], traces["manifest"]
    per_pair = per_pair_sleep_did(data, REM_MINUS_NREM)
    estimates = heart_rate_estimates(data)
    robustness = sleep_robustness(data)
    after_onset = change[change.segment.eq("rem")].groupby("arm")["mean"].mean()
    primary = estimates.query("analysis == 'semaglutide' and measurement == @REM_MINUS_NREM")
    if np.sign(after_onset["initiator"] - after_onset["control"]) != np.sign(
            primary.effect.iloc[0]):
        raise AssertionError("REM-episode change curves disagree in sign with REM minus NREM")
    msf.export(change, "figureS2_a_rem_episode_change")
    msf.export(per_pair_summary(per_pair), "figureS2_b_per_pair_summary")
    msf.export(estimates[estimates.measurement.eq(REM_MINUS_NREM)], "figureS2_b_estimates")
    msf.export(robustness.assign(label=robustness.analysis.map(ROBUSTNESS_LABELS)),
               "figureS2_c_rem_minus_nrem_robustness")

    fig = plt.figure(figsize=(msf.PAGE_WIDTH_IN, 4.8))
    ax = fig.add_axes((0.1, 0.6, 0.35, 0.38))
    rem_episode_change_panel(ax, change, manifest)
    panel_label(ax, "a")
    ax = fig.add_axes((0.62, 0.6, 0.2, 0.38))
    sleep_contrast_panel(ax, per_pair, estimates, REM_MINUS_NREM,
                         "REM minus NREM heart rate,\ndifference-in-differences (bpm)")
    panel_label(ax, "b", x=0.5)
    # Panel c's design labels fill the left margin; n sits to its right.
    ax = fig.add_axes((0.4, 0.08, 0.38, 0.37))
    robustness_panel(ax, robustness)
    panel_label(ax, "c")
    msf.save(fig, "figureS2_rem_minus_nrem")


# --------------------------------------------------------------------------- shared

def drug_exclusion_retention(data: dict) -> tuple[int, int]:
    """Initiators kept after excluding users of heart-rate-modifying drugs, and the eligible
    sleep initiators: the numerator and denominator of that analysis's retention gate."""
    kept = one(data["hr_drugs"], measurement=REM_MINUS_NREM).pairs_kept
    eligible = one(data["gates"], modality="sleep").eligible_treated
    return int(kept), int(eligible)


def sleep_robustness(data: dict) -> pd.DataFrame:
    base = msf.rem_minus_nrem_robustness(data)
    # Weight adjustment reuses the primary pairs, so it carries the primary match's gate.
    primary_gate = bool(one(base, analysis="Primary match").design_gate_pass)
    # Excluding drug users removes pairs; no balance is recomputed, so retention is the gate.
    kept, eligible = drug_exclusion_retention(data)
    drug_exclusion_gate = kept / eligible >= msf.GATE_RETENTION
    drugs = one(data["hr_drugs"], measurement=REM_MINUS_NREM)
    weight = one(data["weight_adjusted"], measurement=REM_MINUS_NREM)
    calendar = [
        (f"Calendar-aligned ({months}-month blocks)", r.effect, r.ci_low, r.ci_high,
         int(r.n_pairs), bool(r.design_gate_pass))
        for months in (6, 12)
        for r in [one(data["calendar"], measurement=REM_MINUS_NREM,
                      modality=f"calendar-aligned ({months}-month blocks)")]]
    extra = pd.DataFrame([
        ("Heart-rate-modifying drugs excluded", drugs.effect, drugs.ci_low, drugs.ci_high,
         int(drugs.n_pairs), drug_exclusion_gate),
        *calendar,
        ("Adjusted for weight change", weight.covariate_adjusted_intercept,
         weight.intercept_ci_low, weight.intercept_ci_high, int(weight.n), primary_gate),
    ], columns=base.columns)
    return pd.concat([base.iloc[:2], extra, base.iloc[2:]], ignore_index=True)


def heart_rate_estimates(data: dict) -> pd.DataFrame:
    """Semaglutide and statin DiD per heart-rate outcome."""
    rows = []
    for modality, measurement in HEART_RATE_ROWS:
        for key in ("semaglutide", "statin"):
            r = one(data["replication"], cohort=COHORTS[key], modality=modality,
                    measurement=measurement)
            rows.append({"measurement": measurement, "analysis": key, "n_pairs": int(r.n_pairs),
                         "effect": r.effect, "ci_low": r.ci_low, "ci_high": r.ci_high,
                         "design_gate_pass": bool(r.design_gate_pass)})
    frame = pd.DataFrame(rows)
    primary = frame[frame.analysis.eq("semaglutide") & frame.measurement.eq(REM_MINUS_NREM)]
    if not np.isclose(primary.effect.iloc[0], data["did_sleep"].set_index("measurement").loc[
            REM_MINUS_NREM, "effect"], atol=1e-9):
        raise AssertionError("replication summary differs from the primary run")
    return frame


# --------------------------------------------------------------------------- figure 3

DOSE_ROWS = [PULSE, ECG_HR, SLEEP_HR, REM, REM_MINUS_NREM]  # top to bottom
DOSE_PANELS = [  # regressor in dose_response.csv -> x label
    ("pair % weight-change difference",
     "Slope, bpm per percentage point of weight\nchange (initiator minus control)"),
    ("months on drug", "Slope, bpm per month since initiation")]


WEIGHT_REGRESSOR = DOSE_PANELS[0][0]
SCATTER_ROWS = [PULSE, SLEEP_HR]  # per-pair panels c and d


def dose_slope_panels(axes, dose: pd.DataFrame) -> None:
    """Panels a and b: slope of each heart-rate pair DiD on the pair's % weight-change
    difference and on months since initiation (HC3 95% CI), with the pairs right of b."""
    y = dict(zip(DOSE_ROWS, np.arange(len(DOSE_ROWS))[::-1]))
    pairs = {}
    for ax, (regressor, xlabel) in zip(axes, DOSE_PANELS):
        frame = dose[dose.regressor.eq(regressor)].set_index("measurement").loc[DOSE_ROWS]
        for measurement, r in frame.iterrows():
            msf.interval(ax, y[measurement], r.slope, r.slope_ci_low, r.slope_ci_high,
                         color=msf.DRUG)
            pairs.setdefault(measurement, []).append(int(r.n_pairs))
        msf.zero_line(ax)
        ax.set_xlabel(xlabel)
        msf.despine(ax)
    # Pairs once, right of panel b; "a / b" where the weight regression lost a pair.
    axes[1].text(1.04, len(DOSE_ROWS) - 0.5, "Pairs", transform=axes[1].get_yaxis_transform(),
                 va="bottom", fontsize=SMALL_FONT, fontweight="bold")
    for measurement, counts in pairs.items():
        text = str(counts[0]) if len(set(counts)) == 1 else " / ".join(map(str, counts))
        axes[1].text(1.04, y[measurement], text, va="center", fontsize=SMALL_FONT,
                     transform=axes[1].get_yaxis_transform())
    axes[0].set_yticks(list(y.values()), [forest_label(m) for m in y])
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    axes[0].set_ylim(-0.5, len(DOSE_ROWS) - 0.5)


def hc3_fit_band(x: np.ndarray, y: np.ndarray, grid: np.ndarray):
    """OLS with HC3 covariance (t-based, as ``core.fit_hc3``), and its fitted line with the
    95% confidence band over ``grid``."""
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.tools import add_constant
    fit = OLS(y, add_constant(x)).fit(cov_type="HC3", use_t=True)
    band = fit.get_prediction(add_constant(grid)).summary_frame(alpha=0.05)
    return fit, band


def weight_scatter_panel(ax: plt.Axes, pairs: pd.DataFrame, dose: pd.DataFrame,
                         measurement: str) -> pd.DataFrame:
    """Per-pair DiD against the pair's % weight-change difference, with the HC3 fit and its
    95% band. Returns the fitted line and band (the exported source data; points are not)."""
    frame = pairs[pairs.measurement.eq(measurement)].dropna(subset=["did", "pct_weight_did"])
    x, y = frame.pct_weight_did.to_numpy(float), frame.did.to_numpy(float)
    grid = np.linspace(x.min(), x.max(), 60)
    fit, band = hc3_fit_band(x, y, grid)
    slope = one(dose, measurement=measurement, regressor=WEIGHT_REGRESSOR)
    if len(x) != slope.n_pairs or not np.isclose(fit.params[1], slope.slope, atol=1e-9):
        raise AssertionError(f"{measurement}: scatter fit differs from the dose-response slope")
    ax.scatter(x, y, s=6, color=msf.DRUG, alpha=0.55, linewidths=0, zorder=2)
    ax.fill_between(grid, band.mean_ci_lower, band.mean_ci_upper, color=msf.DRUG, alpha=0.2,
                    linewidth=0, zorder=1)
    ax.plot(grid, band["mean"], color="black", linewidth=0.9, zorder=3)
    msf.zero_line(ax, vertical=False)
    ax.axvline(0, color="0.6", linewidth=0.5, linestyle=":", zorder=0)
    ax.text(1.0, 1.01, f"Slope {ci_cell(slope.slope, slope.slope_ci_low, slope.slope_ci_high, 3)}"
            f" bpm per %; {slope.n_pairs} pairs", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=SMALL_FONT)
    ax.set_xlabel("Weight change, initiator minus control (%)")
    ax.set_ylabel(f"{msf.outcome_label(measurement)},\ndifference-in-differences (bpm)")
    msf.despine(ax)
    return pd.DataFrame({"measurement": measurement, "pct_weight_did": grid,
                         "fit": band["mean"].to_numpy(), "ci_low": band.mean_ci_lower.to_numpy(),
                         "ci_high": band.mean_ci_upper.to_numpy()})


def figure3(data: dict) -> None:
    """Dose-response: slopes of each heart-rate pair DiD on the pair's % weight-change
    difference and on months since initiation (a, b), and the per-pair clinic pulse and sleep
    heart rate against the weight-change difference with the HC3 fit (c, d). Pair values are
    plotted, never exported."""
    dose = data["dose"]
    fig = plt.figure(figsize=(msf.PAGE_WIDTH_IN, 5.4))
    ax_a = fig.add_axes((0.24, 0.62, 0.31, 0.36))
    ax_b = fig.add_axes((0.585, 0.62, 0.31, 0.36), sharey=ax_a)
    dose_slope_panels([ax_a, ax_b], dose)
    ax_c = fig.add_axes((0.1, 0.08, 0.36, 0.38))
    ax_d = fig.add_axes((0.6, 0.08, 0.36, 0.38))
    fits = [weight_scatter_panel(ax, data["dose_pairs"], dose, measurement)
            for ax, measurement in zip((ax_c, ax_d), SCATTER_ROWS)]
    msf.export(dose, "figure3_ab_dose_response")
    msf.export(pd.concat(fits, ignore_index=True), "figure3_cd_weight_fit")
    panel_label(ax_a, "a")
    panel_label(ax_b, "b", x=ax_b.get_position().x0 - 0.02)
    panel_label(ax_c, "c", y=1.04)
    panel_label(ax_d, "d", x=0.5, y=1.04)
    msf.save(fig, "figure3_dose_response")


# --------------------------------------------------------------------------- main

def remove_generated_items() -> None:
    """Delete the generated tables and source data, so a renamed or dropped item leaves no
    stale file behind; this build writes every one of them again."""
    for path in [*TABLES.glob("*.md"), *msf.SOURCE_DATA.glob("*.csv")]:
        path.unlink()



def main() -> int:
    plt.style.use(str(msf.STYLE))
    plt.rcParams.update(DOM_TEXT)
    for folder in (FIGURES, TABLES):
        folder.mkdir(parents=True, exist_ok=True)
    data = load()
    msf.check_gates(data)
    remove_generated_items()
    tables = {"table1_baseline": table1, "table2_heart_rate": table2,
              "tableS2_initiators": table_s2_initiators,
              "tableS4_replication_negative_control": table_s3_replication,
              "tableS7_sleep_architecture": table_s4_sleep_architecture,
              "tableS8_other_outcomes": table_s5_other_outcomes,
              "tableS3_baseline_ecg_statin": table_s6_baseline,
              "tableS9_additional_analyses": table_s7_additional,
              "tableS5_design_checks": table_s5_design_checks,
              "tableS6_sleep_checks": table_s6_sleep_checks}
    for name, build in tables.items():
        (TABLES / f"{name}.md").write_text(build(data) + "\n")
    figure1(data)
    figure2(data)
    figure3(data)
    figure_s1(data)
    figure_s2(data)
    print(f"wrote {PACKAGE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
