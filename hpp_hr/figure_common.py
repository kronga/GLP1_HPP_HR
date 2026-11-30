"""Shared figure helpers and source readers used by scripts/11_figures_tables.py.

``load_sources`` reads the aggregate outputs of the analysis scripts (no identifiers).
``export`` writes the exact rows a panel plots to ``SOURCE_DATA`` and refuses identifier
columns; ``save`` writes a figure to ``FIGURES`` as PNG (400 dpi) and PDF. Both default to
OUTPUT_DIR/figures/, and scripts/11_figures_tables.py points them at its own
folders.
"""

from __future__ import annotations

from hpp_hr import paths
from pathlib import Path


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

OUTPUTS = paths.OUTPUTS
FINAL_RUN = (OUTPUTS / "unified_cohort/runs/"
             "semaglutide__floor_3m__stages_main__blocks_plus_diabetes__modalities_paper__tabular")
WEIGHT_ADJUSTMENT = OUTPUTS / "weight_adjustment"
FIGURES = paths.OUTPUTS / "figures"
SOURCE_DATA = FIGURES / "source_data"

STYLE = paths.STYLE
PALETTE = sns.color_palette("Set2", n_colors=8)
DRUG, NEUTRAL = PALETTE[1], "dimgray"
GATE_SMD = 0.10
GATE_RETENTION = 0.85
PAGE_WIDTH_IN = 7.0
IDENTIFIER_COLUMNS = {"participant_id", "RegistrationCode", "treated_id", "control_id"}

# --------------------------------------------------------------------------- labels

MODALITIES = {
    "anthropometrics": "Anthropometrics",
    "blood_pressure": "Blood pressure",
    "sleep": "Home sleep test",
    "hmo": "Clinical blood tests",
    "dxa": "Body composition (DXA)",
    "microbiome": "Gut microbiome taxa",
    "microbiome_function": "Gut microbial pathways",
    "diet": "Diet",
    "liver_ultrasound": "Liver ultrasound",
    "carotid_ultrasound": "Carotid ultrasound",
    "fundus": "Retinal fundus",
}

# measurement -> (display label, unit, scale applied to the native value for display)
OUTCOMES = {
    "weight": ("Weight", "kg", 1.0),
    "bmi": ("BMI", "kg/m²", 1.0),
    "waist_circumference": ("Waist circumference", "cm", 1.0),
    "hip_circumference": ("Hip circumference", "cm", 1.0),
    "sitting_blood_pressure_systolic": ("Systolic blood pressure", "mmHg", 1.0),
    "sitting_blood_pressure_diastolic": ("Diastolic blood pressure", "mmHg", 1.0),
    "sitting_blood_pressure_pulse_rate": ("Clinic pulse", "bpm", 1.0),
    "hr_bpm": ("ECG heart rate", "bpm", 1.0),
    "pr_ms": ("PR interval", "ms", 1.0),
    "qrs_ms": ("QRS duration", "ms", 1.0),
    "qtcf_ms": ("QTc (Fridericia)", "ms", 1.0),
    "heart_rate_rem_minus_nrem": ("REM minus NREM heart rate", "bpm", 1.0),
    "heart_rate_mean_during_sleep": ("Sleep heart rate", "bpm", 1.0),
    "heart_rate_mean_during_rem": ("REM sleep heart rate", "bpm", 1.0),
    "heart_rate_mean_during_nrem": ("NREM sleep heart rate", "bpm", 1.0),
    "heart_rate_mean_during_wake": ("Nocturnal wake heart rate", "bpm", 1.0),
    "neurokit_hrv_time_pnn20_during_rem": ("pNN20, REM sleep", "%", 1.0),
    "neurokit_hrv_time_pnn20_during_nrem": ("pNN20, NREM sleep", "%", 1.0),
    "body_comp_total_fat_mass": ("Total fat mass", "kg", 1e-3),
    "body_comp_total_lean_mass": ("Total lean mass", "kg", 1e-3),
    "body_comp_android_fat_mass": ("Android fat mass", "kg", 1e-3),
    "body_comp_gynoid_fat_mass": ("Gynoid fat mass", "kg", 1e-3),
    "total_scan_vat_area": ("Visceral fat area", "cm²", 1.0),
    "total_scan_vat_volume": ("Visceral fat volume", "cm³", 1.0),
    "microbiome_clr::Roseburia": ("Roseburia", "CLR", 1.0),
    "energy_kcal_per_day": ("Energy intake", "kcal/day", 1.0),
    "liver_attenuation": ("Liver attenuation", "dB/cm/MHz", 1.0),
    "liver_speed_of_sound": ("Liver speed of sound", "m/s", 1.0),
    "liver_stiffness_kpa": ("Liver stiffness", "kPa", 1.0),
    "carotid_imt": ("Carotid intima-media thickness", "mm", 1.0),
    "automorph_fractal_dimension": ("Vessel fractal dimension", "", 1.0),
    "automorph_vessel_density": ("Vessel density", "", 1.0),
    "automorph_artery_fractal_dimension": ("Artery fractal dimension", "", 1.0),
    "automorph_vein_fractal_dimension": ("Vein fractal dimension", "", 1.0),
    "automorph_distance_tortuosity": ("Vessel tortuosity", "", 1.0),
}


SLEEP_HR = {  # measurement -> label used in the robustness tables
    "heart_rate_rem_minus_nrem": "REM minus NREM heart rate",
    "heart_rate_mean_during_sleep": "Sleep heart rate (overall)",
    "heart_rate_mean_during_rem": "REM sleep heart rate",
    "heart_rate_mean_during_nrem": "NREM sleep heart rate",
    "heart_rate_mean_during_wake": "Nocturnal wake heart rate",
}
PRIMARY_SLEEP = "heart_rate_rem_minus_nrem"
IMAGING = ("liver_ultrasound", "carotid_ultrasound", "fundus")



def outcome_label(measurement: str) -> str:
    return OUTCOMES[measurement][0]


def native_digits(measurement: str, effect: float, low: float, high: float) -> int:
    """Decimals giving about three significant figures on the largest of estimate and bounds."""
    scale = OUTCOMES[measurement][2]
    largest = np.abs(np.array([effect, low, high]) * scale).max()
    return int(min(4, max(0, 2 - np.floor(np.log10(largest))))) if largest > 0 else 2


def fixed(value: float, digits: int, signed: bool = False) -> str:
    """Fixed-point text that never shows a negative zero ("-0.00" prints as "0.00")."""
    rounded = round(float(value), digits) + 0.0
    return f"{rounded:+.{digits}f}" if signed else f"{rounded:.{digits}f}"


def native_text(measurement: str, effect: float, low: float, high: float,
                signed: bool = True) -> str:
    _, unit, scale = OUTCOMES[measurement]
    values = np.array([effect, low, high]) * scale
    digits = native_digits(measurement, effect, low, high)
    unit = f" {unit}" if unit else ""
    if signed:
        return f"{values[0]:+.{digits}f} ({values[1]:+.{digits}f} to {values[2]:+.{digits}f}){unit}"
    estimate, lower, upper = (fixed(v, digits) for v in values)
    return f"{estimate} ({lower} to {upper}){unit}"


# --------------------------------------------------------------------------- data

def read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def load_sources() -> dict[str, pd.DataFrame]:
    if not (FINAL_RUN / "run_manifest.json").exists():
        raise FileNotFoundError(FINAL_RUN / "run_manifest.json")
    data = {
        "primary": read(FINAL_RUN / "primary_results.csv"),
        "gates": read(FINAL_RUN / "design_gates.csv"),
        "did_sleep": read(FINAL_RUN / "did_sleep.csv"),
        "e_values": read(OUTPUTS / "causal_robustness/e_values.csv"),
        "diabetes": read(OUTPUTS / "diabetes_sensitivity/diabetes_sensitivity_estimates.csv"),
        "rematched": read(OUTPUTS / "unified_cohort/sleep_robustness/"
                                    "rematched_bootstrap_summary.csv"),
        "initiator_funnel": read(OUTPUTS / "cohort_selection/initiator_funnel.csv"),
        "control_funnel": read(OUTPUTS / "cohort_selection/control_funnel.csv"),
    }
    data["balance"] = pd.concat(
        [read(FINAL_RUN / f"balance_{modality}.csv") for modality in MODALITIES])
    data["primary"] = standardise(data["primary"])
    return data


def standardise(results: pd.DataFrame) -> pd.DataFrame:
    """Effect and CI divided by the baseline SD (the equivalence margin is 0.2 baseline SD)."""
    baseline_sd = results.equivalence_margin_0p2_baseline_sd / 0.2
    return results.assign(
        baseline_sd=baseline_sd,
        std_effect=results.effect / baseline_sd,
        std_low=results.ci_low / baseline_sd,
        std_high=results.ci_high / baseline_sd,
    )



# --------------------------------------------------------------------------- plotting helpers

def export(frame: pd.DataFrame, name: str) -> None:
    leaked = IDENTIFIER_COLUMNS & set(frame.columns)
    if leaked:
        raise AssertionError(f"{name}: identifier columns {leaked} in source data")
    SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SOURCE_DATA / f"{name}.csv", index=False)


def save(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", dpi=400, facecolor="white",
                    transparent=False, bbox_inches="tight")
    plt.close(fig)



def despine(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def zero_line(ax: plt.Axes, vertical: bool = True) -> None:
    (ax.axvline if vertical else ax.axhline)(0, color="black", linestyle="--",
                                             linewidth=0.5, zorder=0)


def interval(ax: plt.Axes, y: float, estimate: float, low: float, high: float, *,
             color, filled: bool = True, marker: str = "o", size: float = 3.2,
             label: str = "_nolegend_") -> None:
    ax.plot([low, high], [y, y], color=color, linewidth=0.8, zorder=2,
            solid_capstyle="butt")
    ax.plot(estimate, y, marker=marker, markersize=size, color=color, zorder=3,
            markerfacecolor=color if filled else "white", markeredgewidth=0.7, label=label,
            linestyle="none")


# --------------------------------------------------------------------------- matching summary

def modality_matching_rows(data: dict) -> pd.DataFrame:
    """Per modality: eligible initiators, matched pairs, and largest |SMD| before and after."""
    gates = data["gates"].set_index("modality").loc[list(MODALITIES)]
    before = (data["balance"].assign(abs_before=lambda f: f.smd_before.abs())
              .groupby("modality").abs_before.max().loc[list(MODALITIES)])
    return pd.DataFrame({
        "modality": gates.index, "label": [MODALITIES[m] for m in gates.index],
        "eligible_initiators": gates.eligible_treated.to_numpy(),
        "matched_pairs": gates.matched.to_numpy(), "retention": gates.retention.to_numpy(),
        "max_abs_smd_before": before.to_numpy(), "max_abs_smd_after": gates.max_abs_smd.to_numpy(),
        "design_gate_pass": gates.design_gate_pass.to_numpy(),
    })



def retention_panel(ax: plt.Axes, rows: pd.DataFrame, count_fontsize: float = 5,
                    eligible_color=PALETTE[7], hatch_failing: bool = False) -> None:
    """Matched pairs out of eligible initiators, per modality. With ``hatch_failing``, the
    matched bar of a modality that fails the matching criteria is hatched, not filled."""
    y = np.arange(len(rows))[::-1]
    ax.barh(y, rows.eligible_initiators, color=eligible_color, height=0.7,
            label="Eligible initiators")
    if hatch_failing:
        passing = rows.design_gate_pass.to_numpy(bool)
        ax.barh(y[passing], rows.matched_pairs[passing], color=DRUG, height=0.7,
                label="Matched pairs")
        ax.barh(y[~passing], rows.matched_pairs[~passing], facecolor="white", edgecolor=DRUG,
                hatch="/////", linewidth=0.6, height=0.7,
                label="Matched pairs, matching criteria not met")
    else:
        ax.barh(y, rows.matched_pairs, color=DRUG, height=0.7, label="Matched pairs")
    for yi, n, total in zip(y, rows.matched_pairs, rows.eligible_initiators):
        ax.text(total + 3, yi, f"{n}/{total}", va="center", fontsize=count_fontsize)
    ax.set_yticks(y, rows.label)
    ax.set_xlabel("Initiators")
    ax.set_xlim(0, rows.eligible_initiators.max() * 1.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    despine(ax)


def balance_panel(ax: plt.Axes, rows: pd.DataFrame, failing_color="black",
                  label_failing: bool = False, decimal_ticks: bool = False) -> None:
    """Largest |SMD| before and after matching, per modality; hollow, criteria not met.
    ``label_failing`` adds the hollow marker to the legend; ``decimal_ticks`` writes the log
    axis as 0.1 and 1 rather than powers of ten."""
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows.itertuples()):
        ax.plot([r.max_abs_smd_before, r.max_abs_smd_after], [yi, yi], color=NEUTRAL,
                linewidth=0.5, zorder=1)
        ax.plot(r.max_abs_smd_before, yi, "o", color=PALETTE[7], markersize=3, zorder=2,
                label="Before matching" if yi == y[0] else "_nolegend_")
        ax.plot(r.max_abs_smd_after, yi, "o", markersize=3, zorder=3,
                color=DRUG if r.design_gate_pass else failing_color,
                markerfacecolor=DRUG if r.design_gate_pass else "white",
                label="After matching" if yi == y[0] else "_nolegend_")
    if label_failing:
        ax.plot([], [], "o", markersize=3, color=failing_color, markerfacecolor="white",
                label="Matching criteria not met")
    ax.axvline(GATE_SMD, color="black", linestyle="--", linewidth=0.5)
    ax.set_xscale("log")
    if decimal_ticks:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks(y, rows.label)
    ax.set_xlabel("Largest absolute standardised mean difference")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    despine(ax)


# --------------------------------------------------------------------------- sleep robustness

def rem_minus_nrem_robustness(data: dict) -> pd.DataFrame:
    label = SLEEP_HR[PRIMARY_SLEEP]
    rematched = data["rematched"].set_index("estimand").loc[PRIMARY_SLEEP]
    diabetes = data["diabetes"][data["diabetes"].outcome.eq(label)].set_index("analysis")
    primary = data["did_sleep"].set_index("measurement").loc[PRIMARY_SLEEP]
    # The rematched bootstrap's observed estimate is the primary match, so it shares its gate.
    primary_gate = bool(data["gates"].set_index("modality").loc["sleep", "design_gate_pass"])
    rows = [
        ("Primary match", primary.effect, primary.ci_low, primary.ci_high, int(primary.n_pairs),
         primary_gate),
        ("Rematched bootstrap (refit and rematch)", rematched.observed_estimate,
         rematched.bootstrap_ci_low, rematched.bootstrap_ci_high, int(rematched.observed_n_pairs),
         primary_gate),
    ]
    for analysis, display in [("self-reported diabetes only", "Diabetes by self-report only"),
                              ("diabetes excluded from both arms", "Diabetes excluded")]:
        r = diabetes.loc[analysis]
        rows.append((display, r.effect, r.ci_low, r.ci_high, int(r.n_pairs), bool(r.design_gate_pass)))
    return pd.DataFrame(rows, columns=["analysis", "effect", "ci_low", "ci_high", "n_pairs",
                                       "design_gate_pass"])



# --------------------------------------------------------------------------- text

def textwrap_label(text: str, width: int = 42) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(str(text), width))



# --------------------------------------------------------------------------- checks

def check_gates(data: dict) -> None:
    gates = data["gates"]
    failing = set(gates.loc[~gates.design_gate_pass, "modality"])
    hollow_in_fig2 = {m for m in MODALITIES if m in failing}
    if failing != hollow_in_fig2 or not failing <= set(MODALITIES):
        raise AssertionError(f"failing modalities {failing} are not all drawn hollow")
    if set(gates.modality) != set(MODALITIES):
        raise AssertionError("modality list differs from the final run")
