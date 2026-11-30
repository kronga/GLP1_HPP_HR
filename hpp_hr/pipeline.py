"""Sleep robustness analyses on the matched semaglutide cohort, run by scripts/02_sleep_robustness.py.

The primary matches of ``cohort_builder`` are rebuilt and reused by these analyses:

1. Alternative designs: the primary 1:1 match without control reuse, capped control reuse
   (up to 1:3, each control used at most twice) and exact-stratum overlap weighting
   (``alt_matching``).
2. Rematched bootstrap: resample initiators, refit the propensity model and redraw the
   match inside every replicate (``bootstrap_rematch``), so the interval includes
   match-selection uncertainty that the fixed-match bootstrap conditions away.
3. Untreated-cohort drift: the matched controls' change against every eligible
   never-GLP-1 participant over the same visit windows (``core.untreated_drift``).
4. Relative scale: ratio of proportional heart-rate changes, naive and Oldham baseline
   slopes, and the REM minus non-REM gap against the wake rise (``log_scale``).
5. Interpretation checks on the same sleep pairs: REM heart rate adjusted for the pair's
   weight change (``core.attenuation_model``), the change in REM share of sleep and whether
   the REM minus non-REM gap tracks it, and the slope of each DiD on months on drug at the
   post visit.

Every rebuilt match is checked against the saved matching run of scripts/01_match_cohorts.py
before anything is fitted. Participant identifiers and matched-pair rows stay in memory;
outputs are aggregate estimates plus one id-free, value-sorted per-pair table for the
relative-scale figure. Outputs go to OUTPUT_DIR/unified_cohort/sleep_robustness/.
"""

from __future__ import annotations

from hpp_hr import paths
import argparse
import hashlib
import importlib
import importlib.util
import json
import logging
import sys
from pathlib import Path


import numpy as np
import pandas as pd


RUNS = paths.OUTPUTS / "unified_cohort/runs"
RUN_SUFFIX = "floor_3m__stages_main__blocks_plus_diabetes"
FINAL_RUN = RUNS / f"semaglutide__{RUN_SUFFIX}__modalities_paper__tabular"
OUT = paths.OUTPUTS / "unified_cohort/sleep_robustness"

REM = "heart_rate_mean_during_rem"
REM_MINUS_NREM = "heart_rate_rem_minus_nrem"
SLEEP_HEART_RATE = [
    "heart_rate_mean_during_sleep",
    "heart_rate_mean_during_wake",
    "heart_rate_mean_during_nrem",
    REM,
    REM_MINUS_NREM,
]
# Endpoints compared across designs.
DESIGN_ENDPOINTS = {
    "anthropometrics": ["weight"],
    "blood_pressure": ["sitting_blood_pressure_systolic", "sitting_blood_pressure_pulse_rate"],
    "sleep": SLEEP_HEART_RATE,
}
# Endpoints of the untreated-cohort drift comparison.
DRIFT_ENDPOINTS = {
    "blood_pressure": [
        "sitting_blood_pressure_systolic",
        "sitting_blood_pressure_diastolic",
        "sitting_blood_pressure_pulse_rate",
    ],
    "sleep": [
        "heart_rate_mean_during_sleep",
        "heart_rate_mean_during_wake",
        "heart_rate_mean_during_nrem",
        REM,
    ],
    "dxa": ["body_comp_total_fat_mass", "body_comp_total_lean_mass", "total_scan_vat_area"],
}
RESAMPLING_SEED_OFFSET = 29
DEFAULT_N_BOOTSTRAP = 500


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Pipeline:
    """The shared analysis modules plus the cohort inputs that every rebuilt match uses."""

    def __init__(self, negative_control: str | None = None) -> None:
        """`negative_control`: a key of ``cohort_builder.NEGATIVE_CONTROLS``. Its defining
        covariates leave the propensity model and the lipid block is dropped, as in the
        matching run of that exposure, so such a pipeline rebuilds that exposure only."""
        # Each Pipeline loads its own copies of the shared modules because some analyses change
        # module settings (the negative control drops matching covariates); a shared import
        # would carry those changes into every other pipeline.
        self.cohort_builder = load_module("robust_cohort_builder", paths.PACKAGE / "cohort_builder.py")
        self.core = self.cohort_builder._load("robust_core", "core.py")
        self.sleep_visits = self.cohort_builder._load("robust_sleep_visits", "sleep_visits.py")
        self.bootstrap_rematch = load_module("robust_bootstrap_rematch", paths.PACKAGE / "bootstrap_rematch.py")
        self.log_scale = load_module(
            "robust_log_scale", paths.PACKAGE / "log_scale.py")
        self.alt_matching = load_module(
            "robust_alt_matching", paths.PACKAGE / "alt_matching.py")
        self.matching = importlib.import_module("hpp_hr.matching_stats")
        self.core.SUPPORTED_STAGES = tuple(self.cohort_builder.MAIN_STAGES)
        self.negative_control = negative_control
        self.blocking = self.cohort_builder.DEFAULT_BLOCKING
        if negative_control is not None:
            defining = self.cohort_builder.NEGATIVE_CONTROLS[negative_control].defining_covariates
            self.core.MATCH_COVARIATES = [
                c for c in self.core.MATCH_COVARIATES if c not in defining]
            self.blocking = "plus_diabetes_no_lipids"
        self.exact_cols = self.cohort_builder.EXACT_BLOCKS[self.blocking]

        self.covariates = self.core.load_covariates()
        self.glp_first = self.cohort_builder.glp_first_use(self.cohort_builder.load_all_glp_reports())
        self.canonical_dates = self.cohort_builder.canonical_visit_dates(self.core)
        self._exposures: dict[str, tuple[pd.DataFrame, pd.Series]] = {}
        self._panels: dict[str, tuple[pd.DataFrame, pd.Series]] = {}

    def _cohort(self, key: str) -> tuple[pd.DataFrame, pd.Series]:
        if key not in self._exposures:
            frame, first_use = self.cohort_builder.exposure_cohort(key)
            frame["participant_id"] = self.cohort_builder.as_registration_code(
                frame.participant, self.core).to_numpy()
            self._exposures[key] = (frame, first_use)
        return self._exposures[key]

    def exposure(self, key: str) -> pd.DataFrame:
        return self._cohort(key)[0]

    def first_use(self, key: str) -> pd.Series:
        """First use of any drug that makes a control window ineligible for `key`."""
        return self._cohort(key)[1]

    def panel(self, modality: str) -> tuple[pd.DataFrame, pd.Series]:
        # No panel used here depends on the exposure argument (only diet does), so the
        # primary exposure is passed and the panel is shared across exposure definitions.
        if modality not in self._panels:
            values = self.cohort_builder.load_panel(self.core, modality, self.exposure("semaglutide"))
            dates = self.cohort_builder.dates_for(self.core, modality, self.canonical_dates)
            self._panels[modality] = (values, dates)
        return self._panels[modality]

    def exposed_windows(self, modality: str) -> set[tuple[str, str]]:
        """Visits at which a GLP-1 reporter may already be on drug, for this modality's dates."""
        return self.cohort_builder.glp_exposed_windows(
            self.glp_first, self.panel(modality)[1], self.cohort_builder.MAIN_STAGES)

    def rebuild(self, modality: str, exposure_key: str, reference_run: Path) -> dict:
        """Rebuild one saved match and check that it equals the saved run."""
        if (exposure_key in self.cohort_builder.NEGATIVE_CONTROLS
                or self.negative_control is not None) and exposure_key != self.negative_control:
            raise ValueError(f"{exposure_key}: a negative control needs its own "
                             f"Pipeline(negative_control={exposure_key!r}), which serves no "
                             "other exposure")
        values, dates = self.panel(modality)
        outcome, windows, audit = self.cohort_builder.run_instrument(
            self.core, modality, values,
            self.exposure(exposure_key), dates, self.covariates, self.first_use(exposure_key),
            self.cohort_builder.FLOOR_MONTHS, self.blocking,
            stages=self.cohort_builder.MAIN_STAGES,
        )
        if not outcome or outcome["result"].empty:
            raise RuntimeError(f"{exposure_key}/{modality}: match could not be rebuilt")
        assert_matches_run(outcome["result"], reference_run / f"did_{modality}.csv",
                           f"{exposure_key}/{modality}")
        outcome["values"] = values
        outcome["windows"] = windows
        # Per-initiator pairing outcome (why an initiator has no window), for the selection funnel.
        outcome["audit"] = audit
        outcome["deltas"] = self.core.unit_deltas(values, outcome["units"])
        return outcome


def assert_matches_run(rebuilt: pd.DataFrame, saved_path: Path, label: str) -> None:
    saved = pd.read_csv(saved_path).set_index("measurement")
    rebuilt = rebuilt.set_index("measurement")
    shared = saved.index.intersection(rebuilt.index)
    if len(shared) != len(saved):
        raise AssertionError(f"{label}: rebuilt endpoints differ from {saved_path}")
    if not np.array_equal(saved.loc[shared, "n_pairs"].to_numpy(int),
                          rebuilt.loc[shared, "n_pairs"].to_numpy(int)):
        raise AssertionError(f"{label}: rebuilt pair counts differ from {saved_path}")
    if not np.allclose(saved.loc[shared, "effect"].to_numpy(float),
                       rebuilt.loc[shared, "effect"].to_numpy(float), rtol=0, atol=1e-12):
        raise AssertionError(f"{label}: rebuilt estimates differ from {saved_path}")


def design_estimates(pipe: Pipeline, outcome: dict, modality: str,
                     endpoints: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Primary 1:1, capped reuse and exact-stratum overlap estimates for `endpoints`."""
    core, alt_matching, matching = pipe.core, pipe.alt_matching, pipe.matching
    units, deltas, primary_pairs = outcome["units"], outcome["deltas"], outcome["pairs"]
    eligible = int(units.loc[units.treated.eq(1), "participant_id"].nunique())

    capped_pairs = matching.capacity_caliper_match(
        units, covariate_cols=core.MATCH_COVARIATES, treatment_col="treated",
        id_col="participant_id", exact_cols=pipe.exact_cols, max_ratio=3,
        control_capacity=2, caliper_sd=pipe.cohort_builder.CALIPER_SD, seed=pipe.cohort_builder.SEED,
    )
    diagnostics = []
    for design, pairs in [(alt_matching.DESIGN_PRIMARY, primary_pairs),
                          (alt_matching.DESIGN_CAPPED, capped_pairs)]:
        balance = alt_matching.balance_from_pairs(core, units, pairs, modality, design)
        ess_treated, ess_controls = alt_matching.pair_ess(pairs)
        diagnostics.append(alt_matching.diagnostic_row(
            modality=modality, design=design, eligible_treated=eligible,
            matched_treated=int(pairs.treated_id.nunique()),
            unique_controls=int(pairs.control_id.nunique()),
            ess_treated=ess_treated, ess_controls=ess_controls,
            max_control_reuse=int(pairs.groupby("control_id").size().max()),
            max_abs_smd=float(balance.smd_after.abs().max()),
            block_difference=alt_matching.pair_block_distribution_difference(pairs, pipe.exact_cols),
            estimand="retained treated initiators (ATT-like)",
        ))
    diagnostics = pd.DataFrame(diagnostics)
    design_gate = diagnostics.set_index("design").design_gate_pass

    primary = alt_matching.add_pair_endpoint_balance(
        core, primary_pairs, deltas, alt_matching.primary_effects(outcome["result"]))
    capped = alt_matching.add_pair_endpoint_balance(
        core, capped_pairs, deltas,
        core.weighted_effect(capped_pairs, deltas, design=alt_matching.DESIGN_CAPPED,
                               modality=modality))
    for frame, design in [(primary, alt_matching.DESIGN_PRIMARY), (capped, alt_matching.DESIGN_CAPPED)]:
        frame["gate_pass"] = bool(design_gate.loc[design])
    overlap_units = alt_matching.exact_stratum_overlap(matching, core, units, pipe.exact_cols)
    overlap = alt_matching.overlap_effects(core, overlap_units, deltas, modality)
    overlap["gate_pass"] = overlap.endpoint_balance_pass.astype(bool)

    columns = ["modality", "measurement", "design", "n_treated", "n_controls", "effect",
               "ci_low", "ci_high", "p", "gate_pass"]
    estimates = pd.concat([primary, capped, overlap], ignore_index=True)
    estimates = estimates.loc[estimates.measurement.isin(endpoints), columns]
    if estimates.groupby("measurement").design.nunique().lt(3).any():
        raise AssertionError(f"{modality}: an endpoint is missing a design estimate")
    return estimates, diagnostics


def replicate_estimates(pair_rows: pd.DataFrame, replicate: int) -> list[dict]:
    records = []
    for measurement in SLEEP_HEART_RATE:
        group = pair_rows.loc[pair_rows.measurement.eq(measurement), ["treated_id", "did"]]
        group = group.dropna()
        records.append({
            "replicate": replicate, "estimand_type": "endpoint", "estimand": measurement,
            "n_pairs": int(group.treated_id.nunique()),
            "estimate": float(group.did.mean()) if len(group) else np.nan,
        })
    return records


def rematched_bootstrap(pipe: Pipeline, sleep: dict, n_bootstrap: int) -> pd.DataFrame:
    """Percentile intervals when the propensity model and match are refit per replicate."""
    core, cohort_builder, matching = pipe.core, pipe.cohort_builder, pipe.matching
    base_units = sleep["units"].drop(columns=["propensity", "ps_logit"])
    observed = sleep["result"].set_index("measurement").loc[SLEEP_HEART_RATE]
    observed = pd.DataFrame({
        "estimand_type": "endpoint", "estimand": SLEEP_HEART_RATE,
        "observed_estimate": observed.effect.to_numpy(float),
        "observed_n_pairs": observed.n_pairs.to_numpy(int),
        "fixed_match_ci_low": observed.ci_low.to_numpy(float),
        "fixed_match_ci_high": observed.ci_high.to_numpy(float),
    })
    rng = np.random.default_rng(cohort_builder.SEED + RESAMPLING_SEED_OFFSET)
    records: list[dict] = []
    for replicate in range(n_bootstrap):
        units, deltas = pipe.bootstrap_rematch.resample_treated_units(base_units, sleep["deltas"], rng)
        units = matching.propensity_score(
            units, treatment_col="treated", covariate_cols=core.MATCH_COVARIATES)
        pairs = matching.optimal_pair_match(
            units, covariate_cols=core.MATCH_COVARIATES, treatment_col="treated",
            id_col="participant_id", exact_cols=pipe.exact_cols,
            caliper_sd=cohort_builder.CALIPER_SD, seed=cohort_builder.SEED + replicate,
        )
        if pairs.empty:
            continue
        records.extend(replicate_estimates(core.pair_effects(pairs, deltas), replicate))
        if (replicate + 1) % 25 == 0:
            logging.info("rematched bootstrap: %d/%d replicates", replicate + 1, n_bootstrap)
    summary = pipe.bootstrap_rematch.summarize(pd.DataFrame(records), observed, n_bootstrap)
    fixed = observed.set_index("estimand")[["fixed_match_ci_low", "fixed_match_ci_high"]]
    return summary.merge(fixed, left_on="estimand", right_index=True, how="left")


def untreated_drift(pipe: Pipeline, outcome: dict, modality: str,
                    endpoints: list[str]) -> pd.DataFrame:
    drift = pipe.core.untreated_drift(
        outcome["deltas"], outcome["units"], outcome["pairs"], modality)
    arms = outcome["result"].set_index("measurement")[[
        "n_pairs", "control_delta", "control_delta_ci_low", "control_delta_ci_high",
    ]]
    drift = drift.merge(arms, left_on="measurement", right_index=True, how="inner")
    missing = set(endpoints) - set(drift.measurement)
    if missing:
        raise AssertionError(f"{modality}: no drift reference for {sorted(missing)}")
    return drift.loc[drift.measurement.isin(endpoints)]


def relative_scale(pipe: Pipeline, sleep: dict) -> dict[str, pd.DataFrame]:
    """Relative-scale estimators of ``log_scale`` applied to the sleep pair rows."""
    core, log_scale = pipe.core, pipe.log_scale
    rows = sleep["rows"]
    log_rows = log_scale.log_scale_pair_rows(rows)
    contrasts = log_scale.relative_contrasts(
        log_rows, contrast_model=core.contrast_model, bh_fdr=core.bh_fdr)
    dependence = log_scale.baseline_dependence(rows, fit_hc3=core.fit_hc3, min_n=core.MIN_N)
    systemic = log_scale.systemic_rise_adjustment(
        log_rows, fit_hc3=core.fit_hc3, min_n=core.MIN_N)

    # Per-pair values behind the figure's point clouds: no identifiers, and sorted so the
    # row order carries no link back to a pair.
    absolute = log_scale._gap_frame(log_rows, "did")
    relative = log_scale._gap_frame(log_rows, "log_did")
    per_pair = pd.DataFrame({
        "rem_minus_nrem_did": absolute.gap,
        "ratio_of_ratios": np.exp(relative.gap),
        "wake_did": absolute.wake,
    }).dropna().sort_values("rem_minus_nrem_did").reset_index(drop=True)

    # The same three stage/state contrasts on the absolute (bpm) scale, paired within
    # participant and corrected together, as in the relative-scale family above.
    absolute_contrasts = pd.DataFrame([
        {**core.contrast_model(rows, log_scale.heart_rate_endpoint(a),
                                 log_scale.heart_rate_endpoint(b),
                                 f"{log_scale.STATE_LABEL[a]} minus {log_scale.STATE_LABEL[b]} heart-rate DiD"),
         "state_a": a, "state_b": b}
        for a, b in log_scale.CONTRAST_PAIRS
    ])
    absolute_contrasts["fdr_within_contrast_family"] = core.bh_fdr(
        absolute_contrasts.p.to_numpy(float))

    reported = rows.loc[rows.measurement.eq(REM_MINUS_NREM), "did"].dropna()
    if len(per_pair) != len(reported) or not np.isclose(
            per_pair.rem_minus_nrem_did.mean(), reported.mean(), rtol=0, atol=1e-9):
        raise AssertionError("per-pair REM minus non-REM gap does not reproduce the contrast")
    return {"relative_scale_contrasts": contrasts, "baseline_dependence": dependence,
            "systemic_rise_adjustment": systemic, "relative_scale_per_pair": per_pair,
            "absolute_stage_contrasts": absolute_contrasts}


def pair_rows_for(pipe: Pipeline, outcome: dict, values: pd.DataFrame) -> pd.DataFrame:
    """Another panel's DiD rows on exactly the pairs of `outcome` (same units, same controls)."""
    return pipe.core.pair_effects(
        outcome["pairs"], pipe.core.unit_deltas(values, outcome["units"]))


def weight_attenuation(pipe: Pipeline, sleep: dict) -> pd.DataFrame:
    """Does the pair's own weight change explain its REM heart-rate change?"""
    weight_rows = pair_rows_for(pipe, sleep, pipe.panel("anthropometrics")[0])
    return pd.DataFrame([
        pipe.core.attenuation_model(sleep["rows"], weight_rows, measurement, "weight",
                                      f"sleep:{measurement} adjusted for pairwise weight change")
        for measurement in [REM, REM_MINUS_NREM]
    ])


def rem_composition(pipe: Pipeline, sleep: dict) -> pd.DataFrame:
    """Change in sleep architecture on the same pairs, and whether the REM gap tracks it."""
    composition_rows = pair_rows_for(
        pipe, sleep, pipe.log_scale.load_sleep_composition(pipe.core))
    return pipe.log_scale.rem_composition_check(
        pipe.log_scale.log_scale_pair_rows(sleep["rows"]), composition_rows,
        fit_hc3=pipe.core.fit_hc3, min_n=pipe.core.MIN_N)


def duration_slopes(pipe: Pipeline, outcomes: dict[str, dict],
                    endpoints: dict[str, list[str]]) -> pd.DataFrame:
    """Slope of each pair's DiD on the initiator's months on drug at the post visit."""
    records = []
    for modality, measurements in endpoints.items():
        outcome = outcomes[modality]
        months = outcome["windows"].set_index("RegistrationCode").months_on_drug
        for measurement in measurements:
            group = outcome["rows"].loc[outcome["rows"].measurement.eq(measurement)]
            group = group.assign(months=group.treated_id.map(months)).dropna(
                subset=["did", "months"])
            x = np.column_stack([np.ones(len(group)), group.months.to_numpy(float)])
            beta, standard_error, p_value = pipe.core.fit_hc3(group.did.to_numpy(float), x)
            records.append({
                "modality": modality, "measurement": measurement, "n_pairs": len(group),
                "months_median": float(group.months.median()),
                "months_min": float(group.months.min()),
                "months_max": float(group.months.max()),
                "slope_per_month": float(beta[1]),
                "slope_ci_low": float(beta[1] - 1.96 * standard_error[1]),
                "slope_ci_high": float(beta[1] + 1.96 * standard_error[1]),
                "slope_p": float(p_value[1]),
            })
    frame = pd.DataFrame(records)
    frame["fdr"] = pipe.core.bh_fdr(frame.slope_p.to_numpy(float))
    return frame


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    if not (FINAL_RUN / "run_manifest.json").exists():
        raise FileNotFoundError(f"missing matched-cohort run (run scripts/01_match_cohorts.py first): {FINAL_RUN}")

    pipe = Pipeline()
    primary = {modality: pipe.rebuild(modality, "semaglutide", FINAL_RUN)
               for modality in ["sleep", "blood_pressure", "anthropometrics", "dxa"]}

    designs, diagnostics = zip(*[
        design_estimates(pipe, primary[modality], modality, endpoints)
        for modality, endpoints in DESIGN_ENDPOINTS.items()
    ])
    pd.concat(designs).to_csv(OUT / "design_estimates.csv", index=False)
    pd.concat(diagnostics).to_csv(OUT / "design_diagnostics.csv", index=False)

    drift = pd.concat([untreated_drift(pipe, primary[modality], modality, endpoints)
                       for modality, endpoints in DRIFT_ENDPOINTS.items()])
    drift.to_csv(OUT / "untreated_drift.csv", index=False)

    for name, frame in relative_scale(pipe, primary["sleep"]).items():
        frame.to_csv(OUT / f"{name}.csv", index=False)

    weight_attenuation(pipe, primary["sleep"]).to_csv(
        OUT / "weight_attenuation.csv", index=False)
    rem_composition(pipe, primary["sleep"]).to_csv(OUT / "rem_composition.csv", index=False)
    duration_slopes(pipe, primary, {
        "sleep": [REM, REM_MINUS_NREM],
        "blood_pressure": ["sitting_blood_pressure_systolic"],
    }).to_csv(OUT / "duration_slopes.csv", index=False)

    bootstrap = rematched_bootstrap(pipe, primary["sleep"], args.n_bootstrap)
    bootstrap.to_csv(OUT / "rematched_bootstrap_summary.csv", index=False)

    manifest = {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "script_sha256": sha256(Path(__file__)),
        "final_tabular_run": str(FINAL_RUN.relative_to(paths.OUTPUTS)),
        "final_tabular_manifest_sha256": sha256(FINAL_RUN / "run_manifest.json"),
        "cohort_builder_sha256": sha256(paths.PACKAGE / "cohort_builder.py"),
        "clean_dated_semaglutide_starters": int(len(pipe.exposure("semaglutide"))),
        "sleep_matched": int(len(primary["sleep"]["matched"])),
        "n_bootstrap_requested": args.n_bootstrap,
        "resampling_seed": int(pipe.cohort_builder.SEED + RESAMPLING_SEED_OFFSET),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
