# Heart rate at rest and during sleep after semaglutide initiation

Analysis code for:

> Krongauz D, Talmor-Barkan Y, Kohn S, Zulti A, Schlesinger Y, Etzion-Fuchs A, Godneva A, Segal E. Heart rate at
> rest and during sleep after semaglutide initiation: a matched cohort study with a
> negative-control exposure. Submitted to *Diabetes, Obesity and Metabolism*.

The code matches semaglutide initiators in the Human Phenotype Project (HPP) to controls
measured over the same pair of study visits, and estimates the change in heart rate (clinic
pulse, resting ECG, and home sleep tests) as a difference-in-differences with a pair bootstrap.
Statin initiators serve as a negative-control exposure. It also produces every figure and
table of the paper.

## Data

The HPP data are not included. Qualified academic researchers can request access at
https://humanphenotypeproject.org/data-access (non-commercial data-use agreement via
info@pheno.ai). The code reads one input folder, given by `HPP_DATA_DIR`:

| Path in `HPP_DATA_DIR` | Contents |
|---|---|
| `pheno_snapshot/` | HPP phenotype snapshot: one folder per dataset/table with `df.parquet` and `df_metadata.parquet` (sleep, anthropometrics, blood pressure, ECG, DXA, retina, microbiome, and others) |
| `pheno_snapshot/app_logs/medication_taking.csv` | Medication intake entries logged in the study app (drug name and time, no dose) |
| `tables/medications/` | Medication reports with start dates (`df.pkl`, `df_metadata.pkl`, `df_columns_metadata.pkl`) |
| `tables/dxa/` | DXA body composition |
| `tables/lifestyle/` | Lifestyle questionnaire (numeric answers) |
| `tables/visit_timeline/` | Study-visit dates |
| `tables/ultrasound/` | Liver and carotid ultrasound |
| `files/baseline_conditions.pkl`, `files/follow_up_conditions.pkl` | Self-reported medical conditions at baseline and follow-up |
| `files/lifestyle_questionnaire.pkl`, `files/lifestyle_questionnaire_follow_up.pkl` | Physical-activity questionnaire answers |
| `diet_per_visit.parquet` | Diet-logging aggregates per study visit |
| `microbiome_pathways.parquet` | Gut microbiome functional pathways |
| `sleep_recordings.parquet`, `sleep_timeseries/` | Home sleep test recording index and per-second recordings |

Results are written to `OUTPUT_DIR` (default `./outputs`), which holds participant-level
intermediate files and must not be shared.

## Setup

Python 3.11 with the packages in `requirements.txt`, then from the repository root:

```bash
pip install -r requirements.txt
pip install -e .
export HPP_DATA_DIR=/path/to/hpp_inputs
export OUTPUT_DIR=/path/to/outputs   # optional
```

## Running

```bash
./run_all.sh
```

runs, in order:

| Script | What it computes |
|---|---|
| `scripts/01_match_cohorts.py` | Matched cohorts and difference-in-differences for every modality; four runs: semaglutide (all modalities, and ECG), statin initiators (negative control) and liraglutide or dulaglutide initiators |
| `scripts/02_sleep_robustness.py` | Sleep heart-rate robustness: rematched bootstrap, alternative matching designs, untreated-cohort drift, relative scale, adjustment for weight change in kg |
| `scripts/03_cohort_selection.py` | Selection flow of initiators and controls; initiators with and without paired sleep tests |
| `scripts/04_diabetes_definitions.py` | Alternative diabetes definitions |
| `scripts/05_e_values.py` | E-values for the sleep heart-rate estimates |
| `scripts/06_drug_exclusion_calendar.py` | Exclusion of heart-rate-modifying drugs; calendar-aligned controls |
| `scripts/07_weight_adjustment.py` | Estimates at equal weight change: each pair's DiD regressed on the pair's difference in % weight change (HC3) |
| `scripts/08_negative_control_dose.py` | Statin negative control, liraglutide/dulaglutide and ECG estimates, dependence on weight change and time since initiation, semaglutide reported at follow-up |
| `scripts/09_additional_analyses.py` | Post hoc analyses: sleep architecture, log-scale REM minus NREM, per-protocol, brand, baseline outcomes |
| `scripts/10_sleep_traces.py` | Per-second sleep traces: exemplar night (the initiator whose sleep heart-rate change is closest to the initiator mean) and heart rate across whole REM episodes |
| `scripts/12_revision_analyses.py` | Further post hoc analyses: visit timing around the start, pairs with a baseline visit at most 12 months before the start, baseline-adjusted DiD (ANCOVA), baseline outcomes of the ECG and statin matches, sleep heart rate with the heart-rate quality gate, per-protocol DiD for the remaining heart-rate and ECG outcomes |
| `scripts/13_design_checks.py` | Post hoc design checks of the clinic pulse, ECG and sleep heart-rate estimates: calendar-time blocks, exclusion of heart-rate-modifying drugs, drug starts and stops between visits, refit-and-rematch bootstrap (local worker processes, `--workers`), later semaglutide initiators as controls, E-values, LDL cholesterol in a statin match on the blood-test panel |
| `scripts/14_sleep_checks.py` | Post hoc sleep checks on the matched sleep pairs: apnoea by arm and apnoea-adjusted DiD, baseline sleep architecture, sleep versus daytime heart rate in the same pairs, per-second recordings (time of night, light and deep NREM, within-night REM minus NREM) and night-to-night reliability |
| `scripts/15_app_intake_log.py` | Post hoc check against the study app's medication intake log: semaglutide logged around follow-up, before baseline or before the recorded start; GLP-1 drugs logged by controls; heart-rate estimates in confirmed pairs and without contradicted pairs |
| `scripts/11_figures_tables.py` | Figures 1-3, Supplementary Figures S1-S2, Tables 1-2, Supplementary Tables S2-S9 and their source data, in `OUTPUT_DIR/paper/`; runs last |

The rematched bootstraps in scripts 02 and 13 (500 replicates each) take the longest; the other
scripts run in minutes.

## Code layout

`hpp_hr/` holds the shared code: input readers (`paths.py`, `inputs.py`), cohort and outcome
loaders (`core.py`), exposure definitions and matching (`cohort_builder.py`,
`matching_stats/`), the robustness pipeline (`pipeline.py`) and the figure helpers
(`figure_common.py`). Each analysis loads its own copy of the shared modules, because some
analyses change module settings (for example, the statin control removes lipid-lowering
therapy from the matching covariates); a fresh copy keeps those changes from reaching other
analyses.

## License

MIT; see `LICENSE`. The license covers the code, not the HPP data.
