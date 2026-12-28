#!/usr/bin/env bash
# Reproduce every analysis output, then the figures and tables. Needs HPP_DATA_DIR (README).
set -euo pipefail
cd "$(dirname "$0")"
python scripts/01_match_cohorts.py --exposure semaglutide --modalities paper
python scripts/01_match_cohorts.py --exposure semaglutide --modalities ecg
python scripts/01_match_cohorts.py --exposure statin --blocking plus_diabetes_no_lipids --modalities sleep,blood_pressure,ecg,anthropometrics
python scripts/01_match_cohorts.py --exposure liraglutide_dulaglutide --modalities sleep,blood_pressure,ecg
# Scripts 12 and 15 read the per-protocol output of 09; script 13 reads outputs of 02, 05 and 06;
# script 11 reads every output, so it runs last.
for script in scripts/0[2-9]_*.py scripts/10_*.py scripts/12_*.py scripts/13_*.py \
        scripts/14_*.py scripts/15_*.py scripts/11_*.py; do
    python "$script"
done
