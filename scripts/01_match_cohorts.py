"""Build one matched cohort with ``hpp_hr.cohort_builder``: initiators of the chosen
exposure are matched 1:1 to GLP-1-free control windows by optimal assignment within exact
blocks (by default visit pair, sex, lipid-lowering therapy and diabetes) and a 0.2 SD
propensity-logit caliper, maximizing the matched count and then minimizing Mahalanobis
distance; the pre/post changes are estimated for the chosen modalities. run_all.sh calls it
four times (semaglutide, all modalities; semaglutide, ECG; statin negative control;
liraglutide/dulaglutide). Each run is written to OUTPUT_DIR/unified_cohort/runs/.

    python scripts/01_match_cohorts.py --exposure semaglutide --modalities paper
"""

from hpp_hr import cohort_builder

if __name__ == "__main__":
    raise SystemExit(cohort_builder.main())
