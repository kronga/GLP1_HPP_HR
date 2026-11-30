"""Run the sleep heart-rate robustness analyses of ``hpp_hr.pipeline`` on the matched
semaglutide cohort: rematched bootstrap, alternative designs (capped control reuse, overlap
weighting), the any-GLP-1 and non-semaglutide exposure definitions, and adjustment for weight
change. Writes OUTPUT_DIR/unified_cohort/sleep_robustness/.

    python scripts/02_sleep_robustness.py [--n-bootstrap 500]
"""

from hpp_hr import pipeline

if __name__ == "__main__":
    raise SystemExit(pipeline.main())
