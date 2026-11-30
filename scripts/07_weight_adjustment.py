"""Run ``hpp_hr.weight_loss``: on the primary matched pairs, each outcome's pair DiD is
regressed on the pair's difference in percentage weight change (HC3); the intercept is the
estimate at equal weight change. It conditions on a post-treatment variable, so it is
descriptive, not a total effect. Writes OUTPUT_DIR/weight_adjustment/.

    python scripts/07_weight_adjustment.py
"""

from hpp_hr import weight_loss

if __name__ == "__main__":
    raise SystemExit(weight_loss.main())
