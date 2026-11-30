"""Run ``hpp_hr.credibility``: the statin negative control, the liraglutide/dulaglutide and
ECG matches beside the primary estimates, dependence on weight change and months on drug,
and exposure at follow-up. Reads the matched runs from script 01 and writes
OUTPUT_DIR/credibility/.

    python scripts/08_negative_control_dose.py
"""

from hpp_hr import credibility

if __name__ == "__main__":
    raise SystemExit(credibility.main())
