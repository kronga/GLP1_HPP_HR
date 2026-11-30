"""Benjamini-Hochberg FDR adjustment.

``bh_fdr`` defaults to the simple ``p * n / rank`` form; ``monotonic=True`` gives the
standard step-up BH procedure, which this analysis uses.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "bh_fdr",
]


def bh_fdr(
    pvalues: np.ndarray | Sequence[float],
    *,
    monotonic: bool = False,
) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment, capped at 1.

    With ``monotonic=False`` (default) returns the simple ``p * n / rank``
    form without monotonicity enforcement, with ties ranked by
    :func:`scipy.stats.rankdata`. With ``monotonic=True`` enforces
    ``q[i] = min(q[i:])`` after sorting, the standard step-up BH procedure
    (as in ``statsmodels.stats.multitest.multipletests`` with
    ``method="fdr_bh"``).
    """
    from scipy.stats import rankdata

    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if not monotonic:
        fdr = p * n / rankdata(p)
        fdr[fdr > 1] = 1
        return fdr
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = q
    return np.clip(out, 0.0, 1.0)
