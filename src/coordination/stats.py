"""Small statistical helpers shared across signals."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def empirical_p_value(observed: float, null: npt.NDArray[np.floating]) -> float:
    """One-sided p-value P(null >= observed) with the +1 correction.

    The correction keeps p > 0 for a finite number of permutations
    (Phipson & Smyth, 2010).
    """
    return float((np.sum(null >= observed) + 1) / (len(null) + 1))


def benjamini_hochberg(p_values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Benjamini-Hochberg adjusted p-values (q-values), in the input order."""
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adjusted, 1.0)
    return out
