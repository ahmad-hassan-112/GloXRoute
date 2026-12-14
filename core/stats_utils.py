"""
stats_utils.py - exact Wilcoxon signed-rank test (Dec 2026).

scipy.stats.wilcoxon switches to a normal approximation when the paired
differences contain ties, which they usually do here (rates are multiples of
1/number-of-tasks). That gave p = 4.4e-5 for 20 of 20 seeds in favour, where the
exact value is 2^-20 = 9.5e-7. This module computes the EXACT null
distribution of W+ (sum of positive ranks, average ranks for ties, zero
differences dropped as in Wilcoxon's original method) by dynamic programming
over the 2^n equally likely sign assignments, so it is exact with ties too.
"""
import numpy as np
from scipy.stats import rankdata, wilcoxon as _scipy_wilcoxon

EXACT_MAX_N = 60


def exact_wilcoxon(x, y=None, alternative: str = "two-sided") -> float:
    """p-value of the Wilcoxon signed-rank test on d = x - y (or d = x).
    alternative: 'greater' (d tends to be > 0), 'less', or 'two-sided'."""
    d = np.asarray(x, float) if y is None else np.asarray(x, float) - np.asarray(y, float)
    # Round before testing for zeros and ties. Differences that are equal in exact
    # arithmetic (e.g. two rates that differ by the same number of tasks) can differ in
    # the last bits of a double, and how those bits come out depends on the pandas/numpy
    # version that parsed the CSV. Without rounding, the same data gave different exact
    # p-values on different machines. 1e-9 is far below any real difference here
    # (rates move in steps of 1/1400, latencies are means over >1000 tasks).
    d = np.round(d, 9)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    if n > EXACT_MAX_N:
        return float(_scipy_wilcoxon(d, alternative=alternative).pvalue)
    r2 = np.rint(2 * rankdata(np.abs(d))).astype(int)      # doubled ranks are integers
    w_obs = int(r2[d > 0].sum())
    dist = np.zeros(int(r2.sum()) + 1)
    dist[0] = 1.0
    for r in r2:                                            # each rank: + or -, prob 1/2
        dist = 0.5 * (dist + np.concatenate([np.zeros(r), dist[:-r]]))
    cdf_le = np.cumsum(dist)                                # P(W <= w)
    p_ge = 1.0 - (cdf_le[w_obs - 1] if w_obs > 0 else 0.0)  # P(W >= w_obs)
    p_le = cdf_le[w_obs]                                    # P(W <= w_obs)
    if alternative == "greater":
        return float(min(1.0, p_ge))
    if alternative == "less":
        return float(min(1.0, p_le))
    return float(min(1.0, 2.0 * min(p_ge, p_le)))
