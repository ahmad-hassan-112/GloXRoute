import numpy as np
from scipy.stats import rankdata, wilcoxon as _scipy_wilcoxon

EXACT_MAX_N = 60


def exact_wilcoxon(x, y=None, alternative: str = "two-sided") -> float:
    d = np.asarray(x, float) if y is None else np.asarray(x, float) - np.asarray(y, float)
    d = np.round(d, 9)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    if n > EXACT_MAX_N:
        return float(_scipy_wilcoxon(d, alternative=alternative).pvalue)
    r2 = np.rint(2 * rankdata(np.abs(d))).astype(int)
    w_obs = int(r2[d > 0].sum())
    dist = np.zeros(int(r2.sum()) + 1)
    dist[0] = 1.0
    for r in r2:
        dist = 0.5 * (dist + np.concatenate([np.zeros(r), dist[:-r]]))
    cdf_le = np.cumsum(dist)
    p_ge = 1.0 - (cdf_le[w_obs - 1] if w_obs > 0 else 0.0)
    p_le = cdf_le[w_obs]
    if alternative == "greater":
        return float(min(1.0, p_ge))
    if alternative == "less":
        return float(min(1.0, p_le))
    return float(min(1.0, 2.0 * min(p_ge, p_le)))
