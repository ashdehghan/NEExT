"""Significance tests for scores measured on repeated, overlapping splits.

Ten stratified 70/30 splits share most of their training data, so the plain
paired t-test understates the variance of the mean difference. The corrected
resampled t-test (Nadeau and Bengio 2003) accounts for the overlap; Holm's
step-down adjustment handles several comparisons at once.
"""

import numpy as np
from scipy import stats


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def corrected_ttest(d, ratio: float) -> dict:
    """Corrected resampled t-test (Nadeau and Bengio 2003) on per-split differences d.

    t = mean(d) / sqrt((1/J + n_test/n_train) * s^2), df = J - 1, with s^2 the sample variance of d and J the number
    of splits; the 95 % CI uses the same standard error. `ratio` = n_test / n_train.
    """
    d = np.asarray(d, dtype=float)
    J = len(d)
    mean = float(d.mean())
    s2 = float(d.var(ddof=1)) if J > 1 else np.nan
    se = float(np.sqrt((1.0 / J + ratio) * s2))
    if se == 0.0:
        t, p = (np.inf if mean else 0.0), (0.0 if mean else 1.0)
    else:
        t = mean / se
        p = float(2 * stats.t.sf(abs(t), J - 1))
    half = float(stats.t.ppf(0.975, J - 1) * se)
    return {"diff": mean, "t": t, "p": p, "ci_low": mean - half, "ci_high": mean + half}
