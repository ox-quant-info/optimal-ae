"""Exact discrete bootstrap of the ratio of independent sample quantiles."""
from functools import lru_cache

import numpy as np
from scipy.stats import binom


def intervals(raw, lookup):
    # The kth resampled observation has rank <= j if at least k indices
    # are drawn from the first j entries of the ordered original sample.
    n = 10000
    k = 1 + int(np.ceil((n-1)*.95))
    prob = np.diff(binom.sf(k-1, n, np.arange(n+1)/n))
    keep = prob > 0
    prob = prob[keep]
    prob /= prob.sum()
    weights = np.outer(prob, prob).ravel()

    @lru_cache(None)
    def sample(key):
        x = np.sort(raw[key][0])
        return x[k-1], x[keep]

    @lru_cache(None)
    def bounds(num, den):
        if num == den:
            return 1., 1.
        ratios = (sample(num)[1][:,None]/sample(den)[1]).ravel()
        order = np.argsort(ratios)
        cdf = np.cumsum(weights[order])
        return ratios[order[np.searchsorted(cdf, [.025,.975])]]

    rows = []
    for j in range(21):
        M = 2**j
        den = lookup['depth','hae',M]
        for name in ['hae','t2','t4','t8','tilt_ls','tilt_mle','hae_mle','gae','gae_mod','powerlaw']:
            num = lookup['depth',name,M]
            lo,hi = bounds(num, den)
            rows.append(dict(M=M, method=name, ratio=sample(num)[0]/sample(den)[0], low=lo, high=hi))
    return rows
