"""Integer query allocation for fixed-depth measurement schedules."""

import numpy as np


def incomplete_ladder_counts(depths, remainder):
    """Spend ``remainder`` queries in repeated ascending partial ladders.

    ``depths`` contains distinct increasing positive integer query depths,
    beginning with one. Each pass adds one shot at every successive depth
    until the next shot is unaffordable, then restarts at depth one. Equal
    passes are batched without changing this order. The returned counts are
    additional shots only; their query cost is exactly ``remainder``.
    """
    depths = np.asarray(depths)
    if (depths.ndim != 1 or not depths.size
            or np.any(~np.isfinite(depths)) or np.any(depths < 1)
            or np.any(depths != np.floor(depths)) or depths[0] != 1
            or np.any(depths[1:] <= depths[:-1])):
        raise ValueError('Depths must be increasing distinct positive integers starting at one')
    if (isinstance(remainder, (bool, np.bool_)) or not np.isfinite(remainder)
            or int(remainder) != remainder or remainder < 0):
        raise ValueError('remainder must be a nonnegative integer')
    remaining = int(remainder)
    prefix = np.cumsum(depths, dtype=np.int64)
    extra = np.zeros(len(depths), dtype=np.int64)
    while remaining:
        length = int(np.searchsorted(prefix, remaining, side='right'))
        passes, remaining = divmod(remaining, int(prefix[length - 1]))
        extra[:length] += passes
    return extra
