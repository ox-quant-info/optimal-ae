"""Budget-matched likelihood ladders for the HL comparison.

Depth m counts queries; k Grover iterations give m=2k+1. Construct a
budget-feasible ladder, scale its canonical shot profile, then spend the
remaining queries in ascending partial ladders. No schedule choice uses
the unknown angle.
"""
from functools import lru_cache

import numpy as np

from .schedules import incomplete_ladder_counts


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or int(value) != value or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


@lru_cache(maxsize=64)
def matched_ladder(Q, cap, kind, n_shots=30, ratio=1.45):
    """Return immutable grouped depths/counts costing exactly Q.

    MLAE uses Grover powers 0,1,2,4,... with a flat base shot profile.
    Geometric ML uses rounded powers of ``ratio``, a near-cap rung, and a
    decreasing base profile. Base shots affect MLAE's affordable depth only.
    """
    Q, cap, n_shots = _integer(Q, 'Q'), _integer(cap, 'cap'), _integer(n_shots, 'n_shots')
    if kind not in {'mlae', 'geometric'}:
        raise ValueError('kind must be mlae or geometric')
    if not np.isfinite(ratio) or ratio <= 1:
        raise ValueError('Geometric ratio must exceed one')
    kmax = (cap-1)//2
    while kmax >= 1:
        if kind == 'mlae':
            grover = np.r_[0, 2**np.arange(kmax.bit_length())]
            base = np.full(len(grover), n_shots, dtype=np.int64)
        else:
            values = ratio**np.arange(int(np.floor(np.log(kmax)/np.log(ratio)))+1)
            grover = np.unique(np.r_[0, np.rint(values).astype(np.int64)])
            grover = np.unique(np.r_[grover, int(np.rint(grover[-1]/1.3))])
            base = np.arange(len(grover), 0, -1, dtype=np.int64)
        depths = 2*grover+1
        base_cost = int(depths @ base)
        if base_cost <= Q:
            original_counts = base*(Q//base_cost)
            cost = int(depths @ original_counts)
            counts = np.array([Q*int(n)//cost for n in original_counts], dtype=np.int64)
            remainder = Q-int(depths @ counts)
            extra_counts = incomplete_ladder_counts(depths, remainder)
            counts += extra_counts
            break
        kmax //= 2
    else:
        depths, counts = np.array([1], dtype=np.int64), np.array([Q], dtype=np.int64)
        remainder, extra_counts = 0, np.array([0], dtype=np.int64)
    if int(depths @ counts) != Q or depths[-1] > cap or np.any(counts < 1):
        raise RuntimeError('Invalid likelihood-ladder resource allocation')
    depths.setflags(write=False)
    counts.setflags(write=False)
    extra_counts.setflags(write=False)
    return dict(depths=depths, counts=counts, query_cost=Q, max_depth_used=int(depths[-1]),
                partial_ladder_queries=int(remainder), partial_ladder_counts=extra_counts,
                residual_depth_one_shots=int(extra_counts[0]))
