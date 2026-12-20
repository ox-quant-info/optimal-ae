"""Resource-budgeted ChebAE and modified iterative AE.

Both methods update confidence intervals adaptively; neither uses a global
estimator grid. Depth is capped by M and each batch is truncated to the hard
query budget Q. The planning tolerance controls batching/confidence choices,
not an accuracy guarantee or an early stopping criterion. Every run returns
an estimate, including numerical conflicts and safety-limit stops.

ChebAE adapts Rall and Fuller's implementation (Quantum 7, 937, 2023;
https://github.com/qiskit-community/ChebAE/blob/main/chebae.ipynb), distributed
under Apache-2.0; see ../THIRD_PARTY_LICENSE.txt. This extraction preserves the
project's budgeted adaptation: grouped cosine sampling, legal-depth selection,
absolute interval gaps, hard query budgets and diagnostic stopping outcomes.
Modified IAE independently implements the interval/depth rules of Fukuzawa
et al. (arXiv:2208.14612), with these budget/depth constraints. Native theorem
guarantees are not asserted for either resource-constrained variant.
"""
from functools import lru_cache

import numpy as np
from scipy.stats import beta


def _result(angle, queries, shots, max_depth, rounds, proposals=1, **diagnostics):
    return dict(angle=float(angle), queries=int(queries), shots=int(shots),
                max_depth=int(max_depth), rounds=int(rounds), proposals=int(proposals),
                **diagnostics)


def _validate_interval(tolerance, delta, batch, max_batches):
    if not 0 < tolerance < .5 or not 0 < delta < 1:
        raise ValueError("Require 0 < tolerance < 1/2 and 0 < delta < 1")
    if int(batch) != batch or batch < 1 or int(max_batches) != max_batches or max_batches < 1:
        raise ValueError("batch and max_batches must be positive integers")


def _cp(hits, shots, alpha):
    """Two-sided Clopper--Pearson interval for a binomial probability."""
    lo = 0. if hits == 0 else beta.ppf(alpha / 2, hits, shots - hits + 1)
    hi = 1. if hits == shots else beta.ppf(1 - alpha / 2, hits + 1, shots - hits)
    return float(lo), float(hi)


@lru_cache(maxsize=128)
def _cp_max_error(alpha, shots):
    k = np.arange(shots + 1)
    lo = beta.ppf(alpha / 2, k, shots - k + 1)
    hi = beta.ppf(1 - alpha / 2, k + 1, shots - k)
    lo[0], hi[-1] = 0., 1.
    return float(np.max(hi - lo) / 2)


def _next_cheb(lo, hi, minimum):
    left, right = np.arccos(hi), np.arccos(lo)
    degree = int((np.pi / 2) / (right - left))
    while degree > minimum:
        if int(2 * degree * left / np.pi) == int(2 * degree * right / np.pi):
            return degree
        degree -= 1
    return None


def _invert_cheb(midpoint, degree, probability):
    quadrant = int(np.floor(2 * degree * np.arccos(midpoint) / np.pi))
    phase = np.arccos(2 * probability - 1) / (2 * degree)
    if quadrant % 2:
        phase = np.pi / degree - phase
    return float(np.cos(phase + np.pi * (quadrant // 2) / degree))


def _next_odd_depth(depth, lo, hi):
    candidate = int(np.floor((np.pi / 2) / (hi - lo)))
    candidate -= (candidate + 1) % 2
    while candidate >= 3 * depth:
        left = int(np.floor(candidate * lo / (np.pi / 2)))
        right = int(np.ceil(candidate * hi / (np.pi / 2))) - 1
        if left == right:
            return candidate
        candidate -= 2
    return depth


def _validate(Q, M, delta, tolerance_factor, batch, max_batches):
    if not np.isfinite(Q) or int(Q) != Q or Q < 1:
        raise ValueError("Q must be a positive integer")
    if not np.isfinite(M) or int(M) != M or M < 1:
        raise ValueError("M must be a positive integer")
    if not 0 < delta < 1 or not np.isfinite(tolerance_factor) or tolerance_factor <= 0:
        raise ValueError("Require 0<delta<1 and a finite positive tolerance_factor")
    tolerance = min(.25, float(tolerance_factor)/np.sqrt(float(Q)*float(M)))
    _validate_interval(tolerance, delta, batch, max_batches)
    return int(Q), int(M), tolerance


def _bounded_cheb(lo, hi, minimum, cap):
    """Largest permitted degree satisfying the original monotone-branch test."""
    left, right = np.arccos(hi), np.arccos(lo)
    degree = min(int((np.pi/2)/(right-left)), int(cap))
    while degree > minimum:
        if int(2*degree*left/np.pi) == int(2*degree*right/np.pi):
            return degree
        degree -= 1
    return None


def _bounded_odd(depth, lo, hi, cap):
    """Largest permitted odd depth satisfying modified IAE's branch test."""
    candidate = min(int(np.floor((np.pi/2)/(hi-lo))), int(cap))
    candidate -= (candidate+1) % 2
    while candidate >= 3*depth:
        left = int(np.floor(candidate*lo/(np.pi/2)))
        right = int(np.ceil(candidate*hi/(np.pi/2)))-1
        if left == right:
            return candidate
        candidate -= 2
    return depth


def _chebae(rng, lam, Q, M, delta=.05, tolerance_factor=.25,
                    batch=100, nu=8., r=2., max_batches=1_000_000):
    """ChebAE-derived experiment with depth <=M and total queries <=Q.

    Planning tolerance is min(1/4, tolerance_factor/sqrt(Q*M)); the factor
    may exceed one. It is not a
    promised output error, and reaching it does not terminate the experiment.
    ``depth_limited`` records that native selection proposed a depth above M.
    Returned ``interval_width`` is in angle units, although native ChebAE
    maintains an interval for sin(lambda).
    """
    from .algorithms import sample_cosine

    Q, M, tolerance = _validate(Q,M,delta,tolerance_factor,batch,max_batches)
    if not np.isfinite(r) or r <= 1 or not np.isfinite(nu) or nu <= 0:
        raise ValueError("Require finite r>1 and nu>0")
    stages = max(1, int(np.ceil(np.log(1/(2*tolerance))/np.log(r))))
    alpha = delta/stages
    max_error = _cp_max_error(alpha, int(batch))
    lo, hi, degree = 0., 1., 1
    hits = observations = queries = shots = batches = maximum = 0
    depth_limited = False
    reason = "budget"
    while queries < Q:
        if batches >= max_batches:
            reason = "max_batches"
            break
        if hi <= lo or np.arccos(lo) <= np.arccos(hi):
            reason = "precision_limit"
            break
        proposed = _next_cheb(lo,hi,degree*r)
        if proposed is not None and proposed > M:
            depth_limited = True
        next_degree = _bounded_cheb(lo,hi,degree*r,min(M,Q-queries))
        if next_degree is not None:
            degree, hits, observations = next_degree, 0, 0
        affordable = (Q-queries)//degree
        if affordable == 0:
            break
        gap = abs(np.cos(degree*np.arccos(hi))**2
                  - np.cos(degree*np.arccos(lo))**2)
        count = 1 if gap > 0 and max_error*(hi-lo)/gap < nu*tolerance else int(batch)
        count = min(count, affordable)
        plus = int(sample_cosine(rng,lam,degree,count))
        hits += count-plus if degree % 2 else plus
        observations += count
        queries += count*degree
        shots += count
        batches += 1
        maximum = max(maximum,degree)
        p_lo,p_hi = _cp(hits,observations,alpha)
        midpoint = (lo+hi)/2
        a_lo,a_hi = sorted((_invert_cheb(midpoint,degree,p_lo),
                            _invert_cheb(midpoint,degree,p_hi)))
        new_lo, new_hi = max(lo,a_lo-1e-15,0.), min(hi,a_hi+1e-15,1.)
        if not np.isfinite(new_lo+new_hi) or new_lo > new_hi:
            reason = "interval_conflict"
            break  # retain the previous valid interval; do not drop this run
        lo,hi = new_lo,new_hi
    estimate = float(np.arcsin(np.clip((lo+hi)/2,0,1)))
    return _result(estimate,queries,shots,maximum,batches,
                          stop_reason=reason,depth_limited=depth_limited,
                          planning_tolerance=tolerance,
                          interval_width=float(np.arcsin(hi)-np.arcsin(lo)))


def _miqae(rng, lam, Q, M, delta=.05, tolerance_factor=.25,
                   batch=1, interval="beta", max_batches=1_000_000):
    """Modified-IAE-derived experiment with depth <=M and total queries <=Q.

    Uses native odd-depth selection and interval inversion. At a capped depth,
    sampling continues with accumulated observations until budget exhaustion;
    the native per-round shot ceiling and tolerance stop are not applied.
    ``interval='beta'`` is the native numerical Clopper--Pearson choice;
    ``'chernoff'`` uses its Hoeffding interval. Neither choice inherits a
    theorem-level guarantee after these resource/stopping modifications.
    """
    from .algorithms import sample_cosine

    Q,M,tolerance = _validate(Q,M,delta,tolerance_factor,batch,max_batches)
    if interval not in ("beta","chernoff"):
        raise ValueError("interval must be 'beta' or 'chernoff'")
    lo,hi,depth = 0.,np.pi/2,1
    limit = np.pi/(4*tolerance)
    largest_depth = 2*((min(Q,M)-1)//2)+1
    if 2*delta*largest_depth >= 3*limit:
        raise ValueError("Planning factor and delta give a modified-IAE confidence level "
                         "outside (0,1); reduce planning_factor or delta")
    queries = shots = batches = maximum = 0
    hits = observations = 0
    quadrant = 0
    depth_limited = False
    reason = "budget"
    while queries < Q:
        if batches >= max_batches:
            reason = "max_batches"
            break
        if hi <= lo:
            reason = "precision_limit"
            break
        affordable = (Q-queries)//depth
        if affordable == 0:
            break
        count = min(int(batch),affordable)
        hits += count-int(sample_cosine(rng,lam,depth,count))
        observations += count
        queries += count*depth
        shots += count
        batches += 1
        maximum = max(maximum,depth)
        alpha = 2*delta*depth/(3*limit)
        if interval == "beta":
            p_lo,p_hi = _cp(hits,observations,alpha)
        else:
            radius = np.sqrt(np.log(2/alpha)/(2*observations))
            p_lo,p_hi = max(0.,hits/observations-radius),min(1.,hits/observations+radius)
        gamma_lo,gamma_hi = np.arcsin(np.sqrt([p_lo,p_hi]))
        if quadrant % 2:
            gamma_lo,gamma_hi = np.pi/2-gamma_hi,np.pi/2-gamma_lo
        new_lo = max(0.,float((quadrant*np.pi/2+gamma_lo)/depth))
        new_hi = min(np.pi/2,float((quadrant*np.pi/2+gamma_hi)/depth))
        if not np.isfinite(new_lo+new_hi) or new_lo > new_hi:
            reason = "interval_conflict"
            break
        lo,hi = new_lo,new_hi
        if hi <= lo:
            reason = "precision_limit"
            break
        proposed = _next_odd_depth(depth,lo,hi)
        if proposed > M:
            depth_limited = True
        next_depth = _bounded_odd(depth,lo,hi,min(M,Q-queries))
        if next_depth > depth:
            depth, hits, observations = next_depth,0,0
            quadrant = int(np.floor(depth*lo/(np.pi/2)))
    return _result(float((lo+hi)/2),queries,shots,maximum,batches,
                          stop_reason=reason,depth_limited=depth_limited,
                          planning_tolerance=tolerance,interval_width=float(hi-lo))



def simulate(name, rng, angle, Q, cap, delta=.05, planning_factor=.25, *,
             chebae_batch=100, chebae_nu=8., chebae_growth=2., miqae_batch=1,
             miqae_interval='beta', max_batches=1_000_000):
    """Return one adaptive estimate and all realised-resource diagnostics.

    A finite positive ``planning_factor`` sets min(1/4, factor/sqrt(Q*cap));
    it may exceed one. ``interval_width``
    is in angle units for both methods. ``stop_reason`` is one of budget,
    max_batches, precision_limit or interval_conflict; no outcome is dropped.
    """
    if name not in {'chebae', 'miqae'}:
        raise ValueError('Adaptive method must be chebae or miqae')
    for value, label in ((Q, 'Q'), (cap, 'cap')):
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or int(value) != value or value < 1:
            raise ValueError(f'{label} must be a positive integer')
    if name == 'chebae':
        return _chebae(rng, angle, Q, cap, delta=delta, tolerance_factor=planning_factor,
                       batch=chebae_batch, nu=chebae_nu, r=chebae_growth,
                       max_batches=max_batches)
    return _miqae(rng, angle, Q, cap, delta=delta, tolerance_factor=planning_factor,
                  batch=miqae_batch, interval=miqae_interval, max_batches=max_batches)
