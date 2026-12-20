"""Shared schedules and samplers for low-depth and HL comparisons.

Depth m means m queries, with P(+1)=cos²(m*lambda). Random windows use an
expected budget; HAE rejects whole schedules above twice the expectation.
Power-law, likelihood ladders and classical sampling spend Q exactly;
adaptive interval methods obey hard budgets. No estimator sees lambda.
New runs use a shared midpoint-grid rule and exhaustive LS/MLE searches.
The old grid convention remains available explicitly as grid_rule='legacy'.
"""
from functools import lru_cache
import json
import math

import numpy as np

from .estimators import GlobalMLE, fit_interval, fit_ls
from .hl_schedules import matched_ladder
from .schedules import incomplete_ladder_counts

DEFAULT_OPTIONS = dict(
    grid_factor=50., grid_rule='shared', ls_exact=True, ls_per_period=16, ls_candidates=4,
    ls_newton_steps=6, ls_bisections=22, gae_delta=.05,
    localization_constant=4., localization_budget_fraction=.5,
    gae_depth_rule='query_fraction', gae_postprocess='ls_grid',
    powerlaw_n_shots=10, powerlaw_postprocess='mle_grid',
    mle_per_period=32, mle_candidates=8, mle_memory_mb=256.,
    hae_rejection_factor=2.,
    mlae_n_shots=30, geometric_ratio=1.45, ladder_postprocess='mle_grid',
    adaptive_delta=.05, adaptive_planning_factor=.25,
    chebae_planning_factor=None, miqae_planning_factor=None,
    chebae_batch=100, chebae_nu=8., chebae_growth=2.,
    miqae_batch=1, miqae_interval='beta', adaptive_max_batches=1_000_000,
)
DEFAULT_WINDOWS = dict(uniform=dict(kind='uniform'),
                       gaussian=dict(kind='gaussian', sigma=5.))
LS_OPTIONS = ('grid_factor', 'grid_rule', 'ls_exact', 'ls_per_period', 'ls_candidates',
              'ls_newton_steps', 'ls_bisections')
GAE_OPTIONS = ('grid_factor', 'gae_delta', 'localization_constant',
               'localization_budget_fraction', 'gae_depth_rule', 'gae_postprocess')
PL_OPTIONS = ('powerlaw_n_shots', 'powerlaw_postprocess', 'grid_factor', 'grid_rule',
              'mle_per_period', 'mle_candidates', 'mle_memory_mb')
LADDER_OPTIONS = ('ladder_postprocess', 'grid_factor', 'grid_rule',
                  'mle_per_period', 'mle_candidates', 'mle_memory_mb')
ADAPTIVE_OPTIONS = ('adaptive_delta', 'adaptive_planning_factor', 'adaptive_max_batches')
FIELDS = ('angle', 'queries', 'shots', 'max_depth', 'rounds', 'proposals')
DIAGNOSTICS = ('stop_reason', 'depth_limited', 'planning_tolerance', 'interval_width')


class InfeasibleSchedule(ValueError):
    """The requested schedule cannot fit its query allowance."""


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or int(value) != value or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _options(options):
    unknown = set(options or {}) - set(DEFAULT_OPTIONS)
    if unknown:
        raise ValueError(f'Unknown simulation options: {sorted(unknown)}')
    o = {**DEFAULT_OPTIONS, **(options or {})}
    if o['grid_rule'] not in {'shared', 'legacy'}:
        raise ValueError('grid_rule must be shared or legacy')
    if not isinstance(o['ls_exact'], (bool, np.bool_)):
        raise ValueError('ls_exact must be boolean')
    for key in ('grid_factor', 'localization_constant', 'mle_memory_mb'):
        if not np.isfinite(o[key]) or o[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('ls_per_period', 'ls_candidates', 'ls_newton_steps', 'ls_bisections',
                'powerlaw_n_shots', 'mle_per_period', 'mle_candidates', 'mlae_n_shots',
                'chebae_batch', 'miqae_batch', 'adaptive_max_batches'):
        _integer(o[key], key)
    if not np.isfinite(o['geometric_ratio']) or o['geometric_ratio'] <= 1:
        raise ValueError('geometric_ratio must exceed one')
    if (not 0 < o['adaptive_delta'] < 1
            or not np.isfinite(o['adaptive_planning_factor'])
            or o['adaptive_planning_factor'] <= 0):
        raise ValueError('Adaptive delta must be in (0,1), planning factor finite and positive')
    for key in ('chebae_planning_factor', 'miqae_planning_factor'):
        if o[key] is not None and (not np.isfinite(o[key]) or o[key] <= 0):
            raise ValueError(f'{key} must be None or finite and positive')
    if not np.isfinite(o['chebae_nu']) or o['chebae_nu'] <= 0 or not np.isfinite(o['chebae_growth']) or o['chebae_growth'] <= 1:
        raise ValueError('ChebAE requires nu>0 and growth>1')
    if o['miqae_interval'] not in {'beta', 'chernoff'}:
        raise ValueError('miqae_interval must be beta or chernoff')
    if not 0 < o['gae_delta'] < 1 or not 0 < o['localization_budget_fraction'] < 1:
        raise ValueError('GAE delta and localisation budget fraction must be in (0,1)')
    if not np.isfinite(o['hae_rejection_factor']) or o['hae_rejection_factor'] <= 1:
        raise ValueError('hae_rejection_factor must exceed one')
    if o['gae_depth_rule'] not in {'query_fraction', 'fixed_depth', 'largest_feasible', 'legacy_halving'}:
        raise ValueError('Unknown GAE depth rule')
    if o['gae_postprocess'] not in {'ls_grid', 'ls_refined', 'mle_refined'}:
        raise ValueError('Unknown GAE postprocess')
    if o['powerlaw_postprocess'] not in {'ls_grid', 'mle_grid', 'mle_refined'}:
        raise ValueError('Unknown Power-law postprocess')
    if o['ladder_postprocess'] not in {'mle_grid', 'mle_refined'}:
        raise ValueError('Unknown likelihood-ladder postprocess')
    return o


def sample_cosine(rng, angle, depths, counts):
    """The only operation that uses the true angle."""
    depths, counts = np.asarray(depths), np.asarray(counts)
    if not np.isfinite(angle) or not 0 <= angle <= np.pi/2:
        raise ValueError('angle must lie in [0, pi/2]')
    p = np.cos(depths * angle)**2
    if angle == 0:
        p = np.ones_like(p)
    elif angle == np.pi/2:
        p = (depths % 2 == 0).astype(float)
    return rng.binomial(counts.astype(np.int64), np.clip(p, 0, 1))


def _validate_window_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError('A window specification must be a dictionary')
    kind = spec.get('kind', 'uniform')
    allowed = {
        'uniform': {'kind'}, 'harmonic': {'kind'},
        'tilted_harmonic': {'kind', 'beta', 'dynamic', 'budget', 'beta_cap', 'kappa'},
        'gaussian': {'kind', 'sigma'}, 'kaiser': {'kind', 'beta'},
        'linear': {'kind', 'alpha', 'floor'},
        'cubic': {'kind', 'alpha', 'floor'}, 'power': {'kind', 'alpha', 'floor'},
        'custom': {'kind', 'positions', 'weights'},
    }
    if kind not in allowed:
        raise ValueError(f'Unknown window kind: {kind}')
    unknown = set(spec) - allowed[kind]
    if unknown:
        raise ValueError(f'Unknown {kind} window parameters: {sorted(unknown)}')
    if kind == 'custom' and not {'positions', 'weights'} <= set(spec):
        raise ValueError('Custom windows require positions and weights')


def validate_windows(window_specs):
    """Reject misspelled parameters and names reserved for other algorithms."""
    if not isinstance(window_specs, dict):
        raise ValueError('window_specs must be a dictionary keyed by method name')
    reserved = {'hae', 'gae', 'powerlaw', 'classical', 'mlae', 'geometric', 'chebae', 'miqae'} & set(window_specs)
    if reserved:
        raise ValueError(f'Window names are reserved: {sorted(reserved)}')
    for name, spec in window_specs.items():
        if not isinstance(name, str) or not name:
            raise ValueError('Window names must be nonempty strings')
        _validate_window_spec(spec)
    return window_specs


@lru_cache(maxsize=64)
def _window(M, spec_json):
    """Preserve the original fold/normalise arithmetic for built-in windows."""
    spec = json.loads(spec_json)
    kind = spec.get('kind', 'uniform')
    D = np.arange(-M, M+1)
    if kind == 'tilted_harmonic':
        from scipy.optimize import brentq
        beta = float(spec.get('beta', 0.))
        if spec.get('dynamic', False):
            B, Q, kappa = spec['beta_cap'], spec['budget'], spec['kappa']
            target = kappa*M/Q
            if target > 1+1e-12:
                raise ValueError('Dynamic tilt requires M <= Q/kappa')
            def eta(b):
                return 1. if b == 0 or M == 1 else M*np.expm1(b/M)/np.expm1(b)
            beta = 0. if M == 1 or target >= 1 else (B if eta(B) >= target else brentq(lambda b: eta(b)-target, 0., B))
        if not np.isfinite(beta) or beta < 0:
            raise ValueError('Invalid tilt')
        m = np.arange(1, M+1, dtype=float)
        w = np.r_[0., np.exp(beta*(m/M-1))/m]
    elif kind == 'harmonic':
        w = np.r_[0., 1/np.arange(1, M+1)]
    else:
        if kind == 'uniform':
            W = np.ones(2*M+1)
        elif kind == 'gaussian':
            sigma = float(spec.get('sigma', 5.))
            if not np.isfinite(sigma) or sigma <= 0:
                raise ValueError('Gaussian sigma must be positive (width = M/sigma)')
            W = np.exp(-.5 * D**2 / (M/sigma)**2)
        elif kind == 'kaiser':
            beta = float(spec.get('beta', 5.))
            if not np.isfinite(beta) or beta < 0:
                raise ValueError('Kaiser beta must be nonnegative')
            W = np.kaiser(2*M+1, beta)
        elif kind in {'linear', 'cubic', 'power'}:
            alpha = float(spec.get('alpha', 1. if kind == 'linear' else 3.))
            floor = float(spec.get('floor', .01))
            if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(floor) or floor < 0:
                raise ValueError('Power window requires alpha>0 and floor>=0')
            W = floor + (np.abs(D)/M)**alpha
        elif kind == 'custom':
            # Piecewise-linear weights on relative positive depths m/M.
            x = np.asarray(spec['positions'], float)
            y = np.asarray(spec['weights'], float)
            if (x.ndim != 1 or x.shape != y.shape or len(x) < 2
                    or np.any(~np.isfinite(x)) or np.any(~np.isfinite(y))
                    or np.any(np.diff(x) <= 0) or x[0] != 0 or x[-1] != 1
                    or np.any(y < 0)):
                raise ValueError('Custom windows need increasing positions from 0 to 1 and nonnegative weights')
            W = np.interp(np.abs(D)/M, x, y)
        else:
            raise ValueError(f'Unknown window kind: {kind}')
        if not np.isfinite(W.sum()) or W.sum() <= 0:
            raise ValueError('Window must have nonzero finite total weight')
        W /= W.sum()
        w = np.zeros(M+1)
        np.add.at(w, np.abs(D), W)
        w /= w.sum()
        w[0] = 0
    if not np.isfinite(w.sum()) or w.sum() <= 0:
        raise ValueError('Window must have positive weight at nonzero depths')
    w /= w.sum()
    w.flags.writeable = False
    return w


def window(spec, M):
    """Return weights indexed by 0,...,M; zero has no mass.

    Gaussian ``sigma=5`` means standard deviation M/5, matching old GLSAE.
    Custom windows interpolate ``positions=[0,...,1]`` and ``weights``.
    """
    _validate_window_spec(spec)
    return _window(_integer(M, 'M'), json.dumps(spec, sort_keys=True))


@lru_cache(maxsize=256)
def gae_schedule(Q, M, delta=.05, constant=4., rule='query_fraction', fraction=.5):
    """Localisation blocks plus final uniform-window refinement.

    Query-fraction retains M, J=floor(log2(M)), and blocks j=0,...,J.
    Their shot counts are proportional to log(16/delta)+(J-j)*log(2),
    scaled to a target expected cost fraction*Q and rounded down. Every
    localisation stage and the final window [1,M] must have a shot, or the
    schedule is infeasible. All unused allowance goes to final refinement.
    M=1 uses classical sampling. Explicit historical rules are retained;
    fixed_depth uses the old constant multiplier rather than the fraction.
    """
    Q, M = _integer(Q, 'Q'), _integer(M, 'M')
    if rule not in {'query_fraction', 'fixed_depth', 'largest_feasible', 'legacy_halving'}:
        raise ValueError('Unknown GAE depth rule')
    if not 0 < delta < 1 or not np.isfinite(constant) or constant <= 0:
        raise ValueError('GAE delta must be in (0,1), constant finite and positive')
    if rule == 'query_fraction':
        if not 0 < fraction < 1:
            raise ValueError('GAE localisation query-budget fraction must lie in (0,1)')
        if M == 1:
            return (), (1, Q)
        J = M.bit_length()-1
        depths = [2**j for j in range(J+1)]
        # A common log(2) factor cancels in the normalised shot profile.
        weights = [math.log2(16/delta)+(J-j) for j in range(J+1)]
        normalizer2 = math.fsum(w*(d+1) for w,d in zip(weights, depths))
        target2 = 2*fraction*Q
        scale = target2/normalizer2
        counts = [math.floor(scale*w) for w in weights]
        cost2 = sum(n*(d+1) for d,n in zip(depths, counts))
        # Guard roundoff at integer boundaries without exceeding cQ.
        while cost2 > target2:
            scale = math.nextafter(scale, 0.)
            counts = [math.floor(scale*w) for w in weights]
            cost2 = sum(n*(d+1) for d,n in zip(depths, counts))
        if min(counts) < 1:
            raise InfeasibleSchedule(
                f'GAE at depth {M} with localisation query fraction {fraction:g} '
                f'cannot fund at least one shot in every weighted localisation stage '
                f'within its expected allowance {fraction*Q:g}.')
        final_n = (2*Q-cost2)//(M+1)
        if final_n < 1:
            raise InfeasibleSchedule(
                f'GAE at depth {M} with localisation query fraction {fraction:g} '
                f'leaves fewer than one affordable final shot from budget {Q}.')
        return tuple(zip(depths, counts)), (M, final_n)
    if rule == 'fixed_depth':
        if M == 1:
            return (), (1, Q)
        J = M.bit_length()-1
        blocks = tuple((2**j, math.ceil(constant*(math.log(16/delta)+(J-j)*math.log(2))))
                       for j in range(J+1))
        # Twice the expected cost is integral, including half-integer means.
        cost2 = sum(n*(d+1) for d,n in blocks)
        final_n = (2*Q-cost2)//(M+1)
        if final_n < 1:
            minimum_budget = (cost2+M+2)//2
            raise InfeasibleSchedule(
                f'GAE at depth {M} with localisation constant {constant:g} '
                f'needs at least {minimum_budget} expected queries for localisation '
                f'and one final shot; budget is {Q}.')
        return blocks, (M, final_n)
    if not 0 < fraction < 1:
        raise ValueError('Historical GAE localisation fraction must lie in (0,1)')
    if rule == 'legacy_halving':
        depth = M
        while depth >= 2:
            J = depth.bit_length()-1
            blocks = tuple((2**j, math.ceil(constant*(math.log(16/delta)+(J-j)*math.log(2))))
                           for j in range(J+1))
            cost = sum(n*(d+1)/2 for d,n in blocks)
            if cost <= Q*fraction:
                final_n = int((Q-cost)//((depth+1)/2))
                if final_n >= 1:
                    return blocks, (depth, final_n)
            depth //= 2
    else:
        for J in range(M.bit_length()-1, 0, -1):
            blocks = tuple((2**j, math.ceil(constant*(math.log(16/delta)+(J-j)*math.log(2))))
                           for j in range(J+1))
            cost2 = sum(n*(d+1) for d,n in blocks)
            if cost2 > 2*Q*fraction:
                continue
            depth = min(M, 2**(J+1)-1, 2*Q-cost2-1)
            if depth >= 2**J:
                return blocks, (depth, (2*Q-cost2)//(depth+1))
    return (), (1, Q)


def _schedule_depths(kmax: int, entries: int) -> tuple[np.ndarray, float]:
    """Return anchor plus floor(k**eta), saturating the chosen odd cap."""
    eta = np.log(float(kmax)) / np.log(float(entries))
    k = np.arange(1, entries + 1, dtype=float)
    values = np.exp(eta * np.log(k))
    grover = np.floor(np.nextafter(values, np.inf)).astype(np.int64)
    grover[0] = 1
    grover[-1] = kmax
    return (np.concatenate((np.array([1], dtype=np.int64), 2 * grover + 1)), float(eta))


def powerlaw_schedule(query_budget: int, max_depth: int, n_shots: int=100) -> dict:
    """Construct grouped depths/counts, filling the budget with partial ladders."""
    query_budget = _integer(query_budget, 'query_budget')
    max_depth = _integer(max_depth, 'max_depth')
    n_shots = _integer(n_shots, 'n_shots')
    requested_kmax = (max_depth - 1) // 2
    if requested_kmax == 0 or query_budget < 4 * n_shots:
        return {'depths': np.array([1], dtype=np.int64), 'counts': np.array([query_budget], dtype=np.int64), 'query_cost': query_budget, 'max_depth_used': 1, 'requested_max_depth': max_depth, 'beta': 1.0, 'eta': 0.0, 'K': 0, 'repeats': 1, 'base_shots': n_shots, 'per_entry_shots': query_budget, 'extra_single_shot_sweeps': 0, 'partial_ladder_queries': 0, 'partial_ladder_counts': np.array([0], dtype=np.int64), 'residual_depth_one_shots': 0, 'adaptation': 'classical'}
    affordable_kmax = max(1, (query_budget // n_shots - 5) // 2)
    kmax = min(requested_kmax, affordable_kmax)
    if kmax == 1:
        ungrouped_depths = np.array([1, 3], dtype=np.int64)
        eta, entries = (0.0, 1)
        adaptation = 'repeated_balanced_depths_1_3'
    else:
        upper = min(kmax * kmax, (query_budget // n_shots - 1) // 3)
        lo, hi = (2, int(upper))
        best = 2
        while lo <= hi:
            candidate = (lo + hi) // 2
            candidate_depths, _ = _schedule_depths(kmax, candidate)
            cost = n_shots * int(candidate_depths.sum())
            if cost <= query_budget:
                best = candidate
                lo = candidate + 1
            else:
                hi = candidate - 1
        entries = best
        ungrouped_depths, eta = _schedule_depths(kmax, entries)
        adaptation = 'capped_power_law_with_repeated_anchor'
    sweep_cost = int(ungrouped_depths.sum())
    per_entry_shots = query_budget // sweep_cost
    repeats = per_entry_shots // n_shots
    extra_sweeps = per_entry_shots % n_shots
    remainder = query_budget - per_entry_shots * sweep_cost
    depths, multiplicities = np.unique(ungrouped_depths, return_counts=True)
    counts = multiplicities.astype(np.int64) * per_entry_shots
    extra_counts = incomplete_ladder_counts(depths, remainder)
    counts += extra_counts
    exact_cost = int(np.dot(depths, counts))
    if exact_cost != query_budget or np.max(depths) > max_depth:
        raise AssertionError('Internal resource-accounting error')
    return {'depths': depths, 'counts': counts, 'query_cost': exact_cost, 'max_depth_used': int(depths[-1]), 'requested_max_depth': max_depth, 'beta': 1.0 / (1.0 + 2.0 * eta), 'eta': eta, 'K': entries, 'repeats': int(repeats), 'base_shots': n_shots, 'per_entry_shots': int(per_entry_shots), 'extra_single_shot_sweeps': int(extra_sweeps), 'partial_ladder_queries': int(remainder), 'partial_ladder_counts': extra_counts, 'residual_depth_one_shots': int(extra_counts[0]), 'adaptation': adaptation}


def relevant_options(name, options=None):
    """Only settings that can affect this method's results (for cache keys)."""
    o = _options(options)
    if name in ('chebae', 'miqae') and o[name+'_planning_factor'] is not None:
        o['adaptive_planning_factor'] = o[name+'_planning_factor']
    keys = (() if name == 'classical' else GAE_OPTIONS if name == 'gae'
            else PL_OPTIONS if name == 'powerlaw' else LADDER_OPTIONS if name in ('mlae','geometric')
            else ADAPTIVE_OPTIONS if name in ('chebae','miqae') else LS_OPTIONS)
    if name == 'mlae':
        keys = (*keys, 'mlae_n_shots')
    if name == 'geometric':
        keys = (*keys, 'geometric_ratio')
    if name == 'gae' and o['gae_depth_rule'] == 'fixed_depth':
        keys = tuple(k for k in keys if k != 'localization_budget_fraction')
    if name == 'gae' and o['gae_depth_rule'] == 'query_fraction':
        keys = tuple(k for k in keys if k != 'localization_constant')
    if name == 'chebae':
        keys = (*keys, 'chebae_batch', 'chebae_nu', 'chebae_growth')
    if name == 'miqae':
        keys = (*keys, 'miqae_batch', 'miqae_interval')
    if name == 'hae':
        keys = (*keys, 'hae_rejection_factor')
    if name == 'powerlaw' and o['powerlaw_postprocess'] == 'ls_grid':
        keys = (*keys, *LS_OPTIONS)
    return {k: o[k] for k in dict.fromkeys(keys)}


def make_design(name, Q, cap, options=None, window_specs=None):
    """JSON-serialisable schedule + estimator identity; never uses the angle.

    Equivalent schedules share an identity even if their supplied caps differ
    (notably the GAE and Power-law plateaus). Other windows do not affect it.
    ``active_depth`` is the allowed support maximum, not the sampled maximum.
    """
    Q, cap = _integer(Q, 'Q'), _integer(cap, 'cap')
    o = _options(options)
    windows = validate_windows(DEFAULT_WINDOWS if window_specs is None else window_specs)
    design = dict(algorithm=name, budget=Q, options=relevant_options(name, o))
    if name == 'classical':
        return {**design, 'active_depth': 1, 'shots': Q}
    if name == 'gae':
        blocks, final = gae_schedule(Q, cap, o['gae_delta'], o['localization_constant'],
                                    o['gae_depth_rule'], o['localization_budget_fraction'])
        return {**design, 'active_depth': final[0],
                'blocks': [list(b) for b in blocks], 'final': list(final)}
    if name == 'powerlaw':
        s = powerlaw_schedule(Q, cap, o['powerlaw_n_shots'])
        # Only the legacy LS grid depends on unused trailing histogram bins.
        extra = {'ls_cap': cap} if (o['powerlaw_postprocess'] == 'ls_grid'
                                   and o['grid_rule'] == 'legacy') else {}
        return {**design, 'active_depth': s['max_depth_used'], 'depths': s['depths'].tolist(),
                'counts': s['counts'].tolist(), **extra}
    if name in ('mlae', 'geometric'):
        s = matched_ladder(Q,cap,name,o['mlae_n_shots'],o['geometric_ratio'])
        return {**design, 'active_depth': s['max_depth_used'], 'depths': s['depths'].tolist(),
                'counts': s['counts'].tolist()}
    if name in ('chebae', 'miqae'):
        allowed = min(Q,cap)
        active = allowed if name == 'chebae' else 2*((allowed-1)//2)+1
        return {**design, 'active_depth': active, 'cap': allowed}
    spec = windows.get('tilt', {'kind': 'harmonic'}) if name == 'hae' else windows.get(name)
    if spec is None:
        raise ValueError(f'No window definition for {name!r}')
    w = window(spec, cap)
    mean = float(w @ np.arange(cap+1))
    shots = int(Q // mean)
    if shots < 1:
        raise InfeasibleSchedule(f'Budget {Q} cannot fund one expected shot for {name} at cap {cap}')
    return {**design, 'active_depth': int(np.flatnonzero(w)[-1]),
            'cap': cap, 'window': spec, 'shots': shots, 'mean_depth': mean}


def _ls(c, s, o):
    return fit_ls(c, s, o['grid_factor'], exact=o['ls_exact'],
                  grid_rule=o['grid_rule'],
                  per_period=o['ls_per_period'], n_cand=o['ls_candidates'],
                  newton=o['ls_newton_steps'], bisect=o['ls_bisections'])


def _counts_result(estimate, c, proposals=1):
    m = np.arange(len(c))
    return dict(angle=float(estimate), queries=int(c @ m), shots=int(c.sum()),
                max_depth=int(np.flatnonzero(c)[-1]), rounds=1, proposals=proposals)


def _one(rng, name, angle, design, o):
    Q = design['budget']
    if name == 'classical' or (name == 'gae' and not design['blocks']):
        plus = int(sample_cosine(rng, angle, 1, Q))
        estimate = np.arctan2(np.sqrt(Q-plus), np.sqrt(plus))
        return dict(angle=float(estimate), queries=Q, shots=Q, max_depth=1, rounds=1, proposals=1)
    if name == 'gae':
        schedule = []
        for d,n in (*design['blocks'], design['final']):
            schedule.append((d, rng.multinomial(n, window({'kind': 'uniform'}, d))))
        observations = [(d,c,2*sample_cosine(rng,angle,np.arange(d+1),c)-c)
                        for d,c in schedule]
        fitting = dict(loss='mle' if o['gae_postprocess']=='mle_refined' else 'ls',
                       refine=o['gae_postprocess']!='ls_grid')
        interval = (0.,np.pi/2)
        for d,c,s in observations[:-1]:
            K = math.ceil((interval[1]-interval[0])*o['grid_factor']*d)
            estimate = fit_interval(c,s,interval,K,**fitting)
            interval = (max(0.,estimate-1/d),min(np.pi/2,estimate+1/d))
        d,c,s = observations[-1]
        scale = np.sqrt(c @ np.arange(d+1,dtype=float)**2)
        K = math.ceil((interval[1]-interval[0])*o['grid_factor']*scale)
        estimate = fit_interval(c,s,interval,K,**fitting)
        costs = [_counts_result(0.,c) for _,c,_ in observations]
        return dict(angle=estimate, queries=sum(x['queries'] for x in costs),
                    shots=sum(x['shots'] for x in costs),
                    max_depth=max(x['max_depth'] for x in costs), rounds=1, proposals=1)
    if name in ('chebae', 'miqae'):
        from .adaptive import simulate
        return simulate(name,rng,angle,Q,design['cap'],delta=o['adaptive_delta'],
                        planning_factor=design['options']['adaptive_planning_factor'],
                        chebae_batch=o['chebae_batch'], chebae_nu=o['chebae_nu'],
                        chebae_growth=o['chebae_growth'], miqae_batch=o['miqae_batch'],
                        miqae_interval=o['miqae_interval'], max_batches=o['adaptive_max_batches'])
    cap = design['cap']
    w = window(design['window'], cap)
    m = np.arange(cap+1)
    proposals = 0
    while True:
        proposals += 1
        c = rng.multinomial(design['shots'], w)
        if name != 'hae' or int(c @ m) <= o['hae_rejection_factor']*design['shots']*design['mean_depth']:
            break
    s = 2*sample_cosine(rng,angle,m,c)-c
    return _counts_result(_ls(c,s,o),c,proposals)


@lru_cache(maxsize=2)
def _powerlaw_estimator(design_json):
    d = json.loads(design_json)
    o = d['options']
    postprocess = o['powerlaw_postprocess'] if d['algorithm'] == 'powerlaw' else o['ladder_postprocess']
    if postprocess == 'ls_grid':
        return None
    grid_only = postprocess == 'mle_grid'
    return GlobalMLE(d, per_period=o['mle_per_period'], top_candidates=o['mle_candidates'],
                     matrix_memory_mb=o['mle_memory_mb'],
                     grid_factor=o['grid_factor'] if grid_only else None, refine=not grid_only,
                     grid_rule=o['grid_rule'])


def simulate_batch(name, Q, cap, angle, trials, seed, options=None, window_specs=None):
    """Simulate independent trials; deterministic for a given seed and settings.

    Returns per-trial estimates, errors and realised resources. ``angle`` may
    be a scalar or a vector of length ``trials``. Sampling is in trial order.
    """
    n = _integer(trials, 'trials')
    Q, cap = _integer(Q, 'Q'), _integer(cap, 'cap')
    o = _options(options)
    design = make_design(name,Q,cap,o,window_specs)
    angles = np.broadcast_to(np.asarray(angle,float), (n,))
    if np.any(~np.isfinite(angles)) or np.any(angles<0) or np.any(angles>np.pi/2):
        raise ValueError('Angles must lie in [0, pi/2]')
    rng = np.random.default_rng(seed)
    data = {k: np.empty(n, dtype=float if k=='angle' else np.int64) for k in FIELDS}
    data.update(stop_reason=np.full(n,'fixed_schedule',dtype='<U32'),
                depth_limited=np.zeros(n,dtype=bool), planning_tolerance=np.zeros(n),
                interval_width=np.zeros(n))
    if name in ('powerlaw', 'mlae', 'geometric'):
        depths, counts = np.asarray(design['depths']), np.asarray(design['counts'])
        plus = np.asarray([sample_cosine(rng,a,depths,counts) for a in angles])
        estimator = _powerlaw_estimator(json.dumps(design,sort_keys=True))
        if estimator is None:
            c = np.zeros(cap+1,dtype=np.int64)
            c[depths] = counts
            for i, observed in enumerate(plus):
                s = np.zeros_like(c)
                s[depths] = 2*observed-counts
                data['angle'][i] = _ls(c,s,o)
        else:
            data['angle'][:] = estimator.estimate(plus)
        data['queries'][:] = int(depths @ counts)
        data['shots'][:] = int(counts.sum())
        data['max_depth'][:] = int(depths.max())
        data['rounds'][:] = data['proposals'][:] = 1
    else:
        for i,a in enumerate(angles):
            result = _one(rng,name,float(a),design,o)
            for key in FIELDS:
                data[key][i] = result[key]
            for key in DIAGNOSTICS:
                if key in result:
                    data[key][i] = result[key]
    data['errors'] = np.abs(data['angle']-angles)
    if np.any(~np.isfinite(data['errors'])) or np.any(data['max_depth']>cap):
        raise RuntimeError('Invalid trial result')
    return data
