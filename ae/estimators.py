"""Figure 1 fits on one common schedule-dependent midpoint grid.

The default LS fit evaluates every grid point with a discrete cosine
transform. Optional fast LS searches candidate basins and is approximate.
Explicit legacy rules reproduce the original grid conventions. Fitters
receive observations only, never the true angle.
"""
from typing import Any

import numpy as np
from scipy.fft import dct
from scipy.optimize import minimize_scalar


def midpoint_grid_size(depths, counts, grid_factor=50.):
    """One common grid rule for HAE, WLSAE and on-grid Power-law fitting.

    K=max(2*(m_max+1), ceil(A*sqrt(sum_m n_m*m**2))), with midpoint
    theta_j=(j+1/2)*pi/(2K). Only positive-count depths enter m_max; unused
    trailing depths therefore have no effect. The grid uses the executed
    schedule, independently of measurement outcomes and the true angle.
    """
    depths, counts = np.asarray(depths), np.asarray(counts)
    if (depths.ndim != 1 or depths.shape != counts.shape or not depths.size
            or np.any(~np.isfinite(depths)) or np.any(~np.isfinite(counts))
            or np.any(depths < 0) or np.any(counts < 0)
            or np.any(depths != np.floor(depths))
            or np.any(counts != np.floor(counts))):
        raise ValueError('Matching nonnegative integer depths and counts required')
    if not np.isfinite(grid_factor) or grid_factor <= 0:
        raise ValueError('grid_factor must be finite and positive')
    active = counts > 0
    if not np.any(active) or np.max(depths[active]) < 1:
        raise ValueError('At least one positive-depth observation is required')
    scale = np.sqrt(counts.astype(float) @ depths.astype(float)**2)
    if not np.isfinite(scale * grid_factor):
        raise ValueError('Grid size exceeds finite numerical range')
    return max(2 * (int(np.max(depths[active])) + 1),
               int(np.ceil(grid_factor * scale)))


def loss_grid(c, s, K):
    """L on theta_j = (j+1/2)*pi/(2K), j=0..K-1, via one DCT-III. O(K log K)."""
    tr, P = c.shape
    if K < 2*P:
        raise ValueError("need K >= 2M+1 to represent the degree-4M polynomial")
    N = c.sum(1)[:, None]
    A = np.zeros((tr, K)); A[:, :P] = s
    B = np.zeros((tr, K)); B[:, :2*P-1:2] = c          # index 2m
    Fs = 0.5*(dct(A, type=3, axis=1) + A[:, :1])
    Fc = 0.5*(dct(B, type=3, axis=1) + B[:, :1])
    return 1.5 - (2.0/N)*Fs + (0.5/N)*Fc


def loss_derivs(theta, c, s):
    """theta (tr,k); returns L, L', L'' of shape (tr,k)."""
    m = np.arange(c.shape[1], dtype=float)
    N = c.sum(1)[:, None]
    ph = 2.0*theta[:, :, None]*m
    c1, s1 = np.cos(ph), np.sin(ph)
    c2, s2 = np.cos(2*ph), np.sin(2*ph)
    L  = 1.5 - (2.0/N)*np.einsum('tp,tkp->tk', s, c1) \
             + (0.5/N)*np.einsum('tp,tkp->tk', c, c2)
    L1 = (4.0/N)*np.einsum('tp,tkp->tk', s*m, s1) \
       - (2.0/N)*np.einsum('tp,tkp->tk', c*m, s2)
    L2 = (8.0/N)*np.einsum('tp,tkp->tk', s*m*m, c1) \
       - (8.0/N)*np.einsum('tp,tkp->tk', c*m*m, c2)
    return L, L1, L2


def loss_only(theta, c, s):
    m = np.arange(c.shape[1], dtype=float); N = c.sum(1)[:, None]
    ph = 2.0*theta[:, :, None]*m
    return 1.5 - (2.0/N)*np.einsum('tp,tkp->tk', s, np.cos(ph)) \
               + (0.5/N)*np.einsum('tp,tkp->tk', c, np.cos(2*ph))


def dloss(theta, c, s):
    m = np.arange(c.shape[1], dtype=float); N = c.sum(1)[:, None]
    ph = 2.0*theta[:, :, None]*m
    return (4.0/N)*np.einsum('tp,tkp->tk', s*m, np.sin(ph)) \
         - (2.0/N)*np.einsum('tp,tkp->tk', c*m, np.sin(2*ph))


def estimate_grid_fast(c, s, K, per_period=16, n_cand=4, newton=6, bisect=22, chunk=None):
    """Approximate basin search; return its best candidate on the target grid."""
    tr, P = c.shape; M = P - 1
    Kc  = int(max(64, per_period*max(M, 1), 2*P))
    hw  = np.pi/(2*Kc); kap = np.pi/(2*K)
    if chunk is None:
        chunk = max(1, int(2e7 // max(n_cand*P, Kc)))
    out = np.empty(tr)
    for a in range(0, tr, chunk):
        cc, ss = c[a:a+chunk], s[a:a+chunk]
        L  = loss_grid(cc, ss, Kc)
        Lp = np.pad(L, ((0, 0), (1, 1)), constant_values=np.inf)
        isloc = (Lp[:, 1:-1] <= Lp[:, :-2]) & (Lp[:, 1:-1] <= Lp[:, 2:])
        nc  = min(n_cand, Kc - 1)
        idx = np.argpartition(np.where(isloc, L, np.inf), nc, axis=1)[:, :nc]
        th  = (idx + 0.5)*np.pi/(2*Kc)
        lo_c = np.maximum(th - hw, 0.0); hi_c = np.minimum(th + hw, np.pi/2)

        for _ in range(newton):                    # rank basins, n_cand wide
            _, L1, L2 = loss_derivs(th, cc, ss)
            ok   = L2 > 0
            step = np.where(ok, -L1/np.where(ok, L2, 1.0), -np.sign(L1)*hw)
            th   = np.clip(th + np.clip(step, -hw, hw), lo_c, hi_c)

        r   = np.arange(th.shape[0])
        win = np.argmin(loss_only(th, cc, ss), axis=1)
        lo  = lo_c[r, win][:, None].copy(); hi = hi_c[r, win][:, None].copy()

        for _ in range(bisect):                    # polish winner only, width 1
            mid  = 0.5*(lo + hi)
            left = dloss(mid, cc, ss) > 0
            hi = np.where(left, mid, hi); lo = np.where(left, lo, mid)

        thstar = 0.5*(lo + hi)
        j    = np.floor(thstar/kap - 0.5)
        cand = (np.concatenate([j, j + 1], axis=1).clip(0, K - 1) + 0.5)*kap
        out[a:a+chunk] = cand[r, np.argmin(loss_only(cand, cc, ss), axis=1)]
    return out


def fit_ls(c, s, grid_factor=50., exact=True, *, per_period=16,
           n_cand=4, newton=6, bisect=22, grid_rule='shared'):
    """Minimise LS on the shared midpoint grid, exhaustively by default.

    Exact shared fitting uses a DCT in O(K log K), evaluating the complete
    grid rather than optimising a continuous interpolant. ``exact=False``
    retains the approximate coarse-basin search. ``grid_rule='legacy'``
    preserves the former cap-based minimum K and direct exact evaluation.
    """
    if grid_rule not in {'shared', 'legacy'}:
        raise ValueError('grid_rule must be shared or legacy')
    if not np.isfinite(grid_factor) or grid_factor <= 0:
        raise ValueError("grid_factor must be finite and positive")
    c, s = np.asarray(c), np.asarray(s)
    if grid_rule == 'shared':
        K = midpoint_grid_size(np.arange(len(c)), c, grid_factor)
        if (s.shape != c.shape or np.any(~np.isfinite(s)) or np.any(np.abs(s) > c)
                or np.any(s != np.floor(s)) or np.any((c+s) % 2)):
            raise ValueError('Signed outcomes must match counts and their parity')
        last = int(np.flatnonzero(c)[-1]) + 1
        c, s = c[:last], s[:last]
    else:
        information_scale = np.sqrt(c @ np.arange(len(c), dtype=float)**2)
        K = max(2 * len(c), int(np.ceil(grid_factor * information_scale)))
    if exact:
        if grid_rule == 'shared':
            index = int(np.argmin(loss_grid(c[None, :], s[None, :], K)[0]))
            return float((index + .5) * np.pi / (2*K))
        return fit_interval(c, s, (0., np.pi / 2), K)
    return float(estimate_grid_fast(c[None, :], s[None, :], K,
        per_period=per_period, n_cand=n_cand, newton=newton, bisect=bisect)[0])


def fit_interval(c, s, interval, K, *, loss="ls", refine=False):
    """Fit a midpoint grid, optionally refining each sampled local minimum.

    ``loss='ls'`` is the original least-squares objective; ``'mle'`` is
    Bernoulli negative log likelihood. Refinement keeps the best grid point
    and also checks the interval endpoints. No fitting step uses randomness.
    """
    if loss not in {"ls", "mle"}:
        raise ValueError("loss must be 'ls' or 'mle'")
    lo, hi = interval
    K = max(1, int(K))
    m = np.flatnonzero(c)
    plus, minus = (c[m] + s[m]) / 2, (c[m] - s[m]) / 2

    def objective(theta):
        phase = m[:, None] * np.atleast_1d(theta)
        if loss == "ls":
            co = np.cos(2 * phase)
            return plus @ (1 - co)**2 + minus @ (1 + co)**2
        return (-plus @ np.log(np.maximum(np.cos(phase)**2, 1e-300))
                - minus @ np.log(np.maximum(np.sin(phase)**2, 1e-300)))

    best_loss, best = np.inf, (lo + hi) / 2
    chunk = max(1, min(4096, 1_000_000 // max(1, len(m))))
    grid_losses = []
    for start in range(0, K, chunk):
        theta = lo + (np.arange(start, min(K, start + chunk)) + .5) * (hi - lo) / K
        # Keep the original LS evaluation order for the default estimator.
        if loss == "ls":
            co = np.cos(2 * m[:, None] * theta)
            losses = plus @ (1 - co)**2 + minus @ (1 + co)**2
        else:
            losses = objective(theta)
        if refine:
            grid_losses.append(losses)
        j = int(np.argmin(losses))
        if losses[j] < best_loss:
            best_loss, best = losses[j], theta[j]
    if refine:
        values = np.concatenate(grid_losses)
        minima = np.flatnonzero((values <= np.r_[np.inf, values[:-1]]) &
                               (values <= np.r_[values[1:], np.inf]))
        step = (hi - lo) / K
        for index in minima:
            center = lo + (index + .5) * step
            result = minimize_scalar(lambda x: float(objective(x)[0]),
                                     bounds=(max(lo, center-step), min(hi, center+step)),
                                     method="bounded", options={"xatol": 1e-12})
            if result.fun < best_loss:
                best_loss, best = result.fun, result.x
        for endpoint in (lo, hi):
            value = float(objective(endpoint)[0])
            if value < best_loss:
                best_loss, best = value, endpoint
    return float(best)


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


class GlobalMLE:
    """Reusable batched grid-plus-refinement MLE for a fixed schedule."""

    def __init__(self, schedule: dict[str, Any], per_period: int=32, top_candidates: int=8,
                 matrix_memory_mb: float=64, *, grid_factor=None, refine=True,
                 grid_rule='shared') -> None:
        self.depths = np.asarray(schedule['depths'], dtype=np.int64)
        self.counts = np.asarray(schedule['counts'], dtype=np.int64)
        if self.depths.ndim != 1 or self.depths.shape != self.counts.shape or np.any(self.depths < 1) or np.any(self.counts < 1):
            raise ValueError('schedule must have positive matching depths/counts')
        self.per_period = _positive_integer(per_period, 'per_period')
        self.top_candidates = _positive_integer(top_candidates, 'top_candidates')
        if matrix_memory_mb <= 0:
            raise ValueError('matrix_memory_mb must be positive')
        self.memory_bytes = max(1024 * 1024, int(matrix_memory_mb * 1024 ** 2))
        self.refine = bool(refine)
        if grid_rule not in {'shared', 'legacy'}:
            raise ValueError('grid_rule must be shared or legacy')
        self._shared_grid_only = grid_rule == 'shared' and grid_factor is not None and not refine
        if grid_factor is None:
            intervals = max(256, int(np.ceil(self.per_period * self.depths.max() / 2)))
            self.grid = np.linspace(0.0, np.pi / 2, intervals + 1)
        else:
            if not np.isfinite(grid_factor) or grid_factor <= 0:
                raise ValueError("grid_factor must be finite and positive")
            if grid_rule == 'shared':
                size = midpoint_grid_size(self.depths, self.counts, grid_factor)
            else:
                # Original Power-law grid used an additional interval factor.
                scale = np.sqrt(self.counts @ self.depths.astype(float)**2)
                size = max(1, int(np.ceil((np.pi / 2) * grid_factor * scale)))
            self.grid = (np.arange(size) + .5) * (np.pi / 2) / size
        self._log_odds = None
        self._base = None
        cache_bytes = self.depths.size * self.grid.size * 8
        if cache_bytes <= self.memory_bytes // 2:
            if grid_factor is None:
                self._log_odds, self._base = self._matrix(self.grid)
            else:
                # Build large fine-grid caches in blocks to limit temporaries.
                self._log_odds = np.empty((self.depths.size, self.grid.size))
                self._base = np.empty(self.grid.size)
                block = max(128, self.memory_bytes // max(1, 12 * self.depths.size * 8))
                for first in range(0, self.grid.size, block):
                    stop = min(first + block, self.grid.size)
                    self._log_odds[:, first:stop], self._base[first:stop] = self._matrix(self.grid[first:stop])
        self.last_diagnostics: dict[str, Any] = {}

    def _matrix(self, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phase = self.depths[:, None] * grid[None, :]
        log_p = np.log(np.maximum(np.cos(phase) ** 2, 1e-300))
        log_q = np.log(np.maximum(np.sin(phase) ** 2, 1e-300))
        base = self.counts @ log_q
        return (log_p - log_q, base)

    def _likelihood_grid(self, successes: np.ndarray) -> np.ndarray:
        if self._log_odds is not None:
            return successes @ self._log_odds + self._base
        out = np.empty((successes.shape[0], self.grid.size), dtype=float)
        block = max(128, self.memory_bytes // max(1, 6 * self.depths.size * 8))
        for first in range(0, self.grid.size, block):
            stop = min(first + block, self.grid.size)
            log_odds, base = self._matrix(self.grid[first:stop])
            out[:, first:stop] = successes @ log_odds + base
        return out

    def _log_likelihood(self, theta: float, successes: np.ndarray) -> float:
        phase = self.depths * theta
        log_p = np.log(np.maximum(np.cos(phase) ** 2, 1e-300))
        log_q = np.log(np.maximum(np.sin(phase) ** 2, 1e-300))
        return float(successes @ log_p + (self.counts - successes) @ log_q)

    def _refine(self, values: np.ndarray, successes: np.ndarray) -> tuple[float, int]:
        maxima = np.flatnonzero((values >= np.concatenate(([-np.inf], values[:-1]))) & (values >= np.concatenate((values[1:], [-np.inf]))))
        if maxima.size > self.top_candidates:
            take = np.argpartition(values[maxima], -self.top_candidates)[-self.top_candidates:]
            maxima = maxima[take]
        best_index = int(np.argmax(values))
        best_theta = float(self.grid[best_index])
        best_value = self._log_likelihood(best_theta, successes)
        calls = 1
        for theta in (0.0, np.pi / 2):
            value = self._log_likelihood(theta, successes)
            calls += 1
            if value > best_value:
                best_theta, best_value = (theta, value)
        for index in maxima:
            left = self.grid[max(0, int(index) - 1)]
            right = self.grid[min(self.grid.size - 1, int(index) + 1)]
            result = minimize_scalar(lambda theta: -self._log_likelihood(theta, successes), bounds=(left, right), method='bounded', options={'xatol': 1e-12, 'maxiter': 100})
            calls += result.nfev
            if -result.fun > best_value:
                best_theta, best_value = (float(result.x), float(-result.fun))
        return (best_theta, calls)

    def estimate(self, successes: np.ndarray) -> np.ndarray | float:
        """Estimate one vector or a batch of grouped binomial counts."""
        successes = np.asarray(successes)
        single = successes.ndim == 1
        if single:
            successes = successes[None, :]
        if successes.ndim != 2 or successes.shape[1] != len(self.depths) or np.any(successes < 0) or np.any(successes > self.counts) or np.any(successes != np.floor(successes)):
            raise ValueError('successes must be integer counts matching the schedule')
        if len(self.depths) == 1 and self.depths[0] == 1 and not self._shared_grid_only:
            estimates = np.arccos(np.sqrt(successes[:, 0] / self.counts[0]))
            return float(estimates[0]) if single else estimates
        successes = successes.astype(float, copy=False)
        estimates = np.empty(successes.shape[0], dtype=float)
        cached_bytes = 0 if self._log_odds is None else self._log_odds.nbytes
        batch_size = max(1, (self.memory_bytes - cached_bytes) // (3 * self.grid.size * 8))
        objective_calls = 0
        for first in range(0, len(successes), batch_size):
            stop = min(first + batch_size, len(successes))
            likelihoods = self._likelihood_grid(successes[first:stop])
            for local, row in enumerate(likelihoods):
                if self.refine:
                    theta, calls = self._refine(row, successes[first + local])
                else:
                    theta, calls = float(self.grid[int(np.argmax(row))]), 0
                estimates[first + local] = theta
                objective_calls += calls
        self.last_diagnostics = {'grid_points': int(self.grid.size), 'per_period': self.per_period, 'top_candidates': self.top_candidates, 'objective_calls': int(objective_calls), 'trials': int(successes.shape[0]), 'refined': self.refine}
        return float(estimates[0]) if single else estimates
