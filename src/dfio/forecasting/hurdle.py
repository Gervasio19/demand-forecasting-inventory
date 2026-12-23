"""Hurdle head for the window quantiles of dormant items (D116, D117).

Demand of a window block, given that the item is dormant at the forecast date:

- **restart**: logistic regression for P(any sale in the block); P0 = 1 - that;
- **size given restart**: zero-truncated NB1 (``Var = d * mean`` before truncation), maximum likelihood.

Both use the same inputs: category, log out-of-fold window mean, log days since the last sale and log
sales level before the stop. They are fitted on the out-of-fold Sundays of D101 whose block had ended,
so nothing after the forecast date is read. The quantile of the mixture is

    q = 0                                          if P0 >= tau
    q = size quantile at (tau - P0) / (1 - P0)     otherwise.

Every setting in ``HurdleParams`` was fixed before the code was written (D117); none is tuned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln
from scipy.stats import nbinom

from dfio.forecasting.base import ForecastSpec, WindowDist
from dfio.forecasting.oof import OofForecast, block_forecasts, check_causal

ETA_BOUND = 20.0  # numerical safety of the log mean; far outside any real window demand


@dataclass(frozen=True)
class HurdleParams:
    """Pre-registered settings (D117)."""

    min_restarts: int = 50
    l2: float = 1.0
    d_bounds: tuple[float, float] = (1.01, 1000.0)
    level_days: int = 91
    mean_floor: float = 0.01


@dataclass(frozen=True)
class Cases:
    """One row per (Sunday, dormant item) of one block."""

    day: np.ndarray  # forecast Sunday s
    cat: np.ndarray
    x: np.ndarray  # (n, 3) inputs
    y: np.ndarray  # units sold in the block

    def __len__(self) -> int:
        return len(self.day)

    def take(self, keep: np.ndarray) -> Cases:
        return Cases(self.day[keep], self.cat[keep], self.x[keep], self.y[keep])


class HurdleInputs:
    """The three numeric inputs at any past day s; uses sales up to s only."""

    def __init__(self, sales: np.ndarray, params: HurdleParams):
        n, t = sales.shape
        self.p = params
        self.cum = np.zeros((n, t + 1))
        np.cumsum(sales, axis=1, out=self.cum[:, 1:])
        self.last = np.zeros((n, t + 1), np.int64)  # 1-based day of the last sale up to s
        self.last[:, 1:] = np.maximum.accumulate(np.where(sales > 0, np.arange(1, t + 1), 0), axis=1)

    def at(self, s: int, rows: np.ndarray, window_mean: np.ndarray) -> np.ndarray:
        last = self.last[rows, s]
        if (last == 0).any():
            raise ValueError("a dormant item must have sold before")
        first = np.maximum(last - self.p.level_days, 0)
        level = (self.cum[rows, last] - self.cum[rows, first]) / (last - first)
        gap = np.maximum(s - last, 1)
        return np.column_stack([np.log(np.maximum(window_mean, self.p.mean_floor)), np.log(gap), np.log(level)])


def block_cases(
    oof: list[OofForecast], sales: np.ndarray, valid: np.ndarray, cats: np.ndarray, t: int, start: int, end: int, inputs: HurdleInputs
) -> Cases:
    """Dormant out-of-fold cases of steps start+1..end; masked days count as 0 in forecast and actual."""
    parts = []
    for f in block_forecasts(oof, start, end):
        check_causal(f, t)
        k = np.flatnonzero(f.dormant)
        rows = f.rows[k]
        cols = np.arange(f.origin + start, f.origin + end)
        ok = valid[np.ix_(rows, cols)]
        used = ok.any(axis=1)
        y = np.where(ok, sales[np.ix_(rows, cols)], 0.0).sum(axis=1)[used]
        m = np.where(ok, f.mean[k, start + 1 - f.first_step : end + 1 - f.first_step], 0.0).astype(np.float64).sum(axis=1)[used]
        rows = rows[used]
        parts.append(Cases(np.full(len(rows), f.origin), cats[rows], inputs.at(f.origin, rows, m), y))
    if not parts:
        return Cases(np.empty(0, int), np.empty(0, "U1"), np.empty((0, 3)), np.empty(0))
    return Cases(*(np.concatenate([getattr(p, a) for p in parts]) for a in ("day", "cat", "x", "y")))


# ---------------------------------------------------------------------- likelihoods


def logit_nll(theta, g, x, z, l2):
    """Negative log-likelihood and gradient. ``g``: one-hot intercept groups, ``x``: standardised inputs."""
    k = g.shape[1]
    eta = g @ theta[:k] + x @ theta[k:]
    r = expit(eta) - z
    value = np.logaddexp(0.0, eta).sum() - (z * eta).sum() + 0.5 * l2 * (theta[k:] ** 2).sum()
    return value, np.concatenate([g.T @ r, x.T @ r + l2 * theta[k:]])


def ztnb_nll(theta, g, x, y, l2):
    """Zero-truncated NB1: log mean = intercept + x * slope, log(d - 1) per group; value and gradient."""
    k, m = g.shape[1], x.shape[1]
    raw = g @ theta[:k] + x @ theta[k : k + m]
    eta = np.clip(raw, -ETA_BOUND, ETA_BOUND)
    u = g @ theta[k + m :]
    d = 1.0 + np.exp(u)
    r = np.exp(eta - u)
    z = -r * np.log(d)  # log P(0) of the untruncated distribution
    p_pos = -np.expm1(z)
    value = -(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + z + y * (u - np.log(d)) - np.log(p_pos)).sum()
    value += 0.5 * l2 * (theta[k : k + m] ** 2).sum()
    dg = r * (digamma(y + r) - digamma(r))
    d_eta = np.where(np.abs(raw) < ETA_BOUND, dg + z / p_pos, 0.0)
    d_u = -dg + (-z - r * (d - 1) / d) / p_pos + y / d
    return value, -np.concatenate([g.T @ d_eta, x.T @ d_eta - l2 * theta[k : k + m], g.T @ d_u])


def ztnb_quantile(mean: np.ndarray, d: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Smallest integer q >= 1 with P(Y <= q | Y > 0) >= u. Works on upper tails, so a tiny P(Y > 0) is exact."""
    mean, d, u = np.broadcast_arrays(np.asarray(mean, float), np.asarray(d, float), np.asarray(u, float))
    r, p = mean / (d - 1.0), 1.0 / d
    target = (1.0 - u) * -np.expm1(r * np.log(p)) * (1 + 1e-12)
    lo, hi = np.zeros(mean.shape), np.ones(mean.shape)
    while (short := nbinom.sf(hi, r, p) > target).any():
        lo, hi = np.where(short, hi, lo), np.where(short, 2 * hi, hi)
    while (hi - lo > 1).any():
        mid = np.floor((lo + hi) / 2)
        enough = nbinom.sf(mid, r, p) <= target
        lo, hi = np.where(enough, lo, mid), np.where(enough, mid, hi)
    return hi


def mixture_quantiles(p0: np.ndarray, mean: np.ndarray, d: np.ndarray, levels) -> np.ndarray:
    """(n, Q) quantiles of: 0 with probability P0, else zero-truncated NB1(mean, d)."""
    out = np.zeros((len(p0), len(levels)))
    for j, tau in enumerate(levels):
        k = p0 < tau
        if k.any():
            out[k, j] = ztnb_quantile(mean[k], d[k], (tau - p0[k]) / (1.0 - p0[k]))
    return out


# ---------------------------------------------------------------------- fit


@dataclass(frozen=True)
class HurdleFit:
    groups: dict[str, int]  # category -> intercept group
    pooled: int | None  # group of the categories with too few restarts
    center: np.ndarray
    scale: np.ndarray
    size_center: np.ndarray
    size_scale: np.ndarray
    restart_coef: np.ndarray
    size_coef: np.ndarray
    base_rate: dict[str, float]  # past restart rate per category (reference of the Brier score)

    def group(self, cats: np.ndarray) -> np.ndarray:
        """Intercept group per row; -1 = unknown category and nothing pooled."""
        return np.array([self.groups.get(c, -1 if self.pooled is None else self.pooled) for c in cats], int)

    def predict(self, cats: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(known, P(restart), untruncated mean, dispersion); rows with known = False must keep the base head."""
        grp = self.group(cats)
        g = np.maximum(grp, 0)
        k = max([*self.groups.values(), -1 if self.pooled is None else self.pooled]) + 1
        p = expit(self.restart_coef[:k][g] + (x - self.center) / self.scale @ self.restart_coef[k:])
        m = x.shape[1]
        eta = self.size_coef[:k][g] + (x - self.size_center) / self.size_scale @ self.size_coef[k : k + m]
        d = 1.0 + np.exp(self.size_coef[k + m :][g])
        return grp >= 0, p, np.exp(np.clip(eta, -ETA_BOUND, ETA_BOUND)), d


def _standardise(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sd = x.std(axis=0)
    return x.mean(axis=0), np.where(sd > 1e-12, sd, 1.0)


def _solve(fun, start, args, bounds):
    res = minimize(fun, start, args=args, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000, "maxfun": 5000, "ftol": 1e-13, "gtol": 1e-6})
    if not np.isfinite(res.fun) or res.status == 1:  # 1 = iteration limit
        raise RuntimeError(f"hurdle fit did not converge: {res.message}")
    return res.x


def fit_hurdle(cases: Cases, params: HurdleParams) -> HurdleFit | None:
    """Fit both parts, or None with fewer than ``min_restarts`` restarts in the block (base head)."""
    z = cases.y > 0
    if z.sum() < params.min_restarts:
        return None
    names = np.unique(cases.cat)
    enough = [c for c in names if (z & (cases.cat == c)).sum() >= params.min_restarts]
    groups = {c: i for i, c in enumerate(enough)}
    pooled = len(enough) if len(enough) < len(names) else None
    code = np.array([groups.get(c, pooled) for c in cases.cat], int)
    k = len(enough) + (pooled is not None)
    g = np.eye(k)[code]
    m = cases.x.shape[1]
    eta_box, free = (-ETA_BOUND, ETA_BOUND), (None, None)

    center, scale = _standardise(cases.x)
    start = np.concatenate([np.full(k, np.log(z.mean() / max(1 - z.mean(), 1e-6))), np.zeros(m)])
    restart = _solve(logit_nll, start, (g, (cases.x - center) / scale, z.astype(float), params.l2), [eta_box] * k + [free] * m)

    y, xs, gs = cases.y[z], cases.x[z], g[z]
    sc, ss = _standardise(xs)
    d_box = tuple(np.log(np.asarray(params.d_bounds) - 1.0))
    d0 = np.log(np.clip(y.var() / y.mean(), 1.5, 100.0) - 1.0)
    start = np.concatenate([np.full(k, np.log(y.mean())), np.zeros(m), np.full(k, d0)])
    size = _solve(ztnb_nll, start, (gs, (xs - sc) / ss, y, params.l2), [eta_box] * k + [free] * m + [d_box] * k)
    rates = {str(c): float(z[cases.cat == c].mean()) for c in names}
    return HurdleFit(groups, pooled, center, scale, sc, ss, restart, size, rates)


def hurdle_window_quantiles(
    base_q: np.ndarray,
    window_mean: np.ndarray,
    oof: list[OofForecast],
    sales: np.ndarray,
    valid: np.ndarray,
    cat_ids: np.ndarray,
    dormant: np.ndarray,
    t: int,
    spec: ForecastSpec,
    params: HurdleParams,
    dist: WindowDist | None = None,
) -> np.ndarray:
    """``base_q`` (n, W, Q) with the rows of dormant items replaced block by block.

    ``dist``, if given, is updated in place with the parameters of the replaced rows.
    """
    out = np.array(base_q, copy=True)
    rows = np.flatnonzero(dormant)
    if not len(rows):
        return out
    cats = np.asarray(cat_ids).astype(str)
    inputs = HurdleInputs(sales, params)
    for i, b in enumerate(spec.blocks):
        fit = fit_hurdle(block_cases(oof, sales, valid, cats, t, b.start, b.end, inputs), params)
        if fit is None:
            continue
        known, p, mean, d = fit.predict(cats[rows], inputs.at(t, rows, window_mean[rows, i].astype(np.float64)))
        out[rows[known], i] = mixture_quantiles(1.0 - p[known], mean[known], d[known], spec.levels)
        if dist is not None:
            for name, value in (("p_zero", 1.0 - p), ("mean", mean), ("d", d), ("hurdle", known)):
                getattr(dist, name)[rows[known], i] = value[known]
    return out
