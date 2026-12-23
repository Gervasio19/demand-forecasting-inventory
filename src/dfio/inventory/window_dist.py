"""Quantiles, mean and expected lost sales of the window distributions (D140).

Arrays have any common shape. ``hurdle`` False: NB1(mean, d) (Poisson at d = 1). True: 0 with
probability ``p_zero``, else NB1(mean, d) truncated at zero.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from dfio.forecasting.base import WindowDist
from dfio.forecasting.heads import POISSON_EPS
from dfio.forecasting.hurdle import ztnb_quantile


def _split(dist: WindowDist):
    """(positive mean, Poisson, r, p) with safe values where they do not apply."""
    mean, d = np.asarray(dist.mean, np.float64), np.asarray(dist.d, np.float64)
    pos, pois = mean > 0, d <= 1.0 + POISSON_EPS
    dn = np.where(pois, 2.0, d)
    return mean, pos, pois, np.where(pos, mean, 1.0) / (dn - 1.0), 1.0 / dn


def _p_positive(dist: WindowDist) -> np.ndarray:
    """P(Y > 0) of the untruncated NB1."""
    _, _, _, r, p = _split(dist)
    return -np.expm1(r * np.log(p))


def dist_mean(dist: WindowDist) -> np.ndarray:
    return np.where(dist.hurdle, (1.0 - dist.p_zero) * dist.mean / _p_positive(dist), dist.mean)


def dist_quantile(dist: WindowDist, tau) -> np.ndarray:
    """Smallest integer q with P(D <= q) >= tau; ``tau`` broadcasts against the distribution."""
    mean, pos, pois, r, p = _split(dist)
    tau = np.broadcast_to(np.asarray(tau, np.float64), mean.shape)
    out = np.zeros(mean.shape)
    k = pos & pois & ~dist.hurdle
    out[k] = stats.poisson.ppf(tau[k], mean[k])
    k = pos & ~pois & ~dist.hurdle
    out[k] = stats.nbinom.ppf(tau[k], r[k], p[k])
    k = np.asarray(dist.hurdle, bool) & (dist.p_zero < tau)
    if k.any():
        out[k] = ztnb_quantile(mean[k], np.asarray(dist.d)[k], (tau[k] - dist.p_zero[k]) / (1.0 - dist.p_zero[k]))
    return out


def dist_cdf(dist: WindowDist, x) -> np.ndarray:
    """P(D <= x) for x >= 0."""
    mean, pos, pois, r, p = _split(dist)
    x = np.broadcast_to(np.asarray(x, np.float64), mean.shape)
    sf = np.where(pois, stats.poisson.sf(x, np.where(pos, mean, 1.0)), stats.nbinom.sf(x, r, p))
    sf = np.where(dist.hurdle, (1.0 - dist.p_zero) * sf / _p_positive(dist), sf)
    return np.where(pos, 1.0 - sf, 1.0)


def expected_loss(dist: WindowDist, level) -> np.ndarray:
    """E[(D - S)+] for integer S >= 0, in closed form.

    For NB(r, p) with mean m, k P(k) = m P'(k - 1) with P' = NB(r + 1, p) (Poisson: P' = P), hence
    E[D; D > S] = m P'(D > S - 1). Truncation at zero only rescales the positive part.
    """
    mean, pos, pois, r, p = _split(dist)
    s = np.broadcast_to(np.asarray(level, np.float64), mean.shape)
    if (s < 0).any():
        raise ValueError("the level must be non-negative")
    m = np.where(pos, mean, 1.0)
    nb = m * stats.nbinom.sf(s - 1, r + 1.0, p) - s * stats.nbinom.sf(s, r, p)
    po = m * stats.poisson.sf(s - 1, m) - s * stats.poisson.sf(s, m)
    loss = np.where(pois, po, nb)
    loss = np.where(dist.hurdle, (1.0 - dist.p_zero) * loss / _p_positive(dist), loss)
    return np.where(pos, np.maximum(loss, 0.0), 0.0)
