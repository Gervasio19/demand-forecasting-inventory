"""Distribution heads: turn a daily mean forecast into daily and window quantiles (D49).

NB1 (``Var = d · mean``): with ``r = mean / (d − 1)`` and ``p = 1 / d`` this is the negative
binomial NB(r, p). Days with the same ``p`` add up exactly: NB(r₁, p) + NB(r₂, p) = NB(r₁ + r₂, p),
so a window's demand is NB1 with mean Σμ and the same ``d`` *if days are independent*. That
assumption ignores level uncertainty shared by all days of the horizon, so window quantiles
are expected to under-cover; the backtest measures by how much.

``d`` is estimated per item from the model's own one-step in-sample residuals over the last
``window`` fit-valid days: d = Σ(y − ŷ)² / Σŷ, clipped to ``clip``. d = 1 is Poisson.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from dfio.forecasting.base import Forecast, ForecastSpec, FutureCalendar

POISSON_EPS = 1e-9


def nb1_dispersion(
    y: np.ndarray, yhat: np.ndarray, valid: np.ndarray, window: int, clip: tuple[float, float]
) -> np.ndarray:
    """Per-row NB1 dispersion from in-sample one-step forecasts ``yhat`` (NaN = not available).

    Only the last ``window`` cells that are valid and have a forecast are used. Rows with no
    such cell or Σŷ = 0 get d = clip[0] (Poisson when clip[0] = 1).
    """
    y = np.asarray(y, np.float64)
    yhat = np.asarray(yhat, np.float64)
    use = np.asarray(valid, bool) & np.isfinite(yhat)
    # keep only the last `window` usable cells of each row
    rank_from_end = np.cumsum(use[:, ::-1], axis=1)[:, ::-1]
    use &= rank_from_end <= window
    num = np.where(use, (y - np.where(use, yhat, 0.0)) ** 2, 0.0).sum(axis=1)
    den = np.where(use, yhat, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(den > 0, num / den, clip[0])
    return np.clip(d, clip[0], clip[1])


def nb1_quantiles(mean: np.ndarray, d: np.ndarray, levels) -> np.ndarray:
    """Quantiles (..., Q) of NB1(mean, d); ``d`` broadcasts against ``mean``. Integer-valued."""
    mean = np.asarray(mean, np.float64)
    d = np.broadcast_to(np.asarray(d, np.float64), mean.shape)
    lv = np.asarray(levels, np.float64)
    out = np.zeros(mean.shape + (len(lv),), np.float64)
    pos = mean > 0
    pois = pos & (d <= 1.0 + POISSON_EPS)
    nb = pos & ~pois
    if pois.any():
        out[pois] = stats.poisson.ppf(lv[None, :], mean[pois][:, None])
    if nb.any():
        dn = d[nb]
        out[nb] = stats.nbinom.ppf(lv[None, :], (mean[nb] / (dn - 1.0))[:, None], (1.0 / dn)[:, None])
    return out


def distribution_forecast(
    mean: np.ndarray, d: np.ndarray, future: FutureCalendar, spec: ForecastSpec, head: str = "nb1"
) -> Forecast:
    """Build a ``Forecast`` from a daily mean (n, H) and per-item dispersion d (n,).

    Closure days get mean 0 and quantiles 0 (D51) and contribute nothing to window means.
    ``head="poisson"`` forces d = 1.
    """
    if head == "poisson":
        d = np.ones(mean.shape[0])
    elif head != "nb1":
        raise ValueError(f"unknown head {head!r}")
    mean = np.clip(np.asarray(mean, np.float64), 0.0, None)
    mean = np.where(np.asarray(future.is_closed, bool)[None, :], 0.0, mean)
    d = np.asarray(d, np.float64)
    q = nb1_quantiles(mean, d[:, None], spec.levels)
    window_mean = mean @ spec.block_matrix().T
    window_q = nb1_quantiles(window_mean, d[:, None], spec.levels)
    f32 = np.float32
    return Forecast(mean.astype(f32), q.astype(f32), window_mean.astype(f32), window_q.astype(f32))
