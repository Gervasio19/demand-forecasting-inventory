"""Distribution heads: turn a daily mean forecast into daily and window quantiles (D49).

NB1 (``Var = d · mean``): with ``r = mean / (d − 1)`` and ``p = 1 / d`` this is the negative
binomial NB(r, p). Days with the same ``p`` add up exactly: NB(r₁, p) + NB(r₂, p) = NB(r₁ + r₂, p),
so a window's demand is NB1 with mean Σμ and the same ``d`` *if days are independent*. That
assumption ignores level uncertainty shared by all days of the horizon, so window quantiles
are expected to under-cover; the backtest measures by how much.

``d`` is estimated per item from the model's own one-step in-sample residuals over the last
``window`` fit-valid days: d = Σ(y − ŷ)² / Σŷ, clipped to ``clip``. d = 1 is Poisson.

**Window head ``nb1_window`` (D63–D66).** Window quantiles stay NB1 but use a per-(item, block)
dispersion d_W estimated from the model's own *multi-step window errors* at pseudo-origins
inside the history: for every day t of the last ``pseudo_days`` days whose block
(t + start, t + end] still ends on or before the origin, the forecast made after day t is
compared with the realised block sum. This captures the level-estimation error shared by all
days of a window and level drift over the horizon, which the independence assumption drops.
``d_W / d`` is floored at 1, and its logarithm is partially pooled toward the category median
with weight n_eff / (n_eff + k), where n_eff = (usable pseudo-origins) / (block length) counts
independent windows; items with n_eff < ``min_eff`` take the category median.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from dfio.forecasting.base import Forecast, ForecastSpec, FutureCalendar, WindowDist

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


WINDOW_HEADS = ("nb1", "nb1_window")


@dataclass(frozen=True)
class WindowDispersionParams:
    """Pre-registered settings of the ``nb1_window`` head (D64, D65; not tuned on the backtest)."""

    pseudo_days: int = 364  # pseudo-origins: the last 364 days whose block ends ≤ origin
    min_eff: float = 8.0  # n_eff below this -> category median (no item evidence)
    shrink_k: float = 10.0  # weight of the item's own log ratio: n_eff / (n_eff + k)
    max_ratio: float = 100.0  # sanity cap on d_W / d

    @classmethod
    def from_dict(cls, raw: dict | None) -> WindowDispersionParams:
        return cls(**(raw or {}))


def pseudo_window_errors(
    sales: np.ndarray,
    valid: np.ndarray,
    level: np.ndarray,
    shape: np.ndarray | None,
    start: int,
    end: int,
    pseudo_days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Squared window errors at pseudo-origins inside the history.

    ``level[:, t]`` is the model's level after seeing day t (data ≤ t only) and the forecast it
    makes for a later day s is ``level[:, t] * shape[:, s]`` (``shape=None``: flat forecast).
    The block of pseudo-origin t covers columns t + start + 1 .. t + end, so only t ≤ T − 1 − end
    are used: every block ends on or before the last history day (the origin). Masked days count
    as zero in both the actual and the forecast (as closure days do in the backtest).

    Returns per row: Σ(Y − F)², ΣF and the number of usable pseudo-origins (finite level and at
    least one valid day in the block).
    """
    n, t_len = sales.shape
    hi = t_len - 1 - end
    lo = max(0, hi - pseudo_days + 1)
    if hi < 0:
        z = np.zeros(n)
        return z, z.copy(), z.copy()
    ts = np.arange(lo, hi + 1)
    valid = np.asarray(valid, bool)

    def csum(x):
        c = np.zeros((n, t_len + 1))
        np.cumsum(x, axis=1, out=c[:, 1:])
        return c

    a, b = ts + start + 1, ts + end + 1  # cumulative-sum bounds of columns t+start+1 .. t+end
    cy = csum(np.where(valid, sales, 0.0))
    y = cy[:, b] - cy[:, a]
    del cy
    cv = csum(valid.astype(np.float64))
    n_valid = cv[:, b] - cv[:, a]
    del cv
    if shape is None:
        s = n_valid
    else:
        cs = csum(np.where(valid, np.nan_to_num(np.asarray(shape, np.float64)), 0.0))
        s = cs[:, b] - cs[:, a]
        del cs
    lv = np.asarray(level, np.float64)[:, ts]
    ok = np.isfinite(lv) & (n_valid > 0)
    f = np.where(ok, lv, 0.0) * s
    num = np.where(ok, (y - f) ** 2, 0.0).sum(axis=1)
    den = np.where(ok, f, 0.0).sum(axis=1)
    return num, den, ok.sum(axis=1).astype(np.float64)


def window_dispersion(
    d: np.ndarray,
    cat_ids: np.ndarray,
    num: np.ndarray,
    den: np.ndarray,
    n_pseudo: np.ndarray,
    length: int,
    params: WindowDispersionParams,
) -> np.ndarray:
    """Per-row window dispersion d_W = d · exp(ρ̃) with partial pooling (D64, D65).

    ρ = log(clip(Σ(Y−F)² / ΣF / d, 1, max_ratio)) per item; n_eff = n_pseudo / length;
    m_c = median ρ over items of the same category with n_eff ≥ min_eff (0 if none);
    ρ̃ = w·ρ + (1 − w)·m_c with w = n_eff / (n_eff + k), and w = 0 when n_eff < min_eff.
    """
    d = np.asarray(d, np.float64)
    cat_ids = np.asarray(cat_ids)
    n_eff = np.where(den > 0, np.asarray(n_pseudo, np.float64) / length, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(den > 0, num / np.where(den > 0, den, 1.0) / d, np.nan)
    rho = np.log(np.clip(ratio, 1.0, params.max_ratio))
    has = (n_eff >= params.min_eff) & np.isfinite(rho)
    m = np.zeros(len(d))
    for cat in np.unique(cat_ids):
        rows = cat_ids == cat
        if (has & rows).any():
            m[rows] = np.median(rho[has & rows])
    w = np.where(has, n_eff / (n_eff + params.shrink_k), 0.0)
    rho_s = w * np.where(has, rho, 0.0) + (1.0 - w) * m
    return d * np.exp(rho_s)


def distribution_forecast(
    mean: np.ndarray,
    d: np.ndarray,
    future: FutureCalendar,
    spec: ForecastSpec,
    head: str = "nb1",
    window_d: np.ndarray | None = None,
) -> Forecast:
    """Build a ``Forecast`` from a daily mean (n, H) and per-item dispersion d (n,).

    Closure days get mean 0 and quantiles 0 (D51) and contribute nothing to window means.
    ``head="poisson"`` forces d = 1 everywhere. ``window_d`` (n, W), if given, is the dispersion
    of each window block (``nb1_window`` head); otherwise windows use d (independent days).
    """
    if head == "poisson":
        if window_d is not None:
            raise ValueError("the poisson head has no window dispersion")
        d = np.ones(mean.shape[0])
    elif head != "nb1":
        raise ValueError(f"unknown head {head!r}")
    mean = np.clip(np.asarray(mean, np.float64), 0.0, None)
    mean = np.where(np.asarray(future.is_closed, bool)[None, :], 0.0, mean)
    d = np.asarray(d, np.float64)
    q = nb1_quantiles(mean, d[:, None], spec.levels)
    window_mean = mean @ spec.block_matrix().T
    wd = d[:, None] if window_d is None else np.asarray(window_d, np.float64)
    window_q = nb1_quantiles(window_mean, wd, spec.levels)
    dist = WindowDist(
        window_mean, np.broadcast_to(wd, window_mean.shape).copy(), np.zeros(window_mean.shape), np.zeros(window_mean.shape, bool)
    )
    f32 = np.float32
    return Forecast(mean.astype(f32), q.astype(f32), window_mean.astype(f32), window_q.astype(f32), dist)
