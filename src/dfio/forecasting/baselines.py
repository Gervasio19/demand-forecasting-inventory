"""Baseline forecasters in NumPy, vectorised across items (D48, D49, D55).

Every baseline is a ``MeanForecaster``: it produces
1. in-sample **one-step** forecasts ŷ_t (made with data before t) on the history, used only to
   estimate the NB1 dispersion d, and
2. a daily mean for the horizon,
and the shared distribution head turns them into quantiles.

For the ``nb1_window`` window head (D63) a model also exposes its **level path**
(``pseudo_level_shape``): the forecast it would have made after any history day t for a later
day s is ``level[t] · shape[s]``. Flat models (naive, MA, SES, Croston, SBA, TSB) read the level
off the one-step path (the forecast for t + 1 is the level after t); ``ma28_dow`` multiplies the
trailing mean by the weekday index. ``snaive7`` and ETS have no such path and use ``nb1``.

Masked history days (``History.fit_mask == False``: pre-launch, before first sale, closures and,
for the ``causal`` fit mask, dormant runs) are **skipped**: smoothing states are carried over
unchanged, counters do not advance and averages ignore them.

Initialisation follows the R ``forecast`` package conventions where they exist: Croston/SBA start
at the first sale with size = first demand and interval = 1; TSB starts with probability 1 and
size = first demand; SES starts with level = first valid value.
"""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from dfio.forecasting.base import Forecast, Forecaster, ForecastSpec, FutureCalendar, History
from dfio.forecasting.heads import (
    WINDOW_HEADS,
    WindowDispersionParams,
    distribution_forecast,
    nb1_dispersion,
    pseudo_window_errors,
    window_dispersion,
)


class MeanForecaster(Forecaster):
    """Point model + shared distribution head (daily NB1 or Poisson; windows ``nb1`` or ``nb1_window``)."""

    #: True if every h-step forecast equals the one-step forecast (level path = shifted one-step path)
    flat_forecast: bool = False

    def __init__(
        self,
        head: str = "nb1",
        dispersion_window: int = 364,
        dispersion_clip=(1.0, 50.0),
        window_head: str = "nb1",
        window_params: dict | WindowDispersionParams | None = None,
    ):
        if window_head not in WINDOW_HEADS:
            raise ValueError(f"unknown window head {window_head!r}; known: {WINDOW_HEADS}")
        if window_head == "nb1_window" and head == "poisson":
            raise ValueError("window_head 'nb1_window' needs the nb1 daily head, not poisson")
        self.head = head
        self.dispersion_window = dispersion_window
        self.dispersion_clip = tuple(dispersion_clip)
        self.window_head = window_head
        self.window_params = (
            window_params if isinstance(window_params, WindowDispersionParams) else WindowDispersionParams.from_dict(window_params)
        )
        if window_head == "nb1_window" and not self.has_level_path():
            raise ValueError(f"{type(self).__name__} has no level path; use window_head 'nb1'")

    @abstractmethod
    def mean_paths(self, history: History, future: FutureCalendar) -> tuple[np.ndarray, np.ndarray]:
        """Return (in-sample one-step forecasts (n, T) with NaN where undefined, horizon mean (n, H))."""

    def has_level_path(self) -> bool:
        return self.flat_forecast or type(self).pseudo_level_shape is not MeanForecaster.pseudo_level_shape

    def pseudo_level_shape(self, history: History, insample: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """(level (n, T), shape (n, T) or None): forecast after day t for day s > t = level[t] · shape[s].

        Default for flat models: level[t] = one-step forecast for t + 1 (made with data ≤ t). The last
        column has no following day and is NaN; it is never a pseudo-origin (its block would end
        after the origin).
        """
        if not self.flat_forecast:
            raise NotImplementedError(f"{type(self).__name__} has no level path")
        level = np.full(insample.shape, np.nan)
        level[:, :-1] = insample[:, 1:]
        return level, None

    def window_dispersions(self, history: History, insample: np.ndarray, d: np.ndarray, spec: ForecastSpec) -> np.ndarray:
        """(n, W) dispersion of each window block from pseudo-origin window errors (D63–D65)."""
        level, shape = self.pseudo_level_shape(history, insample)
        p = self.window_params
        out = np.empty((len(d), len(spec.blocks)))
        for i, b in enumerate(spec.blocks):
            num, den, n_ps = pseudo_window_errors(history.sales, history.fit_mask, level, shape, b.start, b.end, p.pseudo_days)
            out[:, i] = window_dispersion(d, history.cat_ids, num, den, n_ps, b.end - b.start, p)
        return out

    def fit_predict(self, history: History, future: FutureCalendar, spec: ForecastSpec) -> Forecast:
        insample, mean = self.mean_paths(history, future)
        mean = np.nan_to_num(mean, nan=0.0)
        d = nb1_dispersion(history.sales, insample, history.fit_mask, self.dispersion_window, self.dispersion_clip)
        window_d = self.window_dispersions(history, insample, d, spec) if self.window_head == "nb1_window" else None
        return distribution_forecast(mean, d, future, spec, self.head, window_d)


# --------------------------------------------------------------------------- helpers


def prev_valid_index(valid: np.ndarray) -> np.ndarray:
    """(n, T) index of the latest valid column strictly before t (-1 if none)."""
    n, t = valid.shape
    idx = np.where(valid, np.arange(t)[None, :], -1)
    last = np.maximum.accumulate(idx, axis=1)
    out = np.full_like(last, -1)
    out[:, 1:] = last[:, :-1]
    return out


def last_valid_value(sales: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(n,) value on each row's latest valid column (NaN if none)."""
    t = sales.shape[1]
    idx = np.where(valid, np.arange(t)[None, :], -1).max(axis=1)
    vals = sales[np.arange(sales.shape[0]), np.maximum(idx, 0)].astype(np.float64)
    return np.where(idx >= 0, vals, np.nan)


def _gather(sales: np.ndarray, idx: np.ndarray) -> np.ndarray:
    vals = np.take_along_axis(sales, np.maximum(idx, 0), axis=1).astype(np.float64)
    return np.where(idx >= 0, vals, np.nan)


def trailing_valid_mean(sales: np.ndarray, valid: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the last ``k`` valid values strictly before each t (n, T), and at the end (n,).

    Uses fewer than ``k`` values when fewer exist; NaN when none exist.
    """
    n, t = sales.shape
    vals = np.where(valid, sales, 0.0).astype(np.float64)
    order = np.argsort(~valid, axis=1, kind="stable")  # valid columns first, in time order
    cum = np.zeros((n, t + 1))
    cum[:, 1:] = np.cumsum(np.take_along_axis(vals, order, axis=1), axis=1)
    cnt_incl = np.cumsum(valid, axis=1)
    cnt_before = np.zeros((n, t), np.int64)
    cnt_before[:, 1:] = cnt_incl[:, :-1]

    def mean_at(cnt):
        lo = np.maximum(cnt - k, 0)
        hi_sum = np.take_along_axis(cum, cnt, axis=1) if cnt.ndim == 2 else cum[np.arange(n), cnt]
        lo_sum = np.take_along_axis(cum, lo, axis=1) if cnt.ndim == 2 else cum[np.arange(n), lo]
        m = np.minimum(cnt, k)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(m > 0, (hi_sum - lo_sum) / m, np.nan)

    return mean_at(cnt_before), mean_at(cnt_incl[:, -1])


def _flat(level: np.ndarray, h: int) -> np.ndarray:
    return np.repeat(np.asarray(level, np.float64)[:, None], h, axis=1)


# --------------------------------------------------------------------------- models


class Naive(MeanForecaster):
    name = "naive"
    flat_forecast = True

    def mean_paths(self, history, future):
        insample = _gather(history.sales, prev_valid_index(history.fit_mask))
        level = last_valid_value(history.sales, history.fit_mask)
        return insample, _flat(level, len(future.dates))


class SeasonalNaive(MeanForecaster):
    """Value of the latest valid day with the same weekday; falls back to naive if there is none."""

    name = "snaive7"

    def mean_paths(self, history, future):
        sales, valid, wd = history.sales, history.fit_mask, history.weekday
        naive_in = _gather(sales, prev_valid_index(valid))
        insample = np.full(sales.shape, np.nan)
        last_by_wd = np.full((sales.shape[0], 7), np.nan)
        for w in range(7):
            cols = np.flatnonzero(wd == w)
            if cols.size == 0:
                continue
            sub_s, sub_v = sales[:, cols], valid[:, cols]
            insample[:, cols] = _gather(sub_s, prev_valid_index(sub_v))
            last_by_wd[:, w] = last_valid_value(sub_s, sub_v)
        insample = np.where(np.isnan(insample), naive_in, insample)
        fallback = last_valid_value(sales, valid)
        mean = last_by_wd[:, future.weekday]
        mean = np.where(np.isnan(mean), fallback[:, None], mean)
        return insample, mean


class MovingAverage(MeanForecaster):
    name = "ma28"
    flat_forecast = True

    def __init__(self, k: int = 28, **kw):
        super().__init__(**kw)
        self.k = k

    def mean_paths(self, history, future):
        insample, level = trailing_valid_mean(history.sales, history.fit_mask, self.k)
        return insample, _flat(level, len(future.dates))


class MovingAverageDow(MovingAverage):
    """MA(k) level x category weekday index from the last ``profile_days`` days ≤ origin."""

    name = "ma28_dow"
    flat_forecast = False

    def __init__(self, k: int = 28, profile_days: int = 364, **kw):
        super().__init__(k=k, **kw)
        self.profile_days = profile_days

    def weekday_index(self, history: History) -> np.ndarray:
        """(n, 7) multiplicative weekday index of each item's category (1 = average day)."""
        lo = max(0, len(history.dates) - self.profile_days)
        s, v, wd = history.sales[:, lo:], history.fit_mask[:, lo:], history.weekday[lo:]
        index = np.ones((len(history.item_ids), 7))
        for cat in np.unique(history.cat_ids):
            rows = history.cat_ids == cat
            vs, vv = np.where(v[rows], s[rows], 0.0), v[rows]
            total_mean = vs.sum() / max(vv.sum(), 1)
            if total_mean <= 0:
                continue
            for w in range(7):
                cols = wd == w
                n_w = vv[:, cols].sum()
                if n_w:
                    index[rows, w] = vs[:, cols].sum() / n_w / total_mean
        return index

    def mean_paths(self, history, future):
        level_in, level = trailing_valid_mean(history.sales, history.fit_mask, self.k)
        idx = self.weekday_index(history)
        insample = level_in * idx[:, history.weekday]
        return insample, level[:, None] * idx[:, future.weekday]

    def pseudo_level_shape(self, history, insample):
        """Level = trailing mean of the last k valid days ≤ t; shape = category weekday index."""
        level_in, _ = trailing_valid_mean(history.sales, history.fit_mask, self.k)
        level = np.full(level_in.shape, np.nan)
        level[:, :-1] = level_in[:, 1:]
        return level, self.weekday_index(history)[:, history.weekday]


def ses_filter(sales: np.ndarray, valid: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SES one-step forecasts (n, T) and final level (n,); ``alpha`` is (n,) or scalar."""
    n, t = sales.shape
    alpha = np.broadcast_to(np.asarray(alpha, np.float64), (n,))
    level = np.full(n, np.nan)
    out = np.full((n, t), np.nan)
    for j in range(t):
        out[:, j] = level
        v = valid[:, j]
        if not v.any():
            continue
        y = sales[:, j]
        init = v & np.isnan(level)
        upd = v & ~init
        level = np.where(init, y, level)
        level = np.where(upd, level + alpha * (y - level), level)
    return out, level


class SES(MeanForecaster):
    """Simple exponential smoothing; alpha per item from a grid, minimising in-sample SSE."""

    name = "ses"
    flat_forecast = True

    def __init__(self, alpha_grid=(0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3), fit_days: int = 364, **kw):
        super().__init__(**kw)
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.fit_days = fit_days

    def select_alpha(self, history: History) -> np.ndarray:
        sales, valid = history.sales, history.fit_mask
        rank_from_end = np.cumsum(valid[:, ::-1], axis=1)[:, ::-1]
        scored = valid & (rank_from_end <= self.fit_days)
        sse = np.empty((len(self.alpha_grid), sales.shape[0]))
        for i, a in enumerate(self.alpha_grid):
            fc, _ = ses_filter(sales, valid, a)
            ok = scored & np.isfinite(fc)
            sse[i] = np.where(ok, (sales - np.where(ok, fc, 0.0)) ** 2, 0.0).sum(axis=1)
        return np.asarray(self.alpha_grid)[np.argmin(sse, axis=0)]  # ties -> smallest alpha

    def mean_paths(self, history, future):
        alpha = self.select_alpha(history)
        insample, level = ses_filter(history.sales, history.fit_mask, alpha)
        return insample, _flat(level, len(future.dates))


def croston_filter(sales: np.ndarray, valid: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Croston states. Returns (one-step z/p forecasts (n, T), final size z (n,), final interval p (n,))."""
    n, t = sales.shape
    z = np.full(n, np.nan)
    p = np.full(n, np.nan)
    since = np.zeros(n)  # valid days since the last demand, including the current one
    out = np.full((n, t), np.nan)
    for j in range(t):
        out[:, j] = z / p
        v = valid[:, j]
        if not v.any():
            continue
        y = sales[:, j]
        since = np.where(v, since + 1, since)
        demand = v & (y > 0)
        init = demand & np.isnan(z)
        upd = demand & ~init
        z = np.where(init, y, np.where(upd, z + alpha * (y - z), z))
        p = np.where(init, 1.0, np.where(upd, p + alpha * (since - p), p))
        since = np.where(demand, 0, since)
    return out, z, p


class Croston(MeanForecaster):
    name = "croston"
    flat_forecast = True
    correction = False

    def __init__(self, alpha: float = 0.1, **kw):
        super().__init__(**kw)
        self.alpha = float(alpha)

    def mean_paths(self, history, future):
        insample, z, p = croston_filter(history.sales, history.fit_mask, self.alpha)
        factor = 1.0 - self.alpha / 2.0 if self.correction else 1.0
        return insample * factor, _flat(factor * z / p, len(future.dates))


class SBA(Croston):
    """Syntetos–Boylan approximation: Croston x (1 − alpha / 2)."""

    name = "sba"
    correction = True


def tsb_filter(sales: np.ndarray, valid: np.ndarray, alpha_b: float, alpha_z: float):
    """TSB states. Returns (one-step b*z forecasts (n, T), final probability b, final size z)."""
    n, t = sales.shape
    b = np.full(n, np.nan)
    z = np.full(n, np.nan)
    out = np.full((n, t), np.nan)
    for j in range(t):
        out[:, j] = b * z
        v = valid[:, j]
        if not v.any():
            continue
        y = sales[:, j]
        demand = v & (y > 0)
        init = demand & np.isnan(z)
        upd = v & ~np.isnan(z) & ~init
        b = np.where(init, 1.0, np.where(upd, b + alpha_b * (demand - b), b))
        z = np.where(init, y, np.where(upd & demand, z + alpha_z * (y - z), z))
    return out, b, z


class TSB(MeanForecaster):
    """Teunter–Syntetos–Babai: demand probability updated every valid day, size on demand days."""

    name = "tsb"
    flat_forecast = True

    def __init__(self, alpha_b: float = 0.1, alpha_z: float = 0.1, **kw):
        super().__init__(**kw)
        self.alpha_b, self.alpha_z = float(alpha_b), float(alpha_z)

    def mean_paths(self, history, future):
        insample, b, z = tsb_filter(history.sales, history.fit_mask, self.alpha_b, self.alpha_z)
        return insample, _flat(b * z, len(future.dates))
