"""Common forecaster interface (D08, D49).

Every forecaster is a pure function of what the harness hands it:

    Forecaster.fit_predict(history, future, spec) -> Forecast

- ``History`` holds **copies** of the sales and fit-mask matrices up to and including the
  origin, marked read-only. A NumPy view would keep ``.base`` pointing at the full matrix
  (a path to the future), so the constructor refuses arrays that share memory with anything.
- ``FutureCalendar`` carries only known-in-advance information (dates, weekday, closure days and,
  optionally, SNAP days, events and planned prices [H]).
- Optional fields (departments, prices, ``DayInfo``) are ``None`` unless the harness provides them;
  the baselines never read them (D99).
- ``Forecast`` holds the daily mean (the point forecast), daily quantiles and the mean and
  quantiles of each aggregate window. Window quantiles are computed by the model, never by
  summing daily quantiles (quantiles of a sum are not sums of quantiles).

``validate_forecast`` is the output contract the harness enforces: shapes, finite and
non-negative values, quantiles non-decreasing in the level, and exact zeros on closure days.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


class LeakageError(RuntimeError):
    """A forecaster tried to use information after the origin."""


class ForecastContractError(ValueError):
    """A forecaster returned output that violates the forecast contract."""


def _frozen_copy(a: np.ndarray, dtype) -> np.ndarray:
    out = np.array(a, dtype=dtype, copy=True, order="C")
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class DayInfo:
    """Calendar facts per day, all known in advance (codes are stable over the whole calendar)."""

    is_closed: np.ndarray  # (T,) bool
    snap: np.ndarray  # (T,) bool
    event_name: np.ndarray  # (T,) int16, 0 = no event
    event_type: np.ndarray  # (T,) int8, 0 = no event

    def __getitem__(self, days: slice) -> DayInfo:
        return DayInfo(*(_frozen_copy(a[days], a.dtype) for a in (self.is_closed, self.snap, self.event_name, self.event_type)))


@dataclass(frozen=True)
class History:
    """Everything a forecaster may learn from: data on days ≤ ``origin`` only."""

    item_ids: np.ndarray  # (n,) str
    cat_ids: np.ndarray  # (n,) str
    dates: pd.DatetimeIndex  # (T,), ends at origin
    sales: np.ndarray  # (n, T) float64, read-only copy
    fit_mask: np.ndarray  # (n, T) bool, read-only copy; True = usable for fitting
    dept_ids: np.ndarray | None = None  # (n,) str
    price: np.ndarray | None = None  # (n, T) float32, read-only copy; NaN = unpriced
    days: DayInfo | None = None  # (T,) calendar facts

    @classmethod
    def build(cls, item_ids, cat_ids, dates, sales, fit_mask, dept_ids=None, price=None, days=None) -> History:
        return cls(
            item_ids=_frozen_copy(item_ids, object),
            cat_ids=_frozen_copy(cat_ids, object),
            dates=pd.DatetimeIndex(dates),
            sales=_frozen_copy(sales, np.float64),
            fit_mask=_frozen_copy(fit_mask, bool),
            dept_ids=None if dept_ids is None else _frozen_copy(dept_ids, object),
            price=None if price is None else _frozen_copy(price, np.float32),
            days=days,
        )

    def __post_init__(self) -> None:
        n, t = self.sales.shape
        if self.fit_mask.shape != (n, t) or len(self.dates) != t or len(self.item_ids) != n:
            raise ValueError("History arrays have inconsistent shapes")
        if self.price is not None and self.price.shape != (n, t):
            raise ValueError("History.price has the wrong shape")
        if self.days is not None and len(self.days.snap) != t:
            raise ValueError("History.days must cover exactly the history")
        for name in ("sales", "fit_mask", "price"):
            arr = getattr(self, name)
            if arr is None:
                continue
            if arr.flags.writeable or arr.base is not None:
                raise LeakageError(f"History.{name} must be an owned read-only copy (no view of a larger array)")

    @property
    def origin(self) -> pd.Timestamp:
        return self.dates[-1]

    @property
    def weekday(self) -> np.ndarray:
        return self.dates.dayofweek.to_numpy()

    def at(self, date) -> np.ndarray:
        """Sales of every item on ``date``; raises ``LeakageError`` after the origin."""
        date = pd.Timestamp(date)
        if date > self.origin:
            raise LeakageError(f"requested {date.date()} but the origin is {self.origin.date()}")
        return self.sales[:, self.dates.get_loc(date)]


@dataclass(frozen=True)
class FutureCalendar:
    """Known-in-advance information for the forecast horizon (whitelisted columns only)."""

    dates: pd.DatetimeIndex  # (H,)
    is_closed: np.ndarray  # (H,) bool
    days: DayInfo | None = None  # (H,) SNAP and events
    price: np.ndarray | None = None  # (n, H) planned shelf prices [H], rows aligned with History

    def __post_init__(self) -> None:
        h = len(self.dates)
        if len(self.is_closed) != h or (self.days is not None and len(self.days.snap) != h):
            raise ValueError("FutureCalendar arrays have inconsistent shapes")
        if self.price is not None and self.price.shape[1] != h:
            raise ValueError("FutureCalendar.price must cover exactly the horizon")
        if len(self.dates) > 1 and not (np.diff(self.dates.asi8) == 86_400 * 10**9).all():
            raise ValueError("FutureCalendar dates must be consecutive days")

    @property
    def weekday(self) -> np.ndarray:
        return self.dates.dayofweek.to_numpy()


@dataclass(frozen=True)
class WindowBlock:
    """One aggregate block: steps ``start`` (inclusive) .. ``end`` (exclusive), 0-based."""

    name: str
    block: int  # 1-based block number within the window family
    start: int
    end: int


@dataclass(frozen=True)
class ForecastSpec:
    horizon: int
    levels: tuple[float, ...]
    blocks: tuple[WindowBlock, ...]

    @classmethod
    def build(cls, horizon: int, levels, windows) -> ForecastSpec:
        """``windows``: iterable of objects with ``name`` and ``length`` (e.g. ``WindowSpec``)."""
        blocks = []
        for w in windows:
            if horizon % w.length:
                raise ValueError(f"horizon {horizon} is not a multiple of window {w.name}")
            for b in range(horizon // w.length):
                blocks.append(WindowBlock(w.name, b + 1, b * w.length, (b + 1) * w.length))
        return cls(horizon, tuple(float(x) for x in levels), tuple(blocks))

    def block_matrix(self) -> np.ndarray:
        """(W, H) 0/1 matrix mapping daily steps to blocks."""
        m = np.zeros((len(self.blocks), self.horizon), np.float64)
        for i, b in enumerate(self.blocks):
            m[i, b.start : b.end] = 1.0
        return m


@dataclass(frozen=True)
class WindowDist:
    """Parameters behind the window quantiles, all (n, W) float64 (D140).

    ``hurdle`` False: NB1(mean, d). True: 0 with probability ``p_zero``, else NB1(mean, d) truncated
    at zero, so ``mean`` is the mean *before* truncation.
    """

    mean: np.ndarray
    d: np.ndarray
    p_zero: np.ndarray
    hurdle: np.ndarray


@dataclass(frozen=True)
class Forecast:
    mean: np.ndarray  # (n, H)
    q: np.ndarray  # (n, H, Q)
    window_mean: np.ndarray  # (n, W)
    window_q: np.ndarray  # (n, W, Q)
    window_dist: WindowDist | None = None  # parameters of window_q, when the head has them (D140)


class Forecaster(ABC):
    """Base class: subclasses implement ``fit_predict`` and set ``name``."""

    name: str = "forecaster"

    @abstractmethod
    def fit_predict(self, history: History, future: FutureCalendar, spec: ForecastSpec) -> Forecast: ...


def validate_forecast(fc: Forecast, n_items: int, future: FutureCalendar, spec: ForecastSpec, name: str) -> None:
    """Raise ``ForecastContractError`` if ``fc`` violates the forecast contract."""
    h, q, w = spec.horizon, len(spec.levels), len(spec.blocks)
    expected = {"mean": (n_items, h), "q": (n_items, h, q), "window_mean": (n_items, w), "window_q": (n_items, w, q)}
    for attr, shape in expected.items():
        arr = getattr(fc, attr)
        if arr.shape != shape:
            raise ForecastContractError(f"{name}: {attr} has shape {arr.shape}, expected {shape}")
        if not np.isfinite(arr).all():
            raise ForecastContractError(f"{name}: {attr} contains NaN or inf")
        if (arr < 0).any():
            raise ForecastContractError(f"{name}: {attr} contains negative values")
    for attr in ("q", "window_q"):
        if (np.diff(getattr(fc, attr), axis=-1) < 0).any():
            raise ForecastContractError(f"{name}: {attr} is not non-decreasing in the quantile level")
    closed = np.asarray(future.is_closed, bool)
    if closed.any() and (fc.mean[:, closed].any() or fc.q[:, closed, :].any()):
        raise ForecastContractError(f"{name}: forecasts on closure days must be exactly 0 (D51)")
