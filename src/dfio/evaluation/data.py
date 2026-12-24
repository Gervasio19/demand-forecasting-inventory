"""Backtest inputs: the item x day panel without the holdout, plus per-origin slices.

``load_backtest_data`` drops every day from the holdout start onwards **at load time**, so no
backtest code path can reach the holdout (D45). ``history_at`` and ``future_at`` are the only
ways the backtester hands data to a forecaster.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from dfio.analysis.panel import to_panel
from dfio.config import DataConfig, SegmentConfig
from dfio.evaluation.masks import base_fit_mask, causal_dormant, retro_day_flags
from dfio.forecasting.base import DayInfo, FutureCalendar, History


@dataclass(frozen=True)
class BacktestData:
    items: pd.Index  # item_id
    cat_ids: np.ndarray  # (n,) str
    dates: pd.DatetimeIndex  # (T,) d_1 .. day before the holdout
    sales: np.ndarray  # (n, T) int32
    active: np.ndarray  # (n, T) bool
    price: np.ndarray  # (n, T) float32, NaN when unpriced
    closed: np.ndarray  # (T,) bool
    retro: dict  # name -> (n, T) bool, evaluation-only flags
    dept_ids: np.ndarray | None = None  # (n,) str
    days: DayInfo | None = None  # (T,) SNAP and events, None if the table does not carry them

    @property
    def n_days(self) -> int:
        return len(self.dates)

    def replace_sales(self, sales: np.ndarray) -> BacktestData:
        return replace(self, sales=sales)


def _codes(values: pd.Series, dtype) -> np.ndarray:
    """1-based codes in sorted label order; 0 = missing."""
    return (pd.Categorical(values.astype(object), categories=sorted(values.dropna().astype(str).unique())).codes + 1).astype(dtype)


def day_info(long: pd.DataFrame, closed: np.ndarray, keep: int) -> DayInfo | None:
    """Calendar facts of the first ``keep`` days (None without the SNAP / event columns).

    Only the first event of a day is used (4 days have a second one). Codes come from the calendar,
    which is known in advance, so they may be built from the whole table.
    """
    if not {"snap", "event_name_1", "event_type_1"} <= set(long.columns):
        return None
    cal = long.drop_duplicates("date").sort_values("date")
    return DayInfo(
        is_closed=np.asarray(closed, bool),
        snap=cal["snap"].to_numpy(bool)[:keep],
        event_name=_codes(cal["event_name_1"], np.int16)[:keep],
        event_type=_codes(cal["event_type_1"], np.int8)[:keep],
    )


def build_backtest_data(
    long: pd.DataFrame, closures: pd.DataFrame, runs: pd.DataFrame, holdout_start: int
) -> BacktestData:
    """Panel up to day ``holdout_start - 1`` (1-based) with closure days and retrospective flags."""
    panel = to_panel(long)
    keep = holdout_start - 1
    if keep > panel.shape[1]:
        raise ValueError(f"holdout starts at d_{holdout_start} but the table has {panel.shape[1]} days")
    dates = panel.dates[:keep]
    closed = dates.isin(pd.DatetimeIndex(closures["date"]))
    static = long.drop_duplicates("item_id").set_index("item_id")
    static.index = static.index.astype(str)
    return BacktestData(
        items=panel.items,
        cat_ids=static["cat_id"].astype(str).reindex(panel.items).to_numpy(),
        dates=dates,
        sales=np.ascontiguousarray(panel.sales[:, :keep]),
        active=np.ascontiguousarray(panel.active[:, :keep]),
        price=np.ascontiguousarray(panel.price[:, :keep]),
        closed=np.asarray(closed),
        retro=retro_day_flags(panel.items, dates, np.asarray(closed), runs),
        dept_ids=static["dept_id"].astype(str).reindex(panel.items).to_numpy() if "dept_id" in static else None,
        days=day_info(long, closed, keep),
    )


@dataclass(frozen=True)
class OriginSlice:
    """What the backtester knows at one origin."""

    rows: np.ndarray  # indices of eligible items (first sale <= origin) into BacktestData.items
    history: History
    dormant_at_origin: np.ndarray  # (len(rows),) bool, causal
    n_not_launched: int  # items not yet sold at the origin (excluded, cold start)


def history_at(data: BacktestData, origin: int, fit_mask: str, seg_cfg: SegmentConfig) -> OriginSlice:
    """History of eligible items up to 1-based day ``origin`` with the requested fit mask."""
    if not 1 <= origin <= data.n_days:
        raise ValueError(f"origin d_{origin} outside the backtest data (1..{data.n_days})")
    k = origin
    sales = data.sales[:, :k]
    closed = data.closed[:k]
    mask = base_fit_mask(sales, data.active[:, :k], closed)
    dormant_days, at_origin = causal_dormant(data.items, data.dates[:k], sales, closed, seg_cfg)
    if fit_mask == "causal":
        mask &= ~dormant_days
    elif fit_mask != "base":
        raise ValueError(f"unknown fit mask {fit_mask!r}")
    rows = np.flatnonzero((sales > 0).any(axis=1))
    history = History.build(
        item_ids=data.items.to_numpy()[rows],
        cat_ids=data.cat_ids[rows],
        dates=data.dates[:k],
        sales=sales[rows],
        fit_mask=mask[rows],
        dept_ids=None if data.dept_ids is None else data.dept_ids[rows],
        price=data.price[rows, :k] if data.price.size else None,
        days=None if data.days is None else data.days[:k],
    )
    return OriginSlice(rows, history, at_origin[rows], len(data.items) - len(rows))


def future_at(data: BacktestData, origin: int, horizon: int, rows: np.ndarray | None = None) -> FutureCalendar:
    """Known-in-advance calendar for days ``origin + 1 .. origin + horizon``.

    With ``rows`` (the item rows of the ``OriginSlice``) it also carries the planned prices [H].
    """
    lo, hi = origin, origin + horizon
    if hi > data.n_days:
        raise ValueError(f"horizon of origin d_{origin} goes beyond the backtest data")
    return FutureCalendar(
        dates=data.dates[lo:hi],
        is_closed=data.closed[lo:hi].copy(),
        days=None if data.days is None else data.days[lo:hi],
        price=data.price[rows, lo:hi] if rows is not None and data.price.size else None,
    )


def without_closed_sales(data: BacktestData, data_cfg: DataConfig) -> BacktestData:
    """Another store: units sold on a day that counts as closed are set to 0 for every model (D248). CA_1 is not touched."""
    if data_cfg.labels_until is None or not data.sales[:, data.closed].any():
        return data
    sales = data.sales.copy()
    sales[:, data.closed] = 0
    return data.replace_sales(sales)


def data_until(data: BacktestData, day: int) -> BacktestData:
    """The same panel without anything after 1-based ``day`` (tuning must not see later days, D103)."""
    if not 1 <= day <= data.n_days:
        raise ValueError(f"d_{day} outside the backtest data (1..{data.n_days})")
    return replace(
        data,
        dates=data.dates[:day],
        sales=data.sales[:, :day],
        active=data.active[:, :day],
        price=data.price[:, :day] if data.price.size else data.price,
        closed=data.closed[:day],
        retro={k: v[:, :day] for k, v in data.retro.items()},
        days=None if data.days is None else data.days[:day],
    )
