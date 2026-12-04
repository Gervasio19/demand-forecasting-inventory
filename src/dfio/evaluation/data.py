"""Backtest inputs: the item x day panel without the holdout, plus per-origin slices.

``load_backtest_data`` drops every day from the holdout start onwards **at load time**, so no
backtest code path can reach the holdout (D45). ``history_at`` and ``future_at`` are the only
ways the backtester hands data to a forecaster.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dfio.analysis.panel import to_panel
from dfio.config import SegmentConfig
from dfio.evaluation.masks import base_fit_mask, causal_dormant, retro_day_flags
from dfio.forecasting.base import FutureCalendar, History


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

    @property
    def n_days(self) -> int:
        return len(self.dates)

    def replace_sales(self, sales: np.ndarray) -> BacktestData:
        return BacktestData(self.items, self.cat_ids, self.dates, sales, self.active, self.price, self.closed, self.retro)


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
    cats = long.drop_duplicates("item_id").set_index("item_id")["cat_id"].astype(str)
    return BacktestData(
        items=panel.items,
        cat_ids=cats.reindex(panel.items).to_numpy(),
        dates=dates,
        sales=np.ascontiguousarray(panel.sales[:, :keep]),
        active=np.ascontiguousarray(panel.active[:, :keep]),
        price=np.ascontiguousarray(panel.price[:, :keep]),
        closed=np.asarray(closed),
        retro=retro_day_flags(panel.items, dates, np.asarray(closed), runs),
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
    )
    return OriginSlice(rows, history, at_origin[rows], len(data.items) - len(rows))


def future_at(data: BacktestData, origin: int, horizon: int) -> FutureCalendar:
    """Known-in-advance calendar for days ``origin + 1 .. origin + horizon``."""
    lo, hi = origin, origin + horizon
    if hi > data.n_days:
        raise ValueError(f"horizon of origin d_{origin} goes beyond the backtest data")
    return FutureCalendar(dates=data.dates[lo:hi], is_closed=data.closed[lo:hi].copy())
