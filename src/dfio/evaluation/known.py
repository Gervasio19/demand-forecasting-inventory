"""Phase 7 inputs: sales up to the holdout, calendar and prices some days beyond it (D171).

``load_inputs`` reads the whole table and then drops the holdout. Here the sales of the holdout are
filtered out while reading, so they never reach this process. Calendar and planned prices are known
in advance [H] and are read in a second pass that does not name the sales column.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dfio.config import BacktestConfig, DataConfig, SegmentConfig
from dfio.data.errors import MissingInputError
from dfio.evaluation.data import BacktestData, day_info, without_closed_sales
from dfio.forecasting.base import DayInfo, FutureCalendar

SALES_COLUMNS = ["item_id", "dept_id", "cat_id", "date", "sales", "is_active"]
KNOWN_COLUMNS = ["item_id", "date", "sell_price", "snap", "event_name_1", "event_type_1"]


@dataclass(frozen=True)
class KnownAhead:
    """Calendar and prices of days 1..K, all known in advance; no sales."""

    dates: pd.DatetimeIndex  # (K,)
    closed: np.ndarray  # (K,)
    days: DayInfo
    price: np.ndarray  # (n, K)

    def future(self, origin: int, horizon: int, rows: np.ndarray) -> FutureCalendar:
        lo, hi = origin, origin + horizon
        if hi > len(self.dates):
            raise ValueError(f"d_{hi} is after the last day whose calendar may be read (d_{len(self.dates)})")
        return FutureCalendar(self.dates[lo:hi], self.closed[lo:hi].copy(), self.days[lo:hi], self.price[rows, lo:hi])


def _matrix(frame: pd.DataFrame, column: str, shape: tuple[int, int], dtype) -> np.ndarray:
    return np.ascontiguousarray(frame[column].to_numpy(dtype=dtype).reshape(shape))


def _panel_order(frame: pd.DataFrame, what: str) -> tuple[pd.DataFrame, pd.Index, pd.DatetimeIndex]:
    frame = frame.sort_values(["item_id", "date"], kind="stable")
    items = pd.Index(frame["item_id"].astype(str).unique(), name="item_id")
    dates = pd.DatetimeIndex(np.sort(frame["date"].unique()))
    if len(frame) != len(items) * len(dates) or not (frame["date"].to_numpy().reshape(len(items), -1) == dates.to_numpy()).all():
        raise ValueError(f"the {what} table is not a rectangular item x day panel")
    return frame, items, dates


def load_known_inputs(
    data_cfg: DataConfig, seg_cfg: SegmentConfig, bt_cfg: BacktestConfig, known_until: int
) -> tuple[BacktestData, KnownAhead, pd.DataFrame]:
    """(panel up to the day before the holdout, calendar and prices up to ``known_until``, item segments)."""
    for p in (data_cfg.sales_long_path, seg_cfg.closure_days_path, seg_cfg.item_segments_path):
        if not p.is_file():
            raise MissingInputError(f"{p} not found. Run `python -m dfio prepare` and `segment` first.")
    cut = data_cfg.first_date + pd.Timedelta(days=bt_cfg.holdout_start - 1)  # first holdout day
    keep = bt_cfg.holdout_start - 1

    sold = pd.read_parquet(data_cfg.sales_long_path, columns=SALES_COLUMNS, filters=[("date", "<", cut)])
    sold, items, dates = _panel_order(sold, "sales")
    if len(dates) != keep or dates[-1] >= cut:
        raise ValueError(f"expected {keep} days of sales before the holdout, found {len(dates)} up to {dates[-1].date()}")
    shape = (len(items), keep)
    sales, active = _matrix(sold, "sales", shape, np.int32), _matrix(sold, "is_active", shape, bool)
    static = sold.iloc[::keep]
    cats, depts = static["cat_id"].astype(str).to_numpy(), static["dept_id"].astype(str).to_numpy()
    del sold, static

    ahead = pd.read_parquet(data_cfg.known_ahead_path or data_cfg.sales_long_path, columns=KNOWN_COLUMNS)
    ahead, same_items, all_dates = _panel_order(ahead, "price")
    if not same_items.equals(items) or not all_dates[:keep].equals(dates) or known_until > len(all_dates):
        raise ValueError("the price table does not match the sales table")
    price = np.ascontiguousarray(_matrix(ahead, "sell_price", (len(items), len(all_dates)), np.float32)[:, :known_until])
    known_dates = all_dates[:known_until]
    # the closure table was derived from sales, so it is used only before the holdout; later days follow the calendar rule
    closures = pd.DatetimeIndex(pd.read_parquet(seg_cfg.closure_days_path)["date"])
    closed = np.where(np.arange(known_until) < keep, known_dates.isin(closures), (known_dates.month == 12) & (known_dates.day == 25))
    days = day_info(ahead, closed, known_until)
    del ahead

    data = BacktestData(
        items=items, cat_ids=cats, dates=dates, sales=sales, active=active, price=np.ascontiguousarray(price[:, :keep]),
        closed=closed[:keep].copy(), retro={}, dept_ids=depts, days=DayInfo(closed[:keep], days.snap[:keep], days.event_name[:keep], days.event_type[:keep]),
    )  # fmt: skip
    return without_closed_sales(data, data_cfg), KnownAhead(known_dates, closed, days, price), pd.read_parquet(seg_cfg.item_segments_path)
