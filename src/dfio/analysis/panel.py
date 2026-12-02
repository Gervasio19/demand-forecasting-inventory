"""Item x day matrix view of the long table.

Phase 1 guarantees a rectangular panel sorted by (id, date): every item has every
date exactly once. The ``sales`` column can then be reshaped to an
``(n_items, n_days)`` matrix without any join, which makes per-item logic
(first sale, ADI/CV², zero runs) fully vectorised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Panel:
    items: pd.Index  # item_id, one per matrix row
    dates: pd.DatetimeIndex  # one per matrix column, ascending
    weeks: np.ndarray  # wm_yr_wk per column
    sales: np.ndarray  # (n_items, n_days) int
    active: np.ndarray  # (n_items, n_days) bool
    price: np.ndarray  # (n_items, n_days) float32 (NaN when unpriced)

    @property
    def shape(self) -> tuple[int, int]:
        return self.sales.shape


def to_panel(long: pd.DataFrame) -> Panel:
    """Reshape the long table into item x day matrices (validating the layout)."""
    order = long.sort_values(["item_id", "date"], kind="stable")
    items = pd.Index(order["item_id"].astype(str).unique(), name="item_id")
    dates = pd.DatetimeIndex(np.sort(order["date"].unique()))
    n_items, n_days = len(items), len(dates)
    if len(order) != n_items * n_days:
        raise ValueError(f"panel is not rectangular: {len(order)} rows != {n_items} items x {n_days} days")
    first = order.iloc[:n_days]
    if not (pd.DatetimeIndex(first["date"]) == dates).all():
        raise ValueError("dates are not identical and ascending for every item")

    def mat(col: str, dtype=None) -> np.ndarray:
        return order[col].to_numpy(dtype=dtype).reshape(n_items, n_days)

    # Every item must carry the same date sequence.
    if not (mat("date") == dates.to_numpy()[None, :]).all():
        raise ValueError("dates are not identical and ascending for every item")
    return Panel(
        items=items,
        dates=dates,
        weeks=first["wm_yr_wk"].to_numpy(),
        sales=mat("sales", np.int32),
        active=mat("is_active", bool),
        price=mat("sell_price", np.float32),
    )
