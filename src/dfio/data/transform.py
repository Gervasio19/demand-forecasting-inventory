"""Wide-to-long reshape and joins that build the long daily sales table.

Output: one row per (item, day), sorted by (id, date), with calendar fields,
the weekly sell price, and ``is_active`` (True from the item's first priced week on).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dfio.data.load import EVENT_COLS, day_columns

LONG_ID_COLS: list[str] = ["id", "item_id", "dept_id", "cat_id", "store_id"]
OUTPUT_COLS: list[str] = [
    *LONG_ID_COLS,
    "d",
    "date",
    "wm_yr_wk",
    "sales",
    "sell_price",
    "is_active",
    *EVENT_COLS,
    "snap_CA",
]


def wide_to_long(sales_wide: pd.DataFrame, n_days: int) -> pd.DataFrame:
    """Reshape ``d_1..d_n`` columns into rows: ``id cols, d, sales``.

    Day columns are selected by name in numeric order (``day_columns``), so the
    physical column order of the input does not matter. The numpy row-major ravel
    yields item-major order (all days of item 1, then item 2, ...), and the input
    is sorted by ``id`` first, so the result is sorted by (id, day).
    """
    d_cols = day_columns(n_days)
    wide = sales_wide.sort_values("id", kind="stable").reset_index(drop=True)
    n_items = len(wide)

    long = pd.DataFrame(
        {
            col: pd.Categorical.from_codes(
                np.repeat(wide[col].cat.codes.to_numpy(), n_days), dtype=wide[col].dtype
            )
            for col in LONG_ID_COLS
        }
    )
    long["d"] = pd.Categorical.from_codes(
        np.tile(np.arange(n_days, dtype=np.int16), n_items),
        dtype=pd.CategoricalDtype(d_cols, ordered=True),
    )
    long["sales"] = wide[d_cols].to_numpy(dtype=np.int16).ravel()  # row-major = item-major
    return long


def attach_calendar(long: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Add date, Walmart week, events and SNAP flag by position.

    ``calendar`` row i must describe ``d_{i+1}`` (guaranteed by the calendar schema),
    so the d category code is a direct row index: no 5.9M-row merge needed.
    """
    if list(calendar["d"]) != list(long["d"].cat.categories):
        raise ValueError("calendar rows must match the d categories (d_1..d_n) one-to-one, in order")
    take = calendar.iloc[long["d"].cat.codes.to_numpy()].reset_index(drop=True)
    out = long.copy()
    out["date"] = take["date"].to_numpy()
    out["wm_yr_wk"] = take["wm_yr_wk"].to_numpy()
    for col in EVENT_COLS:
        out[col] = take[col].reset_index(drop=True)
    out["snap_CA"] = take["snap_CA"].to_numpy().astype(bool)
    return out


def attach_prices(long: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Left-join weekly ``sell_price`` on (item_id, wm_yr_wk). Missing stays NaN.

    Both inputs are already one store. Price item categories are aligned to the
    long table's so the join key keeps its categorical dtype.
    """
    keys = prices[["item_id", "wm_yr_wk", "sell_price"]].copy()
    keys["item_id"] = keys["item_id"].cat.set_categories(long["item_id"].cat.categories)
    keys = keys.dropna(subset=["item_id"])  # priced items with no sales series (none expected)
    out = long.merge(keys, on=["item_id", "wm_yr_wk"], how="left", validate="many_to_one", sort=False)
    out["sell_price"] = out["sell_price"].astype("float32")
    return out


def add_is_active(long: pd.DataFrame) -> pd.DataFrame:
    """``is_active`` = the row's week is on/after the item's first week with a price.

    Price-based launch, not first sale: an item can be listed before it sells.
    Items that never have a price are never active.
    """
    codes = long["item_id"].cat.codes.to_numpy()
    n_cats = len(long["item_id"].cat.categories)
    weeks = long["wm_yr_wk"].to_numpy()
    priced = long["sell_price"].notna().to_numpy()

    never = np.iinfo(np.int32).max
    first_week = np.full(n_cats, never, dtype=np.int32)
    np.minimum.at(first_week, codes[priced], weeks[priced])

    out = long.copy()
    out["is_active"] = weeks >= first_week[codes]
    return out


def build_sales_long(
    sales_wide: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame, n_days: int
) -> pd.DataFrame:
    """Full Phase 1 transform: reshape, attach calendar and prices, flag activity."""
    long = wide_to_long(sales_wide, n_days)
    long = attach_calendar(long, calendar)
    long = attach_prices(long, prices)
    long = add_is_active(long)
    return long[OUTPUT_COLS]
