"""Wide-to-long reshape and joins that build the long daily sales table.

Output: one row per (item, day), sorted by (id, date), with calendar fields,
the weekly sell price, and ``is_active`` (True from the item's first priced week on).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dfio.data.load import EVENT_COLS, SNAP_COL, day_columns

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
    SNAP_COL,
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
    so the d category code is a direct row index: no 5.9M-row merge needed. Only the
    needed columns are gathered, one numpy take each.
    """
    if list(calendar["d"]) != list(long["d"].cat.categories):
        raise ValueError("calendar rows must match the d categories (d_1..d_n) one-to-one, in order")
    pos = long["d"].cat.codes.to_numpy()
    out = long.copy(deep=False)  # adding columns never touches the caller's frame
    out["date"] = calendar["date"].to_numpy()[pos]
    out["wm_yr_wk"] = calendar["wm_yr_wk"].to_numpy()[pos]
    for col in EVENT_COLS:
        out[col] = pd.Categorical.from_codes(calendar[col].cat.codes.to_numpy()[pos], dtype=calendar[col].dtype)
    out[SNAP_COL] = calendar[SNAP_COL].to_numpy()[pos].astype(bool)
    return out


def attach_prices(long: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Look up the weekly ``sell_price`` for each (item_id, wm_yr_wk). Missing stays NaN.

    Equivalent to a many-to-one left join, done as a dense ``[item x week]`` float32
    lookup table (3,049 x 278 for CA_1, ~3 MB) indexed by category code and week
    position. This avoids the large intermediates of ``DataFrame.merge`` on 5.9M rows.
    Both inputs are already one store.
    """
    items = long["item_id"].cat.categories
    weeks = np.unique(long["wm_yr_wk"].to_numpy())

    item_pos = pd.Index(items).get_indexer(prices["item_id"].astype(str))
    week_pos = np.searchsorted(weeks, prices["wm_yr_wk"].to_numpy())
    week_pos = np.minimum(week_pos, len(weeks) - 1)
    keep = (item_pos >= 0) & (weeks[week_pos] == prices["wm_yr_wk"].to_numpy())  # drop out-of-scope keys
    item_pos, week_pos = item_pos[keep], week_pos[keep]

    flat = item_pos.astype(np.int64) * len(weeks) + week_pos
    if len(np.unique(flat)) != len(flat):
        raise ValueError("sell prices must have one row per (item_id, wm_yr_wk)")
    table = np.full((len(items), len(weeks)), np.nan, dtype=np.float32)
    table[item_pos, week_pos] = prices["sell_price"].to_numpy(dtype=np.float32)[keep]

    row_item = long["item_id"].cat.codes.to_numpy()
    row_week = np.searchsorted(weeks, long["wm_yr_wk"].to_numpy())
    out = long.copy(deep=False)
    out["sell_price"] = table[row_item, row_week]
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

    out = long.copy(deep=False)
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
