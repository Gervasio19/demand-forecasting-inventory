"""Read raw M5 CSV files with explicit dtypes, filtered to one store.

Filtering happens while reading (chunked for the wide sales file) so the
x1,941 wide-to-long blow-up only ever applies to the store we keep.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from dfio.config import DataConfig
from dfio.data.errors import DataContractError, RawDataMissingError

SALES_ID_COLS: list[str] = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CALENDAR_COLS: list[str] = [
    "date",
    "wm_yr_wk",
    "d",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
]
SNAP_COL = "snap"  # output name; read from calendar's snap_<state_id> column
EVENT_COLS: list[str] = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
EVENT_TYPES: list[str] = ["Cultural", "National", "Religious", "Sporting"]
SELL_PRICE_COLS: list[str] = ["store_id", "item_id", "wm_yr_wk", "sell_price"]

ACQUISITION_DOC = "docs/data_acquisition.md"


def day_columns(n_days: int) -> list[str]:
    """Day columns in chronological order: ``d_1 .. d_{n_days}``.

    Built numerically on purpose. Sorting the names as strings would give
    ``d_1, d_10, d_100, ...`` and silently misalign days with dates.
    """
    return [f"d_{i}" for i in range(1, n_days + 1)]


def check_raw_files(cfg: DataConfig) -> None:
    """Fail fast, listing every missing raw file and where to get it."""
    missing = [p for p in cfg.raw_files.values() if not p.is_file()]
    if missing:
        listing = "\n".join(f"  - {p}" for p in missing)
        raise RawDataMissingError(
            f"Missing raw M5 file(s):\n{listing}\n"
            f"Download them from Kaggle as described in {ACQUISITION_DOC}."
        )


def _present(path: Path, wanted: Iterable[str]) -> list[str]:
    """Columns from ``wanted`` that exist in the CSV header (missing ones are left
    for schema validation to report, instead of a pandas usecols error)."""
    header = set(pd.read_csv(path, nrows=0).columns)
    return [c for c in wanted if c in header]


def load_calendar(path: Path, n_days: int, state_id: str) -> pd.DataFrame:
    """Calendar rows for ``d_1 .. d_{n_days}``, sorted by date.

    The raw file also holds the 28 Kaggle test days after ``d_1941``; those are dropped.
    The SNAP flag of ``state_id`` (``snap_<state_id>``) is returned as column ``snap``.
    """
    snap_src = f"snap_{state_id}"
    if snap_src not in pd.read_csv(path, nrows=0).columns:
        raise DataContractError(f"calendar has no '{snap_src}' column for state '{state_id}'")
    cols = _present(path, CALENDAR_COLS) + [snap_src]
    dtypes = {"wm_yr_wk": "int16", "d": "string", snap_src: "int8"}
    dtypes.update({c: "string" for c in EVENT_COLS})
    cal = pd.read_csv(
        path,
        usecols=cols,
        dtype={c: t for c, t in dtypes.items() if c in cols},
        parse_dates=["date"] if "date" in cols else False,
    ).rename(columns={snap_src: SNAP_COL})
    if "d" in cal.columns:
        cal = cal[cal["d"].isin(day_columns(n_days))]
    if "date" in cal.columns:
        cal = cal.sort_values("date")
    return _categorize_events(cal.reset_index(drop=True))


def _categorize_events(cal: pd.DataFrame) -> pd.DataFrame:
    """Give event columns fixed, non-empty categories.

    A categorical column that happens to be all-null would otherwise have no
    categories and lose its dtype in a Parquet round trip. ``event_name_1/2`` share
    one category set (so they are comparable); ``event_type_1/2`` use the known
    M5 types plus anything observed, so unexpected values survive to be rejected
    by the schema instead of silently becoming NaN.
    """
    def observed(cols: list[str]) -> set[str]:
        return {v for c in cols if c in cal for v in cal[c].dropna().unique()}

    groups = {
        ("event_name_1", "event_name_2"): sorted(observed(["event_name_1", "event_name_2"])),
        ("event_type_1", "event_type_2"): sorted(set(EVENT_TYPES) | observed(["event_type_1", "event_type_2"])),
    }
    for cols, categories in groups.items():
        dtype = pd.CategoricalDtype(pd.Index(categories, dtype=str))
        for c in cols:
            if c in cal:
                cal[c] = cal[c].astype(object).astype(dtype)
    return cal


def load_sales_wide(path: Path, store_id: str, n_days: int, chunksize: int = 4096) -> pd.DataFrame:
    """Wide daily sales for one store, day columns as ``int16`` in ``d_1..d_n`` order.

    Read in chunks and filtered per chunk, so the full 30,490-row file is never
    held in memory at once.
    """
    id_cols = _present(path, SALES_ID_COLS)
    d_cols = _present(path, day_columns(n_days))
    dtypes = {c: "string" for c in id_cols} | {c: "int16" for c in d_cols}
    chunks = [
        chunk[chunk["store_id"] == store_id]
        for chunk in pd.read_csv(path, usecols=id_cols + d_cols, dtype=dtypes, chunksize=chunksize)
    ]
    wide = pd.concat(chunks, ignore_index=True)
    # Fixed column order: ids, then days in numeric order (never string-sorted).
    wide = wide[id_cols + d_cols]
    # Categories are created after filtering, so only this store's values exist.
    return wide.astype({c: "category" for c in id_cols})


def load_sell_prices(path: Path, store_id: str, weeks: Iterable[int]) -> pd.DataFrame:
    """Weekly prices for one store, restricted to the Walmart weeks in the horizon.

    The raw file extends past ``d_1941`` (Kaggle test weeks); ``weeks`` drops those.
    """
    cols = _present(path, SELL_PRICE_COLS)
    dtypes = {"store_id": "category", "item_id": "category", "wm_yr_wk": "int16", "sell_price": "float32"}
    prices = pd.read_csv(path, usecols=cols, dtype={c: t for c, t in dtypes.items() if c in cols})
    mask = prices["store_id"] == store_id
    if "wm_yr_wk" in prices.columns:
        mask &= prices["wm_yr_wk"].isin(list(weeks))
    prices = prices[mask].reset_index(drop=True)
    for col in prices.select_dtypes("category").columns:
        prices[col] = prices[col].cat.remove_unused_categories()
    return prices
