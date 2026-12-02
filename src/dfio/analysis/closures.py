"""Data-driven detection of store closure days (e.g. Christmas)."""

from __future__ import annotations

import pandas as pd

CLOSURE_COLUMNS = ["store_id", "date", "store_sales", "ratio_to_median"]


def store_daily_totals(long: pd.DataFrame) -> pd.DataFrame:
    """Total units sold per store and day."""
    return (
        long.groupby(["store_id", "date"], observed=True)["sales"]
        .sum()
        .astype("int64")
        .rename("store_sales")
        .reset_index()
    )


def detect_closure_days(long: pd.DataFrame, max_ratio: float) -> pd.DataFrame:
    """Days whose store total is below ``max_ratio`` x the store's median daily total.

    Returns one row per closed (store, date) with the evidence, sorted by date.
    """
    totals = store_daily_totals(long)
    median = totals.groupby("store_id", observed=True)["store_sales"].transform("median")
    totals["ratio_to_median"] = totals["store_sales"] / median
    closed = totals[totals["ratio_to_median"] < max_ratio]
    out = closed[CLOSURE_COLUMNS].sort_values(["store_id", "date"]).reset_index(drop=True)
    out["store_id"] = out["store_id"].astype(str).astype("category")
    return out


def closed_mask(dates: pd.DatetimeIndex, closures: pd.DataFrame) -> "pd.Series[bool]":
    """Boolean array over ``dates``: True on closure days (single-store data)."""
    return dates.isin(pd.DatetimeIndex(closures["date"]))


def closure_days_schema():
    """Contract of ``closure_days.parquet``."""
    import pandera.pandas as pa

    return pa.DataFrameSchema(
        {
            "store_id": pa.Column("category"),
            "date": pa.Column("datetime64[ns]"),
            "store_sales": pa.Column("int64", pa.Check.ge(0)),
            "ratio_to_median": pa.Column("float64", pa.Check.ge(0)),
        },
        unique=["store_id", "date"],
        strict=True,
        ordered=True,
        name="closure_days",
    )
