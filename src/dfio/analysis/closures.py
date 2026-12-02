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
