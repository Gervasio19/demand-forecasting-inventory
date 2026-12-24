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


def causal_closure_days(long: pd.DataFrame, max_ratio: float, last_known: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(days that count as closed, later low days that nobody could know in advance) for another store (D248).

    Closures up to ``last_known`` are detected as usual, from sales up to that day. Later on only 25 December counts,
    and only if every earlier 25 December was a detected closure.
    """
    totals = store_daily_totals(long).sort_values("date").reset_index(drop=True)
    early = totals["date"] <= last_known
    totals["ratio_to_median"] = totals["store_sales"] / totals.loc[early, "store_sales"].median()
    low = totals["ratio_to_median"] < max_ratio
    christmas = (totals["date"].dt.month == 12) & (totals["date"].dt.day == 25)
    announced = bool((christmas & early).any() and low[christmas & early].all())
    counts = (low & early) | (christmas & ~early & announced)
    totals["store_id"] = totals["store_id"].astype(str).astype("category")
    return tuple(totals.loc[m, CLOSURE_COLUMNS].reset_index(drop=True) for m in (counts, low & ~counts))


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
