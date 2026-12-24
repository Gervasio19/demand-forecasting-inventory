"""Phase 1 pipeline: raw M5 CSVs -> validated long Parquet table + validation report."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.config import REPO_ROOT, DataConfig
from dfio.data.load import SALES_ID_COLS, check_raw_files, day_columns, load_calendar, load_sales_wide, load_sell_prices
from dfio.data.transform import build_sales_long
from dfio.data.validate import (
    calendar_schema,
    check_active_prices,
    check_conservation,
    check_inactive_no_sales,
    check_sales_long_contract,
    sales_long_schema,
    sales_wide_schema,
    sell_prices_schema,
    single_state,
    validate_frame,
)


@dataclass(frozen=True)
class PrepareReport:
    """Aggregate results of one ``prepare`` run (no row-level data)."""

    store_id: str
    n_rows: int
    n_items: int
    n_days: int
    first_date: str
    last_date: str
    total_sales: int
    inactive_share: float
    zero_share_active: float
    n_items_launched_late: int
    n_inactive_rows_with_sales: int
    n_active_missing_price: int
    price_min: float
    price_max: float
    output_path: str
    output_mb: float
    runtime_s: float
    peak_memory_mb: float | None


def peak_memory_mb() -> float | None:
    """Peak resident set size of this process so far (None where unsupported, e.g. Windows)."""
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS, kilobytes on Linux.
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write atomically (temp file + rename) so a failed run never leaves a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, engine="pyarrow", compression="zstd", index=False)
    os.replace(tmp, path)


def prepare(cfg: DataConfig, write_report: bool = True) -> PrepareReport:
    """Validate raw inputs, build the long table, validate it, write Parquet + report.

    Raises:
        RawDataMissingError: a raw file is missing.
        DataContractError: any input or output violates the data contract.
    """
    start = time.perf_counter()
    check_raw_files(cfg)

    wide = load_sales_wide(cfg.sales_path, cfg.store_id, cfg.n_days)
    validate_frame(wide, sales_wide_schema(cfg.n_days, cfg.store_id, cfg.categories), "sales_wide")

    calendar = load_calendar(cfg.calendar_path, cfg.n_days, single_state(wide))
    validate_frame(calendar, calendar_schema(cfg.n_days, cfg.first_date), "calendar")

    prices = load_sell_prices(cfg.sell_prices_path, cfg.store_id, calendar["wm_yr_wk"].unique())
    validate_frame(prices, sell_prices_schema(cfg.store_id), "sell_prices")

    write_known_ahead(wide, cfg)
    long = build_sales_long(wide, calendar, prices, cfg.n_days)
    schema = sales_long_schema(cfg)
    validate_frame(long, schema, "sales_long")
    check_sales_long_contract(long, cfg)
    check_active_prices(long)
    check_inactive_no_sales(long)
    total_sales = check_conservation(wide, long, cfg.n_days)
    del wide, prices
    stats = _aggregate(long, cfg)

    write_parquet(long, cfg.sales_long_path)
    del long  # free before the round-trip read so both copies never coexist
    # Round trip: the contract must hold for what downstream phases actually read.
    reread = pd.read_parquet(cfg.sales_long_path)
    validate_frame(reread, schema, "sales_long (Parquet round trip)")
    check_sales_long_contract(reread, cfg)
    del reread

    report = PrepareReport(
        store_id=cfg.store_id,
        total_sales=total_sales,
        **stats,
        output_path=_display_path(cfg.sales_long_path),
        output_mb=cfg.sales_long_path.stat().st_size / 2**20,
        runtime_s=time.perf_counter() - start,
        peak_memory_mb=peak_memory_mb(),
    )
    if write_report:
        write_validation_report(report, cfg.validation_report_path)
    return report


def write_known_ahead(wide: pd.DataFrame, cfg: DataConfig) -> None:
    """Calendar and shelf prices of days 1..``known_days``, in a table that never held a sale (D171, D243)."""
    if cfg.known_ahead_path is None:
        return
    from dfio.evaluation.known import KNOWN_COLUMNS

    n = cfg.known_days
    calendar = load_calendar(cfg.calendar_path, n, single_state(wide))
    validate_frame(calendar, calendar_schema(n, cfg.first_date), "calendar")
    prices = load_sell_prices(cfg.sell_prices_path, cfg.store_id, calendar["wm_yr_wk"].unique())
    ids = wide[SALES_ID_COLS].reset_index(drop=True)
    blank = pd.DataFrame(np.zeros((len(wide), n), np.int16), columns=day_columns(n))
    table = build_sales_long(pd.concat([ids, blank], axis=1), calendar, prices, n)
    check_active_prices(table)
    write_parquet(table[KNOWN_COLUMNS], cfg.known_ahead_path)


def _aggregate(long: pd.DataFrame, cfg: DataConfig) -> dict:
    """Aggregate figures for the report (computed before ``long`` is released)."""
    active = long["is_active"].to_numpy()
    sales = long["sales"].to_numpy()
    price = long["sell_price"]
    return {
        "n_rows": len(long),
        "n_items": int(long["item_id"].nunique()),
        "n_days": int(long["date"].nunique()),
        "first_date": str(long["date"].min().date()),
        "last_date": str(long["date"].max().date()),
        "inactive_share": float((~active).mean()),
        "zero_share_active": float((sales[active] == 0).mean()) if active.any() else float("nan"),
        "n_items_launched_late": int(
            long.loc[(long["date"] == cfg.first_date) & ~long["is_active"], "item_id"].nunique()
        ),
        "n_inactive_rows_with_sales": int(((sales > 0) & ~active).sum()),
        "n_active_missing_price": int((active & price.isna().to_numpy()).sum()),
        "price_min": float(price.min()),
        "price_max": float(price.max()),
    }


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def format_summary(r: PrepareReport) -> str:
    """Short plain-text summary for the terminal."""
    mem = f"{r.peak_memory_mb:,.0f} MB" if r.peak_memory_mb is not None else "n/a"
    return "\n".join(
        [
            f"prepare: OK - {r.output_path}",
            f"  rows               {r.n_rows:,} ({r.n_items:,} items x {r.n_days:,} days, {r.first_date}..{r.last_date})",
            f"  total sales        {r.total_sales:,} (conserved wide -> long)",
            f"  inactive rows      {r.inactive_share:.2%} ({r.n_items_launched_late:,} items launch after day 1)",
            f"  zero sales|active  {r.zero_share_active:.2%}",
            f"  active w/o price   {r.n_active_missing_price:,}",
            f"  inactive w/ sales  {r.n_inactive_rows_with_sales:,}",
            f"  output size        {r.output_mb:.1f} MB (Parquet, zstd)",
            f"  runtime            {r.runtime_s:.1f} s, peak memory {mem}",
        ]
    )


def write_validation_report(r: PrepareReport, path: Path) -> None:
    """Markdown report of aggregates only (safe to commit: no row-level M5 data).

    Deterministic by design: the same inputs give a byte-identical file, so a
    re-run never creates a git diff. Runtime and memory go to the console only.
    """
    expected_rows = r.n_items * r.n_days
    rows = [
        ("Rows", f"{r.n_rows:,}", f"== {expected_rows:,} ({r.n_items:,} x {r.n_days:,})", "✅"),
        ("Unique items", f"{r.n_items:,}", "== n_series", "✅"),
        ("store_id", r.store_id, "single store", "✅"),
        ("(item_id, date) unique; dates continuous", f"{r.first_date} → {r.last_date}", "every item, every day", "✅"),
        ("sales", "int16, ≥ 0", "non-negative integer", "✅"),
        ("Total sales (conservation)", f"{r.total_sales:,}", "long == wide", "✅"),
        ("sell_price > 0 where present", f"min {r.price_min:.2f}, max {r.price_max:.2f}", "> 0", "✅"),
        ("Active rows without price", f"{r.n_active_missing_price:,}", "== 0 (fail hard otherwise)", "✅"),
        ("Inactive rows with sales > 0", f"{r.n_inactive_rows_with_sales:,}", "== 0 (fail hard otherwise)", "✅"),
    ]
    table = "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows)
    text = f"""# Phase 1 — Data validation report

Generated by `python -m dfio prepare`. Aggregates only — no row-level M5 data.

## Data contract

| Check | Result | Rule | Status |
|---|---|---|---|
{table}

All checks are enforced in code (`src/dfio/data/validate.py`); the pipeline fails on any violation,
so this report is only ever written for a passing run.

## Descriptive figures

| Metric | Value |
|---|---|
| Inactive rows (before first priced week) | {r.inactive_share:.2%} |
| Items launched after the first day | {r.n_items_launched_late:,} of {r.n_items:,} |
| Zero-sales share among active rows | {r.zero_share_active:.2%} |
| Output | `{r.output_path}` — {r.output_mb:.1f} MB (Parquet, zstd) |
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
