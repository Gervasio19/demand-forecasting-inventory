"""Phase 2 pipeline: Phase 1 long table -> closure days, stockout runs, item segments."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dfio.analysis.closures import causal_closure_days, closure_days_schema, detect_closure_days
from dfio.analysis.panel import Panel, to_panel
from dfio.analysis.segments import build_item_segments, causal_classes, dormant_sensitivity, item_segments_schema
from dfio.analysis.stockouts import flag_runs, stockout_day_rates, stockout_runs_schema, zero_runs
from dfio.config import DataConfig, SegmentConfig
from dfio.data.errors import DataContractError, MissingInputError
from dfio.data.prepare import peak_memory_mb, write_parquet
from dfio.data.validate import validate_frame

LONG_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "date", "wm_yr_wk", "sales", "sell_price", "is_active"]


@dataclass
class SegmentResult:
    """Everything the segmentation computes (reused by the EDA notebook)."""

    panel: Panel
    closed: np.ndarray
    closures: pd.DataFrame
    all_runs: pd.DataFrame
    flagged_runs: pd.DataFrame
    segments: pd.DataFrame


def load_sales_long(data_cfg: DataConfig, columns: list[str] | None = None) -> pd.DataFrame:
    """Read the Phase 1 table, with a clear message if it has not been built yet."""
    path = data_cfg.sales_long_path
    if not path.is_file():
        raise MissingInputError(f"{path} not found. Run `python -m dfio prepare` first (Phase 1).")
    return pd.read_parquet(path, columns=columns or LONG_COLUMNS)


def run_segmentation(long: pd.DataFrame, cfg: SegmentConfig, closures: pd.DataFrame | None = None) -> SegmentResult:
    panel = to_panel(long)
    closures = detect_closure_days(long, cfg.closure_max_ratio) if closures is None else closures
    closed = panel.dates.isin(pd.DatetimeIndex(closures["date"]))
    runs = zero_runs(panel, closed, cfg)
    flagged = flag_runs(runs, cfg.stockout_alpha, cfg.max_stockout_days)
    segments = build_item_segments(long, panel, closed, flagged, cfg)
    return SegmentResult(panel, closed, closures, runs, flagged, segments)


def validate_result(res: SegmentResult, data_cfg: DataConfig, cfg: SegmentConfig) -> None:
    validate_frame(res.segments, item_segments_schema(data_cfg.categories), "item_segments")
    validate_frame(res.flagged_runs, stockout_runs_schema(cfg.stockout_alpha, cfg.max_stockout_days), "stockout_runs")
    validate_frame(res.closures, closure_days_schema(), "closure_days")
    if len(res.segments) != data_cfg.n_series:
        raise DataContractError(f"item_segments has {len(res.segments)} rows, expected {data_cfg.n_series}")


@dataclass(frozen=True)
class SegmentReport:
    n_items: int
    closure_dates: list[str]
    daily_classes: dict[str, int]
    weekly_classes: dict[str, int]
    abc_counts: dict[str, int]
    flagged_runs: int
    stockout_runs: int
    stockout_days: int
    dormant_days: int
    stockout_day_rate: float
    changed_daily_without_dormant: int
    changed_weekly_without_dormant: int
    runtime_s: float
    peak_memory_mb: float | None
    unannounced_closures: tuple[str, ...] = ()  # low days after the label day, treated as ordinary (D248)
    units_on_closed_days: int = 0  # set to 0 for every model (D248)


def segment(data_cfg: DataConfig, cfg: SegmentConfig) -> SegmentReport:
    """Build, validate and write closure_days, stockout_runs and item_segments."""
    start = time.perf_counter()
    long = load_sales_long(data_cfg)
    closures = later = None
    if data_cfg.labels_until is not None:
        closures, later = causal_closure_days(long, cfg.closure_max_ratio, data_cfg.first_date + pd.Timedelta(days=data_cfg.labels_until - 1))
    res = run_segmentation(long, cfg, closures)
    if data_cfg.labels_until is not None:
        for name, values in causal_classes(res.panel, res.closed, data_cfg.labels_until, cfg).items():
            res.segments[name] = pd.Categorical(values.astype(str), categories=res.segments[name].cat.categories)
    validate_result(res, data_cfg, cfg)

    write_parquet(res.closures, cfg.closure_days_path)
    write_parquet(res.flagged_runs, cfg.stockout_runs_path)
    write_parquet(res.segments, cfg.item_segments_path)

    cats = res.segments.set_index(res.segments["item_id"].astype(str))["cat_id"].astype(str)
    rates = stockout_day_rates(res.panel, res.closed, res.flagged_runs, cats)
    changes, _ = dormant_sensitivity(res.panel, res.closed, res.flagged_runs, res.segments, cfg)
    seg = res.segments

    def counts(col: str) -> dict[str, int]:
        return {str(k): int(v) for k, v in seg[col].value_counts(sort=False).items()}

    return SegmentReport(
        n_items=len(seg),
        closure_dates=[str(d.date()) for d in res.closures["date"]],
        daily_classes=counts("demand_class"),
        weekly_classes=counts("demand_class_weekly"),
        abc_counts=counts("abc_class"),
        flagged_runs=len(res.flagged_runs),
        stockout_runs=int((res.flagged_runs["run_type"] == "stockout").sum()),
        stockout_days=int(rates.loc["ALL", "stockout_days"]),
        dormant_days=int(rates.loc["ALL", "dormant_days"]),
        stockout_day_rate=float(rates.loc["ALL", "stockout_day_rate"]),
        changed_daily_without_dormant=int(changes.loc["ALL", "changed_daily"]),
        changed_weekly_without_dormant=int(changes.loc["ALL", "changed_weekly"]),
        runtime_s=time.perf_counter() - start,
        peak_memory_mb=peak_memory_mb(),
        unannounced_closures=() if later is None else tuple(f"{r.date.date()} ({r.ratio_to_median:.1%} of the median day)" for r in later.itertuples()),
        units_on_closed_days=0 if closures is None else int(closures["store_sales"].sum()),
    )


def format_segment_summary(r: SegmentReport, cfg: SegmentConfig) -> str:
    mem = f"{r.peak_memory_mb:,.0f} MB" if r.peak_memory_mb is not None else "n/a"
    fmt = lambda d: ", ".join(f"{k} {v:,}" for k, v in d.items())  # noqa: E731
    return "\n".join(
        [
            f"segment: OK - {r.n_items:,} items",
            f"  closure days       {', '.join(r.closure_dates) or 'none'}",
            f"  SBC daily          {fmt(r.daily_classes)}",
            f"  SBC weekly         {fmt(r.weekly_classes)}",
            f"  ABC (52 weeks)     {fmt(r.abc_counts)}",
            f"  flagged runs       {r.flagged_runs:,} (stockout {r.stockout_runs:,}) at alpha={cfg.stockout_alpha:g}",
            f"  stockout days      {r.stockout_days:,} ({r.stockout_day_rate:.2%} of active open days); "
            f"dormant days {r.dormant_days:,}",
            f"  class changes w/o dormant days: daily {r.changed_daily_without_dormant:,}, "
            f"weekly {r.changed_weekly_without_dormant:,}",
            f"  outputs            {cfg.item_segments_path.parent}",
            f"  runtime            {r.runtime_s:.1f} s, peak memory {mem}",
        ]
    )

