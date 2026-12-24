"""Phase 3 pipeline: Phase 1/2 outputs -> rolling-origin backtest -> scoreboard tables.

``python -m dfio backtest`` writes everything to ``configs/backtest.yaml -> outputs.dir``
(default ``data/processed/backtest/``). The directory is rebuilt from scratch in a temporary
sibling and swapped in at the end, so it always reflects exactly one complete run.
"""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from dfio.analysis.pipeline import LONG_COLUMNS, load_sales_long
from dfio.config import BacktestConfig, DataConfig, SegmentConfig
from dfio.data.errors import MissingInputError
from dfio.data.prepare import peak_memory_mb, write_parquet
from dfio.evaluation.backtest import BacktestRun, run_backtest
from dfio.evaluation.data import BacktestData, build_backtest_data, without_closed_sales
from dfio.evaluation.origins import OriginSchedule
from dfio.evaluation.scoreboard import build_scoreboard, calibration_check, calibration_verdict
from dfio.forecasting.base import ForecastSpec
from dfio.forecasting.registry import build_model, model_fit_masks

TABLES = ("scoreboard", "calibration", "per_origin", "by_block", "exclusions", "calibration_check")


@dataclass
class BacktestReport:
    run: BacktestRun
    tables: dict[str, pd.DataFrame]
    runtime_s: float
    peak_memory_mb: float | None


def resolve_models(
    cfg: BacktestConfig, models: list[str] | None, sensitivity: bool, optional: bool = False, comparison: bool = False
) -> list[str]:
    names = list(models) if models else list(cfg.default_models)
    for flag, group in ((optional, cfg.optional_models), (comparison, cfg.comparison_models), (sensitivity, cfg.sensitivity_models)):
        if flag:
            names += [m for m in group if m not in names]
    return names


def run_and_score(
    data: BacktestData,
    segments: pd.DataFrame,
    cfg: BacktestConfig,
    seg_cfg: SegmentConfig,
    names: list[str],
    log=print,
) -> tuple[BacktestRun, dict[str, pd.DataFrame]]:
    """Backtest ``names`` on ``data`` and write forecasts + tables to ``cfg.output_dir``."""
    schedule = OriginSchedule.from_config(cfg)
    spec = ForecastSpec.build(cfg.horizon, cfg.quantiles, cfg.windows)
    models = {n: build_model(n, cfg) for n in names}
    fit_masks = {n: model_fit_masks(n, cfg) for n in names}

    out = Path(cfg.output_dir)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    run = run_backtest(data, schedule, spec, models, fit_masks, seg_cfg, tmp, log)
    log("  scoring ...")
    tables = build_scoreboard(tmp, names, segments, cfg)
    tables["calibration_check"] = calibration_check(tables["calibration"], cfg.primary_scenario, levels=cfg.headline_levels)
    for name in TABLES:
        write_parquet(tables[name], tmp / f"{name}.parquet")
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    run.out_dir = out
    return run, tables


def load_inputs(data_cfg: DataConfig, seg_cfg: SegmentConfig, cfg: BacktestConfig) -> tuple[BacktestData, pd.DataFrame]:
    for p in (seg_cfg.closure_days_path, seg_cfg.stockout_runs_path, seg_cfg.item_segments_path):
        if not p.is_file():
            raise MissingInputError(f"{p} not found. Run `python -m dfio segment` first (Phase 2).")
    long = load_sales_long(data_cfg, [*LONG_COLUMNS, "snap", "event_name_1", "event_type_1"])
    data = build_backtest_data(
        long,
        pd.read_parquet(seg_cfg.closure_days_path),
        pd.read_parquet(seg_cfg.stockout_runs_path),
        cfg.holdout_start,
    )
    return without_closed_sales(data, data_cfg), pd.read_parquet(seg_cfg.item_segments_path)


def backtest(
    data_cfg: DataConfig,
    seg_cfg: SegmentConfig,
    cfg: BacktestConfig,
    models: list[str] | None = None,
    sensitivity: bool = False,
    log=print,
    optional: bool = False,
    comparison: bool = False,
) -> BacktestReport:
    t0 = time.perf_counter()
    names = resolve_models(cfg, models, sensitivity, optional, comparison)
    data, segments = load_inputs(data_cfg, seg_cfg, cfg)
    log(f"backtest: {len(data.items)} items, {len(names)} models, data up to {data.dates[-1].date()} (holdout dropped)")
    run, tables = run_and_score(data, segments, cfg, seg_cfg, names, log)
    return BacktestReport(run, tables, time.perf_counter() - t0, peak_memory_mb())


def headline(tables: dict[str, pd.DataFrame], cfg: BacktestConfig, resolution: str) -> pd.DataFrame:
    """Primary scenario, all items: one row per model."""
    sb = tables["scoreboard"]
    sel = sb[(sb["scenario"] == cfg.primary_scenario) & (sb["resolution"] == resolution) & (sb["slice_dim"] == "all")]
    wide = sel.pivot_table(index="model", columns="metric", values="value", observed=True)
    cols = ["wape", "bias", "wql_mean", "rmsse_mean", "cov_lo_q90", "cov_hi_q90", "cov_lo_q95", "cov_hi_q95"]
    return wide[[c for c in cols if c in wide]].sort_values("wql_mean")


def format_backtest_summary(report: BacktestReport, cfg: BacktestConfig) -> str:
    run = report.run
    mem = f"{report.peak_memory_mb:.0f} MB" if report.peak_memory_mb is not None else "n/a"
    lines = [
        f"backtest: OK - {len(run.models)} models x {len(run.origins)} origins -> {run.out_dir}",
        f"  runtime {report.runtime_s:.0f}s, peak memory {mem}; ETS fallbacks {run.ets_fallbacks}",
        "  model fit time (s): " + ", ".join(f"{m} {s:.0f}" for m, s in run.model_seconds.items()),
    ]
    with pd.option_context("display.width", 160, "display.precision", 3):
        for res in ("daily", "14d"):
            lines.append(f"\nScenario {cfg.primary_scenario}, {res}, all items (sorted by wQL):")
            lines.append(headline(report.tables, cfg, res).to_string())
        lines.append(f"\nWindow calibration check (7d/14d block 1, all + ABC, τ ∈ {cfg.headline_levels}, ±2 pp):")
        lines.append(calibration_verdict(report.tables["calibration_check"]).to_string(index=False))
    return "\n".join(lines)
