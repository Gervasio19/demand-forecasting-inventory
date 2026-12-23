"""Rolling-origin backtester (D45–D52).

For each origin (outer loop, so memory stays bounded) and each fit mask, the backtester builds
the ``History`` (read-only copies up to the origin) and the ``FutureCalendar`` once, then runs
every model on them, validates the forecast contract and writes one Parquet file per
(model, origin):

    <out>/forecasts_daily/model=<name>/origin=<YYYY-MM-DD>.parquet
    <out>/forecasts_window/model=<name>/origin=<YYYY-MM-DD>.parquet

Actuals and evaluation flags are attached by the harness *after* forecasting; the forecaster
never receives them. ``item_origin.parquet`` holds the per (origin, item) RMSSE/MASE scales
(base fit mask, history only), revenue weights (28 days before the origin, M5 style) and the
causal dormant-at-origin flag.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.config import SegmentConfig
from dfio.data.prepare import write_parquet
from dfio.evaluation.data import BacktestData, OriginSlice, future_at, history_at
from dfio.evaluation.metrics import naive_scales
from dfio.evaluation.origins import OriginSchedule
from dfio.forecasting.base import Forecast, Forecaster, ForecastSpec, validate_forecast

WEIGHT_DAYS = 28


def qcol(level: float) -> str:
    """Column name of a quantile level: 0.5 -> q50, 0.95 -> q95, 0.99 -> q99."""
    return f"q{round(level * 100):02d}"


@dataclass
class BacktestRun:
    out_dir: Path
    models: list[str]
    origins: list[pd.Timestamp]
    runtime_s: float = 0.0
    model_seconds: dict[str, float] = field(default_factory=dict)
    ets_fallbacks: int = 0
    n_not_launched: dict[str, int] = field(default_factory=dict)


def daily_frame(
    fc: Forecast, sl: OriginSlice, data: BacktestData, origin: int, spec: ForecastSpec, fit_mask: str
) -> pd.DataFrame:
    rows, h = sl.rows, spec.horizon
    n = len(rows)
    cols = slice(origin, origin + h)  # 0-based columns of days origin+1 .. origin+h
    frame = {
        "fit_mask": np.full(n * h, fit_mask),
        "origin": np.full(n * h, data.dates[origin - 1]),
        "item_id": np.repeat(sl.history.item_ids, h),
        "step": np.tile(np.arange(1, h + 1, dtype=np.int8), n),
        "date": np.tile(data.dates[cols].to_numpy(), n),
        "actual": data.sales[rows, cols].astype(np.int16).ravel(),
        "mean": fc.mean.ravel(),
    }
    for k, lv in enumerate(spec.levels):
        frame[qcol(lv)] = fc.q[:, :, k].ravel()
    frame["is_closed"] = np.tile(data.closed[cols], n)
    frame["dormant_at_origin"] = np.repeat(sl.dormant_at_origin, h)
    for name, flags in data.retro.items():
        frame[name] = flags[rows, cols].ravel()
    return pd.DataFrame(frame)


def window_frame(
    fc: Forecast, sl: OriginSlice, data: BacktestData, origin: int, spec: ForecastSpec, fit_mask: str
) -> pd.DataFrame:
    rows, h, nb = sl.rows, spec.horizon, len(spec.blocks)
    n = len(rows)
    cols = slice(origin, origin + h)
    bm = spec.block_matrix()  # (W, H)
    actual = data.sales[rows, cols].astype(np.float64) @ bm.T
    open_days = (~data.closed[cols]).astype(np.float64) @ bm.T
    frame = {
        "fit_mask": np.full(n * nb, fit_mask),
        "origin": np.full(n * nb, data.dates[origin - 1]),
        "item_id": np.repeat(sl.history.item_ids, nb),
        "window": np.tile([b.name for b in spec.blocks], n),
        "block": np.tile(np.array([b.block for b in spec.blocks], np.int8), n),
        "start_step": np.tile(np.array([b.start + 1 for b in spec.blocks], np.int8), n),
        "end_step": np.tile(np.array([b.end for b in spec.blocks], np.int8), n),
        "n_open_days": np.tile(open_days.astype(np.int8), n),
        "actual": actual.astype(np.int32).ravel(),
        "mean": fc.window_mean.ravel(),
    }
    for k, lv in enumerate(spec.levels):
        frame[qcol(lv)] = fc.window_q[:, :, k].ravel()
    frame["dormant_at_origin"] = np.repeat(sl.dormant_at_origin, nb)
    for name, flags in data.retro.items():
        frame[name] = ((flags[rows, cols].astype(np.float64) @ bm.T) > 0).ravel()
    return pd.DataFrame(frame)


def item_origin_frame(data: BacktestData, origin: int, sl: OriginSlice) -> pd.DataFrame:
    base = sl.history  # caller passes the base-mask slice
    sq, ab = naive_scales(base.sales, base.fit_mask)
    lo = max(0, origin - WEIGHT_DAYS)
    rev = np.nan_to_num(data.sales[sl.rows, lo:origin] * data.price[sl.rows, lo:origin]).sum(axis=1)
    return pd.DataFrame(
        {
            "origin": data.dates[origin - 1],
            "item_id": base.item_ids,
            "scale_sq": sq,
            "scale_abs": ab,
            "weight": rev,
            "dormant_at_origin": sl.dormant_at_origin,
            "n_fit_days": base.fit_mask.sum(axis=1).astype(np.int32),
        }
    )


def _write(df: pd.DataFrame, path: Path) -> None:
    for col in ("fit_mask", "item_id", "window"):
        if col in df:
            df[col] = df[col].astype("category")
    write_parquet(df, path)


def run_backtest(
    data: BacktestData,
    schedule: OriginSchedule,
    spec: ForecastSpec,
    models: dict[str, Forecaster],
    fit_masks: dict[str, tuple[str, ...]],
    seg_cfg: SegmentConfig,
    out_dir: Path,
    log: Callable[[str], None] = print,
) -> BacktestRun:
    """Run every model at every origin and fit mask; write forecasts and item-origin tables."""
    t0 = time.perf_counter()
    run = BacktestRun(out_dir, list(models), [data.dates[o - 1] for o in schedule.origins])
    run.model_seconds = {m: 0.0 for m in models}
    needed = sorted({fm for fms in fit_masks.values() for fm in fms} | {"base"})
    item_origin = []
    for origin in schedule.origins:
        tag = data.dates[origin - 1].strftime("%Y-%m-%d")
        slices = {fm: history_at(data, origin, fm, seg_cfg) for fm in needed}
        future = future_at(data, origin, spec.horizon, slices["base"].rows)  # rows do not depend on the mask
        run.n_not_launched[tag] = slices["base"].n_not_launched
        item_origin.append(item_origin_frame(data, origin, slices["base"]))
        for name, model in models.items():
            daily, window = [], []
            for fm in fit_masks[name]:
                sl = slices[fm]
                t = time.perf_counter()
                fc = model.fit_predict(sl.history, future, spec)
                run.model_seconds[name] += time.perf_counter() - t
                validate_forecast(fc, len(sl.rows), future, spec, f"{name}/{fm}@{tag}")
                run.ets_fallbacks += getattr(model, "last_fallbacks", 0)
                daily.append(daily_frame(fc, sl, data, origin, spec, fm))
                window.append(window_frame(fc, sl, data, origin, spec, fm))
            _write(pd.concat(daily, ignore_index=True), out_dir / "forecasts_daily" / f"model={name}" / f"origin={tag}.parquet")
            _write(pd.concat(window, ignore_index=True), out_dir / "forecasts_window" / f"model={name}" / f"origin={tag}.parquet")
        log(f"  origin {tag}: {len(slices['base'].rows)} items, {time.perf_counter() - t0:.0f}s elapsed")
    _write(pd.concat(item_origin, ignore_index=True), out_dir / "item_origin.parquet")
    run.runtime_s = time.perf_counter() - t0
    return run


def read_model(out_dir: Path, table: str, model: str) -> pd.DataFrame:
    """All origins of one model's daily or window forecasts."""
    files = sorted((out_dir / table / f"model={model}").glob("origin=*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {table} output for model {model!r} in {out_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
