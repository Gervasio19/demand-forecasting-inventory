"""Phase 4 pipeline: weekly forecasts -> (R, S) targets -> daily simulation -> KPI tables.

``python -m dfio simulate`` rebuilds ``configs/simulation.yaml -> outputs.dir`` in a temporary
sibling and swaps it in at the end, so the directory always reflects exactly one complete run.
The invariants of ``engine.check_ledger`` are verified on every driver of every run.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.config import BacktestConfig, DataConfig, SegmentConfig, SimulationConfig
from dfio.data.prepare import peak_memory_mb, write_parquet
from dfio.evaluation.data import BacktestData
from dfio.evaluation.pipeline import load_inputs
from dfio.simulation.engine import Ledger, check_ledger, simulate
from dfio.simulation.kpis import csl_bridge, cycle_frame, dormant_spells, kpi_tables, kpi_window_days, spell_summary
from dfio.simulation.targets import SimulationInputs, build_inputs, crosscheck_phase3, targets_frame
from dfio.simulation.tradeoff import item_totals, tradeoff_table, verdict

TABLES = ("kpis", "kpis_sensitivity", "item_kpis", "dormant", "csl_bridge", "spells", "spell_summary",
          "tradeoff", "tradeoff_sensitivity", "tradeoff_secondary")  # fmt: skip


@dataclass
class SimulationReport:
    out_dir: Path
    tables: dict[str, pd.DataFrame]
    verdicts: dict[str, str]
    verdicts_sensitivity: dict[str, str]
    n_items: int
    n_reviews: int
    excluded_units: int
    n_never_entered: int
    n_item_days_checked: int
    fit_seconds: float
    crosscheck: dict = field(default_factory=dict)
    runtime_s: float = 0.0
    peak_memory_mb: float | None = None


def daily_frame(led: Ledger, inputs: SimulationInputs, k: int) -> pd.DataFrame:
    """Daily ledger of one policy level, from each item's entry on."""
    n, d = led.demand.shape
    keep = (np.arange(d)[None, :] >= led.entry[:, None] * led.review_period).ravel()
    frame = {
        "item_id": pd.Categorical.from_codes(np.repeat(np.arange(n), d), categories=pd.Index(inputs.items)),
        "date": np.tile(inputs.dates.to_numpy(), n),
        "demand": led.demand.ravel(),
    }
    for name in ("receipts", "orders", "served", "lost", "on_hand"):
        frame[name] = getattr(led, name)[k].ravel()
    return pd.DataFrame(frame)[keep].reset_index(drop=True)


def _write(df: pd.DataFrame, path: Path) -> None:
    for col in ("driver", "item_id", "group", "slice_dim", "slice_value", "reference", "comparator", "service", "basis", "spells"):
        if col in df and df[col].dtype == object:
            df[col] = df[col].astype(str)
    write_parquet(df, path)


def run_simulation(
    data: BacktestData,
    segments: pd.DataFrame,
    cfg: SimulationConfig,
    bt_cfg: BacktestConfig,
    seg_cfg: SegmentConfig,
    log=print,
) -> SimulationReport:
    """Fit, simulate and score every driver; write all tables to ``cfg.output_dir``."""
    log(f"  fitting {len(cfg.drivers)} drivers at {len(cfg.reviews)} weekly reviews ({cfg.n_jobs} workers) ...")
    inputs = build_inputs(data, cfg, bt_cfg, seg_cfg)
    log(f"  targets ready ({inputs.fit_seconds:.0f}s); simulating ...")

    out = Path(cfg.output_dir)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    _write(targets_frame(inputs), tmp / "targets.parquet")

    parts: dict[str, list[pd.DataFrame]] = {}
    totals, totals_sens = {}, {}
    checked = days = days_sens = 0
    for name in cfg.drivers:
        led = simulate(inputs.demand, inputs.targets[name], inputs.entry, cfg.review_period, cfg.lead_time)
        check_ledger(led)
        checked += led.on_hand.size
        cycles = cycle_frame(led, inputs, cfg.warmup_weeks, cfg.warmup_sensitivity_weeks)
        days = kpi_window_days(cycles, "in_kpi", cfg.review_period)
        days_sens = kpi_window_days(cycles, "in_kpi_sensitivity", cfg.review_period)
        spells = dormant_spells(led, inputs, cfg.warmup_weeks)
        tables = kpi_tables(cycles, segments, cfg.slices, cfg.review_period)
        tables |= {"csl_bridge": csl_bridge(cycles), "spells": spells, "spell_summary": spell_summary(spells)}
        for table, df in tables.items():
            df.insert(0, "driver", name)
            parts.setdefault(table, []).append(df)
        totals[name] = item_totals(cycles, inputs.items, inputs.levels)
        sens = cycles.assign(in_kpi=cycles["in_kpi_sensitivity"])
        totals_sens[name] = item_totals(sens, inputs.items, inputs.levels)
        _write(cycles, tmp / "cycles" / f"driver={name}.parquet")
        _write(daily_frame(led, inputs, inputs.levels.index(cfg.headline_level)), tmp / "daily" / f"driver={name}.parquet")
        log(f"  {name}: simulated and checked {led.on_hand.size:,} item-days")

    result = {t: pd.concat(p, ignore_index=True) for t, p in parts.items()}
    bs = (cfg.bootstrap_resamples, cfg.bootstrap_seed, cfg.bootstrap_confidence)
    result["tradeoff"] = tradeoff_table(totals, inputs.levels, cfg.reference, days, *bs)
    result["tradeoff_sensitivity"] = tradeoff_table(totals_sens, inputs.levels, cfg.reference, days_sens, *bs)
    # secondary: CSL axis, and every other driver as reference (separates mean-model from head effects)
    result["tradeoff_secondary"] = pd.concat(
        [
            tradeoff_table(totals, inputs.levels, ref, days, *bs, service=service)
            for ref in cfg.drivers
            for service in ("fill_rate", "csl")
            if (ref, service) != (cfg.reference, "fill_rate")
        ],
        ignore_index=True,
    )
    for table in TABLES:
        _write(result[table], tmp / f"{table}.parquet")
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)

    others = [d for d in cfg.drivers if d != cfg.reference]
    return SimulationReport(
        out_dir=out,
        tables=result,
        verdicts={d: verdict(result["tradeoff"], d) for d in others},
        verdicts_sensitivity={d: verdict(result["tradeoff_sensitivity"], d) for d in others},
        n_items=len(inputs.items),
        n_reviews=len(cfg.reviews),
        excluded_units=inputs.excluded_units,
        n_never_entered=inputs.n_never_entered,
        n_item_days_checked=checked,
        fit_seconds=inputs.fit_seconds,
        crosscheck=crosscheck_phase3(inputs, bt_cfg.output_dir, cfg.fit_mask, cfg.protection),
    )


def simulate_command(
    data_cfg: DataConfig,
    seg_cfg: SegmentConfig,
    bt_cfg: BacktestConfig,
    cfg: SimulationConfig,
    drivers: list[str] | None = None,
    log=print,
) -> SimulationReport:
    t0 = time.perf_counter()
    if drivers:
        cfg = dataclasses.replace(cfg, drivers=tuple(drivers))
    data, segments = load_inputs(data_cfg, seg_cfg, bt_cfg)
    log(f"simulate: {len(data.items)} items, data up to {data.dates[-1].date()} (holdout dropped)")
    report = run_simulation(data, segments, cfg, bt_cfg, seg_cfg, log)
    report.runtime_s = time.perf_counter() - t0
    report.peak_memory_mb = peak_memory_mb()
    return report


def headline(tables: dict[str, pd.DataFrame], cfg: SimulationConfig) -> pd.DataFrame:
    k = tables["kpis"]
    k = k[(k["slice_dim"] == "all") & np.isclose(k["tau"], cfg.headline_level)].set_index("driver")
    cols = ["fill_rate", "fill_rate_item_mean", "csl", "csl_demand", "coverage", "stockout_day_share", "lost_units",
            "avg_on_hand", "avg_value", "turnover_units", "n_orders"]  # fmt: skip
    return k[cols]


def format_simulation_summary(r: SimulationReport, cfg: SimulationConfig) -> str:
    mem = f"{r.peak_memory_mb:.0f} MB" if r.peak_memory_mb is not None else "n/a"
    lines = [
        f"simulate: OK - {r.n_items} items x {r.n_reviews} reviews -> {r.out_dir}",
        f"  runtime {r.runtime_s:.0f}s (forecasts {r.fit_seconds:.0f}s), peak memory {mem} (main process)",
        f"  invariants hold on {r.n_item_days_checked:,} policy-item-days; "
        f"{r.excluded_units} units before item entry not simulated",
    ]
    for d, c in r.crosscheck.items():
        lines.append(f"  Phase 3 cross-check {d}: {c['mismatches']} mismatches in {c['compared']:,} quantiles")
    with pd.option_context("display.width", 200, "display.precision", 3, "display.max_columns", 30):
        lines.append(f"\nHeadline, target CSL {cfg.headline_level} (demand = observed sales, so service is optimistic):")
        lines.append(headline(r.tables, cfg).to_string())
        t = r.tables["tradeoff"]
        if len(t):
            lines.append(f"\nStock saved by {cfg.reference} at equal pooled fill rate:")
            lines.append(t.drop(columns=["reference", "service", "stock_comparator", "stock_reference"]).to_string(index=False))
    for d, v in r.verdicts.items():
        lines.append(f"  rule (D83) {cfg.reference} vs {d}: {v} (4-week warm-up: {r.verdicts_sensitivity[d]})")
    return "\n".join(lines)
