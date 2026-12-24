"""``python -m dfio external-check``: the whole pipeline on a second store with frozen settings, then T1, T2 and S1-S7 (D243-D249).

Every step runs through one bundle of settings (``dfio.stores``), so no step can fall back to a path of CA_1.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from dfio.data.prepare import write_parquet
from dfio.evaluation.audit import AuditConfig, store_tests
from dfio.stores import StoreSettings, base_settings, check_separate

STEPS = ("prepare", "segment", "backtest", "simulate", "criteria", "optimize", "policies", "stress", "allocate", "tests")


def store_run_settings(s: StoreSettings, cfg: AuditConfig, jobs: int = 2) -> StoreSettings:
    """Only the parts that the registered tests need: fewer drivers, methods and demand scenarios; no setting changes."""
    stress = replace(s.stress, scenarios={s.stress.base_scenario: 0}, department_sensitivity=False, n_jobs=jobs)
    allocation = replace(s.allocation, methods=cfg.methods, unconstrained=tuple(m for m in s.allocation.unconstrained if m in cfg.methods), n_jobs=jobs)
    return replace(s, sim=replace(s.sim, drivers=cfg.drivers, n_jobs=jobs), stress=stress, allocation=allocation)


def run_step(step: str, s: StoreSettings, cfg: AuditConfig, log=print) -> str:
    """One step; returns its summary. Inputs are always read back from the store's own folders."""
    processed = Path(s.data.processed_dir)
    if step == "prepare":
        from dfio.data.prepare import format_summary, prepare

        return format_summary(prepare(s.data))
    if step == "segment":
        from dfio.analysis.pipeline import format_segment_summary, segment

        r = segment(s.data, s.seg)
        return f"{format_segment_summary(r, s.seg)}\n  not announced       {r.unannounced_closures or 'none'}\n  units on closed days {r.units_on_closed_days}"
    if step == "backtest":
        from dfio.evaluation.pipeline import backtest, format_backtest_summary

        return format_backtest_summary(backtest(s.data, s.seg, s.bt, list(cfg.models), log=log), s.bt)
    if step == "simulate":
        from dfio.simulation.pipeline import format_simulation_summary, simulate_command

        return format_simulation_summary(simulate_command(s.data, s.seg, s.bt, s.sim, log=log), s.sim)
    if step == "criteria":
        from dfio.evaluation.ml_report import evaluate, write_tables

        tables = evaluate(s.bt.output_dir, s.sim.output_dir, pd.read_parquet(s.seg.item_segments_path), s.bt)
        write_tables(tables, processed / "evaluation")
        return tables["criteria_summary"].to_string(index=False)
    if step == "optimize":
        from dfio.inventory.optimize import format_optimize_summary, optimize_command

        return format_optimize_summary(optimize_command(s.data, s.seg, s.bt, s.sim, s.costs, s.policy, log))
    if step == "policies":
        from dfio.simulation.policy_pipeline import format_policy_summary, simulate_policies_command

        return format_policy_summary(simulate_policies_command(s.data, s.seg, s.bt, s.sim, s.costs, s.policy, log))
    if step == "stress":
        from dfio.simulation.stress import format_stress_summary, stress_command

        return format_stress_summary(stress_command(s.data, s.seg, s.bt, s.sim, s.costs, s.policy, s.stress, log))
    if step == "allocate":
        from dfio.simulation.allocation_run import allocation_command, format_allocation_summary

        return format_allocation_summary(allocation_command(s.data, s.seg, s.bt, s.sim, s.costs, s.policy, s.stress, s.allocation, s.bt.output_dir, log))
    if step == "tests":
        table, cells = store_tests(
            s.bt.output_dir, s.sim.output_dir, pd.read_parquet(processed / "evaluation" / "criteria.parquet"), s.stress.output_dir, s.allocation.output_dir,
            s.costs, s.stress, cfg, s.bt.quantiles, s.sim.headline_level,
        )  # fmt: skip
        for name, t in {"tests": table, **cells}.items():
            write_parquet(t, processed / "audit" / f"{name}.parquet")
        return format_tests(table)
    raise ValueError(f"unknown step {step!r}")


def run_store(s: StoreSettings, cfg: AuditConfig, steps: tuple[str, ...] = STEPS, log=print) -> None:
    check_separate(s, base_settings(), [s.data.interim_dir, s.data.processed_dir, s.seg.figures_dir])
    if s.data.store_id != cfg.store:
        raise ValueError(f"the registered store is {cfg.store}, not {s.data.store_id}")
    s = store_run_settings(s, cfg)
    for step in steps:
        t0 = time.perf_counter()
        log(f"\n=== {s.data.store_id}: {step}")
        log(run_step(step, s, cfg, log))
        log(f"=== {step} finished in {time.perf_counter() - t0:.0f}s")


def format_tests(t: pd.DataFrame) -> str:
    cols = ["test", "a", "b", "setting", "difference", "ci_low", "ci_high", "relative", "relative_low", "relative_high", "verdict", "overall", "too_small_to_matter"]
    return t[cols].to_string(index=False, float_format=lambda x: f"{x:,.4f}" if abs(x) < 20 else f"{x:,.0f}")
