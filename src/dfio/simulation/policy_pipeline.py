"""``python -m dfio simulate --policy-config``: simulate and cost the Phase 6 policies (D135-D142).

Reads the targets written by ``optimize``, runs the Phase 4 simulator on each policy, checks every
ledger and reconciles its costs, and writes all tables in one swap. The uniform target must
reproduce the daily ledger of Phase 5 (D138).
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.config import BacktestConfig, CostConfig, DataConfig, PolicyConfig, SegmentConfig, SimulationConfig
from dfio.data.errors import MissingInputError
from dfio.data.prepare import write_parquet
from dfio.evaluation.data import BacktestData
from dfio.evaluation.pipeline import load_inputs
from dfio.inventory.costs import CostParams
from dfio.inventory.optimize import settings
from dfio.inventory.policies import COST, DORMANT_ZERO, FILL, SMOOTH, UNIFORM, reorder_policy, scenario_policy, write_off_policy
from dfio.simulation.costing import COMPONENTS, QUANTITIES, cost_components, cost_quantities, daily_costs, reconcile, total_cost
from dfio.simulation.engine import check_ledger, simulate
from dfio.simulation.kpis import aggregate, cycle_frame, in_kpi_window, kpi_window_days
from dfio.simulation.pipeline import daily_frame
from dfio.simulation.targets import SimulationInputs, assemble_inputs

TABLES = ("policy_kpis", "comparisons", "item_costs", "stability")


class RegressionError(RuntimeError):
    """The uniform target does not reproduce the earlier simulation."""


@dataclass
class PolicyReport:
    out_dir: Path
    tables: dict[str, pd.DataFrame]
    p1: bool
    p2_count: int
    p2_total: int
    misspecified_count: int
    regression: dict[str, str] = field(default_factory=dict)
    n_item_days: int = 0
    runtime_s: float = 0.0


@dataclass(frozen=True)
class Comparison:
    """Cost of run ``a`` minus cost of run ``b``, both priced with ``costs``."""

    kind: str  # P1, P2, misspecified, K, policy, write_off, driver
    scenario: str
    a: tuple[str, str]
    b: tuple[str, str]
    costs: CostParams
    write_off: float = 0.0


def comparisons(costs: CostConfig, cfg: PolicyConfig) -> list[Comparison]:
    """Every pre-registered comparison (D135, D137, D141, D142)."""
    m, ref, base = cfg.primary, cfg.reference, costs.base
    u, nv = (m, UNIFORM), (m, COST)
    out = [Comparison("P1", "base", nv, u, base)]
    out += [Comparison("P2", s, (m, scenario_policy(s)), u, c) for s, c in costs.scenarios.items()]
    out += [Comparison("misspecified", s, nv, u, c) for s, c in costs.scenarios.items()]
    for k in sorted({base.order_line, *costs.order_lines}):
        c = dataclasses.replace(base, order_line=k)
        out.append(Comparison("K", f"K={k:.2f}", (m, reorder_policy(k, base.order_line)), nv, c))
    out += [Comparison("policy", "base", (m, p), nv, base) for p in (FILL, SMOOTH)]
    for w in (0.0, *costs.write_off_shares):
        names = [DORMANT_ZERO, *(write_off_policy(x) for x in costs.write_off_shares)]
        out += [Comparison("write_off", f"write-off {w:.0%}", (m, p), nv, base, w) for p in names]
        out.append(Comparison("write_off", f"write-off {w:.0%}", nv, u, base, w))
    out += [Comparison("driver", "base", (m, p), (ref, p), base) for p in (UNIFORM, COST)]
    out.append(Comparison("driver", "base", (ref, COST), (ref, UNIFORM), base))
    return out


def comparison_table(items: dict[tuple[str, str], pd.DataFrame], comps: list[Comparison], resamples: int, seed: int, confidence: float) -> pd.DataFrame:
    """Point estimate and paired item-bootstrap CI (the resamples of D86) of each cost difference."""
    n = len(next(iter(items.values())))
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=resamples).astype(np.float64)
    q = [(1 - confidence) / 2, (1 + confidence) / 2]
    rows = []
    for c in comps:
        a, b = (total_cost(items[x], c.costs, c.write_off).to_numpy(np.float64) for x in (c.a, c.b))
        lo, hi = np.quantile(weights @ (a - b), q)
        rows.append((c.kind, c.scenario, *c.a, *c.b, c.write_off, a.sum(), b.sum(), (a - b).sum(), lo, hi, (a - b).sum() / b.sum()))
    cols = ["kind", "scenario", "driver_a", "policy_a", "driver_b", "policy_b", "write_off_share", "cost_a", "cost_b", "difference", "ci_low", "ci_high", "relative"]
    return pd.DataFrame(rows, columns=cols)


def slice_labels(cycles: pd.DataFrame, segments: pd.DataFrame, slices: tuple[str, ...], fill_items: set[str]) -> dict[str, np.ndarray]:
    ids, code = cycles["item_id"].cat.categories, cycles["item_id"].cat.codes.to_numpy()
    seg = segments.assign(item_id=segments["item_id"].astype(str)).set_index("item_id")
    out = {"all": np.full(len(cycles), "all")}
    out |= {dim: seg[dim].astype(str).reindex(ids).to_numpy()[code] for dim in slices}
    dormant = cycles["dormant"].to_numpy()
    out["dormant"] = np.where(dormant, "dormant", "not_dormant")
    out["dormant_outcome"] = np.where(~dormant, "not_dormant", np.where(cycles["window_demand"] > 0, "restart", "no_sale"))
    out["fill_rate_group"] = np.where(np.isin(ids, list(fill_items))[code], "targeted", "other")
    return out


def policy_kpis(cycles: pd.DataFrame, labels: dict[str, np.ndarray], n_days: int, costs: CostConfig) -> pd.DataFrame:
    """KPIs and base costs per slice of the KPI cycles (which carry the cost quantities)."""
    parts = []
    for dim, label in labels.items():
        c = cycles.assign(slice_value=label)
        t = aggregate(c, ["slice_value"], n_days).set_index("slice_value")
        t = t.join(c.groupby("slice_value")[list(QUANTITIES)].sum())
        for name, value in cost_components(t, costs.base).items():
            if name != "write_off":
                t[name] = value
        t["total"] = total_cost(t, costs.base)
        for w in costs.write_off_shares:
            t[f"write_off_{w:.0%}".rstrip("%")] = cost_components(t, costs.base, w)["write_off"]
        parts.append(t.reset_index().assign(slice_dim=dim))
    return pd.concat(parts, ignore_index=True)


def stability(cycles: pd.DataFrame) -> dict[str, float]:
    """S volatility and the share of reviews whose position is above S (D108)."""
    c = cycles.sort_values(["item_id", "review"])
    change = c.groupby("item_id", observed=True)["target"].diff().abs().sum()
    return {"volatility": change / c["target"].sum(), "share_position_above_target": float((c["position_before"] > c["target"]).mean())}


def load_targets(cfg: PolicyConfig, costs: CostConfig, sim: SimulationConfig) -> pd.DataFrame:
    path = Path(cfg.policy_dir) / "targets.parquet"
    if not path.is_file():
        raise MissingInputError(f"{path} not found. Run `python -m dfio optimize` first.")
    saved = json.loads((path.parent / "settings.json").read_text(encoding="utf-8"))
    if saved != settings(costs, cfg, sim):
        raise ValueError(f"the targets in {path.parent} were written with other settings; run `python -m dfio optimize` again")
    return pd.read_parquet(path)


def policy_grids(targets: pd.DataFrame, items: pd.Index, dates: pd.DatetimeIndex, names: list[str]):
    """(entered, dormant, policy -> (1, n, V) target, policy -> reorder or None) of one driver."""
    shape = (len(items), len(dates))
    entered, dormant, s, r = None, None, {}, {}
    for name in names:
        t = targets[targets["policy"] == name]
        i, j = items.get_indexer(t["item_id"].astype(str)), dates.get_indexer(pd.DatetimeIndex(t["review"]))
        if (i < 0).any() or (j < 0).any():
            raise ValueError("the saved targets do not match the data")
        present, dorm = np.zeros(shape, bool), np.zeros(shape, bool)
        present[i, j], dorm[i, j] = True, t["dormant_at_review"]
        if entered is None:
            entered, dormant = present, dorm
        elif (present != entered).any() or (dorm != dormant).any():
            raise ValueError("the policies do not cover the same items and reviews")
        s[name], r[name] = np.zeros((1, *shape), np.int32), None
        s[name][0, i, j] = t["target"]
        if t["has_reorder"].iloc[0]:
            r[name] = np.full((1, *shape), -1, np.int32)
            r[name][0, i, j] = t["reorder"]
    return entered, dormant, s, r


def check_regression(daily: pd.DataFrame, path: Path) -> str:
    """Compare the daily ledger with the one of the earlier phase, cell by cell."""
    if not path.is_file():
        return "skipped (no earlier simulation)"
    old = pd.read_parquet(path)
    if len(old) != len(daily) or list(old.columns) != list(daily.columns):
        raise RegressionError(f"{path}: {len(old)} rows against {len(daily)}, or other columns")
    for col in old.columns:
        a, b = (x[col].astype(str) if col == "item_id" else x[col] for x in (old, daily))
        bad = int((a.to_numpy() != b.to_numpy()).sum())
        if bad:
            raise RegressionError(f"{path}: {bad} cells of {col!r} differ")
    return f"identical ({len(old):,} item-days)"


def run_policies(
    data: BacktestData, segments: pd.DataFrame, sim: SimulationConfig, costs: CostConfig, cfg: PolicyConfig, log=print, regression: bool = True
) -> PolicyReport:
    t0 = time.perf_counter()
    targets = load_targets(cfg, costs, sim)
    taus = pd.read_parquet(Path(cfg.policy_dir) / "taus.parquet")
    fill = pd.read_parquet(Path(cfg.policy_dir) / "fill_items.parquet")
    fill_items = set(fill.loc[fill["fill_rate_target"], "item_id"].astype(str))
    dates = data.dates[[r - 1 for r in sim.reviews]]
    out = Path(cfg.simulation_dir)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)

    kpis, item_costs, stab, items, regressions, checked = [], [], [], {}, {}, 0
    for driver in (cfg.primary, cfg.reference):
        names = taus.loc[taus["driver"] == driver, "policy"].tolist()
        entered, dormant, s, reorder = policy_grids(targets[targets["driver"] == driver], pd.Index(data.items.astype(str)), dates, names)
        keep = entered.any(axis=1)
        for name in names:
            tau = float(taus.loc[(taus["driver"] == driver) & (taus["policy"] == name), "tau"].iloc[0])
            inputs: SimulationInputs = assemble_inputs(data, sim, entered, dormant, {name: s[name]}, (tau,))
            r = None if reorder[name] is None else reorder[name][:, keep]
            led = simulate(inputs.demand, inputs.targets[name], inputs.entry, sim.review_period, sim.lead_time, r)
            check_ledger(led)
            checked += led.on_hand.size
            cycles = cycle_frame(led, inputs, sim.warmup_weeks, sim.warmup_sensitivity_weeks)
            q = cost_quantities(led, inputs, costs.write_off_days)
            if not np.allclose(q["on_hand_value_days"], cycles["on_hand_value_days"]):
                raise ValueError("cost quantities and cycles are not aligned")
            cycles = cycles.join(q.drop(columns="on_hand_value_days"))
            main = cycles[cycles["in_kpi"]].reset_index(drop=True)
            in_kpi = in_kpi_window(led, sim.warmup_weeks)
            for w in (0.0, *costs.write_off_shares):
                parts = cost_components(main[list(QUANTITIES)].sum(), costs.base, w)
                reconcile(daily_costs(led, inputs, costs.base, costs.write_off_days, w, in_kpi), parts, f"{driver} {name}")
            days = kpi_window_days(cycles, "in_kpi", sim.review_period)
            table = policy_kpis(main, slice_labels(main, segments, sim.slices, fill_items), days, costs)
            kpis.append(table.assign(driver=driver, policy=name))
            per_item = main.groupby("item_id", observed=False)[["demand", "served", "lost", "ordered", *QUANTITIES]].sum()
            items[(driver, name)] = per_item
            item_costs.append(per_item.reset_index().assign(driver=driver, policy=name))
            stab.append({"driver": driver, "policy": name, "tau": tau, **stability(main)})
            daily = daily_frame(led, inputs, 0)
            if name == UNIFORM and regression:
                regressions[driver] = check_regression(daily, Path(cfg.regression_dir) / "daily" / f"driver={driver}.parquet")
            if name in (UNIFORM, COST):
                write_parquet(daily, tmp / "daily" / f"driver={driver}_policy={name}.parquet")
        log(f"  {driver}: {len(names)} policies simulated, checked and reconciled")

    comps = comparison_table(items, comparisons(costs, cfg), sim.bootstrap_resamples, sim.bootstrap_seed, sim.bootstrap_confidence)
    tables = {
        "policy_kpis": pd.concat(kpis, ignore_index=True).drop(columns="n_items_no_demand"),
        "comparisons": comps,
        "item_costs": pd.concat(item_costs, ignore_index=True),
        "stability": pd.DataFrame(stab),
    }
    for name, df in tables.items():
        write_parquet(df, tmp / f"{name}.parquet")
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    p1 = comps[comps["kind"] == "P1"].iloc[0]
    p2, miss = comps[comps["kind"] == "P2"], comps[comps["kind"] == "misspecified"]
    return PolicyReport(
        out, tables, bool(p1["ci_high"] < 0), int((p2["difference"] < 0).sum()), len(p2), int((miss["difference"] < 0).sum()),
        regressions, checked, time.perf_counter() - t0,
    )  # fmt: skip


def simulate_policies_command(
    data_cfg: DataConfig, seg_cfg: SegmentConfig, bt_cfg: BacktestConfig, sim: SimulationConfig, costs: CostConfig, cfg: PolicyConfig, log=print
) -> PolicyReport:
    t0 = time.perf_counter()
    data, segments = load_inputs(data_cfg, seg_cfg, bt_cfg)
    log(f"simulate: Phase 6 policies, data up to {data.dates[-1].date()} (holdout dropped)")
    report = run_policies(data, segments, sim, costs, cfg, log)
    report.runtime_s = time.perf_counter() - t0
    return report


def format_policy_summary(r: PolicyReport) -> str:
    k = r.tables["policy_kpis"]
    k = k[k["slice_dim"] == "all"].set_index(["driver", "policy"])
    cols = ["fill_rate", "csl", "avg_value", "n_orders", *(c for c in COMPONENTS if c != "write_off"), "total"]
    c = r.tables["comparisons"]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        return "\n".join(
            [
                f"simulate: OK - {len(k)} policies, {r.n_item_days:,} item-days checked and costed -> {r.out_dir} ({r.runtime_s:.0f}s)",
                *(f"  uniform target against the earlier simulation, {d}: {v}" for d, v in r.regression.items()),
                "\nAll costs are hypothetical [H], USD over the KPI window:",
                k[cols].to_string(float_format=lambda x: f"{x:,.4f}" if x < 2 else f"{x:,.0f}"),
                "\nCost of A minus cost of B:",
                c.to_string(index=False, float_format=lambda x: f"{x:,.4f}" if abs(x) < 2 else f"{x:,.0f}"),
                f"\nP1 {'PASS' if r.p1 else 'FAIL'}; P2 {'PASS' if r.p2_count == r.p2_total else 'FAIL'} ({r.p2_count}/{r.p2_total}); "
                f"fixed base target under misspecified costs still cheaper in {r.misspecified_count}/{r.p2_total}",
            ]
        )
