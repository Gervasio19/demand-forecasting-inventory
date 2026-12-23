"""``python -m dfio optimize``: every Phase 6 order-up-to level and reorder point, before any simulation.

The drivers are fitted at every weekly review exactly as in the simulation of Phases 4-5; the window
distributions behind their quantiles are kept, and every policy is computed from them. The saved
quantile levels must come out of the same distributions, otherwise the command fails.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.analysis.intermittency import sbc_weekly
from dfio.analysis.panel import Panel
from dfio.config import BacktestConfig, CostConfig, DataConfig, PolicyConfig, SegmentConfig, SimulationConfig
from dfio.data.prepare import write_parquet
from dfio.evaluation.data import BacktestData
from dfio.evaluation.pipeline import load_inputs
from dfio.forecasting.base import WindowDist
from dfio.inventory.newsvendor import quantile_target
from dfio.inventory.policies import Policy, build_policies
from dfio.inventory.reorder import eoq
from dfio.inventory.window_dist import dist_mean, dist_quantile
from dfio.simulation.targets import fit_reviews, review_spec


@dataclass(frozen=True)
class ReviewPanel:
    """Window distributions of every driver on (all items, V) grids."""

    entered: np.ndarray
    dormant: np.ndarray
    price: np.ndarray  # last price known on the review evening
    dists: dict[str, dict[str, WindowDist]]  # driver -> window name -> (n, V) arrays, block 1
    checked: int  # quantiles recomputed from the parameters and compared


@dataclass
class OptimizeReport:
    out_dir: Path
    policies: dict[str, list[Policy]]
    taus: pd.DataFrame
    coverage: pd.DataFrame
    eoq: pd.DataFrame
    n_fill_items: int
    checked: int
    runtime_s: float = 0.0


def settings(costs: CostConfig, cfg: PolicyConfig, sim: SimulationConfig) -> dict:
    """What the targets depend on; ``simulate`` refuses targets written with other settings."""
    skip = {"policy_dir", "simulation_dir", "regression_dir"}
    policy = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in skip}
    schedule = {k: getattr(sim, k) for k in ("first_review", "last_review", "review_period", "lead_time", "fit_mask")}
    return json.loads(json.dumps({"costs": dataclasses.asdict(costs), "policy": policy, "schedule": schedule}))


def causal_demand_class(data: BacktestData, day: int, seg_cfg: SegmentConfig) -> np.ndarray:
    """Weekly SBC class per item from full Walmart weeks up to 1-based ``day`` only (D131)."""
    if data.dates[0].dayofweek != 5:
        raise ValueError("the data must start on a Saturday, the first day of a Walmart week")
    weeks = 11101 + np.arange(day) // 7  # labels only; weeks are 7-day blocks from the first Saturday
    panel = Panel(data.items, data.dates[:day], weeks, data.sales[:, :day], data.active[:, :day], data.price[:, :day])
    return sbc_weekly(panel, seg_cfg)["demand_class_weekly"].astype(str).to_numpy()


def review_panel(data: BacktestData, sim: SimulationConfig, bt: BacktestConfig, seg: SegmentConfig) -> ReviewPanel:
    fitted = fit_reviews(data, sim, bt, seg, keep_dist=True)
    n, v = len(data.items), len(fitted)
    entered, dormant = np.zeros((n, v), bool), np.zeros((n, v), bool)
    blocks = [(i, b.name) for i, b in enumerate(review_spec(sim, True).blocks) if b.start == 0]
    dists = {
        d: {name: WindowDist(np.zeros((n, v)), np.ones((n, v)), np.zeros((n, v)), np.zeros((n, v), bool)) for _, name in blocks} for d in sim.drivers
    }
    checked = 0
    for r, (origin, rows, dorm, fits) in enumerate(fitted):
        entered[rows, r], dormant[rows, r] = True, dorm
        for d, fit in fits.items():
            for i, name in blocks:
                for field in dataclasses.fields(WindowDist):
                    getattr(dists[d][name], field.name)[rows, r] = getattr(fit.dist, field.name)[:, i]
            first = WindowDist(*(getattr(fit.dist, f.name)[:, 0] for f in dataclasses.fields(WindowDist)))
            for k, tau in enumerate(sim.all_levels):
                if (quantile_target(first, tau) != fit.target[:, k]).any():
                    raise ValueError(f"{d}@d_{origin}: the window distribution does not reproduce the quantile at {tau}")
                checked += len(rows)
    price = data.price[:, [r - 1 for r in sim.reviews]].astype(np.float64)
    return ReviewPanel(entered, dormant, price, dists, checked)


def tail_coverage(
    data: BacktestData, panel: ReviewPanel, driver: str, segments: pd.DataFrame, sim: SimulationConfig, bt: BacktestConfig, cfg: PolicyConfig
) -> pd.DataFrame:
    """P(y <= q) of the first 7d / 14d window, on the backtest origins and on all weekly reviews (D139)."""
    reviews = np.asarray(sim.reviews)
    cum = np.concatenate([np.zeros((len(data.items), 1), np.int64), np.cumsum(data.sales[:, : sim.last_day], axis=1, dtype=np.int64)], axis=1)
    abc = segments.assign(item_id=segments["item_id"].astype(str)).set_index("item_id")["abc_class"].astype(str).reindex(data.items.astype(str)).to_numpy()
    groups = {("all", "all"): panel.entered}
    groups |= {("abc_class", c): panel.entered & (abc == c)[:, None] for c in sorted(set(abc))}
    groups |= {("dormant", "not_dormant"): panel.entered & ~panel.dormant, ("dormant", "dormant"): panel.dormant}
    samples = {
        "backtest_origins": np.isin(reviews, np.arange(bt.first_origin, bt.last_origin + 1, bt.step_days)),
        "weekly_reviews": np.ones(len(reviews), bool),
    }
    rows = []
    for length in (sim.review_period, sim.protection):
        actual = cum[:, reviews + length] - cum[:, reviews]
        for tau in cfg.coverage_levels:
            covered = actual <= dist_quantile(panel.dists[driver][f"{length}d"], tau)
            for sample, cols in samples.items():
                for (dim, value), mask in groups.items():
                    m = mask & cols[None, :]
                    if not m.any():
                        continue
                    share = float(covered[m].mean())
                    ratio = (1 - share) / (1 - tau)
                    rows.append((driver, sample, f"{length}d", tau, dim, value, int(m.sum()), share, ratio,
                                 bool(tau in cfg.coverage_flagged and ratio > cfg.max_exceedance_ratio)))  # fmt: skip
    return pd.DataFrame(
        rows, columns=["driver", "sample", "window", "tau", "slice_dim", "slice_value", "n", "coverage", "exceedance_ratio", "materially_below"]
    )


def policy_frame(driver: str, policies: list[Policy], panel: ReviewPanel, items: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per (driver, policy, item, review) from entry on; ``reorder`` = S - 1 for order-up-to policies."""
    keep = panel.entered.ravel()
    n, v = panel.entered.shape
    parts = [
        pd.DataFrame(
            {
                "driver": driver,
                "policy": p.name,
                "item_id": np.repeat(items, v)[keep],
                "review": np.tile(dates.to_numpy(), n)[keep],
                "target": p.target.ravel()[keep].astype(np.int32),
                "reorder": (p.target - 1 if p.reorder is None else p.reorder).ravel()[keep].astype(np.int32),
                "has_reorder": p.reorder is not None,
                "dormant_at_review": panel.dormant.ravel()[keep],
            }
        )
        for p in policies
    ]
    return pd.concat(parts, ignore_index=True)


def eoq_table(panel: ReviewPanel, driver: str, items: np.ndarray, costs: CostConfig, sim: SimulationConfig) -> pd.DataFrame:
    """EOQ per item from the mean forecast and mean price over its reviews (reference only, D130)."""
    dist = panel.dists[driver][f"{sim.protection}d"]
    count = panel.entered.sum(axis=1)
    keep = count > 0
    demand = np.where(panel.entered, dist_mean(dist), 0).sum(axis=1)[keep] / count[keep] * 365 / sim.protection
    price = np.where(panel.entered, panel.price, 0).sum(axis=1)[keep] / count[keep]
    lot, days = eoq(demand, price, costs.base)
    return pd.DataFrame({"item_id": items[keep], "annual_demand": demand, "price": price, "eoq_units": lot, "eoq_days": days})


def run_optimize(
    data: BacktestData, segments: pd.DataFrame, sim: SimulationConfig, bt: BacktestConfig, seg: SegmentConfig, costs: CostConfig, cfg: PolicyConfig, log=print
) -> OptimizeReport:
    t0 = time.perf_counter()
    sim = dataclasses.replace(sim, drivers=(cfg.primary, cfg.reference), reference=cfg.reference)
    log(f"  fitting {', '.join(sim.drivers)} at {len(sim.reviews)} weekly reviews ({sim.n_jobs} workers) ...")
    panel = review_panel(data, sim, bt, seg)
    fill_items = causal_demand_class(data, sim.first_review, seg) == cfg.fill_class
    items = data.items.to_numpy().astype(str)
    dates = data.dates[[r - 1 for r in sim.reviews]]
    window = f"{sim.protection}d"
    policies = {
        d: build_policies(
            panel.dists[d][window], panel.entered, panel.dormant, fill_items, panel.price, costs, cfg, sim.review_period, sim.protection, d == cfg.primary
        )
        for d in sim.drivers
    }
    taus = pd.DataFrame([(d, p.name, p.tau, p.tau_dormant) for d, ps in policies.items() for p in ps], columns=["driver", "policy", "tau", "tau_dormant"])
    coverage = pd.concat([tail_coverage(data, panel, d, segments, sim, bt, cfg) for d in sim.drivers], ignore_index=True)
    lots = eoq_table(panel, cfg.primary, items, costs, sim)

    out = Path(cfg.policy_dir)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    frame = pd.concat([policy_frame(d, ps, panel, items, dates) for d, ps in policies.items()], ignore_index=True)
    write_parquet(frame.astype({"driver": "category", "policy": "category", "item_id": "category"}), tmp / "targets.parquet")
    write_parquet(taus, tmp / "taus.parquet")
    write_parquet(coverage, tmp / "coverage.parquet")
    write_parquet(lots, tmp / "eoq.parquet")
    write_parquet(pd.DataFrame({"item_id": items, "fill_rate_target": fill_items}), tmp / "fill_items.parquet")
    (tmp / "settings.json").write_text(json.dumps(settings(costs, cfg, sim), indent=1), encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    return OptimizeReport(out, policies, taus, coverage, lots, int((fill_items & panel.entered.any(axis=1)).sum()), panel.checked, time.perf_counter() - t0)


def optimize_command(
    data_cfg: DataConfig, seg_cfg: SegmentConfig, bt_cfg: BacktestConfig, sim: SimulationConfig, costs: CostConfig, cfg: PolicyConfig, log=print
) -> OptimizeReport:
    t0 = time.perf_counter()
    data, segments = load_inputs(data_cfg, seg_cfg, bt_cfg)
    log(f"optimize: {len(data.items)} items, data up to {data.dates[-1].date()} (holdout dropped)")
    report = run_optimize(data, segments, sim, bt_cfg, seg_cfg, costs, cfg, log)
    report.runtime_s = time.perf_counter() - t0
    return report


def format_optimize_summary(r: OptimizeReport) -> str:
    c = r.coverage[(r.coverage["slice_dim"] == "all") | (r.coverage["slice_dim"] == "dormant")]
    lines = [
        f"optimize: OK - {sum(len(p) for p in r.policies.values())} policies -> {r.out_dir} ({r.runtime_s:.0f}s)",
        f"  {r.checked:,} saved quantiles reproduced from the window distributions; {r.n_fill_items} items get the fill-rate target",
        r.taus.to_string(index=False, float_format=lambda x: f"{x:.5f}"),
        "\nTail coverage P(y <= q):",
        c.drop(columns="slice_dim").to_string(index=False, float_format=lambda x: f"{x:.4f}"),
    ]
    return "\n".join(lines)
