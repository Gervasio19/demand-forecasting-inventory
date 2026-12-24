"""``python -m dfio allocate``: six ways of splitting a stock budget, simulated and costed (D193-D205).

Order of work: forecast, compare the windows with Phases 5-7, simulate the policy without a budget and
compare it with Phase 7, set the budgets from it, and only then run the methods. Any failed check raises
before a result is written; the output directory is swapped in at the end.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import multiprocessing as mp
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.config import AllocationConfig, BacktestConfig, CostConfig, DataConfig, PolicyConfig, SegmentConfig, SimulationConfig, StressConfig
from dfio.data.errors import MissingInputError
from dfio.data.prepare import write_parquet
from dfio.evaluation.backtest import qcol
from dfio.evaluation.data import BacktestData
from dfio.evaluation.known import KnownAhead, load_known_inputs
from dfio.evaluation.label_check import causal_abc
from dfio.inventory.allocation import ABC, CYC, GREEDY, UNI, build_steps, buying_order
from dfio.inventory.costs import critical_ratio
from dfio.inventory.optimize import causal_demand_class
from dfio.inventory.window_dist import dist_mean, dist_quantile
from dfio.simulation.allocation_loop import TRACE, OrderBook, Store, Task, TaskResult, run_task, start_worker, work
from dfio.simulation.leadtime import delivery_leads
from dfio.simulation.policy_pipeline import RegressionError
from dfio.simulation.stress import AWARE, RANDOM, Group, coverage_table, item_frame, summary_table
from dfio.simulation.stress_forecast import ScenarioPanel, fit_scenario
from dfio.simulation.stress_stats import QUANTITIES, Q, TwoWayBootstrap
from dfio.simulation.targets import assemble_inputs

UNLIMITED = "none"
TABLES = ("criteria", "comparisons", "summary", "runs", "budget", "trace", "coverage")
SLICES = ("cat_id", "abc_class", "demand_class_weekly")  # both classes are causal here
MAX_RUNTIME_S = 7200


@dataclass(frozen=True)
class WindowedStress(StressConfig):
    """Phase 7 settings with more demand windows than lead times, for the forecaster only."""

    def __post_init__(self) -> None:
        pass


@dataclass(frozen=True)
class References:
    """Saved results that the new run must reproduce (D203)."""

    phase7: Path  # targets, coverage and item quantities of the aware NV
    phase6_coverage: Path
    backtest: Path | None  # Phase 5 window quantiles; None only in tests without a saved backtest


@dataclass
class AllocationReport:
    out_dir: Path
    tables: dict[str, pd.DataFrame]
    regression: list[str]
    full_budget: float
    n_simulations: int
    n_item_days: int
    clipped_share: float
    seconds: dict[str, float]


def label_of(level: float) -> str:
    return f"{round(100 * level):d}"


# ---------------------------------------------------------------------- regression (D203)


def _require_equal(mine: np.ndarray, saved: np.ndarray, what: str) -> None:
    if mine.shape != saved.shape or not np.array_equal(mine, saved):
        bad = int((mine != saved).sum()) if mine.shape == saved.shape else "shape"
        raise RegressionError(f"{what} differs from the saved result ({bad})")


def _read(path: Path, **kw) -> pd.DataFrame:
    if not Path(path).exists():
        raise MissingInputError(f"{path} not found; run the earlier phase first")
    return pd.read_parquet(path, **kw)


def check_windows(
    panel: ScenarioPanel, windows: tuple[int, ...], coverage: pd.DataFrame, top: np.ndarray, data: BacktestData, sim: SimulationConfig,
    bt: BacktestConfig, driver: str, refs: References,
) -> list[str]:  # fmt: skip
    """14 / 17 / 21 days against Phase 7, 7 days against Phases 5 and 6."""
    done = []
    dates = data.dates[[r - 1 for r in sim.reviews]]
    t = _read(refs.phase7 / "targets.parquet", filters=[("scenario", "==", "base"), ("planner", "==", AWARE)])
    i, r = data.items.astype(str).get_indexer(t["item_id"].astype(str)), dates.get_indexer(t["review"])
    entered, dormant, target = np.zeros_like(panel.entered), np.zeros_like(panel.entered), np.zeros_like(top)
    entered[i, r], dormant[i, r], target[i, r] = True, t["dormant_at_review"], t["target_NV"]
    _require_equal(panel.entered, entered, "entry")
    _require_equal(panel.dormant, dormant, "dormant state")
    _require_equal(top, target, "S of the aware NV")
    done.append(f"S of the aware NV identical to Phase 7 ({len(t):,} item-reviews)")

    keys = ["window", "tau", "slice_dim", "slice_value"]
    old7 = _read(refs.phase7 / "coverage.parquet")
    old7 = old7[old7["scenario"] == "base"]
    old6 = _read(refs.phase6_coverage)
    old6 = old6[(old6["driver"] == driver) & (old6["sample"] == "weekly_reviews")]
    for old, name, wanted in ((old7, "Phase 7", {f"{w}d" for w in windows} & set(old7["window"])), (old6, "Phase 6", {"7d", "14d"})):
        old = old[old["window"].isin(wanted)]
        both = old.merge(coverage, on=keys, suffixes=("_old", ""), how="left")
        _require_equal(both["coverage"].to_numpy(), both["coverage_old"].to_numpy(), f"coverage of {sorted(wanted)} in {name}")
        done.append(f"coverage of {', '.join(sorted(wanted, key=lambda w: int(w[:-1])))} identical to {name} ({len(both)} cells)")

    if refs.backtest is None:
        done.append("7-day quantiles of Phase 5: no saved backtest given, not compared")
        return done
    cells, weekly = 0, panel.dists[windows.index(7)]
    for origin in (o for o in range(bt.first_origin, bt.last_origin + 1, bt.step_days) if o in sim.reviews):
        path = refs.backtest / "forecasts_window" / f"model={driver}" / f"origin={data.dates[origin - 1].date()}.parquet"
        f = _read(path)
        f = f[(f["fit_mask"].astype(str) == "base") & (f["window"].astype(str) == "7d") & (f["block"] == 1)]
        rows, col = data.items.astype(str).get_indexer(f["item_id"].astype(str)), list(sim.reviews).index(origin)
        for tau in bt.quantiles:
            _require_equal(dist_quantile(weekly, tau)[rows, col], f[qcol(tau)].to_numpy(np.float64), f"7-day quantile {tau} at d_{origin}")
            cells += len(rows)
    done.append(f"7-day quantiles identical to the Phase 5 backtest ({cells:,} values)")
    return done


def check_unconstrained(result: np.ndarray, items: np.ndarray, seeds: tuple[int, ...], refs: References) -> str:
    """Item quantities of UNI without a budget against the aware NV of Phase 7, all seeds."""
    t = _read(refs.phase7 / "items" / f"design={RANDOM}_scenario=base_planner={AWARE}.parquet", filters=[("policy", "==", "NV")])
    t = t.sort_values("seed", kind="stable")
    if len(t) != len(seeds) * len(items) or (t["item_id"].astype(str).to_numpy().reshape(len(seeds), -1) != items[None]).any():
        raise RegressionError("Phase 7 covers other items or seeds")
    for q in QUANTITIES:
        _require_equal(result[..., Q[q]], t[q].to_numpy(np.float64).reshape(len(seeds), -1), f"{q} per item and seed of the unconstrained policy")
    return f"unconstrained UNI = aware NV of Phase 7: {len(QUANTITIES)} quantities identical ({len(items):,} items x {len(seeds)} seeds)"


# ---------------------------------------------------------------------- tables


def comparison_tables(groups: dict[str, Group], names: dict[str, tuple[str, ...]], costs: CostConfig, cfg: AllocationConfig, stress: StressConfig):
    """(every method minus UNI and greedy minus CYC, A1 with the practical rule)."""
    boot, rows = None, []
    for label, g in groups.items():
        boot = boot or TwoWayBootstrap(len(g.items), len(g.seeds), stress.resamples, stress.seed, stress.confidence)
        pairs = [(m, UNI) for m in names[label] if m != UNI] + ([(GREEDY, CYC)] if {GREEDY, CYC} <= set(names[label]) else [])
        for w in stress.write_off_shares:
            c = g.cost(costs, w)
            for a, b in pairs:
                ca, cb = c[:, names[label].index(a)], c[:, names[label].index(b)]
                d, lo, hi = boot.interval((ca - cb).T)
                base = float(cb.sum(axis=1).mean())
                rows.append({"budget": label, "policy_a": a, "policy_b": b, "write_off_share": w, "cost_a": float(ca.sum(axis=1).mean()), "cost_b": base,
                             "difference": d, "ci_low": lo, "ci_high": hi, "relative": d / base, "relative_low": lo / base, "relative_high": hi / base,
                             "seeds_below_zero": int(((ca - cb).sum(axis=1) < 0).sum()), "n_seeds": len(g.seeds)})  # fmt: skip
    comparisons = pd.DataFrame(rows)
    a, b = cfg.criterion_policies
    c = comparisons[(comparisons["policy_a"] == a) & (comparisons["policy_b"] == b) & (comparisons["write_off_share"] == 0) & (comparisons["budget"] != UNLIMITED)]
    criteria = c[["budget", "policy_a", "policy_b", "difference", "ci_low", "ci_high", "relative", "relative_low", "relative_high"]].copy()
    criteria.insert(0, "criterion", cfg.criterion)
    criteria["passed"] = criteria["ci_high"] < 0
    criteria["worth_it_in_practice"] = criteria["relative"] <= -cfg.practical_threshold
    return comparisons, criteria.reset_index(drop=True)


def trace_frame(traces: dict[tuple[str, str], np.ndarray], budgets: dict[str, float], reviews: pd.DatetimeIndex, seeds: tuple[int, ...]) -> pd.DataFrame:
    parts = []
    for (label, method), x in traces.items():
        s, v, _ = x.shape
        part = {"budget": label, "policy": method, "seed": np.repeat(seeds, v), "review": np.tile(reviews, s), "budget_usd": budgets[label]}
        parts.append(pd.DataFrame(part | {name: x[..., i].ravel() for i, name in enumerate(TRACE)}))
    out = pd.concat(parts, ignore_index=True)
    return out.astype({"over": bool, "n_zero": np.int32, "n_watched": np.int32})


def budget_table(trace: pd.DataFrame, first_kpi_review: pd.Timestamp, min_fill: float) -> pd.DataFrame:
    """Budget use, shadow price and empty items per method, over the reviews that govern KPI weeks."""
    t = trace[trace["review"] >= first_kpi_review]
    unused = (t["budget_usd"] - t["used"]).where(~t["over"])
    lowered = (t["floor"] < min_fill).where(t["floor"].notna())
    g = t.assign(unused=unused, floor_lowered=lowered.astype(float), over=t["over"].astype(float)).groupby(["budget", "policy"], sort=False)
    out = g.agg(
        budget_usd=("budget_usd", "first"), used_mean=("used", "mean"), used_max=("used", "max"), unused_mean=("unused", "mean"), unused_max=("unused", "max"),
        over_share=("over", "mean"), shadow_price=("shadow_price", "mean"), shadow_price_min=("shadow_price", "min"), shadow_price_max=("shadow_price", "max"),
        implied_tau=("implied_tau", "mean"), implied_tau_min=("implied_tau", "min"), stuck_value=("stuck_value", "mean"), n_zero=("n_zero", "mean"), n_zero_max=("n_zero", "max"), n_watched=("n_watched", "mean"),
        floor_mean=("floor", "mean"), floor_min=("floor", "min"), floor_lowered_share=("floor_lowered", "mean"),
    )  # fmt: skip
    out.insert(2, "used_share", out["used_mean"] / out["budget_usd"])
    return out.reset_index()


# ---------------------------------------------------------------------- run


def _tasks(method: str, budgets: list[tuple[str, float]], seeds: tuple[int, ...], leads: np.ndarray, per_task: int = 5) -> list[Task]:
    """Two budgets at a time keep the ledgers of one call small."""
    out = []
    for k in range(0, len(budgets), 2):
        for i in range(0, len(seeds), per_task):
            out.append(Task(method, tuple(budgets[k : k + 2]), seeds[i : i + per_task], leads[i : i + per_task]))
    return out


def run_allocation(
    data: BacktestData, known: KnownAhead, segments: pd.DataFrame, sim: SimulationConfig, bt: BacktestConfig, seg: SegmentConfig, costs: CostConfig,
    policy: PolicyConfig, stress: StressConfig, cfg: AllocationConfig, refs: References, log=print,
) -> AllocationReport:  # fmt: skip
    if data.n_days >= bt.holdout_start:
        raise ValueError("the sales panel reaches into the holdout")
    if cfg.long_windows != stress.windows or cfg.short_windows != stress.lead_days:
        raise ValueError("the windows must be R + L and L of the lead times of the stress test")
    start = clock = time.perf_counter()
    seconds: dict[str, float] = {}

    def lap(what: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        seconds[what] = seconds.get(what, 0.0) + now - clock
        clock = now

    out = Path(cfg.output_dir)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    reviews = list(sim.reviews)
    v = len(reviews)
    fields = {f.name: getattr(stress, f.name) for f in dataclasses.fields(StressConfig)}
    windowed = WindowedStress(**fields | {"windows": cfg.windows, "n_jobs": cfg.n_jobs})
    log(f"  forecasting {v} reviews, windows {cfg.windows}, frozen models ({cfg.n_jobs} workers) ...")
    panel = fit_scenario(data, known, stress.base_scenario, sim, windowed, bt, seg)
    lap("forecasts")

    base = costs.base
    tau = critical_ratio(base, sim.review_period, policy.tau_clip)
    underage, overage = base.underage / base.unit_cost, base.overage(sim.review_period) / base.unit_cost
    keep = panel.entered.any(axis=1)
    at = lambda w, r: type(panel.dists[0])(*(getattr(panel.dists[cfg.windows.index(w)], f.name)[keep, r] for f in dataclasses.fields(panel.dists[0])))  # noqa: E731
    klass = pd.Series(causal_abc(data, cfg.abc_until, seg)[keep]).map({"A": 0, "B": 1, "C": 2}).to_numpy()
    steps, orders = [], {m: [] for m in cfg.methods}
    for r in range(v):
        s = build_steps([at(w, r) for w in cfg.long_windows], [at(w, r) for w in cfg.short_windows], stress.lead_probs, tau, panel.entered[keep, r])
        steps.append(s)
        for m in cfg.methods:
            orders[m].append(buying_order(m, s, underage, overage, klass if m == ABC else None))
    clipped = sum(s.n_clipped for s in steps) / max(1, sum(len(s.loss) for s in steps))
    OrderBook.write(tmp / "_orders", steps, orders)
    top = np.zeros(panel.entered.shape, np.int64)
    top[keep] = np.stack([s.top for s in steps], axis=1)
    del steps, orders
    lap("buying orders")

    abc = segments.assign(item_id=segments["item_id"].astype(str)).set_index("item_id")["abc_class"].astype(str).reindex(data.items.astype(str)).to_numpy()
    coverage = coverage_table({stress.base_scenario: panel}, abc, sim, windowed)
    regression = check_windows(panel, cfg.windows, coverage, top, data, sim, bt, stress.driver, refs)
    for line in regression:
        log(f"  regression: {line}")
    lap("regression")

    inputs = assemble_inputs(data, sim, panel.entered, panel.dormant, {}, ())
    entered = panel.entered[keep]
    price = np.where(entered, inputs.review_price.astype(np.float64), 0.0)
    if not np.isfinite(price).all() or (price[entered] <= 0).any():
        raise ValueError("an item without a known price would be free of budget")
    weekly = dist_mean(panel.dists[cfg.windows.index(sim.review_period)])[keep]
    watched = entered & ~panel.dormant[keep] & (weekly >= cfg.zero_stock_min_demand)
    category = np.unique(data.cat_ids[keep].astype(str), return_inverse=True)[1]
    store = Store(inputs, price * base.unit_cost, watched, category, cfg.min_fill, costs, sim.review_period, sim.lead_time, sim.warmup_weeks,
                  max(stress.write_off_shares), tmp / "_orders")  # fmt: skip
    seeds = tuple(range(stress.n_seeds))
    leads = delivery_leads(stress, v)
    first_kpi = next(r for r in range(v) if r * sim.review_period + sim.lead_time >= 7 * sim.warmup_weeks)

    done: dict[tuple[str, str], list] = {}

    def run(pool, tasks: list[Task]) -> None:
        run_one = partial(run_task, store, OrderBook(store.orders, cfg.methods, mapped=False)) if pool is None else None
        results: list[TaskResult] = list(map(run_one, tasks) if pool is None else pool.map(work, tasks))
        for res in results:
            for k, name in enumerate(res.labels):
                for j, one in enumerate(res.seeds):
                    done.setdefault((name, res.method), []).append((one.seed, one.item[k], one.dormant[k], one.week[k], res.trace[j, k], one.item_days // len(res.labels)))

    executor = contextlib.nullcontext()
    if cfg.n_jobs > 1:
        executor = ProcessPoolExecutor(cfg.n_jobs, mp_context=mp.get_context("spawn"), initializer=start_worker, initargs=(store, cfg.methods))
    with executor as pool:
        first = time.perf_counter()
        run(pool, _tasks(UNI, [(UNLIMITED, np.inf)], seeds, leads))
        mine = np.stack([x[1] for x in sorted(done[UNLIMITED, UNI], key=lambda x: x[0])])
        regression.append(check_unconstrained(mine, inputs.items, seeds, refs))
        log(f"  regression: {regression[-1]}")
        full = float(np.mean([x[4][first_kpi:, TRACE.index("used")].mean() for x in done[UNLIMITED, UNI]]))
        budgets = {label_of(b): b * full for b in cfg.budget_levels} | {UNLIMITED: np.inf}
        log(f"  average stock on hand + on order of the unconstrained policy: ${full:,.0f} at cost [H]")
        tasks = [t for m in cfg.unconstrained if m != UNI for t in _tasks(m, [(UNLIMITED, np.inf)], seeds, leads)]
        tasks += [t for m in cfg.methods for t in _tasks(m, [(k, b) for k, b in budgets.items() if k != UNLIMITED], seeds, leads)]
        per_simulation = (time.perf_counter() - first) / len(seeds)
        remaining = sum(len(t.seeds) * len(t.budgets) for t in tasks)
        projected = time.perf_counter() - start + per_simulation * remaining
        log(f"  {remaining} simulations left, projected total {projected / 60:.0f} min")
        if projected > MAX_RUNTIME_S:
            raise RuntimeError(f"the run would take {projected / 3600:.1f} hours (limit 2, D203)")
        run(pool, tasks)
    lap("simulations")

    labels = pd.DataFrame({"item_id": data.items.astype(str), "cat_id": data.cat_ids.astype(str), "abc_class": causal_abc(data, cfg.abc_until, seg),
                           "demand_class_weekly": causal_demand_class(data, cfg.abc_until, seg)})  # fmt: skip
    groups, names, traces = {}, {}, {}
    for label in (*(k for k in budgets if k != UNLIMITED), UNLIMITED):
        names[label] = cfg.unconstrained if label == UNLIMITED else cfg.methods
        cells = [sorted(done[label, m], key=lambda x: x[0]) for m in names[label]]
        if any(tuple(x[0] for x in c) != seeds for c in cells):
            raise RuntimeError("a seed is missing")
        week = np.stack([[x[3] for x in c] for c in cells], axis=1)
        n_days = int((week[0, 0, :, Q["weeks"]] > 0).sum()) * sim.review_period
        groups[label] = Group(RANDOM, label, AWARE, inputs.items, seeds, np.stack([[x[1] for x in c] for c in cells], axis=1),
                              np.stack([[x[2] for x in c] for c in cells], axis=1), week, n_days, sum(x[5] for c in cells for x in c))  # fmt: skip
        traces |= {(label, m): np.stack([x[4] for x in c]) for m, c in zip(names[label], cells)}
    summaries = [summary_table([g], names[label], labels, SLICES, costs, stress.write_off_shares) for label, g in groups.items()]
    summary, runs = (pd.concat([s[i] for s in summaries], ignore_index=True).drop(columns=["design", "planner"]).rename(columns={"scenario": "budget"}) for i in (0, 1))
    comparisons, criteria = comparison_tables(groups, names, costs, cfg, stress)
    trace = trace_frame(traces, budgets, inputs.review_dates, seeds)
    tables = {"criteria": criteria, "comparisons": comparisons, "summary": summary, "runs": runs, "trace": trace,
              "budget": budget_table(trace, inputs.review_dates[first_kpi], cfg.min_fill), "coverage": coverage.drop(columns="scenario")}  # fmt: skip
    for name in TABLES:
        write_parquet(tables[name], tmp / f"{name}.parquet")
    for label, g in groups.items():
        write_parquet(item_frame(g, names[label]), tmp / "items" / f"budget={label}.parquet")
    settings = {"allocation": dataclasses.asdict(cfg), "costs": dataclasses.asdict(costs), "full_budget": full, "tau_star": tau,
                "clipped_share": clipped, "lead_probs": stress.lead_probs, "lead_days": stress.lead_days}  # fmt: skip
    for k in ("output_dir", "regression_dir", "n_jobs"):
        del settings["allocation"][k]
    (tmp / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    shutil.rmtree(tmp / "_orders")
    if out.exists():
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, out)
    lap("tables")
    n_sims = sum(len(g.seeds) * len(names[k]) for k, g in groups.items())
    return AllocationReport(out, tables, regression, full, n_sims, sum(g.item_days for g in groups.values()), clipped, seconds)




def allocation_command(
    data_cfg: DataConfig, seg_cfg: SegmentConfig, bt_cfg: BacktestConfig, sim: SimulationConfig, costs: CostConfig, policy: PolicyConfig,
    stress: StressConfig, cfg: AllocationConfig, backtest_dir: Path, log=print,
) -> AllocationReport:  # fmt: skip
    t0 = time.perf_counter()
    data, known, segments = load_known_inputs(data_cfg, seg_cfg, bt_cfg, stress.known_until)
    log(f"allocate: {len(data.items)} items, sales up to {data.dates[-1].date()} (holdout sales not read), calendar and prices up to {known.dates[-1].date()}")
    loaded = time.perf_counter() - t0
    refs = References(cfg.regression_dir, Path(policy.policy_dir) / "coverage.parquet", backtest_dir)
    report = run_allocation(data, known, segments, sim, bt_cfg, seg_cfg, costs, policy, stress, cfg, refs, log)
    report.seconds = {"load": loaded, **report.seconds}
    return report


def format_allocation_summary(r: AllocationReport) -> str:
    s = r.tables["summary"]
    s = s[s["slice_dim"] == "all"].set_index(["budget", "policy"])
    b = r.tables["budget"].set_index(["budget", "policy"])
    view = s[["total_0", "total_50", "fill_rate", "csl", "on_hand_cost", "transit_cost"]].join(b[["used_mean", "used_share", "shadow_price", "n_zero", "over_share", "floor_mean"]])
    fmt = lambda x: f"{x:,.4f}" if abs(x) < 20 else f"{x:,.0f}"  # noqa: E731
    c = r.tables["criteria"]
    lines = [
        f"allocate: OK - {r.n_simulations} simulations, {r.n_item_days:,} item-days checked and costed -> {r.out_dir}",
        "  " + ", ".join(f"{k} {x:.0f}s" for k, x in r.seconds.items()) + f"; {r.clipped_share:.2%} of the unit steps had a negative marginal loss, set to 0",
        *(f"  regression: {x}" for x in r.regression),
        f"\nBudgets are shares of ${r.full_budget:,.0f} [H]; USD over the KPI window, mean over seeds:",
        view.to_string(float_format=fmt),
        "\nRegistered criterion:",
        c.to_string(index=False, float_format=fmt),
        f"{c['criterion'].iloc[0]} {'PASS' if c['passed'].all() else 'FAIL'} ({int(c['passed'].sum())}/{len(c)}); "
        f"saving of at least the practical limit at {int(c['worth_it_in_practice'].sum())}/{len(c)} budgets",
    ]
    return "\n".join(lines)
