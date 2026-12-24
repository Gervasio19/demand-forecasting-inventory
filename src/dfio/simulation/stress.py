"""``python -m dfio stress``: the Phase 6 policies under random lead times and demand shocks (D157-D175).

Order of work: forecast the base scenario, reproduce Phase 6 with a constant lead time, and only then
forecast the shocks and simulate the rest. Any failed check raises before a result is written; the
output directory is swapped in at the end.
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
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.config import BacktestConfig, CostConfig, DataConfig, PolicyConfig, SegmentConfig, SimulationConfig, StressConfig
from dfio.data.errors import MissingInputError
from dfio.data.prepare import write_parquet
from dfio.evaluation.data import BacktestData
from dfio.evaluation.known import KnownAhead, load_known_inputs
from dfio.inventory.policies import COST, REORDER, UNIFORM
from dfio.inventory.stress_policies import AWARE, COMBINED, UNAWARE, planner_weights, stress_targets
from dfio.inventory.window_dist import dist_quantile
from dfio.simulation.engine import Ledger, check_ledger, simulate
from dfio.simulation.kpis import in_kpi_window
from dfio.simulation.leadtime import delivery_leads, department_leads
from dfio.simulation.pipeline import daily_frame
from dfio.simulation.policy_pipeline import RegressionError, check_regression, load_targets, policy_grids
from dfio.simulation.stress_forecast import ScenarioPanel, fit_scenario
from dfio.simulation.stress_stats import QUANTITIES, Q, TwoWayBootstrap, check_transit, item_costs, kpis, reconcile_costs, weekly_quantities, worst_seeds
from dfio.simulation.targets import SimulationInputs, assemble_inputs

RANDOM, FIXED, DEPARTMENT = "random", "fixed", "department"
PAIRS = ((COST, UNIFORM), (REORDER, COST), (REORDER, UNIFORM), (COMBINED, REORDER), (COMBINED, COST), (COMBINED, UNIFORM))
LEDGER_FIELDS = ("initial", "receipts", "orders", "served", "lost", "on_hand", "target", "position_before")
TABLES = ("criteria", "comparisons", "aware_unaware", "summary", "runs", "worst", "coverage", "weekly", "scenario_demand")


@dataclass
class StressReport:
    out_dir: Path
    tables: dict[str, pd.DataFrame]
    regression: list[str]
    n_simulations: int
    n_item_days: int
    quantiles_checked: int
    seconds: dict[str, float]

    def passed(self, criterion: str) -> tuple[int, int]:
        c = self.tables["criteria"]
        c = c[c["criterion"] == criterion]
        return int(c["passed"].sum()), len(c)


@dataclass(frozen=True)
class Job:
    """One batch: every policy of one demand scenario and planner, for some seeds."""

    inputs: SimulationInputs
    target: np.ndarray  # (K, n, V)
    reorder: np.ndarray
    seeds: tuple[int, ...]
    leads: np.ndarray  # (len(seeds), V) or (len(seeds), n, V)
    review_period: int
    lead_time: int
    warmup_weeks: int
    costs: CostConfig
    share: float
    name: str


@dataclass(frozen=True)
class SeedResult:
    seed: int
    item: np.ndarray  # (K, n, quantities) over the KPI weeks
    dormant: np.ndarray  # (K, quantities) of the KPI weeks whose review found the item dormant
    week: np.ndarray  # (K, V, quantities) over items in their KPI window
    item_days: int


def run_job(job: Job) -> list[SeedResult]:
    out = []
    for seed, lead in zip(job.seeds, job.leads):
        led = simulate(job.inputs.demand, job.target, job.inputs.entry, job.review_period, job.lead_time, job.reorder, lead)
        out.append(account(led, job, seed))
    return out


def account(led: Ledger, job: Job, seed: int) -> SeedResult:
    """Check one batch of ledgers and reduce it to the quantities that every table needs."""
    check_ledger(led)
    check_transit(led)
    in_kpi = in_kpi_window(led, job.warmup_weeks)
    q = weekly_quantities(led, job.inputs, job.costs.write_off_days) * in_kpi[None, :, :, None]
    item = q.sum(axis=2)
    reconcile_costs(led, job.inputs, item, in_kpi, job.costs, job.share, f"{job.name}, seed {seed}")
    return SeedResult(seed, item, (q * job.inputs.dormant[None, :, :, None]).sum(axis=(1, 2)), q.sum(axis=1), led.on_hand.size)


@dataclass(frozen=True)
class Group:
    """All seeds of one (lead-time design, demand scenario, planner)."""

    design: str
    scenario: str
    planner: str
    items: np.ndarray  # (n,) item ids
    seeds: tuple[int, ...]
    item: np.ndarray  # (S, K, n, quantities)
    dormant: np.ndarray  # (S, K, quantities)
    week: np.ndarray  # (S, K, V, quantities)
    n_days: int
    item_days: int

    def cost(self, costs: CostConfig, share: float) -> np.ndarray:
        """(S, K, n) total cost."""
        return item_costs(self.item, costs.base, share)


# ---------------------------------------------------------------------- regression (D159)


def check_phase6(
    base: ScenarioPanel, s_up: np.ndarray, reorder: np.ndarray, fixed: Ledger, inputs: SimulationInputs, group: Group, names: tuple[str, ...],
    data: BacktestData, sim: SimulationConfig, costs: CostConfig, cfg: PolicyConfig, driver: str,
) -> list[str]:  # fmt: skip
    """Targets, daily ledgers and item costs with constant L must equal Phase 6, cell by cell."""
    old = [UNIFORM, COST, REORDER]
    saved = load_targets(cfg, costs, sim)
    dates = data.dates[[r - 1 for r in sim.reviews]]
    entered, dormant, s6, r6 = policy_grids(saved[saved["driver"] == driver], pd.Index(data.items.astype(str)), dates, old)
    if (entered != base.entered).any() or (dormant != base.dormant).any():
        raise RegressionError("entry or dormant state differs from Phase 6")
    keep = entered.any(axis=1)
    done, cells = [], 0
    for name in old:
        k = names.index(name)
        wanted = s6[name][0] - 1 if r6[name] is None else r6[name][0]
        bad = int((s_up[k] != s6[name][0]).sum() + (reorder[k] != np.where(entered, wanted, -1)).sum())
        if bad:
            raise RegressionError(f"{name}: {bad} targets or reorder points differ from Phase 6")
        cells += int(entered.sum())
        again = simulate(inputs.demand, s6[name][:, keep], inputs.entry, sim.review_period, sim.lead_time, None if r6[name] is None else r6[name][:, keep])
        for f in LEDGER_FIELDS:
            if (getattr(again, f)[0] != getattr(fixed, f)[k]).any():
                raise RegressionError(f"{name}: {f} differs from the Phase 6 policy in the fixed-lead engine")
    done.append(f"targets, reorder points, entry and dormant state identical ({cells:,} policy-item-reviews)")
    for name in (UNIFORM, COST):
        path = Path(cfg.simulation_dir) / "daily" / f"driver={driver}_policy={name}.parquet"
        if not path.is_file():
            raise MissingInputError(f"{path} not found. Run `python -m dfio simulate --policy-config` first.")
        done.append(f"{name} daily ledger {check_regression(daily_frame(fixed, inputs, names.index(name)), path)}")
    table = pd.read_parquet(Path(cfg.simulation_dir) / "item_costs.parquet")
    for name in old:
        t = table[(table["driver"] == driver) & (table["policy"] == name)]
        t = t.set_index(t["item_id"].astype(str)).reindex(inputs.items)
        mine = group.item[0, names.index(name)]
        for col in ("demand", "served", "lost", "order_lines", "on_hand_value_days", "lost_value", "aged_value"):
            exact = col in ("demand", "served", "lost", "order_lines")
            if not np.allclose(mine[:, Q[col]], t[col].to_numpy(np.float64), rtol=0 if exact else 1e-12, atol=0 if exact else 1e-9):
                raise RegressionError(f"{name}: {col} per item differs from Phase 6")
    done.append(f"item costs of {', '.join(old)} identical ({len(inputs.items):,} items)")
    return done


# ---------------------------------------------------------------------- tables


def coverage_table(panels: dict[str, ScenarioPanel], abc: np.ndarray, sim: SimulationConfig, cfg: StressConfig) -> pd.DataFrame:
    """P(demand of the first w days <= quantile), only for windows that end before the holdout (D162)."""
    reviews = np.asarray(sim.reviews)
    rows = []
    for scenario, p in panels.items():
        cum = np.concatenate([np.zeros((len(p.sales), 1), np.int64), np.cumsum(p.sales, axis=1, dtype=np.int64)], axis=1)
        for w, dist in zip(cfg.windows, p.dists):
            usable = reviews + w <= p.sales.shape[1]
            t = reviews[usable]
            actual = cum[:, t + w] - cum[:, t]
            overlap = (t + w >= cfg.shock_first) & (t < cfg.shock_last)
            entered, dormant = p.entered[:, usable], p.dormant[:, usable]
            groups = {("all", "all"): entered}
            groups |= {("abc_class", c): entered & (abc == c)[:, None] for c in sorted(set(abc))}
            groups |= {("dormant", "not_dormant"): entered & ~dormant, ("dormant", "dormant"): entered & dormant}
            groups |= {("shock_window", "overlaps"): entered & overlap, ("shock_window", "other"): entered & ~overlap}
            for tau in cfg.coverage_levels:
                covered = actual <= dist_quantile(dist, tau)[:, usable]
                for (dim, value), m in groups.items():
                    if m.any():
                        share = float(covered[m].mean())
                        rows.append((scenario, f"{w}d", tau, dim, value, int(usable.sum()), int(m.sum()), share, (1 - share) / (1 - tau)))
    return pd.DataFrame(rows, columns=["scenario", "window", "tau", "slice_dim", "slice_value", "n_reviews", "n", "coverage", "exceedance_ratio"])


def summary_table(groups: list[Group], names, segments: pd.DataFrame, slices, costs: CostConfig, shares) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(KPIs averaged over seeds by slice, KPIs of every single simulation)."""
    seg = segments.assign(item_id=segments["item_id"].astype(str)).set_index("item_id")
    rows, runs = [], []
    for g in groups:
        key = {"design": g.design, "scenario": g.scenario, "planner": g.planner}
        labels = {"all": np.full(len(g.items), "all")} | {d: seg[d].astype(str).reindex(g.items).to_numpy() for d in slices}
        n = len(g.seeds)
        for k, name in enumerate(names):
            for dim, label in labels.items():
                for value in sorted(set(label)):
                    total = g.item[:, k][:, label == value].sum(axis=(0, 1))
                    rows.append({**key, "policy": name, "slice_dim": dim, "slice_value": value, "n_items": int((label == value).sum()),
                                 **kpis(total, g.n_days, n, costs.base, shares)})  # fmt: skip
            asleep = g.dormant[:, k].sum(axis=0)
            for value, total in (("dormant", asleep), ("not_dormant", g.item[:, k].sum(axis=(0, 1)) - asleep)):
                rows.append({**key, "policy": name, "slice_dim": "dormant", "slice_value": value, "n_items": len(g.items),
                             **kpis(total, g.n_days, n, costs.base, shares)})  # fmt: skip
            for j, seed in enumerate(g.seeds):
                runs.append({**key, "policy": name, "seed": seed, **kpis(g.item[j, k].sum(axis=0), g.n_days, 1, costs.base, shares)})
    return pd.DataFrame(rows), pd.DataFrame(runs)


def comparison_tables(groups: list[Group], names, costs: CostConfig, cfg: StressConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(policy A minus policy B, aware minus unaware), with two-way intervals."""
    boots: dict[tuple[int, int], TwoWayBootstrap] = {}

    def boot(g: Group) -> TwoWayBootstrap:
        size = (len(g.items), len(g.seeds))
        if size not in boots:
            boots[size] = TwoWayBootstrap(*size, cfg.resamples, cfg.seed, cfg.confidence)
        return boots[size]

    rows, planner_rows = [], []
    by_key = {(g.design, g.scenario, g.planner): g for g in groups}
    for g in groups:
        for w in cfg.write_off_shares:
            c = g.cost(costs, w)
            for a, b in PAIRS:
                if a not in names or b not in names:
                    continue
                ca, cb = c[:, names.index(a)], c[:, names.index(b)]
                d, lo, hi = boot(g).interval((ca - cb).T)
                cost_b = float(cb.sum(axis=1).mean())
                rows.append({"design": g.design, "scenario": g.scenario, "planner": g.planner, "policy_a": a, "policy_b": b, "write_off_share": w,
                             "cost_a": float(ca.sum(axis=1).mean()), "cost_b": cost_b, "difference": d, "ci_low": lo, "ci_high": hi,
                             "relative": d / cost_b, "seeds_below_zero": int(((ca - cb).sum(axis=1) < 0).sum()), "n_seeds": len(g.seeds)})  # fmt: skip
    for (design, scenario, planner), g in by_key.items():
        other = by_key.get((design, scenario, UNAWARE))
        if planner != AWARE or other is None:
            continue
        if g.seeds != other.seeds or (g.items != other.items).any():
            raise ValueError("the planners do not cover the same items and seeds")
        for k, name in enumerate(names):
            a, b = (kpis(x.item[:, k].sum(axis=(0, 1)), x.n_days, len(x.seeds), costs.base, cfg.write_off_shares) for x in (g, other))
            stock = (g.item[:, k] - other.item[:, k])[..., Q["on_hand_value_days"]] * costs.base.unit_cost / g.n_days
            extra, slo, shi = boot(g).interval(stock.T)
            for w in cfg.write_off_shares:
                d, lo, hi = boot(g).interval((g.cost(costs, w)[:, k] - other.cost(costs, w)[:, k]).T)
                planner_rows.append({
                    "scenario": scenario, "policy": name, "write_off_share": w,
                    "on_hand_cost_unaware": b["on_hand_cost"], "extra_on_hand_cost": extra, "extra_on_hand_low": slo, "extra_on_hand_high": shi,
                    "extra_transit_cost": a["transit_cost"] - b["transit_cost"],
                    "fill_rate_unaware": b["fill_rate"], "fill_rate_aware": a["fill_rate"], "csl_unaware": b["csl"], "csl_aware": a["csl"],
                    "cost_unaware": b[f"total_{w * 100:.0f}"], "cost_aware": a[f"total_{w * 100:.0f}"], "difference": d, "ci_low": lo, "ci_high": hi,
                })  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(planner_rows)


def criteria_table(comparisons: pd.DataFrame, cfg: StressConfig) -> pd.DataFrame:
    """R1 and R2 exactly as registered (D165)."""
    c = comparisons[(comparisons["design"] == RANDOM) & (comparisons["planner"] == UNAWARE) & (comparisons["write_off_share"] == 0)]
    rows = []
    for name, (a, b) in cfg.criteria.items():
        for scenario in cfg.scenarios:
            r = c[(c["policy_a"] == a) & (c["policy_b"] == b) & (c["scenario"] == scenario)].iloc[0]
            rows.append({"criterion": name, "scenario": scenario, "policy_a": a, "policy_b": b, "difference": r["difference"],
                         "ci_low": r["ci_low"], "ci_high": r["ci_high"], "passed": bool(r["ci_high"] < 0)})  # fmt: skip
    return pd.DataFrame(rows)


def worst_table(groups: list[Group], names, costs: CostConfig, cfg: StressConfig) -> pd.DataFrame:
    """Mean of the worst seeds: ranked per policy, and on one common set per demand scenario (D167)."""
    common = {}
    for g in groups:
        if g.design == RANDOM and g.planner == UNAWARE:
            common[g.scenario] = worst_seeds(g.cost(costs, 0.0).sum(axis=2).mean(axis=1), cfg.n_worst)
    rows = []
    for g in groups:
        if g.design == FIXED:
            continue
        for k, name in enumerate(names):
            for w in cfg.write_off_shares:
                total = g.cost(costs, w)[:, k].sum(axis=1)
                sets = {"own": worst_seeds(total, cfg.n_worst)}
                if g.design == RANDOM:
                    sets["common"] = common[g.scenario]
                for kind, idx in sets.items():
                    q = kpis(g.item[idx, k].sum(axis=(0, 1)), g.n_days, len(idx), costs.base, cfg.write_off_shares)
                    rows.append({"design": g.design, "scenario": g.scenario, "planner": g.planner, "policy": name, "write_off_share": w, "ranking": kind,
                                 "seeds": ",".join(str(g.seeds[i]) for i in idx), "mean_cost": float(total.mean()), "worst_cost": float(total[idx].mean()),
                                 "worst_fill_rate": q["fill_rate"], "worst_csl": q["csl"]})  # fmt: skip
    return pd.DataFrame(rows)


def weekly_table(groups: list[Group], names, dates: pd.DatetimeIndex, sim: SimulationConfig, costs: CostConfig) -> pd.DataFrame:
    """Store totals per week, averaged over seeds (path of a shock)."""
    v = groups[0].week.shape[2]
    monday = dates[np.arange(v) * sim.review_period + sim.lead_time]
    parts = []
    for g in groups:
        m = g.week.mean(axis=0)
        for k, name in enumerate(names):
            unit = costs.base.unit_cost / sim.review_period
            parts.append(pd.DataFrame({
                "design": g.design, "scenario": g.scenario, "planner": g.planner, "policy": name, "week": monday,
                "demand": m[k, :, Q["demand"]], "lost": m[k, :, Q["lost"]],
                "on_hand_cost": m[k, :, Q["on_hand_value_days"]] * unit, "transit_cost": m[k, :, Q["transit_value_days"]] * unit,
            })[m[k, :, Q["weeks"]] > 0])  # fmt: skip
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------- run


def simulate_group(pool, jobs: int, job: Job, seeds: tuple[int, ...], leads: np.ndarray, design: str, scenario: str, planner: str) -> Group:
    """Run all seeds of one group, split over the pool; results are put back in seed order."""
    chunks = [dataclasses.replace(job, seeds=seeds[i::jobs], leads=leads[i::jobs]) for i in range(min(jobs, len(seeds)))]
    done = [r for part in (map(run_job, chunks) if pool is None else pool.map(run_job, chunks)) for r in part]
    done.sort(key=lambda r: r.seed)
    if [r.seed for r in done] != list(seeds):
        raise RuntimeError("a seed is missing")
    week = np.stack([r.week for r in done])
    n_days = int((week[0, 0, :, Q["weeks"]] > 0).sum()) * job.review_period
    return Group(design, scenario, planner, job.inputs.items, seeds, np.stack([r.item for r in done]), np.stack([r.dormant for r in done]), week, n_days,
                 sum(r.item_days for r in done))  # fmt: skip


def run_stress(
    data: BacktestData, known: KnownAhead, segments: pd.DataFrame, sim: SimulationConfig, bt: BacktestConfig, seg: SegmentConfig, costs: CostConfig,
    policy: PolicyConfig, cfg: StressConfig, log=print,
) -> StressReport:  # fmt: skip
    if data.n_days >= bt.holdout_start:
        raise ValueError("the sales panel reaches into the holdout")
    if sim.lead_time != cfg.lead_days[0] or tuple(sim.review_period + x for x in cfg.lead_days) != cfg.windows:
        raise ValueError("windows must be R + L and the shortest lead time must be the one of Phase 6")
    names, seconds, clock = cfg.policies, {}, time.perf_counter()

    def lap(what: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        seconds[what] = seconds.get(what, 0.0) + now - clock
        clock = now

    reviews = list(sim.reviews)
    v = len(reviews)
    price = data.price[:, [r - 1 for r in reviews]].astype(np.float64)
    out = Path(cfg.output_dir)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)

    def targets(panel: ScenarioPanel, planner: str) -> tuple[np.ndarray, np.ndarray]:
        weights = planner_weights(planner, cfg.lead_probs)
        return stress_targets(names, panel.dists, weights, panel.entered, panel.dormant, price, costs, policy, sim.review_period)

    def make_job(panel: ScenarioPanel, s_up: np.ndarray, reorder: np.ndarray, name: str) -> Job:
        current = dataclasses.replace(data, sales=panel.sales)
        inputs = assemble_inputs(current, sim, panel.entered, panel.dormant, {}, ())
        keep = panel.entered.any(axis=1)
        return Job(inputs, s_up[:, keep], reorder[:, keep], (), np.empty(0), sim.review_period, sim.lead_time, sim.warmup_weeks, costs, max(cfg.write_off_shares), name)

    base_name = cfg.base_scenario
    fixed_lead = np.full((1, v), sim.lead_time)
    log(f"  base scenario: forecasting {v} reviews with frozen models ({cfg.n_jobs} workers) ...")
    panels = {base_name: fit_scenario(data, known, base_name, sim, cfg, bt, seg)}
    lap("forecasts")
    s_up, reorder = targets(panels[base_name], UNAWARE)
    job = make_job(panels[base_name], s_up, reorder, "constant lead time, base")
    group = simulate_group(None, 1, job, (0,), fixed_lead, FIXED, base_name, UNAWARE)
    ledger = simulate(job.inputs.demand, job.target, job.inputs.entry, sim.review_period, sim.lead_time, job.reorder, fixed_lead[0])
    regression = check_phase6(panels[base_name], s_up, reorder, ledger, job.inputs, group, names, data, sim, costs, policy, cfg.driver)
    del ledger
    for line in regression:
        log(f"  regression: {line}")
    lap("regression")
    for name in cfg.scenarios:
        if name != base_name:
            log(f"  {name}: forecasting the reviews after the shock starts ...")
            panels[name] = fit_scenario(data, known, name, sim, cfg, bt, seg, panels[base_name])
    lap("forecasts")

    seeds = tuple(range(cfg.n_seeds))
    leads = delivery_leads(cfg, v)
    frames, groups = [], [group]
    executor = ProcessPoolExecutor(cfg.n_jobs, mp_context=mp.get_context("spawn")) if cfg.n_jobs > 1 else contextlib.nullcontext()
    with executor as pool:
        for scenario in cfg.scenarios:
            panel = panels[scenario]
            for planner in cfg.planners:
                s_up, reorder = targets(panel, planner)
                lap("targets")
                job = make_job(panel, s_up, reorder, f"{scenario}, {planner}")
                frames.append(target_frame(names, s_up, reorder, panel, data, sim, scenario, planner))
                groups.append(simulate_group(pool, cfg.n_jobs, job, seeds, leads, RANDOM, scenario, planner))
                if planner == UNAWARE and scenario != base_name:
                    groups.append(simulate_group(None, 1, job, (0,), fixed_lead, FIXED, scenario, planner))
                if planner == UNAWARE and scenario == base_name and cfg.department_sensitivity:
                    dept = data.dept_ids[panel.entered.any(axis=1)]
                    groups.append(simulate_group(pool, cfg.n_jobs, job, seeds, department_leads(cfg, v, dept), DEPARTMENT, scenario, planner))
                lap("simulations")
            log(f"  {scenario}: simulated, checked and reconciled")

    abc = segments.assign(item_id=segments["item_id"].astype(str)).set_index("item_id")["abc_class"].astype(str).reindex(data.items.astype(str)).to_numpy()
    summary, runs = summary_table(groups, names, segments, sim.slices, costs, cfg.write_off_shares)
    comparisons, planners = comparison_tables(groups, names, costs, cfg)
    window = slice(cfg.shock_first - 1, cfg.shock_last)
    demand = [{"scenario": s, "units_shock_window": int(p.sales[:, window].sum()), "units_simulated": int(p.sales[:, sim.first_review : sim.last_day].sum())}
              for s, p in panels.items()]  # fmt: skip
    tables = {
        "criteria": criteria_table(comparisons, cfg),
        "comparisons": comparisons,
        "aware_unaware": planners,
        "summary": summary,
        "runs": runs,
        "worst": worst_table(groups, names, costs, cfg),
        "coverage": coverage_table(panels, abc, sim, cfg),
        "weekly": weekly_table(groups, names, data.dates[sim.first_review : sim.last_day], sim, costs),
        "scenario_demand": pd.DataFrame(demand),
    }
    for name in TABLES:
        write_parquet(tables[name], tmp / f"{name}.parquet")
    write_parquet(pd.concat(frames, ignore_index=True), tmp / "targets.parquet")
    write_parquet(pd.DataFrame(leads, columns=[f"d_{r}" for r in reviews]).rename_axis("seed").reset_index(), tmp / "lead_times.parquet")
    for g in groups:
        write_parquet(item_frame(g, names), tmp / "items" / f"design={g.design}_scenario={g.scenario}_planner={g.planner}.parquet")
    settings = {"stress": dataclasses.asdict(cfg), "costs": dataclasses.asdict(costs)}
    del settings["stress"]["output_dir"], settings["stress"]["n_jobs"]
    (tmp / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    lap("tables")
    return StressReport(
        out, tables, regression, sum(len(g.seeds) for g in groups) * len(names), sum(g.item_days for g in groups), sum(p.checked for p in panels.values()), seconds
    )


def target_frame(names, s_up, reorder, panel: ScenarioPanel, data: BacktestData, sim: SimulationConfig, scenario: str, planner: str) -> pd.DataFrame:
    """One row per item and review from entry on, with S and s of every policy."""
    i, r = np.nonzero(panel.entered)
    out = {"scenario": scenario, "planner": planner, "item_id": data.items.astype(str).to_numpy()[i], "review": data.dates[[x - 1 for x in sim.reviews]][r],
           "dormant_at_review": panel.dormant[i, r]}  # fmt: skip
    for k, name in enumerate(names):
        out |= {f"target_{name}": s_up[k][i, r], f"reorder_{name}": reorder[k][i, r]}
    return pd.DataFrame(out).astype({"scenario": "category", "planner": "category", "item_id": "category"})


def item_frame(g: Group, names) -> pd.DataFrame:
    s, k, n, _ = g.item.shape
    out = {
        "seed": np.repeat(np.asarray(g.seeds), k * n),
        "policy": pd.Categorical.from_codes(np.tile(np.repeat(np.arange(k), n), s), categories=list(names)),
        "item_id": pd.Categorical.from_codes(np.tile(np.arange(n), s * k), categories=pd.Index(g.items)),
    }
    flat = g.item.reshape(-1, len(QUANTITIES))
    for q, i in Q.items():
        out[q] = flat[:, i] if q.endswith("value") or q.endswith("value_days") else flat[:, i].astype(np.int32)
    return pd.DataFrame(out)


def stress_command(
    data_cfg: DataConfig, seg_cfg: SegmentConfig, bt_cfg: BacktestConfig, sim: SimulationConfig, costs: CostConfig, policy: PolicyConfig,
    cfg: StressConfig, log=print,
) -> StressReport:  # fmt: skip
    t0 = time.perf_counter()
    data, known, segments = load_known_inputs(data_cfg, seg_cfg, bt_cfg, cfg.known_until)
    log(f"stress: {len(data.items)} items, sales up to {data.dates[-1].date()} (holdout sales not read), calendar and prices up to {known.dates[-1].date()}")
    loaded = time.perf_counter() - t0
    report = run_stress(data, known, segments, sim, bt_cfg, seg_cfg, costs, policy, cfg, log)
    report.seconds = {"load": loaded, **report.seconds}
    return report


def format_stress_summary(r: StressReport) -> str:
    t = r.tables
    s = t["summary"]
    s = s[(s["slice_dim"] == "all") & (s["design"] == RANDOM)].set_index(["scenario", "planner", "policy"])
    cols = ["fill_rate", "csl", "turnover", "on_hand_cost", "transit_cost", "holding", "stockout", "ordering", "write_off_50", "total_0", "total_50"]
    small = lambda x: f"{x:,.4f}" if abs(x) < 20 else f"{x:,.0f}"  # noqa: E731
    lines = [
        f"stress: OK - {r.n_simulations} simulations, {r.n_item_days:,} item-days checked and costed -> {r.out_dir}",
        "  " + ", ".join(f"{k} {v:.0f}s" for k, v in r.seconds.items()) + f"; {r.quantiles_checked:,} quantiles reproduced",
        *(f"  Phase 6 regression: {x}" for x in r.regression),
        "\nAll scenario values and costs are hypothetical [H], USD over the KPI window, mean over seeds:",
        s[cols].to_string(float_format=small),
        "\nAware minus unaware:",
        t["aware_unaware"].to_string(index=False, float_format=small),
        "\nRegistered criteria (unaware, random lead time, write-off 0 %):",
        t["criteria"].to_string(index=False, float_format=small),
    ]
    for name in t["criteria"]["criterion"].unique():
        ok, n = r.passed(name)
        lines.append(f"{name} {'PASS' if ok == n else 'FAIL'} ({ok}/{n})")
    return "\n".join(lines)
