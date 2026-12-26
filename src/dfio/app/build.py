"""``python -m dfio build-app-data``: everything the app reads, checked against Phases 5-8 (D218, D225).

Runs with the pipeline's packages, never inside the app. The forecast distributions of all weekly reviews come from
the frozen models; the five stock situations are UNI simulated with one lead-time seed. Any difference from the
saved results stops the build before a file is written.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.app.core import DIST, Inputs, plan_orders, unconstrained
from dfio.app.store import NO_BUDGET, REAL, SCHEMA, SYNTHETIC, open_store
from dfio.config import (
    AllocationConfig, BacktestConfig, CostConfig, DataConfig, PolicyConfig, SegmentConfig, SimulationConfig, StressConfig,
)  # fmt: skip
from dfio.data.errors import MissingInputError
from dfio.data.prepare import write_parquet
from dfio.evaluation.audit import accuracy_row, load_audit_config
from dfio.evaluation.known import load_known_inputs
from dfio.evaluation.label_check import causal_abc
from dfio.evaluation.masks import causal_dormant
from dfio.inventory.allocation import GREEDY, UNI, build_steps, buying_order
from dfio.inventory.costs import critical_ratio
from dfio.inventory.optimize import causal_demand_class
from dfio.simulation.allocation_loop import OrderBook, Store, check_budget, plan
from dfio.simulation.allocation_run import WindowedStress
from dfio.simulation.engine import simulate
from dfio.simulation.leadtime import delivery_leads
from dfio.simulation.policy_pipeline import RegressionError
from dfio.simulation.stress import AWARE, RANDOM, Job, account
from dfio.simulation.stress_forecast import fit_scenario
from dfio.simulation.stress_stats import QUANTITIES
from dfio.simulation.targets import assemble_inputs

STATE_SEED = 0  # lead-time seed of the stock situations, fixed in the design before any result was seen (D219)
QUANTITY_COLUMNS = ["demand", "served", "weeks", "ok_weeks", "order_lines", "on_hand_value_days", "transit_value_days", "lost_value", "aged_value"]
MODELS = ("lgbm", "lgbm_noprice", "ses", "ma28_dow", "snaive7")


@dataclass(frozen=True)
class Sources:
    """The configs and saved results the app data come from."""

    data: DataConfig
    seg: SegmentConfig
    bt: BacktestConfig
    sim: SimulationConfig
    costs: CostConfig
    policy: PolicyConfig
    stress: StressConfig
    allocation: AllocationConfig
    backtest_dir: Path
    source: str = REAL


@dataclass
class BuildReport:
    out_dir: Path
    checks: list[str]
    size_mb: float
    seconds: float


def _same(mine, saved, what: str) -> None:
    if np.shape(mine) != np.shape(saved) or not np.array_equal(mine, saved):
        raise RegressionError(f"{what} differs from the saved result")


def _read(path: Path, **kw) -> pd.DataFrame:
    if not Path(path).exists():
        raise MissingInputError(f"{path} not found; run the earlier phases first")
    return pd.read_parquet(path, **kw)


# ---------------------------------------------------------------------- stored simulations


def scenario_tables(src: Sources) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(quantities per category of every stored policy, stored total costs to check the re-costing against)."""
    rows, totals = [], []
    phase7, phase8 = src.stress.output_dir, src.allocation.output_dir

    def add(items: pd.DataFrame, cats: pd.Series, n_days: int, **keys) -> None:
        g = items.assign(cat_id=items["item_id"].astype(str).map(cats)).groupby("cat_id", observed=True)[QUANTITY_COLUMNS].sum() / items["seed"].nunique()
        rows.append(g.reset_index().assign(n_days=n_days, **keys))

    def stored(summary: pd.DataFrame, **keys) -> None:
        for share in src.stress.write_off_shares:
            r = summary[summary["slice_dim"] == "all"].iloc[0]
            totals.append({**keys, "write_off_share": share, "total": float(r[f"total_{100 * share:.0f}"]), "fill_rate": float(r["fill_rate"]), "csl": float(r["csl"]),
                           "on_hand_cost": float(r["on_hand_cost"]), "transit_cost": float(r["transit_cost"])})  # fmt: skip

    cats = _read(src.seg.item_segments_path, columns=["item_id", "cat_id"]).astype(str).set_index("item_id")["cat_id"]  # the category is not a label
    n_days = 7 * (len(src.sim.reviews) - src.sim.warmup_weeks + 1)
    s7, s8 = _read(phase7 / "summary.parquet"), _read(phase8 / "summary.parquet")
    for planner in src.stress.planners:
        t = _read(phase7 / "items" / f"design={RANDOM}_scenario=base_planner={planner}.parquet")
        one = s7[(s7["design"] == RANDOM) & (s7["scenario"] == "base") & (s7["planner"] == planner)]
        for policy in src.stress.policies:
            keys = {"family": "policy", "planner": planner, "budget": NO_BUDGET, "policy": policy}
            add(t[t["policy"] == policy], cats, n_days, **keys)
            stored(one[one["policy"] == policy], **keys)
    for budget in [f"{round(100 * b)}" for b in src.allocation.budget_levels] + [NO_BUDGET]:
        t = _read(phase8 / "items" / f"budget={budget}.parquet")
        for policy in (p for p in t["policy"].unique() if p != GREEDY):  # a wrong solver on purpose, not for the app (D199)
            keys = {"family": "budget", "planner": AWARE, "budget": budget, "policy": policy}
            add(t[t["policy"] == policy], cats, n_days, **keys)
            stored(s8[(s8["budget"] == budget) & (s8["policy"] == policy)], **keys)
    # Phase 6: every delivery takes 7 days; transit value is not stored there
    k6 = _read(src.policy.simulation_dir / "policy_kpis.parquet")
    k6 = k6[(k6["driver"] == src.policy.primary) & k6["policy"].isin(("U95", "NV", "RSS", "WO50"))]
    for r in k6[k6["slice_dim"].isin(("all", "cat_id"))].itertuples():
        keys = {"family": "on_time", "planner": "exact", "budget": NO_BUDGET, "policy": str(r.policy)}
        if r.slice_dim == "cat_id":
            rows.append(pd.DataFrame([{"cat_id": str(r.slice_value), "demand": r.demand_units, "served": r.demand_units - r.lost_units, "weeks": r.n_cycles, "ok_weeks": r.csl * r.n_cycles,
                                       "order_lines": r.order_lines, "on_hand_value_days": r.on_hand_value_days, "transit_value_days": np.nan, "lost_value": r.lost_value,
                                       "aged_value": r.aged_value, "n_days": n_days, **keys}]))  # fmt: skip
        else:
            for share, extra in ((0.0, 0.0), (0.5, r.write_off_50)):
                totals.append({**keys, "write_off_share": share, "total": r.total + extra, "fill_rate": r.fill_rate, "csl": r.csl,
                               "on_hand_cost": r.on_hand_value_days * src.costs.base.unit_cost / n_days, "transit_cost": np.nan})  # fmt: skip
    return pd.concat(rows, ignore_index=True), pd.DataFrame(totals)


def comparison_rows(src: Sources) -> pd.DataFrame:
    """Stored differences with their intervals; the app never computes an interval."""
    keep = ["family", "planner", "budget", "policy_a", "policy_b", "write_off_share", "cost_a", "cost_b", "difference", "ci_low", "ci_high", "relative"]
    a = _read(src.stress.output_dir / "comparisons.parquet")
    a = a[(a["design"] == RANDOM) & (a["scenario"] == "base")].assign(family="policy", budget=NO_BUDGET)
    b = _read(src.allocation.output_dir / "comparisons.parquet")
    b = b[(b["policy_a"] != GREEDY) & (b["policy_b"] != GREEDY)].assign(family="budget", planner=AWARE)
    return pd.concat([a[keep], b[keep]], ignore_index=True).astype({c: str for c in keep[:5]})


def model_tables(src: Sources) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = _read(src.backtest_dir / "by_block.parquet")
    s = s[(s["scenario"] == "A") & s["window"].isin(["7d", "14d"]) & (s["block"] == 1) & s["metric"].isin(["wql_mean", "wape"]) & s["model"].isin(MODELS)]
    c = _read(src.backtest_dir / "calibration.parquet")
    c = c[(c["scenario"] == "A") & c["resolution"].isin(["7d", "14d"]) & c["slice_dim"].isin(["all", "cat_id"]) & c["model"].isin(MODELS)]  # no full-history labels (D184)
    text = lambda t, cols: t.astype({x: str for x in cols}).reset_index(drop=True)  # noqa: E731
    return (
        text(s[["window", "model", "metric", "value"]], ["window", "model", "metric"]),
        text(c[["resolution", "slice_dim", "slice_value", "model", "level", "cov_lower", "cov_upper", "n_obs"]], ["resolution", "slice_dim", "slice_value", "model"]),
    )


# ---------------------------------------------------------------------- build


def build_app_data(src: Sources, out_dir: Path, log=print) -> BuildReport:
    t0 = time.perf_counter()
    data, known, _ = load_known_inputs(src.data, src.seg, src.bt, src.stress.known_until)
    if data.n_days >= src.bt.holdout_start:
        raise ValueError("the sales panel reaches into the holdout")
    sim, stress, cfg, base = src.sim, src.stress, src.allocation, src.costs.base
    reviews, v = list(sim.reviews), len(sim.reviews)
    log(f"build-app-data: {len(data.items)} items, sales up to {data.dates[-1].date()} (holdout sales not read), forecasting {v} reviews ...")
    fields = {f.name: getattr(stress, f.name) for f in dataclasses.fields(StressConfig)}
    panel = fit_scenario(data, known, "base", sim, WindowedStress(**fields | {"windows": cfg.windows, "n_jobs": cfg.n_jobs}), src.bt, src.seg)
    if not panel.entered.any(axis=1).all():
        raise ValueError("an item never enters")  # rows of all files are the items, in order
    settings = json.loads((cfg.output_dir / "settings.json").read_text(encoding="utf-8"))
    budgets = {NO_BUDGET: np.inf} | {f"{round(100 * b)}": b * settings["full_budget"] for b in sorted(cfg.budget_levels, reverse=True)}
    if any(settings["costs"]["base"][k] != x for k, x in dataclasses.asdict(base).items()):
        raise RegressionError("Phase 8 was run with other costs")

    tau = critical_ratio(base, sim.review_period, src.policy.tau_clip)
    at = lambda w, r: type(panel.dists[0])(*(getattr(panel.dists[cfg.windows.index(w)], f)[:, r] for f in DIST))  # noqa: E731
    checks, steps, orders = [], [], []
    for r in range(v):
        s = build_steps([at(w, r) for w in cfg.long_windows], [at(w, r) for w in cfg.short_windows], stress.lead_probs, tau, panel.entered[:, r])
        steps.append(s)
        orders.append(buying_order(UNI, s, 1.0, 1.0))
    saved = _read(cfg.regression_dir / "targets.parquet", filters=[("scenario", "==", "base"), ("planner", "==", AWARE)])
    i, r = data.items.astype(str).get_indexer(saved["item_id"].astype(str)), data.dates[[x - 1 for x in reviews]].get_indexer(saved["review"])
    target = np.zeros(panel.entered.shape, np.int64)
    target[i, r] = saved["target_NV"]
    _same(np.stack([s.top for s in steps], axis=1), target, "S of the aware NV")
    checks.append(f"S of the aware NV identical to Phase 7 ({len(saved):,} item-reviews)")

    inputs = assemble_inputs(data, sim, panel.entered, panel.dormant, {}, ())
    price = np.where(panel.entered, inputs.review_price.astype(np.float64), 0.0)
    lead = delivery_leads(stress, v)[STATE_SEED]
    with tempfile.TemporaryDirectory() as tmp:
        OrderBook.write(Path(tmp), steps, {UNI: orders})
        book = OrderBook(Path(tmp), (UNI,), mapped=False)
        store = Store(inputs, price * base.unit_cost, panel.entered, np.zeros(len(data.items), int), cfg.min_fill, src.costs, sim.review_period, sim.lead_time, sim.warmup_weeks,
                      max(stress.write_off_shares), Path(tmp))  # fmt: skip
        level = np.stack([plan(store, book, UNI, b, lead)[0] for b in budgets.values()])
    led = simulate(inputs.demand, level, inputs.entry, sim.review_period, sim.lead_time, None, lead)
    check_budget(led, store, tuple(budgets.values()))
    job = Job(inputs, level, None, (STATE_SEED,), lead[None], sim.review_period, sim.lead_time, sim.warmup_weeks, src.costs, max(stress.write_off_shares), "app states")
    result = account(led, job, STATE_SEED)
    for k, name in enumerate(budgets):
        t = _read(cfg.output_dir / "items" / f"budget={name}.parquet", filters=[("policy", "==", UNI), ("seed", "==", STATE_SEED)])
        _same(result.item[k], t[list(QUANTITIES)].to_numpy(np.float64), f"UNI at budget {name}, seed {STATE_SEED}")
    checks.append(f"{len(budgets)} simulated stock situations identical to Phase 8 ({len(QUANTITIES)} quantities per item)")

    day = np.arange(v) * sim.review_period
    order, opening = led.orders[:, :, day], led.initial[:, :, day]
    end_before = np.concatenate([np.zeros_like(led.on_hand[:, :, :1]), led.on_hand[:, :, day[1:] - 1]], axis=2)
    on_hand = end_before + led.receipts[:, :, day]
    on_order = led.position_before - opening - on_hand
    if (on_order < 0).any():
        raise RegressionError("negative stock on order")

    out = Path(out_dir)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "weeks").mkdir(parents=True)
    names = [str(d.date()) for d in inputs.review_dates]
    for r, name in enumerate(names):
        w = {"entered": panel.entered[:, r], "new_item": inputs.entry == r, "dormant": panel.dormant[:, r], "price": np.where(panel.entered[:, r], inputs.review_price[:, r], 0).astype(np.float32)}
        for x in cfg.windows:
            w |= {f"{f}_{x}": getattr(at(x, r), f) for f in DIST}
        for k, s in enumerate(budgets):
            w |= {f"on_hand_{s}": on_hand[k, :, r], f"on_order_{s}": on_order[k, :, r], f"engine_{s}": (order + opening)[k, :, r]}
        write_parquet(pd.DataFrame(w), tmp / "weeks" / f"{name}.parquet")
    items = pd.DataFrame({"item_id": data.items.astype(str), "dept_id": data.dept_ids.astype(str), "cat_id": data.cat_ids.astype(str),
                          "abc_class": causal_abc(data, cfg.abc_until, src.seg), "demand_class": causal_demand_class(data, cfg.abc_until, src.seg)})  # fmt: skip
    scenarios, totals = scenario_tables(src)
    models, calibration = model_tables(src)
    for name, t in {"items": items, "scenarios": scenarios, "stored_costs": totals, "comparisons": comparison_rows(src), "models": models, "calibration": calibration}.items():
        write_parquet(t, tmp / f"{name}.parquet")
    if data.sales.min() < 0 or data.sales.max() > np.iinfo(np.uint16).max:
        raise ValueError("sales do not fit into 16 bits")
    np.save(tmp / "sales.npy", data.sales.astype(np.uint16))
    dormant_days, _ = causal_dormant(data.items, data.dates, data.sales, data.closed, src.seg)
    np.save(tmp / "dormant.npy", np.packbits(dormant_days, axis=1))

    first = data.dates[0]
    files = sorted(p.relative_to(tmp).as_posix() for p in tmp.rglob("*.*"))
    manifest = {
        "schema": SCHEMA, "source": src.source, "n_items": len(items), "first_day": str(first.date()), "last_sales_day": str(data.dates[-1].date()),
        "holdout_start": str((first + pd.Timedelta(days=src.bt.holdout_start - 1)).date()), "reviews": names, "closed_days": [str(d.date()) for d in data.dates[data.closed]],
        "budgets": {k: (None if np.isinf(b) else b) for k, b in budgets.items()}, "full_budget": settings["full_budget"], "state_seed": STATE_SEED,
        "long_windows": cfg.long_windows, "short_windows": cfg.short_windows, "lead_probs": stress.lead_probs, "lead_days": stress.lead_days, "n_seeds": stress.n_seeds,
        "kpi_days": 7 * (v - sim.warmup_weeks + 1), "base_costs": dataclasses.asdict(base), "write_off_days": src.costs.write_off_days,
        "files": files, "sha256": {f: hashlib.sha256((tmp / f).read_bytes()).hexdigest() for f in files},
    }  # fmt: skip
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    checks.append(check_orders(tmp))
    if out.exists():
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, out)
    size = sum(p.stat().st_size for p in out.rglob("*.*")) / 1e6
    return BuildReport(out, checks, size, time.perf_counter() - t0)


def check_orders(folder: Path) -> str:
    """The app's own code must return the engine's orders for every review and stock situation (stop rule of Phase 9)."""
    app = open_store(folder)
    long, short, probs = app.windows
    base: Inputs = app.base_inputs
    n = 0
    for review in app.reviews:
        w = app.week(review)
        steps = unconstrained(w, base, long, short, probs)
        for state, dollars in app.states.items():
            lines = plan_orders(w, state, base, np.inf if dollars is None else dollars, steps).lines
            _same(lines["quantity"].to_numpy(), w.loc[w["entered"], f"engine_{state}"].to_numpy(), f"order list of {review}, stock situation {state}")
            n += len(lines)
    return f"order lists of the app identical to the engine ({len(app.reviews)} reviews x {len(app.states)} stock situations, {n:,} lines)"


def default_sources() -> Sources:
    from dfio import config as c

    policy = c.load_policy_config()
    return Sources(c.load_data_config(), c.load_segment_config(), c.load_backtest_config(), c.load_simulation_config(), c.load_cost_config(), policy,
                   c.load_stress_config(), c.load_allocation_config(), c.REPO_ROOT / "data" / "processed" / "phase5" / "backtest")  # fmt: skip


def study_results(src: Sources) -> dict:
    """Pre-registered criteria and headline differences of the M5 study: totals only, taken from the saved tables (D230)."""
    phase5 = _read(src.backtest_dir.parent / "evaluation" / "criteria_summary.parquet")
    phase5 = phase5[phase5["model"] == src.policy.primary]
    k6 = _read(src.policy.simulation_dir / "comparisons.parquet")
    k7, k8 = _read(src.stress.output_dir / "criteria.parquet"), _read(src.allocation.output_dir / "criteria.parquet")
    rows = [(r.criterion, 5, int(r.passed_checks), int(r.checks)) for r in phase5.itertuples()]
    p1, p2 = k6[k6["kind"] == "P1"], k6[k6["kind"] == "P2"]
    rows += [("P1", 6, int((p1["ci_high"] < 0).sum()), len(p1)), ("P2", 6, int((p2["difference"] < 0).sum()), len(p2))]
    rows += [(c, 7, int(g["passed"].sum()), len(g)) for c, g in k7.groupby("criterion")]
    rows.append(("A1", 8, int(k8["passed"].sum()), len(k8)))
    c = comparison_rows(src)

    def difference(family: str, planner: str, budget: str, a: str, b: str, share: float) -> dict:
        r = c[(c["family"] == family) & (c["planner"] == planner) & (c["budget"] == budget) & (c["policy_a"] == a) & (c["policy_b"] == b) & (c["write_off_share"] == share)]
        if len(r) != 1:
            raise RegressionError(f"{len(r)} stored comparisons {a} - {b}, {planner}, {budget}, {share}")
        return {k: float(r.iloc[0][k]) for k in ("cost_a", "cost_b", "difference", "ci_low", "ci_high", "relative")}

    trade = _read(src.backtest_dir.parent / "simulation" / "tradeoff_secondary.parquet")

    def saving(model: str) -> pd.Series:
        """Stock saved against exponential smoothing at the fill rate of its 95 % level (criterion C3)."""
        r = trade[(trade["reference"] == model) & (trade["comparator"] == "ses") & (trade["service"] == "fill_rate") & (trade["basis"] == "units") & (trade["tau"] == 0.95)]
        if len(r) != 1:
            raise RegressionError(f"{len(r)} stored stock savings of {model} against ses")
        return r.iloc[0]

    main = saving(src.policy.primary)
    return {
        "source": "M5, store CA_1, simulated weeks before the holdout; `audit`: holdout of CA_1 and store TX_1; every cost is hypothetical",
        "criteria": [{"id": i, "phase": p, "passed_checks": n, "checks": m, "passed": n == m} for i, p, n, m in rows],
        "stock_saving": {**{k: float(main[k]) for k in ("saving", "ci_low", "ci_high")}, "fill_rate": float(main["service_level"]),
                         "saving_without_future_prices": float(saving(f"{src.policy.primary}_noprice")["saving"])},
        "audit": audit_results(src, src.backtest_dir.parents[1]),
        "a1_worth_it_in_practice": int(k8["worth_it_in_practice"].sum()),
        "differences": {
            "prop_uni_60": difference("budget", AWARE, "60", "PROP", UNI, 0.0), "cyc_uni_60": difference("budget", AWARE, "60", "CYC", UNI, 0.0),
            **{f"nv_u95_{p}_{round(100 * s)}": difference("policy", p, NO_BUDGET, "NV", "U95", s) for p in src.stress.planners for s in src.stress.write_off_shares},
        },
    }  # fmt: skip


def audit_results(src: Sources, folder: Path) -> dict:
    """The final audit of Phase 10 from its saved tables: the three primary claims and every registered test (D251, D254)."""
    h1 = _read(folder / "phase10" / "holdout" / "summary" / "h1.parquet")
    tests = _read(folder / "TX_1" / "audit" / "tests.parquet")
    points = _read(folder / "TX_1" / "audit" / "t2_points.parquet")
    tests = pd.concat([h1, tests[~tests["test"].str.startswith("(") & ~tests["test"].str.contains("report-only")]], ignore_index=True)
    by = {k: g for k, g in tests.groupby("test", sort=False)}

    def checks(test: str, g: pd.DataFrame) -> tuple[int, int]:
        r = g.iloc[0]
        if test == "T2":  # every comparable point above 0, and the lower limit at the 95 % level (as C3)
            return int(r["points_better"]) + int(r["ci_low"] > 0), int(r["points"]) + 1
        if test == "S1":
            return int(r["points_better"]), int(r["points"])
        return int(g["verdict"].isin(["PASS", "EQUIVALENT"]).sum()), len(g)

    rows = []
    for test, g in by.items():
        n, m = checks(test, g)
        passed = (g["verdict"].isin(["PASS", "EQUIVALENT"])).all() and g["overall"].dropna().eq("PASS").all() if test != "S1" else g["verdict"].eq("PASS").all()
        if passed != (n == m):
            raise RegressionError(f"{test}: the saved verdict does not agree with {n} of {m} checks")
        rows.append({"id": test, "phase": 10, "data": "CA_1 holdout" if test == "H1" else "TX_1", "primary": bool(g["primary"].iloc[0]), "passed_checks": n, "checks": m, "passed": bool(passed)})
    error = ("value_a", "value_b", "relative", "relative_low", "relative_high")
    first = accuracy_row("C1", src.backtest_dir, load_audit_config(), src.bt.quantiles)  # the backtest on CA_1, the same statistic
    value = points[(points["tau"] == 0.95) & (points["basis"] == "value")]
    s6 = by["S6"].iloc[0]
    return {
        "tests": rows,
        "forecast_error": {t: {k: float(r[k]) for k in error} for t, r in (("C1", first), ("H1", by["H1"].iloc[0]), ("T1", by["T1"].iloc[0]))},
        "stock_saving": {"saving": float(by["T2"].iloc[0]["difference"]), **{k: float(by["T2"].iloc[0][k]) for k in ("ci_low", "ci_high")}, "saving_in_value": float(value["saving"].iloc[0])},
        "s6": {k: float(s6[k]) for k in ("relative", "relative_low", "relative_high")},
    }  # fmt: skip


def write_study_results(src: Sources, path: Path) -> Path:
    path.write_text(json.dumps(study_results(src), indent=1) + "\n", encoding="utf-8", newline="\n")
    return path


__all__ = ["REAL", "SYNTHETIC", "BuildReport", "Sources", "build_app_data", "check_orders", "default_sources", "study_results", "write_study_results"]
