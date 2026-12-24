"""``python -m dfio build-demo``: a small invented shop, run through the real pipeline (D227).

Every number comes from the random generator below and from round parameters chosen by hand. Nothing is read from
``data/`` and nothing is fitted to M5. The pipeline then treats the shop like the real one: segments, backtest,
policies, stress test, budget runs, app data. Results differ from the study and say nothing about it.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.app.build import BuildReport, Sources, build_app_data
from dfio.app.store import SYNTHETIC

SEED = 9
N_ITEMS, N_DAYS = 120, 632
FIRST_DAY = pd.Timestamp("2030-01-05")  # a Saturday, far away from the M5 years
ANCHOR, LAST_REVIEW, LAST_ORIGIN = 422, 604, 590  # Sundays; 27 weekly reviews, aligned like the real schedule
HOLDOUT_START = LAST_REVIEW + 15  # days after it have a calendar and prices, but their sales are never read
CATEGORIES = {"Pantry": 0.45, "Home care": 0.30, "Leisure": 0.25}
WEEKDAY = {"Pantry": [1.25, 1.2, 0.95, 0.85, 0.85, 0.9, 1.0], "Home care": [1.3, 1.25, 0.9, 0.85, 0.85, 0.9, 0.95], "Leisure": [1.4, 1.2, 0.8, 0.8, 0.8, 0.9, 1.1]}  # Saturday first
FESTIVALS = {(2, 14): ("Winter fair", "Cultural"), (4, 21): ("Spring fair", "Cultural"), (7, 4): ("Summer fair", "Cultural"), (10, 31): ("Autumn fair", "Cultural")}


def make_shop(seed: int = SEED) -> pd.DataFrame:
    """Long daily table with the columns of the Phase 1 output; sales, prices and events are invented."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(FIRST_DAY, periods=N_DAYS)
    day = np.arange(N_DAYS)
    cats = np.repeat(list(CATEGORIES), [round(N_ITEMS * s) for s in CATEGORIES.values()])
    payday = np.asarray(dates.day <= 5)
    festival = [FESTIVALS.get((d.month, d.day)) for d in dates]
    closed = np.asarray((dates.month == 12) & (dates.day == 25))
    frames = []
    for i, cat in enumerate(cats):
        kind = rng.choice(["steady", "slow", "lumpy", "paused", "new"], p=[0.5, 0.2, 0.12, 0.08, 0.1])
        rate = {"steady": rng.uniform(1, 9), "slow": rng.uniform(0.08, 0.5), "lumpy": rng.uniform(0.6, 2), "paused": rng.uniform(1, 3), "new": rng.uniform(1, 5)}[kind]
        price = np.full(N_DAYS, round(rng.uniform(1, 6) if cat == "Pantry" else rng.uniform(2, 15), 1))
        for start in rng.choice(np.arange(4, N_DAYS // 7 - 2), 5, replace=False):  # weeks on offer
            price[7 * start : 7 * start + 14] = np.round(price[0] * 0.8, 2)
        level = rate * np.asarray(WEEKDAY[cat])[day % 7] * (1 + 0.15 * np.sin(2 * np.pi * (day / 365 + rng.uniform()))) * np.where(price < price[0], 1.5, 1.0)
        level = level * np.where(payday, 1.15, 1.0) * np.where([f is not None for f in festival], 1.3, 1.0)
        if kind == "lumpy":
            level = level * (rng.random(N_DAYS) < 0.2) * 5
        if kind == "paused":  # one or two long gaps
            for start in rng.choice(np.arange(200, N_DAYS - 60), 2):
                level[start : start + int(rng.integers(45, 110))] = 0
        launch = int(rng.integers(430, 540)) if kind == "new" else 0
        spread = rng.uniform(1.2, 2.2)
        sales = np.where(level > 0, rng.negative_binomial(np.maximum(level, 1e-9) / (spread - 1), 1 / spread), 0)
        sales[closed] = 0
        sales[:launch] = 0
        sales[launch] = max(sales[launch], 1)
        name = f"DEMO_{i + 1:03d}"
        frames.append(pd.DataFrame({
            "id": f"{name}_shop", "item_id": name, "dept_id": f"{cat} {1 + i % 2}", "cat_id": cat, "store_id": "DEMO", "d": [f"d_{x + 1}" for x in day], "date": dates,
            "wm_yr_wk": (13001 + day // 7).astype(np.int16), "sales": sales.astype(np.int16), "sell_price": np.where(day >= launch, price, np.nan).astype(np.float32),
            "is_active": day >= launch, "snap": payday, "event_name_1": [f and f[0] for f in festival], "event_type_1": [f and f[1] for f in festival],
        }))  # fmt: skip
    long = pd.concat(frames, ignore_index=True)
    return long.astype(dict.fromkeys(["id", "item_id", "dept_id", "cat_id", "store_id", "d", "event_name_1", "event_type_1"], "category"))


def demo_sources(root: Path) -> Sources:
    """The project's own settings; only the schedule, the folders and the size of the models are smaller."""
    from dfio import config as c

    change = dataclasses.replace
    data = change(
        c.load_data_config(), raw_dir=root, interim_dir=root, processed_dir=root, calendar_path=root / "none", sell_prices_path=root / "none", sales_path=root / "none", store_id="DEMO",
        categories=tuple(CATEGORIES), n_series=N_ITEMS, n_days=N_DAYS, first_date=FIRST_DAY, last_date=FIRST_DAY + pd.Timedelta(days=N_DAYS - 1),
        sales_long_path=root / "long.parquet", validation_report_path=root / "none",
    )  # fmt: skip
    seg = change(c.load_segment_config(), item_segments_path=root / "segments.parquet", stockout_runs_path=root / "runs.parquet", closure_days_path=root / "closed.parquet", figures_dir=root)
    lgbm = change(
        c.load_lgbm_config(), anchor=ANCHOR, train_weeks=30, pseudo_days=84, processes=1, cache_dir=root / "models",
        frozen=c.FrozenParams({"tweedie_variance_power": 1.3, "num_leaves": 15, "min_data_in_leaf": 50}, (80, 60), False),
    )  # fmt: skip
    bt = c.load_backtest_config()
    params = bt.model_params | {"lgbm": {**(bt.model_params["lgbm"] or {}), "config": lgbm}}
    bt = change(bt, output_dir=root / "backtest", first_origin=ANCHOR, last_origin=LAST_ORIGIN, holdout_start=HOLDOUT_START, holdout_end=N_DAYS, model_params=params)
    sim = change(c.load_simulation_config(), output_dir=root / "phase4", first_review=ANCHOR, last_review=LAST_REVIEW, n_jobs=1)
    policy = change(c.load_policy_config(), policy_dir=root / "policy", simulation_dir=root / "phase6", regression_dir=root / "none")
    stress = change(c.load_stress_config(), output_dir=root / "phase7", shock_first=ANCHOR + 71, shock_last=ANCHOR + 98, known_until=N_DAYS, n_jobs=1)
    allocation = change(c.load_allocation_config(), output_dir=root / "phase8", regression_dir=root / "phase7", abc_until=ANCHOR, n_jobs=1)
    return Sources(data, seg, bt, sim, c.load_cost_config(), policy, stress, allocation, bt.output_dir, SYNTHETIC)


def build_demo(out_dir: Path, seed: int = SEED, log=print) -> BuildReport:
    from dfio.analysis.pipeline import segment
    from dfio.data.prepare import write_parquet
    from dfio.evaluation.known import load_known_inputs
    from dfio.evaluation.pipeline import backtest, load_inputs
    from dfio.inventory.optimize import run_optimize
    from dfio.simulation.allocation_run import References, run_allocation
    from dfio.simulation.policy_pipeline import run_policies
    from dfio.simulation.stress import run_stress

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        s = demo_sources(root)
        write_parquet(make_shop(seed), s.data.sales_long_path)
        segment(s.data, s.seg)
        backtest(s.data, s.seg, s.bt, ["lgbm", "ses", "ma28_dow", "snaive7"], log=log)
        data, segments = load_inputs(s.data, s.seg, s.bt)
        run_optimize(data, segments, s.sim, s.bt, s.seg, s.costs, s.policy, log=log)
        run_policies(data, segments, s.sim, s.costs, s.policy, log=log, regression=False)
        data, known, segments = load_known_inputs(s.data, s.seg, s.bt, s.stress.known_until)
        args = (data, known, segments, s.sim, s.bt, s.seg, s.costs, s.policy, s.stress)
        run_stress(*args, log=log)
        run_allocation(*args, s.allocation, References(s.stress.output_dir, s.policy.policy_dir / "coverage.parquet", s.backtest_dir), log=log)
        return build_app_data(s, out_dir, log)
