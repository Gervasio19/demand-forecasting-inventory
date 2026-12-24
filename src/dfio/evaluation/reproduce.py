"""``python -m dfio reproduce``: rerun CA_1 into a separate folder and compare every table with the saved one (D250).

The sales are read from ``sales_train_validation.csv``, which ends on d_1913, so the holdout is not in memory. Item labels
are the saved ones, because the registered tables were cut with them. Trained models come from the cache; the step
``retrain`` trains some of them again in an empty cache and compares the files byte by byte.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.config import REPO_ROOT, load_backtest_config, load_simulation_config
from dfio.stores import StoreSettings, base_settings, in_folder

STEPS = ("data", "phase3", "phase4", "phase5", "phase6", "phase7", "phase8", "reduced", "retrain")
PHASE5_MODELS = ["ses", "ma28_dow", "snaive7", "lgbm", "lgbm_noprice", "lgbm_diag_base"]
RETRAIN_ORIGINS = (1549, 1717, 1885)


class ReproductionError(RuntimeError):
    """A rerun differs from the saved result."""


def reproduction_settings(folder: Path, sales: str = "sales_train_validation.csv") -> StoreSettings:
    base = base_settings()
    n = base.bt.holdout_start - 1
    data = replace(
        base.data, sales_path=base.data.raw_dir / sales, n_days=n, last_date=base.data.first_date + pd.Timedelta(days=n - 1), sales_long_path=folder / "sales_long.parquet",
        validation_report_path=folder / "data_validation.md", known_ahead_path=folder / "known_ahead.parquet", known_days=base.stress.known_until,
    )  # fmt: skip
    s = in_folder(replace(base, data=data), folder)
    return replace(s, bt=replace(base.bt, output_dir=s.bt.output_dir), lgbm=base.lgbm)  # saved models: the default cache


def compare_frames(new: pd.DataFrame, old: pd.DataFrame) -> int:
    """Number of different cells; NaN equals NaN, categories compare by label."""
    if list(new.columns) != list(old.columns) or len(new) != len(old):
        raise ReproductionError(f"{new.shape} with columns {list(new.columns)[:6]} against {old.shape} with {list(old.columns)[:6]}")
    bad = 0
    for c in new:
        a, b = (x[c].astype(object if isinstance(x[c].dtype, pd.CategoricalDtype) else x[c].dtype) for x in (new, old))
        bad += int((~((a == b) | (a.isna() & b.isna()))).sum())
    return bad


def compare_folders(new: Path, old: Path, skip: tuple[str, ...] = ()) -> str:
    """Every Parquet table of ``old`` against the same file of ``new``."""
    names = [{p.relative_to(d).as_posix() for p in Path(d).rglob("*.parquet")} for d in (new, old)]
    names = [{n for n in s if not n.startswith(skip)} if skip else s for s in names]
    if names[0] != names[1] or not names[1]:
        raise ReproductionError(f"{old}: other files: {sorted(names[0] ^ names[1])[:5]}")
    rows = 0
    for n in sorted(names[1]):
        a, b = pd.read_parquet(new / n), pd.read_parquet(old / n)
        try:
            bad = compare_frames(a, b)
        except ReproductionError as err:
            raise ReproductionError(f"{n}: {err}") from err
        if bad:
            raise ReproductionError(f"{old / n}: {bad} cells differ")
        rows += len(b)
    for p in Path(old).glob("*.json"):
        if json.loads(p.read_text(encoding="utf-8")) != json.loads((new / p.name).read_text(encoding="utf-8")):
            raise ReproductionError(f"{p} differs")
    return f"{len(names[1])} tables, {rows:,} rows identical to {Path(old).relative_to(REPO_ROOT).as_posix()}"


def check_data(s: StoreSettings, log=print) -> str:
    """The table built from the validation file against the saved one, d_1 to d_1913 only."""
    from dfio.data.prepare import prepare
    from dfio.evaluation.known import KNOWN_COLUMNS

    prepare(s.data)
    saved = base_settings().data.sales_long_path
    last = s.data.last_date
    new, old = pd.read_parquet(s.data.sales_long_path).drop(columns="id"), pd.read_parquet(saved, filters=[("date", "<=", last)]).drop(columns="id")
    old["d"] = old["d"].astype(str)
    new["d"] = new["d"].astype(str)
    bad = compare_frames(new, old)
    ahead = s.data.first_date + pd.Timedelta(days=s.data.known_days - 1)
    a, b = pd.read_parquet(s.data.known_ahead_path), pd.read_parquet(saved, columns=KNOWN_COLUMNS, filters=[("date", "<=", ahead)])
    bad += compare_frames(a, b)
    if bad:
        raise ReproductionError(f"{bad} cells of the data differ")
    return f"sales table up to {last.date()} ({len(new):,} rows) and calendar and prices up to {ahead.date()} ({len(a):,} rows) identical"


def check_retraining(s: StoreSettings, folder: Path, log=print) -> str:
    """Train the models behind three backtest origins again in an empty cache."""
    from dfio.evaluation.data import future_at, history_at
    from dfio.evaluation.pipeline import load_inputs
    from dfio.forecasting.lgbm import LightGBMForecaster, history_digests

    data, _ = load_inputs(s.data, s.seg, s.bt)
    fresh = LightGBMForecaster(config=replace(s.lgbm, cache_dir=folder / "fresh_cache"), segment_config=s.seg)
    saved = LightGBMForecaster(config=s.lgbm, segment_config=s.seg)
    n = 0
    for origin in RETRAIN_ORIGINS:
        h = history_at(data, origin, "base", s.seg).history
        digests = history_digests(h, [origin])
        fresh.ensure_models(h, [origin], [0, 1], digests)
        for b in (0, 1):
            if fresh._model_path(digests[origin], b).read_bytes() != saved._model_path(digests[origin], b).read_bytes():
                raise ReproductionError(f"the model of d_{origin}, bucket {b + 1} differs after retraining")
            n += 1
        log(f"  d_{origin}: both models identical")
    assert np.all([future_at(data, o, 14).dates.size == 14 for o in RETRAIN_ORIGINS])
    return f"{n} models retrained from scratch, byte for byte identical"


def check_reduced(s: StoreSettings, base: StoreSettings, folder: Path, log=print) -> str:
    """The smaller set of runs used for the second store must give CA_1 the same T1, T2 and S1-S7 as the saved full runs."""
    from dfio.evaluation.audit import load_audit_config, store_tests
    from dfio.evaluation.external import run_step, store_run_settings

    cfg = load_audit_config()
    small = store_run_settings(s, cfg)
    out = folder / "reduced"
    small = replace(small, stress=replace(small.stress, output_dir=out / "stress"), allocation=replace(small.allocation, output_dir=out / "allocation", regression_dir=out / "stress"))
    small = replace(small, sim=replace(small.sim, output_dir=out / "simulation"))
    for step in ("simulate", "stress", "allocate"):
        run_step(step, small, cfg, log)
    criteria = pd.read_parquet(base.bt.output_dir.parent / "evaluation" / "criteria.parquet")
    tables = [store_tests(x.bt.output_dir, x.sim.output_dir, criteria, x.stress.output_dir, x.allocation.output_dir, x.costs, x.stress, cfg, x.bt.quantiles, x.sim.headline_level)[0]
              for x in (small, base)]  # fmt: skip
    if compare_frames(*tables):
        raise ReproductionError("the reduced runs change a registered test")
    return f"reduced runs: all {len(tables[0])} rows of the registered tests identical"


def run_reproduction(folder: Path, steps: tuple[str, ...] = STEPS, jobs: int = 2, log=print) -> None:
    from dfio.evaluation.external import run_step  # the same calls as for the second store
    from dfio.evaluation.pipeline import backtest
    from dfio.simulation.pipeline import simulate_command

    base = base_settings()
    s = reproduction_settings(folder)
    s = replace(s, sim=replace(s.sim, n_jobs=jobs), stress=replace(s.stress, n_jobs=jobs), allocation=replace(s.allocation, n_jobs=jobs))
    models = sorted((base.lgbm.cache_dir / "models").iterdir())
    bt3, sim4 = load_backtest_config(), load_simulation_config()
    for step in steps:
        t0 = time.perf_counter()
        if step == "data":
            done = [check_data(s, log)]
        elif step == "phase3":
            backtest(s.data, s.seg, replace(bt3, output_dir=folder / "phase3"), log=log)
            done = [compare_folders(folder / "phase3", bt3.output_dir)]
        elif step == "phase4":
            simulate_command(s.data, s.seg, replace(bt3, output_dir=folder / "phase3"), replace(sim4, output_dir=folder / "phase4", n_jobs=jobs), log=log)
            done = [compare_folders(folder / "phase4", sim4.output_dir)]
        elif step == "phase5":
            backtest(s.data, s.seg, s.bt, PHASE5_MODELS, log=log)
            drivers = ["ses", "snaive7", "lgbm", "lgbm_noprice", "lgbm_diag_base"]
            simulate_command(s.data, s.seg, s.bt, s.sim, drivers, log)
            done = [compare_folders(s.bt.output_dir, base.bt.output_dir), compare_folders(s.sim.output_dir, base.sim.output_dir)]
        elif step == "phase6":
            for part in ("optimize", "policies"):
                run_step(part, s, None, log)
            done = [compare_folders(s.policy.policy_dir, base.policy.policy_dir), compare_folders(s.policy.simulation_dir, base.policy.simulation_dir)]
        elif step == "phase7":
            run_step("stress", s, None, log)
            done = [compare_folders(s.stress.output_dir, base.stress.output_dir)]
        elif step == "phase8":
            run_step("allocate", s, None, log)
            done = [compare_folders(s.allocation.output_dir, base.allocation.output_dir)]
        elif step == "reduced":
            done = [check_reduced(s, base, folder, log)]
        elif step == "retrain":
            done = [check_retraining(s, folder, log)]
        else:
            raise ValueError(f"unknown step {step!r}")
        for line in done:
            log(f"{step}: {line} ({time.perf_counter() - t0:.0f}s)")
    if sorted((base.lgbm.cache_dir / "models").iterdir()) != models:
        raise ReproductionError("new models were trained: the data differ from those of the saved run")
    log("no new model was needed: the cache keys of all saved models still match")
