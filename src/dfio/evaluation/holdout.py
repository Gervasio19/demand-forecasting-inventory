"""``python -m dfio final-holdout``: the one evaluation on d_1914-d_1941 of CA_1, and its rehearsal (D241, D242).

The rehearsal runs exactly the same code on days that end on d_1913 and compares it with the saved Phase 5
results. The real run needs the committed registration, a clean working tree, a finished rehearsal of the same
code and no lock file; the lock is written before the first holdout sale is read.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.config import REPO_ROOT, WindowSpec
from dfio.data.prepare import write_parquet
from dfio.evaluation.audit import AuditConfig, accuracy_row
from dfio.evaluation.backtest import read_model
from dfio.evaluation.criteria import dormant_calibration
from dfio.evaluation.known import load_known_inputs
from dfio.evaluation.label_check import causal_abc
from dfio.evaluation.pipeline import run_and_score
from dfio.inventory.optimize import causal_demand_class, run_optimize
from dfio.simulation.pipeline import run_simulation
from dfio.simulation.policy_pipeline import run_policies
from dfio.stores import StoreSettings

POLICIES = ("U95", "NV", "RSS")


class HoldoutLockError(RuntimeError):
    """The holdout may not be opened."""


@dataclass
class AuditRun:
    out_dir: Path
    tables: dict[str, pd.DataFrame]
    checks: list[str]


# ---------------------------------------------------------------------- lock


def code_hash(root: Path = REPO_ROOT) -> str:
    """Hash of the package and the configuration, independent of line endings."""
    h = hashlib.sha256()
    for p in sorted([*(root / "src" / "dfio").rglob("*.py"), *(root / "configs").rglob("*.yaml")]):
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def open_lock(root: Path, cfg: AuditConfig, out_dir: Path, rehearsal_dir: Path) -> Path:
    """Check every condition and write the lock. Nothing of the holdout has been read when this returns or raises."""
    lock = root / cfg.lock
    if lock.exists() or out_dir.exists() or _git(root, "log", "--format=%H", "--all", "--", cfg.lock):
        raise HoldoutLockError("the holdout has been opened before; it is evaluated once (D242)")
    if _git(root, "status", "--porcelain"):
        raise HoldoutLockError("the working tree is not clean")
    for path in (cfg.registration, "configs/final_audit.yaml"):
        commits = _git(root, "log", "--format=%H", "--", path).split()
        if len(commits) != 1:
            raise HoldoutLockError(f"{path} must have been committed once and never changed; found {len(commits)} commits")
    done = rehearsal_dir / "finished.json"
    if not done.is_file() or json.loads(done.read_text(encoding="utf-8"))["code"] != code_hash(root):
        raise HoldoutLockError("no finished rehearsal of this code")
    content = {
        "opened_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": _git(root, "rev-parse", "HEAD"),
        "registration_commit": commits[0], "code": code_hash(root), "days": f"d_{cfg.rehearsal_end + 1} to d_{cfg.holdout_end}", "store": "CA_1",
    }  # fmt: skip
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("x", encoding="utf-8", newline="\n") as fh:  # fails if another run created it meanwhile
        fh.write(json.dumps(content, indent=1) + "\n")
    return lock


# ---------------------------------------------------------------------- the evaluation


def audit_settings(base: StoreSettings, cfg: AuditConfig, end: int, out: Path) -> StoreSettings:
    """The project's settings with the short schedule; nothing about models or policies changes."""
    first, *_, last = (end - k for k in cfg.reviews_before_end)
    bt = replace(
        base.bt, output_dir=out / "backtest", first_origin=first, last_origin=last, step_days=7, horizon=14, windows=(WindowSpec("7d", 7), WindowSpec("14d", 14)),
        holdout_start=end + 1, holdout_end=end + 28, fit_masks=("base",), scenarios=tuple(s for s in base.bt.scenarios if s.name == base.bt.primary_scenario),
        slices=("cat_id", "abc_class"),
    )  # fmt: skip
    if tuple(range(first, last + 1, 7)) != tuple(end - k for k in cfg.reviews_before_end) or base.sim.lead_time != cfg.lead_time:
        raise ValueError("the reviews must be weekly and the lead time the one of Phase 4")
    sim = replace(
        base.sim, output_dir=out / "simulation", first_review=end - cfg.first_review_before_end, last_review=last, warmup_weeks=cfg.warmup_weeks,
        drivers=cfg.pair[::-1], reference=cfg.pair[1], n_jobs=min(3, base.sim.n_jobs),
    )  # fmt: skip
    policy = replace(base.policy, policy_dir=out / "policy", simulation_dir=out / "policy_simulation", regression_dir=out / "simulation")
    return replace(base, bt=bt, sim=sim, policy=policy)


def evaluate_period(base: StoreSettings, cfg: AuditConfig, end: int, out: Path, log=print) -> AuditRun:
    """Forecast, score and simulate the three weekly reviews before ``end``. Days after ``end`` are never read."""
    s = audit_settings(base, cfg, end, out)
    data, _, _ = load_known_inputs(s.data, s.seg, s.bt, end)
    if data.n_days != end:
        raise ValueError(f"the panel ends at d_{data.n_days}, not d_{end}")
    segments = pd.DataFrame({
        "item_id": data.items.astype(str), "cat_id": data.cat_ids.astype(str), "abc_class": causal_abc(data, cfg.labels_until, s.seg),
        "demand_class_weekly": causal_demand_class(data, cfg.labels_until, s.seg),
    })  # fmt: skip
    log(f"  {len(data.items)} items, sales up to d_{end}; reviews " + ", ".join(f"d_{end - k}" for k in cfg.reviews_before_end))
    _, scores = run_and_score(data, segments, s.bt, s.seg, list(cfg.holdout_models), log)
    sim = run_simulation(data, segments, s.sim, s.bt, s.seg, log)
    if any(c["mismatches"] for c in sim.crosscheck.values()):
        raise RuntimeError(f"the simulation does not use the scored forecasts: {sim.crosscheck}")
    run_optimize(data, segments, s.sim, s.bt, s.seg, s.costs, s.policy, log)
    costs = run_policies(data, segments, s.sim, s.costs, s.policy, log)
    tables = summarise(s, cfg, scores, sim.tables, costs.tables, segments)
    for name, t in tables.items():
        write_parquet(t, out / "summary" / f"{name}.parquet")
    first_kpi = data.dates[s.sim.first_review + 7 * cfg.warmup_weeks]
    days = sorted(pd.read_parquet(s.sim.output_dir / "cycles" / "driver=lgbm.parquet", columns=["review", "in_kpi"]).query("in_kpi")["review"].unique())
    checks = [f"simulation uses the scored forecasts ({sum(c['compared'] for c in sim.crosscheck.values()):,} quantiles)",
              f"KPI weeks: {len(days)}, from {first_kpi.date()} to {data.dates[end - 1].date()}"]  # fmt: skip
    return AuditRun(out, tables, checks)


def summarise(s: StoreSettings, cfg: AuditConfig, scores: dict, sim: dict, policy: dict, segments: pd.DataFrame) -> dict[str, pd.DataFrame]:
    sb = scores["scoreboard"].astype({c: str for c in ("scenario", "resolution", "slice_dim", "slice_value", "model", "metric")})
    accuracy = sb[(sb["slice_dim"] == "all") & sb["metric"].isin(["wql_mean", "rmsse_mean", "wape", "bias"])]
    dormant = dormant_calibration(s.bt.output_dir, list(cfg.holdout_models), segments, s.bt.headline_levels)
    states = []
    for m in cfg.holdout_models:
        w = read_model(s.bt.output_dir, "forecasts_window", m)
        w = w[(w["window"].astype(str) == cfg.window) & (w["block"] == 1)]
        for state, g in w.groupby("dormant_at_origin"):
            states.append({"model": m, "state": "dormant" if state else "not dormant", "item_reviews": len(g), "units": int(g["actual"].sum()),
                           "sold_something": float((g["actual"] > 0).mean()), "mean_forecast_units": float(g["mean"].sum())})  # fmt: skip
    saved = sim["tradeoff_secondary"]
    saved = saved[(saved["reference"].astype(str) == cfg.pair[0]) & (saved["service"].astype(str) == "fill_rate")]
    kpis = policy["policy_kpis"]
    kpis = kpis[(kpis["slice_dim"] == "all") & (kpis["driver"] == cfg.pair[0]) & kpis["policy"].isin(POLICIES)]
    comps = policy["comparisons"]
    comps = comps[(comps["write_off_share"] == 0) & (((comps["kind"] == "P1") & (comps["scenario"] == "base")) | ((comps["kind"] == "K") & (comps["policy_a"] == "RSS")))]
    return {
        "h1": pd.DataFrame([accuracy_row("H1", s.bt.output_dir, cfg, s.bt.quantiles)]), "accuracy": accuracy, "calibration": scores["calibration_check"],
        "dormant_calibration": dormant, "dormant_demand": pd.DataFrame(states), "stock_saving": saved, "driver_kpis": sim["kpis"][sim["kpis"]["slice_dim"].astype(str) == "all"],
        "policy_costs": kpis.drop(columns=[c for c in kpis if c.startswith("write_off")]), "policy_comparisons": comps, "per_review": scores["per_origin"],
    }  # fmt: skip


def check_rehearsal(run: AuditRun, base: StoreSettings, cfg: AuditConfig) -> list[str]:
    """The first rehearsal review is the last origin of the saved backtest, and the earlier targets are those of the saved simulation."""
    day = base.data.first_date + pd.Timedelta(days=cfg.rehearsal_end - cfg.reviews_before_end[0] - 1)
    done = []
    for m in cfg.holdout_models:
        for table, keys, part in (("forecasts_window", ["item_id", "window", "block"], lambda t: t[(t["block"] == 1) & t["window"].astype(str).isin(["7d", "14d"])]),
                                  ("forecasts_daily", ["item_id", "step"], lambda t: t[t["step"] <= 14])):  # fmt: skip
            a, b = (part(pd.read_parquet(d / table / f"model={m}" / f"origin={day.date()}.parquet").query("fit_mask == 'base'")) for d in (run.out_dir / "backtest", base.bt.output_dir))
            cols = ["actual", "mean", *(c for c in a if c.startswith("q"))]
            a, b = (t.astype({k: str for k in keys if k in ("item_id", "window")}).sort_values(keys).reset_index(drop=True) for t in (a, b))
            if len(a) != len(b) or not (a[keys] == b[keys]).all().all() or not np.array_equal(a[cols].to_numpy(np.float64), b[cols].to_numpy(np.float64)):
                raise RuntimeError(f"rehearsal: {table} of {m} on {day.date()} differs from the saved backtest")
            done.append(f"{m}: {table} of {day.date()} identical to the saved backtest ({len(a):,} rows)")
    mine, saved = (pd.read_parquet(d / "targets.parquet") for d in (run.out_dir / "simulation", base.sim.output_dir))
    keys = ["driver", "review", "item_id"]
    both = mine.astype({"driver": str, "item_id": str}).merge(saved.astype({"driver": str, "item_id": str}), on=keys, suffixes=("", "_saved"))
    levels = [c for c in mine if c.startswith("s") and c[1:].isdigit()]
    bad = sum(int((both[c] != both[f"{c}_saved"]).sum()) for c in levels)
    if len(both) != len(mine) or bad:
        raise RuntimeError(f"rehearsal: {bad} targets differ from the saved simulation; {len(both)} of {len(mine)} rows matched")
    return [*done, f"targets identical to the saved simulation ({len(both):,} driver-item-reviews)"]


def rehearse_holdout(base: StoreSettings, cfg: AuditConfig, folder: Path, root: Path = REPO_ROOT, log=print) -> AuditRun:
    done = folder / "finished.json"
    done.unlink(missing_ok=True)
    run = evaluate_period(base, cfg, cfg.rehearsal_end, folder, log)
    run.checks += check_rehearsal(run, base, cfg)
    done.write_text(json.dumps({"code": code_hash(root), "checks": run.checks}, indent=1), encoding="utf-8")
    return run


def open_holdout(base: StoreSettings, cfg: AuditConfig, folder: Path, rehearsal: Path, root: Path = REPO_ROOT, log=print) -> AuditRun:
    lock = open_lock(root, cfg, folder, rehearsal)
    log(f"  lock written: {lock}")
    return evaluate_period(base, cfg, cfg.holdout_end, folder, log)


def format_run(run: AuditRun, title: str) -> str:
    t = run.tables
    f = lambda x: f"{x:,.4f}" if abs(x) < 20 else f"{x:,.0f}"  # noqa: E731
    h = t["h1"].iloc[0]
    acc = t["accuracy"].pivot_table(index=["resolution", "model"], columns="metric", values="value", observed=True)
    lines = [f"{title} -> {run.out_dir}", *(f"  check: {c}" for c in run.checks),
             f"\nH1 {h['verdict']}: 14-day wQL lgbm {h['value_a']:.4f}, ses {h['value_b']:.4f}, difference {h['difference']:.4f} ({h['ci_low']:.4f} to {h['ci_high']:.4f}), "
             f"{h['relative']:.1%}; better at {h['origins_better']} of {h['n_origins']} reviews"]  # fmt: skip
    for name, table in (("accuracy", acc), ("calibration", t["calibration"]), ("dormant items: coverage", t["dormant_calibration"].query("abc_class == 'all'")),
                        ("dormant items: demand", t["dormant_demand"]), ("stock saved at equal fill rate", t["stock_saving"]),
                        ("policy costs, no write-off", t["policy_costs"]), ("policy comparisons", t["policy_comparisons"])):  # fmt: skip
        lines.append(f"\n{name}:\n{table.to_string(float_format=f, index=name == 'accuracy')}")
    return "\n".join(lines)
