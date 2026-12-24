"""The registered tests of Phase 10: H1, T1, T2 and S1-S7 (docs/phase10_registration.md, D239-D250).

Everything is read from saved tables; nothing is forecast or simulated here. A difference is always A minus B.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dfio.config import REPO_ROOT, CostConfig, StressConfig, parse_day
from dfio.evaluation.backtest import qcol, read_model
from dfio.evaluation.metrics import pinball
from dfio.simulation.costing import total_cost
from dfio.simulation.stress_stats import TwoWayBootstrap

DEFAULT_AUDIT_CONFIG = REPO_ROOT / "configs" / "final_audit.yaml"
PASS, TIE, FAIL = "PASS", "TIE", "FAIL"
UNLIMITED = "none"


@dataclass(frozen=True)
class AuditConfig:
    registration: str
    labels_until: int
    pair: tuple[str, str]
    window: str
    resamples: int
    seed: int
    confidence: float
    holdout_end: int
    rehearsal_end: int
    reviews_before_end: tuple[int, ...]
    holdout_models: tuple[str, ...]
    first_review_before_end: int
    warmup_weeks: int
    lead_time: int
    lock: str
    store: str
    models: tuple[str, ...]
    drivers: tuple[str, ...]
    methods: tuple[str, ...]
    allocation_method: str
    planner: str
    practical_threshold: float
    equivalence_margin: float
    s7_level: int


def load_audit_config(path: Path | None = None) -> AuditConfig:
    raw = yaml.safe_load(Path(path or DEFAULT_AUDIT_CONFIG).read_text(encoding="utf-8"))
    h, e, b = raw["holdout"], raw["external"], raw["bootstrap"]
    return AuditConfig(
        registration=raw["registration"], labels_until=parse_day(raw["labels_until"]), pair=tuple(raw["pair"]), window=raw["accuracy_window"],
        resamples=int(b["resamples"]), seed=int(b["seed"]), confidence=float(b["confidence"]), holdout_end=parse_day(h["end"]),
        rehearsal_end=parse_day(h["rehearsal_end"]), reviews_before_end=tuple(h["reviews_before_end"]), holdout_models=tuple(h["models"]),
        first_review_before_end=int(h["simulation"]["first_review_before_end"]), warmup_weeks=int(h["simulation"]["warmup_weeks"]),
        lead_time=int(h["simulation"]["lead_time"]), lock=h["lock"], store=e["store"], models=tuple(e["models"]), drivers=tuple(e["drivers"]),
        methods=tuple(e["methods"]), allocation_method=e["allocation_method"], planner=e["planner"], practical_threshold=float(e["practical_threshold"]),
        equivalence_margin=float(e["equivalence_margin"]), s7_level=int(e["s7_level"]),
    )  # fmt: skip


# ---------------------------------------------------------------------- rules


def verdict(low: float, high: float, side: int = -1) -> str:
    """``side`` -1: the registered claim is a difference below 0; +1: above 0. An interval that contains 0 is a tie."""
    if not (np.isfinite(low) and np.isfinite(high)) or low > high:
        raise ValueError(f"not an interval: {low} to {high}")
    low, high = (low, high) if side < 0 else (-high, -low)
    return PASS if high < 0 else FAIL if low > 0 else TIE


def equivalence(low: float, high: float, margin: float) -> str:
    """S6: the whole interval inside the margin; otherwise "not settled" if it contains 0, else "different"."""
    if -margin <= low and high <= margin:
        return "EQUIVALENT"
    return "NOT SETTLED" if low <= 0 <= high else "DIFFERENT"


def lowest(costs: dict[str, float], intervals: dict[str, tuple[float, float]], level: str) -> str:
    """S7: ``level`` is the cheapest budget; ``intervals`` holds level minus every other one."""
    if any(costs[k] <= costs[level] for k in intervals):
        return FAIL
    return PASS if all(hi < 0 for _, hi in intervals.values()) else TIE


def less_stock(points: pd.DataFrame, tau: float) -> tuple[str, pd.Series]:
    """T2 on the savings (positive = A better) of every tau and basis; also returns the row that carries the interval."""
    ok = points[points["saving"].notna()]
    main = points[np.isclose(points["tau"], tau) & (points["basis"].astype(str) == "units")]
    if len(main) != 1:
        raise ValueError(f"expected one unit saving at tau {tau}, found {len(main)}")
    main = main.iloc[0]
    if np.isnan(main["saving"]) or (ok["saving"] <= 0).any() or np.isnan(main["ci_low"]):
        return FAIL, main
    return (PASS if main["ci_low"] > 0 else TIE), main


# ---------------------------------------------------------------------- accuracy


def window_losses(backtest_dir: Path, models: tuple[str, ...], window: str, levels, fit_mask: str = "base") -> pd.DataFrame:
    """Per origin and item: actual demand of the first ``window`` and, per model, 2 x pinball loss averaged over the quantiles."""
    out = None
    for m in models:
        w = read_model(Path(backtest_dir), "forecasts_window", m)
        w = w[(w["fit_mask"].astype(str) == fit_mask) & (w["window"].astype(str) == window) & (w["block"] == 1) & (w["n_open_days"] > 0)]
        w = w.assign(item_id=w["item_id"].astype(str)).set_index(["origin", "item_id"]).sort_index()
        loss = np.mean([2 * pinball(w["actual"].to_numpy(), w[qcol(lv)].to_numpy(), lv) for lv in levels], axis=0)
        if out is None:
            out = pd.DataFrame({"actual": w["actual"].astype(np.float64), m: loss}, index=w.index)
        else:
            if not out.index.equals(w.index) or (out["actual"].to_numpy() != w["actual"].to_numpy()).any():
                raise ValueError(f"{m} covers other items, origins or sales")
            out[m] = loss
    return out


def paired_wql(losses: pd.DataFrame, a: str, b: str, resamples: int, seed: int, confidence: float) -> dict:
    """wQL of A minus wQL of B, pooled over all windows; items are resampled together with all their windows."""
    g = losses.groupby(level="item_id")[["actual", a, b]].sum().to_numpy()
    weights = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1.0 / len(g)), size=resamples).astype(np.float64)
    boot = weights @ g
    q = [(1 - confidence) / 2, (1 + confidence) / 2]
    y, la, lb = g.sum(axis=0)
    low, high = np.quantile((boot[:, 1] - boot[:, 2]) / boot[:, 0], q)
    by = losses.groupby(level="origin")[["actual", a, b]].sum()
    return {
        "value_a": la / y, "value_b": lb / y, "difference": (la - lb) / y, "ci_low": float(low), "ci_high": float(high), "relative": la / lb - 1,
        "n_items": len(g), "n_windows": len(losses), "origins_better": int((by[a] < by[b]).sum()), "n_origins": len(by),
    }  # fmt: skip


# ---------------------------------------------------------------------- costs


def budget_costs(allocation_dir: Path, method: str, share: float, costs: CostConfig) -> dict[str, np.ndarray]:
    """Budget level -> (seeds, items) cost of one method, from the saved item quantities."""
    out, items = {}, None
    for path in sorted((Path(allocation_dir) / "items").glob("budget=*.parquet")):
        t = pd.read_parquet(path)
        t = t[t["policy"].astype(str) == method].sort_values("seed", kind="stable")
        if t.empty:  # PROP is not run without a budget: there it equals UNI
            continue
        n = t["seed"].nunique()
        ids = t["item_id"].astype(str).to_numpy().reshape(n, -1)
        if (ids != ids[0]).any() or (items is not None and (ids[0] != items).any()):
            raise ValueError("the budgets do not cover the same items in the same order")
        items = ids[0]
        out[path.stem.removeprefix("budget=")] = total_cost(t, costs.base, share).to_numpy(np.float64).reshape(n, -1)
    return out


def _row(test: str, a: str, b: str, setting: str, difference: float, low: float, high: float, base: float, result: str, primary: bool = False, **more) -> dict:
    return {"test": test, "primary": primary, "a": a, "b": b, "setting": setting, "difference": difference, "ci_low": low, "ci_high": high,
            "relative": difference / base, "relative_low": low / base, "relative_high": high / base, "verdict": result, **more}  # fmt: skip


def accuracy_row(test: str, backtest_dir: Path, cfg: AuditConfig, levels) -> dict:
    """H1 or T1."""
    a, b = cfg.pair
    r = paired_wql(window_losses(backtest_dir, cfg.pair, cfg.window, levels), a, b, cfg.resamples, cfg.seed, cfg.confidence)
    more = {k: r[k] for k in ("value_a", "value_b", "n_items", "n_windows", "origins_better", "n_origins")}
    return _row(test, a, b, f"{cfg.window} wQL", r["difference"], r["ci_low"], r["ci_high"], r["value_b"], verdict(r["ci_low"], r["ci_high"]), True, **more)


def stock_row(savings: pd.DataFrame, cfg: AuditConfig, tau: float) -> tuple[dict, pd.DataFrame]:
    """T2 and the points behind it. ``savings``: trade-off tables of the simulation (positive = the reference saves stock)."""
    a, b = cfg.pair
    s = savings[(savings["reference"].astype(str) == a) & (savings["comparator"].astype(str) == b) & (savings["service"].astype(str) == "fill_rate")]
    result, m = less_stock(s, tau)
    row = _row("T2", a, b, f"stock saved at equal fill rate, units, tau {tau:g}", m["saving"], m["ci_low"], m["ci_high"], 1.0, result, True,
               points=int(s["saving"].notna().sum()), points_better=int((s["saving"] > 0).sum()), points_possible=len(s))  # fmt: skip
    return row, s.reset_index(drop=True)


def cost_rows(comparisons: pd.DataFrame, cfg: AuditConfig) -> list[dict]:
    """S2-S4 from the stress-test comparisons: random lead time, observed demand, registered planner."""
    c = comparisons[(comparisons["design"] == "random") & (comparisons["scenario"] == "base") & (comparisons["planner"] == cfg.planner)]
    tests = [("S2a", "NV", "U95", 0.0, -1), ("S2b", "NV", "U95", 0.5, 1), ("S3a", "RSS", "NV", 0.0, -1), ("S3b", "RSS", "NV", 0.5, -1), ("S4", "RSS+WO50", "RSS", 0.5, -1),
             ("(S4 at 0 %, report-only)", "RSS+WO50", "RSS", 0.0, -1)]  # fmt: skip
    rows = []
    for name, a, b, share, side in tests:
        r = c[(c["policy_a"] == a) & (c["policy_b"] == b) & np.isclose(c["write_off_share"], share)]
        if len(r) != 1:
            raise ValueError(f"{name}: expected one comparison, found {len(r)}")
        r = r.iloc[0]
        rows.append(_row(name, a, b, f"write-off {share:.0%}", r["difference"], r["ci_low"], r["ci_high"], r["cost_b"], verdict(r["ci_low"], r["ci_high"], side),
                         value_a=r["cost_a"], value_b=r["cost_b"]))  # fmt: skip
    return rows


def budget_rows(allocation_dir: Path, costs: CostConfig, stress: StressConfig, cfg: AuditConfig, method: str) -> list[dict]:
    """S5-S7. ``method`` decides nothing unless it is the registered one; rows of another method are marked report-only."""
    decides = method == cfg.allocation_method
    zero, half = (budget_costs(allocation_dir, method, w, costs) for w in (0.0, 0.5))
    seeds, n = zero[UNLIMITED].shape
    boot = TwoWayBootstrap(n, seeds, stress.resamples, stress.seed, stress.confidence)
    mean = lambda x: float(x.sum(axis=1).mean())  # noqa: E731
    limits = [k for k in zero if k != UNLIMITED]
    rows = []
    if decides:
        prop = budget_costs(allocation_dir, "PROP", 0.0, costs)
        part = [(k, *boot.interval((zero[k] - prop[k]).T), mean(prop[k])) for k in limits]
        won = sum(verdict(lo, hi) == PASS for _, _, lo, hi, _ in part)
        for k, d, lo, hi, base in part:
            rows.append(_row("S5", method, "PROP", f"budget {k} %, write-off 0%", d, lo, hi, base, verdict(lo, hi), overall=PASS if won == len(part) else f"partly, {won} of {len(part)}",
                             value_a=mean(zero[k]), value_b=base))  # fmt: skip
    mark = "" if decides else f" ({method}, report-only)"
    base = mean(zero[UNLIMITED])
    d, lo, hi = boot.interval((zero["90"] - zero[UNLIMITED]).T)
    rows.append(_row("S6" + mark, f"{method} at 90 %", f"{method}, no budget", "write-off 0%", d, lo, hi, base, equivalence(lo / base, hi / base, cfg.equivalence_margin),
                     value_a=mean(zero["90"]), value_b=base))  # fmt: skip
    level = str(cfg.s7_level)
    part = {k: boot.interval((half[level] - half[k]).T) for k in half if k != level}
    overall = lowest({k: mean(x) for k, x in half.items()}, {k: x[1:] for k, x in part.items()}, level)
    for k, (d, lo, hi) in part.items():
        rows.append(_row("S7" + mark, f"{method} at {level} %", f"{method}, no budget" if k == UNLIMITED else f"{method} at {k} %", "write-off 50%", d, lo, hi, mean(half[k]),
                         verdict(lo, hi), overall=overall, value_a=mean(half[level]), value_b=mean(half[k])))  # fmt: skip
    return rows


def calibration_row(criteria: pd.DataFrame, model: str) -> tuple[dict, pd.DataFrame]:
    """S1 = C2a and C2b of Phase 5, on the store's causal labels."""
    c = criteria[(criteria["model"] == model) & criteria["criterion"].isin(["C2a", "C2b"])].reset_index(drop=True)
    ok = c.groupby("criterion")["passed"].agg(["sum", "size"])
    if ok["size"].to_dict() != {"C2a": 16, "C2b": 8}:
        raise ValueError(f"unexpected number of calibration cells: {ok['size'].to_dict()}")
    row = {"test": "S1", "primary": False, "a": model, "b": "", "setting": "calibration gate", "points": 24, "points_better": int(ok["sum"].sum()),
           "verdict": PASS if c["passed"].all() else FAIL, "overall": f"{ok['sum']['C2a']}/16 and {ok['sum']['C2b']}/8"}  # fmt: skip
    return row, c


def store_tests(
    backtest_dir: Path, simulation_dir: Path, criteria: pd.DataFrame, stress_dir: Path, allocation_dir: Path, costs: CostConfig, stress: StressConfig,
    cfg: AuditConfig, levels, tau: float,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:  # fmt: skip
    """Every test of one store, T1 first; each is computed whatever the others say. Second value: the cells behind S1 and T2."""
    t2, points = stock_row(pd.read_parquet(Path(simulation_dir) / "tradeoff_secondary.parquet"), cfg, tau)
    s1, cells = calibration_row(criteria, cfg.pair[0])
    rows = [accuracy_row("T1", backtest_dir, cfg, levels), t2, s1, *cost_rows(pd.read_parquet(Path(stress_dir) / "comparisons.parquet"), cfg)]
    rows += budget_rows(allocation_dir, costs, stress, cfg, cfg.allocation_method)
    rows += budget_rows(allocation_dir, costs, stress, cfg, "CYC")
    t = pd.DataFrame(rows)
    small = t["value_b"].notna() & t["test"].str.match(r"S[2-7]") & (t["relative"].abs() < cfg.practical_threshold)
    t["too_small_to_matter"] = small
    return t, {"t2_points": points, "s1_cells": cells}
