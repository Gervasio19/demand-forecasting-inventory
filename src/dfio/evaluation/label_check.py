"""Phase 8, step 0: would causal ABC labels have changed any earlier pass / fail result? (D190)

The ABC labels of Phase 2 use revenue up to the last day of the table, holdout included (D184). Here
the checks that used them are repeated with labels built from sales up to one day only. Report-only:
the registered outcomes stand. Every check is first reproduced with the old labels, and the command
fails if that does not give the registered value.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.analysis.panel import Panel
from dfio.analysis.segments import abc_classes, last_full_weeks_mask
from dfio.config import BacktestConfig, LgbmConfig, SegmentConfig
from dfio.data.prepare import write_parquet
from dfio.evaluation.backtest import qcol, read_model
from dfio.evaluation.criteria import BASELINE, DAILY_BASELINE
from dfio.evaluation.data import BacktestData, future_at, history_at
from dfio.evaluation.origins import OriginSchedule
from dfio.evaluation.scoreboard import CALIBRATION_TOLERANCE, calibration_check, score_model
from dfio.forecasting.base import ForecastSpec
from dfio.forecasting.registry import build_model
from dfio.forecasting.select_head import rehearse_heads

GATE_MODELS = {"D66": ("ses", "ma28_dow", "tsb"), "C2a": ("lgbm",)}
OLD_HEADS = ("ses_indep", "ma28_dow_indep", "tsb_indep")  # the window head D61 was decided on
C4_METRICS = (("7d", "wql_mean", BASELINE), ("14d", "wql_mean", BASELINE), ("daily", "rmsse_mean", DAILY_BASELINE))
COLUMNS = ["rule", "model", "check", "abc_class", "old_value", "new_value", "old_threshold", "new_threshold", "old_pass", "new_pass"]


class LabelCheckError(RuntimeError):
    """The registered value could not be reproduced with the old labels."""


def causal_abc(data: BacktestData, day: int, cfg: SegmentConfig) -> np.ndarray:
    """ABC class per item from revenue in the last full Walmart weeks that end by 1-based ``day``."""
    if data.dates[0].dayofweek != 5:
        raise ValueError("the data must start on a Saturday, the first day of a Walmart week")
    if not 7 * cfg.abc_window_weeks <= day <= data.n_days:
        raise ValueError(f"d_{day} leaves no {cfg.abc_window_weeks} full weeks or is after the last day read")
    weeks = 11101 + np.arange(day) // 7  # labels only; weeks are 7-day blocks from the first Saturday
    panel = Panel(data.items, data.dates[:day], weeks, data.sales[:, :day], data.active[:, :day], data.price[:, :day])
    use = last_full_weeks_mask(panel, cfg.abc_window_weeks)
    revenue = np.nansum(panel.sales[:, use] * panel.price[:, use].astype(np.float64), axis=1)
    return abc_classes(pd.Series(revenue, index=data.items.astype(str)), cfg.abc_cuts).astype(str).to_numpy()


def _with_labels(segments: pd.DataFrame, labels: np.ndarray, items: pd.Index) -> pd.DataFrame:
    new = pd.Series(labels, index=items.astype(str))
    ids = segments["item_id"].astype(str)
    return pd.DataFrame({"item_id": ids.to_numpy(), "abc_class": new.reindex(ids).to_numpy()})


def _pair(old: pd.DataFrame, new: pd.DataFrame, on: list[str]) -> pd.DataFrame:
    return old.merge(new, on=on, suffixes=("_old", "_new"), validate="one_to_one")


def _model_tables(folder: Path, model: str, segments: pd.DataFrame, bt: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(scoreboard, calibration) of one model with the given labels, primary scenario only."""
    only = dataclasses.replace(bt, slices=("abc_class",), scenarios=tuple(s for s in bt.scenarios if s.name == bt.primary_scenario))
    origins = pd.read_parquet(folder / "item_origin.parquet")
    rows = score_model(model, read_model(folder, "forecasts_daily", model), read_model(folder, "forecasts_window", model), origins, segments, only)
    return pd.DataFrame(rows["scoreboard"]), pd.DataFrame(rows["calibration"])


def _assert_saved(now: pd.DataFrame, saved: pd.DataFrame, keys: list[str], values: list[str], what: str) -> None:
    saved = saved.astype({k: now[k].dtype for k in keys})
    both = now.merge(saved, on=keys, suffixes=("", "_saved"), how="left", validate="one_to_one")
    for v in values:
        if not np.allclose(both[v], both[f"{v}_saved"], rtol=0, atol=1e-12, equal_nan=True):
            raise LabelCheckError(f"{what}: the old labels do not reproduce the saved {v}")


def backtest_checks(
    folders: dict[str, Path], old: pd.DataFrame, new: pd.DataFrame, bt: BacktestConfig, log: Callable[[str], None] = print
) -> pd.DataFrame:
    """D66, C2a and C4 from the saved forecasts. ``folders``: model -> backtest directory."""
    keep_cal, keep_sb = {"old": {}, "new": {}}, {"old": {}, "new": {}}
    for model, folder in folders.items():
        for name, seg in (("old", old), ("new", new)):
            sb, cal = _model_tables(folder, model, seg, bt)
            keep_sb[name][model] = sb
            keep_cal[name][model] = calibration_check(cal, bt.primary_scenario, levels=bt.headline_levels)
        now = keep_cal["old"][model]
        _assert_saved(now, pd.read_parquet(folder / "calibration_check.parquet"), ["model", "resolution", "level", "slice_dim", "slice_value"],
                      ["cov_upper", "under"], model)  # fmt: skip
        keys = ["scenario", "resolution", "slice_dim", "slice_value", "model", "metric"]
        _assert_saved(keep_sb["old"][model], pd.read_parquet(folder / "scoreboard.parquet"), keys, ["value"], model)
        log(f"  {model}: registered values reproduced")
    rows = []
    for rule, models in GATE_MODELS.items():
        for model in (m for m in models if m in folders):
            t = _pair(*(keep_cal[k][model] for k in ("old", "new")), ["resolution", "level", "slice_dim", "slice_value"])
            for r in t[t["slice_dim"] == "abc_class"].itertuples():
                gate = r.level - CALIBRATION_TOLERANCE
                rows.append((rule, model, f"{r.resolution} q{r.level:g} P(y<=q)", r.slice_value, r.cov_upper_old, r.cov_upper_new, gate, gate,
                             not r.under_old, not r.under_new))  # fmt: skip

    def value(which, model, resolution, metric, cls):
        s = keep_sb[which][model]
        return float(s[(s["resolution"] == resolution) & (s["slice_value"] == cls) & (s["metric"] == metric)]["value"].iloc[0])

    for resolution, metric, base in C4_METRICS:
        for cls in "ABC":
            v = {(w, m): value(w, m, resolution, metric, cls) for w in ("old", "new") for m in ("lgbm", base)}
            o, n, bo, bn = v["old", "lgbm"], v["new", "lgbm"], v["old", base], v["new", base]
            rows.append(("C4", "lgbm", f"{resolution} {metric} < {base}", cls, o, n, bo, bn, o < bo, n < bn))
    return pd.DataFrame(rows, columns=COLUMNS)


def old_head_checks(data: BacktestData, old: pd.DataFrame, new: pd.DataFrame, bt: BacktestConfig, seg_cfg: SegmentConfig, models=OLD_HEADS) -> pd.DataFrame:
    """D61: coverage of the 7, 14 and 28-day quantiles of the first window head, overall and per class."""
    spec = ForecastSpec.build(bt.horizon, bt.quantiles, bt.windows)
    blocks = [(i, b.name) for i, b in enumerate(spec.blocks) if b.block == 1]
    label = {k: s.set_index(s["item_id"].astype(str))["abc_class"].astype(str) for k, s in (("old", old), ("new", new))}
    parts = []
    fitted = {m: build_model(m, bt) for m in models}
    for origin in OriginSchedule.from_config(bt).origins:
        sl = history_at(data, origin, "base", seg_cfg)
        future = future_at(data, origin, spec.horizon, sl.rows)
        actual = data.sales[sl.rows, origin : origin + spec.horizon].astype(np.float64) @ spec.block_matrix().T
        ids = sl.history.item_ids.astype(str)
        for m, model in fitted.items():
            q = model.fit_predict(sl.history, future, spec).window_q
            for i, name in blocks:
                part = {"model": m, "window": name, "old": label["old"].reindex(ids).to_numpy(), "new": label["new"].reindex(ids).to_numpy()}
                parts.append(pd.DataFrame(part | {qcol(lv): actual[:, i] <= q[:, i, spec.levels.index(lv)] for lv in bt.headline_levels}))
    cells = pd.concat(parts, ignore_index=True)
    rows = []
    for (m, window), g in cells.groupby(["model", "window"]):
        for lv in bt.headline_levels:
            covered, gate = g[qcol(lv)], lv - CALIBRATION_TOLERANCE
            o, n = covered.groupby(g["old"]).mean(), covered.groupby(g["new"]).mean()
            o["all"] = n["all"] = covered.mean()
            for cls in ("all", *"ABC"):
                ok = [bool(x[cls] >= gate - 1e-12) for x in (o, n)]
                rows.append(("D61", m, f"{window} q{lv:g} P(y<=q)", cls, o[cls], n[cls], gate, gate, *ok))
    return pd.DataFrame(rows, columns=COLUMNS)


def rehearsal_checks(
    data: BacktestData, labels: dict[str, pd.DataFrame], cfg: LgbmConfig, bt: BacktestConfig, seg_cfg: SegmentConfig, registered: Path,
    log: Callable[[str], None] = print,
) -> tuple[pd.DataFrame, dict[str, dict]]:  # fmt: skip
    """D104 (base head) and D119 (both heads). ``labels`` must hold ``old``; each other entry is compared with it."""
    results = {}
    for name, seg in labels.items():
        results[name] = rehearse_heads(data, seg, cfg, bt, seg_cfg, lambda m: None)
        log(f"  rehearsal with {name} labels: {results[name]['selection']['selected']} head selected")
        if name == "old":
            saved = json.loads(Path(registered).read_text(encoding="utf-8"))
            for head, table in saved["calibration"].items():
                keys = ["window", "level", "slice_dim", "slice_value"]
                _assert_saved(results["old"]["calibration"][head], pd.DataFrame(table), keys, ["cov_upper", "broken"], f"rehearsal, {head} head")
            if results["old"]["selection"] != saved["selection"]:
                raise LabelCheckError("the old labels do not reproduce the registered head selection")
    rows = []
    for name in (n for n in labels if n != "old"):
        for head in ("base", "hurdle"):
            t = _pair(*(results[k]["calibration"][head] for k in ("old", name)), ["window", "level", "slice_dim", "slice_value"])
            rule = "D104" if head == "base" else "D119"
            for r in t[t["slice_dim"] == "abc_class"].itertuples():
                limit = r.level - cfg.rehearsal_max_shortfall
                rows.append((f"{rule} ({name})", f"lgbm, {head} head", f"{r.window} q{r.level:g} P(y<=q)", r.slice_value, r.cov_upper_old,
                             r.cov_upper_new, limit, limit, not r.broken_old, not r.broken_new))  # fmt: skip
    return pd.DataFrame(rows, columns=COLUMNS), {k: v["selection"] for k, v in results.items()}


@dataclass
class LabelReport:
    out_dir: Path
    checks: pd.DataFrame
    moves: pd.DataFrame  # items by old and new class
    selections: dict[str, dict]

    @property
    def changed(self) -> pd.DataFrame:
        return self.checks[self.checks["old_pass"] != self.checks["new_pass"]]


def check_labels(
    data: BacktestData, segments: pd.DataFrame, bt: BacktestConfig, seg_cfg: SegmentConfig, lgbm: LgbmConfig, day: int, folders: dict[str, Path],
    registered: Path, out_dir: Path, log: Callable[[str], None] = print,
) -> LabelReport:  # fmt: skip
    """Repeat every check with ABC labels from sales up to ``day`` and write the comparison."""
    ids = data.items
    old = segments[["item_id", "abc_class"]].astype(str)
    causal = causal_abc(data, day, seg_cfg)
    new = _with_labels(segments, causal, ids)
    before = old.set_index("item_id")["abc_class"].reindex(ids.astype(str)).to_numpy()
    moves = pd.crosstab(pd.Series(before, name="old"), pd.Series(causal, name="new"))
    log(f"labels up to d_{day}: {int((before != causal).sum())} of {len(ids)} items change class")
    first = min(lgbm.rehearsal_origins)  # the rehearsal itself starts before ``day``
    early = _with_labels(segments, causal_abc(data, first, seg_cfg), ids)
    parts = [old_head_checks(data, old, new, bt, seg_cfg), backtest_checks(folders, old, new, bt, log)]
    rehearsal, selections = rehearsal_checks(data, {"old": old, f"d_{day}": new, f"d_{first}": early}, lgbm, bt, seg_cfg, registered, log)
    checks = pd.concat([*parts, rehearsal], ignore_index=True)
    write_parquet(checks, Path(out_dir) / "checks.parquet")
    write_parquet(moves.stack().rename("items").reset_index(), Path(out_dir) / "class_moves.parquet")
    return LabelReport(Path(out_dir), checks, moves, selections)
