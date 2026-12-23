"""Hyperparameter selection and rehearsal of the LightGBM forecaster (D103, D104).

Everything here works on ``data_until(data, anchor)``: the panel ends on the first backtest origin,
so no tuning code path can read a day that the backtest scores.

**Tuning.** A fold is a training cutoff c. The model trained on data ≤ c forecasts from c, and the
score is the wQL of the first 14-day block (mean over the quantile levels). To rank mean models
without building out-of-fold residuals for each of them, the window dispersion is one d_W per
category × dormant state, estimated on the fold itself. That is optimistic in level but the same for
every candidate; it is not used by the final forecaster.

1. ``n_configs`` configurations drawn without replacement from the grid, on the screening folds;
2. the best ``n_finalists`` on all folds;
3. the winner keeps its parameters for bucket 2, which only selects its number of rounds, on days
   15–28.

Each configuration is trained once with the largest number of rounds; the smaller ones are read
from the same model. Ties go to fewer rounds, then to the configuration drawn first.

**Rehearsal.** The complete forecaster with the frozen values, at three origins before the backtest.
It is a bug check with a stop rule, not evidence.
"""

from __future__ import annotations

import itertools
import json
import multiprocessing as mp
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.config import BacktestConfig, FrozenParams, LgbmConfig, SegmentConfig
from dfio.evaluation.data import BacktestData, data_until, future_at, history_at
from dfio.evaluation.metrics import wql
from dfio.features.builder import BUCKETS, FeatureSource, Lookahead, feature_names
from dfio.forecasting.base import ForecastSpec, FutureCalendar, History, validate_forecast
from dfio.forecasting.heads import nb1_quantiles
from dfio.forecasting.lgbm import DiskCache, LightGBMForecaster, TrainedModel, TrainSpec, history_digests, train_model

STATES = ("not_dormant", "dormant")


def draw_configs(cfg: LgbmConfig) -> list[dict]:
    """``n_configs`` distinct points of the grid, in a fixed random order."""
    names = list(cfg.space)
    grid = [dict(zip(names, values, strict=True)) for values in itertools.product(*cfg.space.values())]
    if cfg.n_configs > len(grid):
        raise ValueError(f"n_configs {cfg.n_configs} is larger than the grid ({len(grid)})")
    pick = np.random.default_rng(cfg.tuning_seed).permutation(len(grid))[: cfg.n_configs]
    return [grid[i] for i in pick]


def config_spec(cfg: LgbmConfig, config: dict, bucket_index: int) -> TrainSpec:
    params = {k: v for k, v in config.items() if k != "item_id"}
    return TrainSpec(
        {**cfg.base_params, **params},
        max(cfg.round_grid),
        BUCKETS[bucket_index],
        feature_names(item_id=config["item_id"]),
        cfg.train_weeks,
        cfg.train_seed,
    )


def _window_means(history: History, future: FutureCalendar, spec: TrainSpec, rounds: tuple[int, ...], path: Path) -> None:
    """Train once; store the (n, len(rounds)) mean demand of the bucket's 14 days for every round count."""
    model = TrainedModel.loads(train_model(history, spec))
    lo, hi = spec.bucket
    t = history.sales.shape[1]
    x = FeatureSource(history).rows(t, range(lo, hi + 1), Lookahead.from_future(future, hi), model.vocab)
    n, steps, k = x.shape
    is_open = ~np.asarray(future.is_closed)[lo - 1 : hi]
    out = [
        np.where(is_open, model.predict(x.reshape(-1, k), num_iteration=r).reshape(n, steps), 0.0).sum(axis=1) for r in rounds
    ]
    DiskCache(path.parent).array(path, lambda: np.stack(out, axis=1))


def fold_score(y: np.ndarray, mean: np.ndarray, cats: np.ndarray, dormant: np.ndarray, levels, max_d: float = 100.0) -> float:
    """Mean wQL over ``levels`` with one NB1 dispersion per category × state, fitted on these cells."""
    y, mean = np.asarray(y, np.float64), np.asarray(mean, np.float64)
    d = np.ones(len(y))
    for c in np.unique(cats):
        for state in (False, True):
            k = (cats == c) & (dormant == state)
            if mean[k].sum() > 0:
                d[k] = np.clip(((y[k] - mean[k]) ** 2).sum() / mean[k].sum(), 1.0, max_d)
    q = nb1_quantiles(mean, d, levels)
    return float(np.mean([wql(y, q[:, i], lv) for i, lv in enumerate(levels)]))


class Tuner:
    def __init__(self, data: BacktestData, cfg: LgbmConfig, seg_cfg: SegmentConfig, levels, log: Callable[[str], None] = print):
        self.data = data_until(data, cfg.anchor)
        self.cfg, self.levels, self.log = cfg, tuple(levels), log
        self.cache = DiskCache(cfg.cache_dir)
        self.folds = {}
        for c in cfg.tuning_folds:
            sl = history_at(self.data, c, "base", seg_cfg)
            digest = history_digests(sl.history, [c])[c]
            self.folds[c] = (sl, future_at(self.data, c, BUCKETS[-1][1], sl.rows), digest)

    def _path(self, spec: TrainSpec, fold: int) -> Path:
        f = self.folds[fold][1]
        ahead = [f.price.tobytes(), *(a.tobytes() for a in (np.asarray(f.is_closed), f.days.snap, f.days.event_name, f.days.event_type))]
        return self.cache.path("tuning", self.folds[fold][2], spec.key(), str(self.cfg.round_grid), *ahead)

    def _run(self, jobs: list[tuple[TrainSpec, int]]) -> None:
        """Compute missing jobs, ``cfg.processes`` at a time; finished ones survive an interruption."""
        jobs = [(s, c, self._path(s, c)) for s, c in jobs]
        jobs = [(s, c, p) for s, c, p in jobs if not p.is_file()]
        t0 = time.perf_counter()
        args = ((self.folds[c][0].history, self.folds[c][1], s, self.cfg.round_grid, p) for s, c, p in jobs)
        if self.cfg.processes <= 1:
            for i, a in enumerate(args, 1):
                _window_means(*a)
                self.log(f"  fit {i}/{len(jobs)}, {time.perf_counter() - t0:.0f}s elapsed")
            return
        with ProcessPoolExecutor(self.cfg.processes, mp_context=mp.get_context("spawn")) as pool:
            pending = []
            done = 0
            for a in args:
                pending.append(pool.submit(_window_means, *a))
                if len(pending) >= 2 * self.cfg.processes:  # bound the histories in flight
                    pending.pop(0).result()
                    done += 1
                    self.log(f"  fit {done}/{len(jobs)}, {time.perf_counter() - t0:.0f}s elapsed")
            for job in pending:
                job.result()

    def scores(self, spec: TrainSpec, fold: int) -> np.ndarray:
        """(len(round_grid),) wQL of one fold."""
        means = self.cache.array(self._path(spec, fold), lambda: _missing(fold))
        sl = self.folds[fold][0]
        lo, hi = spec.bucket
        y = self.data.sales[sl.rows, fold + lo - 1 : fold + hi].sum(axis=1)
        cats = sl.history.cat_ids.astype(str)
        return np.array([fold_score(y, means[:, i], cats, sl.dormant_at_origin, self.levels) for i in range(means.shape[1])])

    def evaluate(self, configs: dict[int, dict], folds: tuple[int, ...], bucket_index: int = 0) -> list[dict]:
        """Per configuration: fold scores, mean score per round count and the best round count."""
        specs = {i: config_spec(self.cfg, c, bucket_index) for i, c in configs.items()}
        self._run([(s, f) for f in folds for s in specs.values()])
        out = []
        for i, s in specs.items():
            per_fold = np.stack([self.scores(s, f) for f in folds])
            mean = per_fold.mean(axis=0)
            best = int(np.argmin(mean))  # first minimum = fewest rounds
            out.append(
                {
                    "config": i, **configs[i], "rounds": self.cfg.round_grid[best], "score": float(mean[best]),
                    "fold_scores": {f"d_{f}": float(v) for f, v in zip(folds, per_fold[:, best], strict=True)},
                    "score_by_rounds": {str(r): float(v) for r, v in zip(self.cfg.round_grid, mean, strict=True)},
                }
            )  # fmt: skip
        return sorted(out, key=lambda r: (r["score"], r["config"]))

    def run(self) -> dict:
        t0 = time.perf_counter()
        configs = dict(enumerate(draw_configs(self.cfg)))
        self.log(f"screening {len(configs)} configurations on folds {_days(self.cfg.screen_folds)}")
        screen = self.evaluate(configs, self.cfg.screen_folds)
        finalists = {r["config"]: configs[r["config"]] for r in screen[: self.cfg.n_finalists]}
        self.log(f"finalists {sorted(finalists)} on folds {_days(self.cfg.tuning_folds)}")
        final = self.evaluate(finalists, self.cfg.tuning_folds)
        win = final[0]
        self.log(f"winner: configuration {win['config']}; choosing the rounds of days 15-28")
        second = self.evaluate({win["config"]: configs[win["config"]]}, self.cfg.tuning_folds, bucket_index=1)[0]
        chosen = configs[win["config"]]
        frozen = {
            "params": {k: v for k, v in chosen.items() if k != "item_id"},
            "rounds": [win["rounds"], second["rounds"]],
            "item_id": chosen["item_id"],
        }
        return {
            "last_day_used": f"d_{self.data.n_days}", "metric": "wQL of the 14-day block, mean over levels and folds",
            "levels": list(self.levels), "screen": screen, "final": final, "bucket2": second, "frozen": frozen,
            "runtime_s": round(time.perf_counter() - t0, 1),
        }  # fmt: skip


def _missing(fold: int):
    raise RuntimeError(f"no tuning result for fold d_{fold}")


def _days(folds) -> str:
    return ", ".join(f"d_{f}" for f in folds)


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def calibration_cells(cells: pd.DataFrame, slices: list[str], max_shortfall: float) -> pd.DataFrame:
    """P(y < q) and P(y ≤ q) per window × level × slice; ``broken`` = more than ``max_shortfall`` below τ."""
    rows = []
    for (window, level), g in cells.groupby(["window", "level"]):
        groups = [("all", "all", g)] + [(dim, str(v), s) for dim in slices for v, s in g.groupby(dim)]
        for dim, value, s in groups:
            lo, hi = float((s["y"] < s["q"]).mean()), float((s["y"] <= s["q"]).mean())
            rows.append((window, level, dim, value, len(s), lo, hi, hi < level - max_shortfall - 1e-12))
    return pd.DataFrame(rows, columns=["window", "level", "slice_dim", "slice_value", "n", "cov_lower", "cov_upper", "broken"])


def rehearse(
    data: BacktestData, segments: pd.DataFrame, cfg: LgbmConfig, bt: BacktestConfig, seg_cfg: SegmentConfig,
    log: Callable[[str], None] = print, frozen: FrozenParams | None = None,
) -> tuple[pd.DataFrame, dict]:  # fmt: skip
    """Run the frozen forecaster at the rehearsal origins; returns (calibration table, summary)."""
    from dfio.forecasting.registry import build_model

    data = data_until(data, cfg.anchor)
    spec = ForecastSpec.build(bt.horizon, bt.quantiles, bt.windows)
    models = {
        "lgbm": LightGBMForecaster(
            dispersion_clip=bt.dispersion_clip, window_params=bt.window_params, config=cfg, segment_config=seg_cfg, frozen=frozen
        ),
        "ses": build_model("ses", bt),
    }
    abc = segments.set_index(segments["item_id"].astype(str))["abc_class"].astype(str)
    blocks = [(i, b.name) for i, b in enumerate(spec.blocks) if b.block == 1 and b.name in ("7d", "14d")]
    cells, wqls = [], {m: [] for m in models}
    for origin in cfg.rehearsal_origins:
        t0 = time.perf_counter()
        sl = history_at(data, origin, "base", seg_cfg)
        future = future_at(data, origin, spec.horizon, sl.rows)
        actual = data.sales[sl.rows, origin : origin + spec.horizon].astype(np.float64) @ spec.block_matrix().T
        for name, model in models.items():
            fc = model.fit_predict(sl.history, future, spec)
            validate_forecast(fc, len(sl.rows), future, spec, f"rehearsal {name} d_{origin}")
            i14 = next(i for i, b in blocks if b == "14d")
            wqls[name].append((actual[:, i14], fc.window_q[:, i14]))
            if name != "lgbm":
                continue
            for i, window in blocks:
                for j, level in enumerate(spec.levels):
                    if level in bt.headline_levels:
                        cells.append(
                            pd.DataFrame(
                                {
                                    "origin": origin, "window": window, "level": level, "y": actual[:, i], "q": fc.window_q[:, i, j],
                                    "abc_class": abc.reindex(sl.history.item_ids.astype(str)).to_numpy(),
                                    "state": np.where(sl.dormant_at_origin, STATES[1], STATES[0]),
                                }
                            )
                        )  # fmt: skip
        log(f"  origin d_{origin}: {len(sl.rows)} items, {time.perf_counter() - t0:.0f}s")
    table = calibration_cells(pd.concat(cells, ignore_index=True), ["abc_class", "state"], cfg.rehearsal_max_shortfall)
    summary = {"broken_cells": int(table["broken"].sum()), "cells": len(table)}
    for name, parts in wqls.items():
        y, q = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        summary[f"wql_14d_{name}"] = float(np.mean([wql(y, q[:, j], lv) for j, lv in enumerate(spec.levels)]))
    return table, summary
