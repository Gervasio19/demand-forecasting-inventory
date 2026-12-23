"""Weekly re-fit of every driver and the order-up-to targets it implies (D76–D79).

Each review reuses the Phase 3 harness unchanged: ``history_at`` hands the forecaster read-only
copies up to the review evening, ``validate_forecast`` checks the output contract, and the holdout
was already dropped when the panel was loaded. Only the 14-day (R + L) window quantiles are kept.

Reviews are independent of each other, so they are split over worker processes; results are put
back by review index and do not depend on ``n_jobs``.
"""

from __future__ import annotations

import dataclasses
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.config import BacktestConfig, SegmentConfig, SimulationConfig, WindowSpec
from dfio.evaluation.backtest import qcol, read_model
from dfio.evaluation.data import BacktestData, future_at, history_at
from dfio.forecasting.base import ForecastSpec, WindowDist, validate_forecast
from dfio.forecasting.registry import build_model, model_fit_masks
from dfio.inventory.policy import target_level


@dataclass(frozen=True)
class SimulationInputs:
    """Everything the simulator needs, for the items that enter by the last review.

    n items, V reviews, D simulated days (day 0 = the morning after the first review), K levels.
    """

    items: np.ndarray  # (n,) item_id
    review_dates: pd.DatetimeIndex  # (V,) forecast origins (Sundays)
    dates: pd.DatetimeIndex  # (D,)
    levels: tuple[float, ...]
    targets: dict[str, np.ndarray]  # driver -> (K, n, V) int32; 0 before the item enters
    entry: np.ndarray  # (n,) review index at which the item enters
    dormant: np.ndarray  # (n, V) causal dormant-at-review flag
    window_demand: np.ndarray  # (n, V) realised demand of the R + L days after each review (evaluation)
    demand: np.ndarray  # (n, D) observed sales
    price: np.ndarray  # (n, D) shelf price, NaN when unpriced
    closed: np.ndarray  # (D,) bool
    excluded_units: int  # demand of simulated days before the item entered
    n_never_entered: int
    fit_seconds: float = 0.0
    review_price: np.ndarray | None = None  # (n, V) last price known on the review evening


@dataclass(frozen=True)
class ReviewFit:
    """What one driver forecast at one review: S per level and, if kept, every window distribution."""

    target: np.ndarray  # (rows, K)
    dist: WindowDist | None = None  # (rows, W)


def review_spec(cfg: SimulationConfig, review_window: bool = False) -> ForecastSpec:
    """The R + L window; ``review_window`` adds the blocks of R days after it (tail coverage, D139)."""
    lengths = (cfg.protection, cfg.review_period) if review_window else (cfg.protection,)
    return ForecastSpec.build(cfg.protection, cfg.all_levels, [WindowSpec(f"{h}d", h) for h in lengths])


def _fit_reviews(
    data: BacktestData, reviews: list[int], cfg: SimulationConfig, bt_cfg: BacktestConfig, seg_cfg: SegmentConfig, keep_dist: bool
) -> list[tuple[int, np.ndarray, np.ndarray, dict[str, ReviewFit]]]:
    """(review, item rows, dormant flags, driver -> fit) for each review."""
    spec = review_spec(cfg, keep_dist)
    models = {name: build_model(name, bt_cfg) for name in cfg.drivers}
    out = []
    for origin in reviews:
        sl = history_at(data, origin, cfg.fit_mask, seg_cfg)
        future = future_at(data, origin, spec.horizon, sl.rows)
        s = {}
        for name, model in models.items():
            fc = model.fit_predict(sl.history, future, spec)
            validate_forecast(fc, len(sl.rows), future, spec, f"{name}@d_{origin}")
            s[name] = ReviewFit(target_level(fc.window_q[:, 0, :]).astype(np.int32), fc.window_dist if keep_dist else None)
        out.append((origin, sl.rows, sl.dormant_at_origin, s))
    return out


def fit_reviews(
    data: BacktestData, cfg: SimulationConfig, bt_cfg: BacktestConfig, seg_cfg: SegmentConfig, keep_dist: bool = False
) -> list[tuple[int, np.ndarray, np.ndarray, dict[str, ReviewFit]]]:
    """Forecast with every driver at every review, sorted by review; independent of ``n_jobs``."""
    if cfg.last_day > data.n_days:
        raise ValueError(f"the simulation needs day d_{cfg.last_day} but the data ends at d_{data.n_days} (holdout)")
    for name in cfg.drivers:
        if cfg.fit_mask not in model_fit_masks(name, bt_cfg):
            raise ValueError(f"driver {name!r} does not support the {cfg.fit_mask!r} fit mask")
    reviews = list(cfg.reviews)
    lean = dataclasses.replace(data, retro={})  # forecasters never receive retrospective flags
    jobs = max(1, min(cfg.n_jobs, len(reviews)))
    if jobs == 1:
        fitted = _fit_reviews(lean, reviews, cfg, bt_cfg, seg_cfg, keep_dist)
    else:
        chunks = [reviews[i::jobs] for i in range(jobs)]  # interleaved: later reviews have longer histories
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(_fit_reviews, lean, c, cfg, bt_cfg, seg_cfg, keep_dist) for c in chunks]
            fitted = [row for f in futures for row in f.result()]
    fitted.sort(key=lambda row: row[0])
    return fitted


def build_inputs(
    data: BacktestData, cfg: SimulationConfig, bt_cfg: BacktestConfig, seg_cfg: SegmentConfig
) -> SimulationInputs:
    """Fit every driver at every review and assemble the simulator inputs."""
    t0 = time.perf_counter()
    fitted = fit_reviews(data, cfg, bt_cfg, seg_cfg)
    n, v, k = len(data.items), len(fitted), len(cfg.all_levels)
    targets = {name: np.zeros((k, n, v), np.int32) for name in cfg.drivers}
    eligible = np.zeros((n, v), bool)
    dormant = np.zeros((n, v), bool)
    for r, (_, rows, dorm, s) in enumerate(fitted):
        eligible[rows, r] = True
        dormant[rows, r] = dorm
        for name in cfg.drivers:
            targets[name][:, rows, r] = s[name].target.T
    inputs = assemble_inputs(data, cfg, eligible, dormant, targets, cfg.all_levels)
    return dataclasses.replace(inputs, fit_seconds=time.perf_counter() - t0)


def assemble_inputs(
    data: BacktestData, cfg: SimulationConfig, eligible: np.ndarray, dormant: np.ndarray, targets: dict[str, np.ndarray], levels: tuple[float, ...]
) -> SimulationInputs:
    """Simulator inputs from (all items, V) flags and driver -> (K, all items, V) targets."""
    n, v = eligible.shape
    reviews = list(cfg.reviews)
    if (np.diff(eligible.astype(np.int8), axis=1) < 0).any():
        raise RuntimeError("an item left the assortment after entering")  # impossible: first sale is permanent
    keep = eligible.any(axis=1)
    entry = eligible.argmax(axis=1)

    lo, hi = cfg.first_review, cfg.last_day  # 0-based columns of days first_review+1 .. last_day
    demand = data.sales[:, lo:hi].astype(np.int32)
    if demand[:, data.closed[lo:hi]].any():
        raise ValueError("demand on a closure day must be 0")
    cum = np.concatenate([np.zeros((n, 1), np.int64), np.cumsum(demand, axis=1)], axis=1)
    starts = np.arange(v) * cfg.review_period
    window_demand = cum[:, starts + cfg.protection] - cum[:, starts]
    before = np.arange(hi - lo)[None, :] < entry[:, None] * cfg.review_period
    excluded = int(demand[before & keep[:, None]].sum() + demand[~keep].sum())
    price = data.price[:, lo:hi]
    if np.isnan(price[keep][~before[keep]]).any():
        raise ValueError("a simulated item-day has no price")
    return SimulationInputs(
        items=data.items.to_numpy()[keep].astype(str),
        review_dates=data.dates[[r - 1 for r in reviews]],
        dates=data.dates[lo:hi],
        levels=levels,
        targets={name: t[:, keep] for name, t in targets.items()},
        entry=entry[keep],
        dormant=dormant[keep],
        window_demand=window_demand[keep],
        demand=demand[keep],
        price=price[keep],
        closed=data.closed[lo:hi].copy(),
        excluded_units=excluded,
        n_never_entered=int((~keep).sum()),
        review_price=data.price[:, [r - 1 for r in reviews]][keep],
    )


def targets_frame(inputs: SimulationInputs) -> pd.DataFrame:
    """One row per (driver, review, item): S per level, dormant flag and realised window demand."""
    n, v = inputs.dormant.shape
    entered = (np.arange(v)[None, :] >= inputs.entry[:, None]).ravel()
    frames = []
    for name, s in inputs.targets.items():
        frame = {
            "driver": name,
            "review": np.tile(inputs.review_dates.to_numpy(), n),
            "item_id": np.repeat(inputs.items, v),
            "dormant_at_review": inputs.dormant.ravel(),
            "window_demand": inputs.window_demand.astype(np.int32).ravel(),
        }
        for k, lv in enumerate(inputs.levels):
            frame["s" + qcol(lv)[1:]] = s[k].ravel()
        frames.append(pd.DataFrame(frame)[entered])
    out = pd.concat(frames, ignore_index=True)
    return out.astype({"driver": "category", "item_id": "category"})


def crosscheck_phase3(inputs: SimulationInputs, backtest_dir: Path, fit_mask: str, protection: int = 14) -> dict:
    """Compare S with the saved Phase 3 window quantiles at shared origins and levels.

    Returns the number of compared and mismatching cells per driver (drivers without saved
    forecasts are skipped). The re-fit is the same model on the same history: any mismatch is a bug
    or a stale backtest directory.
    """
    result = {}
    row = pd.Series(np.arange(len(inputs.items)), index=inputs.items)
    for name, s in inputs.targets.items():
        try:
            w = read_model(backtest_dir, "forecasts_window", name)
        except FileNotFoundError:
            continue
        w = w[(w["window"] == f"{protection}d") & (w["block"] == 1) & (w["fit_mask"] == fit_mask)]
        w = w[w["origin"].isin(inputs.review_dates)]
        i = row.reindex(w["item_id"].astype(str)).to_numpy()
        r = inputs.review_dates.get_indexer(pd.DatetimeIndex(w["origin"]))
        compared = bad = 0
        for k, lv in enumerate(inputs.levels):
            if qcol(lv) in w:
                bad += int((target_level(w[qcol(lv)].to_numpy()) != s[k][i.astype(int), r]).sum())
                compared += len(w)
        result[name] = {"compared": compared, "mismatches": bad}
    return result
