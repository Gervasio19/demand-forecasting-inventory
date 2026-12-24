"""Window distributions of every review under each demand scenario (D162, D164).

Reviews before the shock see the same past in every scenario, so they are forecast once.
"""

from __future__ import annotations

import dataclasses
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from dfio.config import BacktestConfig, SegmentConfig, SimulationConfig, StressConfig
from dfio.evaluation.data import BacktestData, history_at
from dfio.evaluation.known import KnownAhead
from dfio.forecasting.base import WindowDist, validate_forecast
from dfio.forecasting.frozen import FrozenLightGBM, check_no_future, model_remap, window_spec
from dfio.forecasting.registry import build_model
from dfio.inventory.newsvendor import quantile_target
from dfio.inventory.policy import target_level
from dfio.simulation.shocks import shocked_sales

DIST_FIELDS = tuple(f.name for f in dataclasses.fields(WindowDist))


@dataclass(frozen=True)
class ScenarioPanel:
    """What the planner knows at every review of one demand scenario, on (all items, V) grids."""

    sales: np.ndarray  # (n, T) sales of the scenario
    entered: np.ndarray
    dormant: np.ndarray
    dists: tuple[WindowDist, ...]  # one per window, block 1
    checked: int  # quantiles recomputed from the parameters and compared


def _fit(data: BacktestData, known: KnownAhead, reviews, cfg: StressConfig, levels, bt: BacktestConfig, seg: SegmentConfig, remap) -> list:
    spec = window_spec(cfg.windows, levels)
    model = FrozenLightGBM.of(build_model(cfg.driver, bt), remap)
    out = []
    for origin in reviews:
        sl = history_at(data, origin, "base", seg)
        check_no_future(sl.history, origin)
        future = known.future(origin, spec.horizon, sl.rows)
        fc = model.fit_predict(sl.history, future, spec)
        validate_forecast(fc, len(sl.rows), future, spec, f"{cfg.driver}@d_{origin}")
        checked = 0
        for i in range(len(spec.blocks)):
            d = WindowDist(*(getattr(fc.window_dist, f)[:, i] for f in DIST_FIELDS))
            for k, tau in enumerate(levels):
                if (quantile_target(d, tau) != target_level(fc.window_q[:, i, k])).any():
                    raise ValueError(f"d_{origin}: the {spec.blocks[i].name} distribution does not reproduce its quantile at {tau}")
                checked += len(sl.rows)
        out.append((origin, sl.rows, sl.dormant_at_origin, fc.window_dist, checked))
    return out


def fit_scenario(
    data: BacktestData, known: KnownAhead, scenario: str, sim: SimulationConfig, cfg: StressConfig, bt: BacktestConfig, seg: SegmentConfig,
    base: ScenarioPanel | None = None,
) -> ScenarioPanel:  # fmt: skip
    """Forecast every review of a scenario; ``base`` supplies the reviews before the shock."""
    reviews = list(sim.reviews)
    sales = shocked_sales(data.sales, data.closed, cfg, scenario)
    current = dataclasses.replace(data, sales=sales, retro={})
    shocked = cfg.scenarios[scenario] != 0
    todo, remap = reviews, {}
    if shocked:
        if base is None:
            raise ValueError("a shocked scenario needs the base panel")
        todo = [r for r in reviews if r >= cfg.shock_first]
        last = reviews[-1]
        remap = model_remap(
            build_model(cfg.driver, bt), history_at(data, last, "base", seg).history, history_at(current, last, "base", seg).history, cfg.shock_first
        )
    jobs = max(1, min(cfg.n_jobs, len(todo)))
    args = (cfg, sim.all_levels, bt, seg, remap)
    if jobs == 1:
        fitted = _fit(current, known, todo, *args)
    else:
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(_fit, current, known, todo[i::jobs], *args) for i in range(jobs)]
            fitted = [row for f in futures for row in f.result()]

    n, v, w = len(data.items), len(reviews), len(cfg.windows)
    entered, dormant = np.zeros((n, v), bool), np.zeros((n, v), bool)
    grids = {f: np.zeros((w, n, v), bool if f == "hurdle" else np.float64) for f in DIST_FIELDS}
    grids["d"][:] = 1.0
    checked = 0
    if shocked:
        early = [r not in set(todo) for r in reviews]
        entered[:, early], dormant[:, early] = base.entered[:, early], base.dormant[:, early]
        for f in DIST_FIELDS:
            grids[f][:, :, early] = np.stack([getattr(d, f) for d in base.dists])[:, :, early]
    for origin, rows, dorm, dist, c in fitted:
        r = reviews.index(origin)
        entered[rows, r], dormant[rows, r] = True, dorm
        for f in DIST_FIELDS:
            grids[f][:, rows, r] = getattr(dist, f).T
        checked += c
    return ScenarioPanel(sales, entered, dormant, tuple(WindowDist(*(grids[f][i] for f in DIST_FIELDS)) for i in range(w)), checked)
