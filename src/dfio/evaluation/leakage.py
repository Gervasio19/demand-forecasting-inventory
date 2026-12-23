"""Behavioural leakage check: a forecast must not change when the future changes.

The structural guards (holdout dropped at load, ``History`` holds read-only copies up to the
origin, ``History.at`` refuses later dates) stop honest code from *accidentally* seeing the
future. This check catches the rest, e.g. a model built with a handle to the full table: it
runs the same forecaster on the original data and on data whose sales after the origin are
replaced by random values, and requires bit-identical forecasts.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from dfio.config import SegmentConfig
from dfio.evaluation.data import BacktestData, future_at, history_at
from dfio.forecasting.base import Forecaster, ForecastSpec, LeakageError

ForecasterFactory = Callable[[BacktestData], Forecaster]


def perturb_future(data: BacktestData, origin: int, seed: int = 0) -> BacktestData:
    """Copy of ``data`` with every sale after 1-based day ``origin`` replaced by random counts."""
    rng = np.random.default_rng(seed)
    sales = data.sales.copy()
    tail = sales[:, origin:]
    sales[:, origin:] = rng.integers(0, 2 * int(tail.max(initial=1)) + 5, size=tail.shape)
    return data.replace_sales(sales)


def check_no_future_dependence(
    factory: ForecasterFactory,
    data: BacktestData,
    origin: int,
    spec: ForecastSpec,
    seg_cfg: SegmentConfig,
    fit_mask: str = "base",
    seed: int = 0,
) -> None:
    """Raise ``LeakageError`` if the forecast at ``origin`` depends on data after it."""
    outputs = []
    for d in (data, perturb_future(data, origin, seed)):
        sl = history_at(d, origin, fit_mask, seg_cfg)
        if len(sl.rows) == 0:
            raise ValueError("no eligible item at this origin")
        future = future_at(d, origin, spec.horizon, sl.rows)
        outputs.append(factory(d).fit_predict(sl.history, future, spec))
    for attr in ("mean", "q", "window_mean", "window_q"):
        if not np.array_equal(getattr(outputs[0], attr), getattr(outputs[1], attr)):
            raise LeakageError(f"forecast '{attr}' changed when data after the origin changed")
