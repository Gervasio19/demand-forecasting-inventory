"""Leakage guard: structural (copies, read-only, holdout dropped) and behavioural (oracle)."""

import numpy as np
import pytest
from helpers import make_backtest_data

from dfio.config import WindowSpec, load_segment_config
from dfio.evaluation.data import future_at, history_at
from dfio.evaluation.leakage import check_no_future_dependence
from dfio.forecasting.base import (
    Forecast,
    ForecastContractError,
    Forecaster,
    ForecastSpec,
    History,
    LeakageError,
    validate_forecast,
)

SEG = load_segment_config()
SPEC = ForecastSpec.build(7, (0.5, 0.9), [WindowSpec("7d", 7)])


def _data(n_items=4, n_days=120, holdout_start=None):
    rng = np.random.default_rng(3)
    sales = rng.poisson(2.0, (n_items, n_days))
    sales[:, 0] = 1
    return make_backtest_data(sales, holdout_start=holdout_start)


def _flat_forecast(level: np.ndarray, future, spec) -> Forecast:
    n = len(level)
    mean = np.repeat(level[:, None], spec.horizon, axis=1) * ~future.is_closed[None, :]
    q = np.repeat(mean[:, :, None], len(spec.levels), axis=2)
    wm = mean @ spec.block_matrix().T
    wq = np.repeat(wm[:, :, None], len(spec.levels), axis=2)
    return Forecast(mean, q, wm, wq.reshape(n, len(spec.blocks), len(spec.levels)))


class LastValue(Forecaster):
    name = "last_value"

    def fit_predict(self, history, future, spec):
        return _flat_forecast(history.sales[:, -1], future, spec)


class Peeker(Forecaster):
    """Tries to read the day after the origin through the public accessor."""

    def fit_predict(self, history, future, spec):
        return _flat_forecast(history.at(future.dates[0]), future, spec)


class Oracle(Forecaster):
    """Cheats: holds the full sales matrix from construction and returns the actuals."""

    def __init__(self, data):
        self.data = data

    def fit_predict(self, history, future, spec):
        rows = self.data.items.get_indexer(history.item_ids)
        lo = self.data.dates.get_loc(future.dates[0])
        actual = self.data.sales[rows, lo : lo + spec.horizon].astype(float)
        return _flat_forecast(actual.mean(axis=1), future, spec)


def test_history_is_a_read_only_copy_ending_at_origin():
    data = _data()
    sl = history_at(data, 60, "base", SEG)
    h = sl.history
    assert h.sales.shape == (4, 60) and h.origin == data.dates[59]
    assert not np.shares_memory(h.sales, data.sales)
    assert h.sales.base is None and h.fit_mask.base is None
    with pytest.raises(ValueError):
        h.sales[0, 0] = 99


def test_history_refuses_views_and_future_dates():
    data = _data()
    view = data.sales[:, :10].astype(float)[:, :5]  # a view of a larger array
    with pytest.raises(LeakageError):
        History(np.array(["a"] * 4, object), np.array(["F"] * 4, object), data.dates[:5], view, view > 0)
    h = history_at(data, 60, "base", SEG).history
    with pytest.raises(LeakageError):
        h.at(data.dates[60])
    np.testing.assert_array_equal(h.at(data.dates[59]), data.sales[:, 59])


def test_holdout_is_dropped_at_load():
    data = _data(n_days=120, holdout_start=101)
    assert data.n_days == 100
    with pytest.raises(ValueError):
        future_at(data, 95, 7)  # horizon would reach the holdout


def test_peeking_forecaster_raises():
    data = _data()
    sl = history_at(data, 60, "base", SEG)
    with pytest.raises(LeakageError):
        Peeker().fit_predict(sl.history, future_at(data, 60, 7), SPEC)


def test_honest_model_passes_and_oracle_is_detected():
    data = _data()
    check_no_future_dependence(lambda d: LastValue(), data, 60, SPEC, SEG)
    with pytest.raises(LeakageError, match="changed"):
        check_no_future_dependence(Oracle, data, 60, SPEC, SEG)


def test_items_not_yet_sold_are_excluded():
    sales = np.ones((3, 50), int)
    sales[2, :30] = 0
    data = make_backtest_data(sales)
    sl = history_at(data, 20, "base", SEG)
    assert list(sl.rows) == [0, 1] and sl.n_not_launched == 1
    assert len(history_at(data, 40, "base", SEG).rows) == 3


def test_forecast_contract():
    data = make_backtest_data(np.ones((2, 30), int), closed_days=[22])
    fut = future_at(data, 20, 7)
    good = _flat_forecast(np.array([1.0, 2.0]), fut, SPEC)
    validate_forecast(good, 2, fut, SPEC, "ok")
    bad_q = Forecast(good.mean, good.q[:, :, ::-1] + np.array([1.0, 0.0]), good.window_mean, good.window_q)
    with pytest.raises(ForecastContractError, match="non-decreasing"):
        validate_forecast(bad_q, 2, fut, SPEC, "bad")
    with pytest.raises(ForecastContractError, match="negative"):
        validate_forecast(Forecast(-good.mean, good.q, good.window_mean, good.window_q), 2, fut, SPEC, "bad")
    open_mean = np.ones_like(good.mean)
    with pytest.raises(ForecastContractError, match="closure"):
        validate_forecast(Forecast(open_mean, good.q, good.window_mean, good.window_q), 2, fut, SPEC, "bad")
    with pytest.raises(ForecastContractError, match="shape"):
        validate_forecast(good, 3, fut, SPEC, "bad")
