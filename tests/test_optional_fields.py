"""Optional History / FutureCalendar fields: alignment, causality, and no effect on the baselines (D99)."""

import dataclasses

import numpy as np
import pytest
from helpers import make_backtest_data

from dfio.config import load_backtest_config, load_segment_config
from dfio.evaluation.data import future_at, history_at
from dfio.forecasting.base import ForecastSpec, FutureCalendar, LeakageError
from dfio.forecasting.registry import build_model

SEG, BT = load_segment_config(), load_backtest_config()


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    sales = rng.poisson(1.5, (6, 200))
    sales[:, 0] = 1
    sales[2, :150] = 0  # not eligible at day 140
    price = np.round(rng.uniform(1, 5, (6, 200)), 2)
    return make_backtest_data(sales, closed_days=[100], price=price)


def test_history_and_future_are_aligned_and_split_at_the_origin(data):
    sl = history_at(data, 140, "base", SEG)
    fut = future_at(data, 140, 14, sl.rows)
    assert len(sl.rows) == 5
    assert np.array_equal(sl.history.price, data.price[sl.rows, :140])
    assert np.array_equal(fut.price, data.price[sl.rows, 140:154])
    assert len(sl.history.days.snap) == 140 and len(fut.days.snap) == 14
    assert sl.history.days.is_closed[100] and sl.history.dept_ids[0] == "FOODS_1"
    assert fut.days.event_name.max() <= 2 and data.days.event_type.max() == 2
    day_15 = data.dates.day == 15
    assert (data.days.event_name[day_15] == 1).all() and (data.days.event_name[data.dates.day == 16] == 0).all()


def test_history_price_is_a_read_only_copy(data):
    h = history_at(data, 140, "base", SEG).history
    assert h.price.base is None and not h.price.flags.writeable and not h.days.snap.flags.writeable
    with pytest.raises(LeakageError, match="price"):
        dataclasses.replace(h, price=data.price[:5, :140])


def test_shapes_are_checked(data):
    sl = history_at(data, 140, "base", SEG)
    with pytest.raises(ValueError, match="cover exactly"):
        dataclasses.replace(sl.history, days=data.days)
    fut = future_at(data, 140, 14, sl.rows)
    with pytest.raises(ValueError, match="horizon"):
        FutureCalendar(fut.dates, fut.is_closed, price=fut.price[:, :3])


def test_baselines_ignore_the_optional_fields(data):
    """Bit-identical forecasts with and without prices, SNAP and events."""
    bare = dataclasses.replace(data, price=np.empty((0, 0), np.float32), dept_ids=None, days=None)
    spec = ForecastSpec.build(28, BT.quantiles, BT.windows)
    for name in BT.default_models:
        out = []
        for d in (data, bare):
            sl = history_at(d, 140, "base", SEG)
            out.append(build_model(name, BT).fit_predict(sl.history, future_at(d, 140, 28, sl.rows), spec))
        for attr in ("mean", "q", "window_mean", "window_q"):
            assert np.array_equal(getattr(out[0], attr), getattr(out[1], attr)), (name, attr)
