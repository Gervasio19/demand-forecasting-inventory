"""Baselines against hand-worked examples; masked days are skipped."""

import numpy as np
import pandas as pd
import pytest

from dfio.config import WindowSpec
from dfio.forecasting.base import ForecastSpec, FutureCalendar, History, validate_forecast
from dfio.forecasting.baselines import (
    SBA,
    SES,
    TSB,
    Croston,
    MovingAverage,
    MovingAverageDow,
    Naive,
    SeasonalNaive,
    croston_filter,
    ses_filter,
    trailing_valid_mean,
    tsb_filter,
)

START = pd.Timestamp("2015-01-05")  # a Monday


def _history(sales, valid=None, cats=None):
    sales = np.atleast_2d(np.asarray(sales, float))
    valid = np.ones(sales.shape, bool) if valid is None else np.atleast_2d(np.asarray(valid, bool))
    n = sales.shape[0]
    cats = cats or ["FOODS"] * n
    return History.build(
        [f"I{i}" for i in range(n)], cats, pd.date_range(START, periods=sales.shape[1]), sales, valid
    )


def _future(history, h, closed=()):
    is_closed = np.zeros(h, bool)
    is_closed[list(closed)] = True
    return FutureCalendar(pd.date_range(history.origin + pd.Timedelta(days=1), periods=h), is_closed)


SPEC = ForecastSpec.build(14, (0.5, 0.9), [WindowSpec("7d", 7), WindowSpec("14d", 14)])

SERIES = [2, 0, 0, 4, 0, 1]


def test_croston_and_sba_hand_example():
    out, z, p = croston_filter(np.array([SERIES], float), np.ones((1, 6), bool), 0.5)
    np.testing.assert_allclose(out[0], [np.nan, 2, 2, 2, 1.5, 1.5])
    assert (z[0], p[0]) == (2.0, 2.0)
    h = _history(SERIES)
    assert Croston(alpha=0.5).mean_paths(h, _future(h, 3))[1][0, 0] == pytest.approx(1.0)
    assert SBA(alpha=0.5).mean_paths(h, _future(h, 3))[1][0, 0] == pytest.approx(0.75)


def test_tsb_hand_example():
    out, b, z = tsb_filter(np.array([SERIES], float), np.ones((1, 6), bool), 0.5, 0.5)
    np.testing.assert_allclose(out[0], [np.nan, 2, 1, 0.5, 1.875, 0.9375])
    assert b[0] == pytest.approx(0.65625) and z[0] == pytest.approx(2.0)
    h = _history(SERIES)
    assert TSB(0.5, 0.5).mean_paths(h, _future(h, 3))[1][0, 0] == pytest.approx(1.3125)


def test_tsb_decays_during_zero_run_while_croston_freezes():
    s = np.array([[3, 3, 3] + [0] * 30], float)
    v = np.ones_like(s, bool)
    _, z, p = croston_filter(s, v, 0.1)
    _, b, zt = tsb_filter(s, v, 0.1, 0.1)
    assert z[0] / p[0] == pytest.approx(3.0)
    assert b[0] * zt[0] == pytest.approx(3 * 0.9**30)


def test_masked_days_are_skipped_in_every_filter():
    s = np.array([[2, 0, 99, 0, 4, 0, 1]], float)
    v = np.array([[1, 1, 0, 1, 1, 1, 1]], bool)
    ref = np.array([SERIES], float)
    keep = v[0]
    for f, args in ((croston_filter, (0.5,)), (tsb_filter, (0.5, 0.5)), (ses_filter, (0.5,))):
        masked, ref_out = f(s, v, *args), f(ref, np.ones_like(ref, bool), *args)
        np.testing.assert_allclose(masked[0][0, keep], ref_out[0][0])
        for a, b in zip(masked[1:], ref_out[1:]):
            np.testing.assert_allclose(a, b)


def test_ses_hand_example():
    out, level = ses_filter(np.array([[2, 0, 4]], float), np.ones((1, 3), bool), 0.5)
    np.testing.assert_allclose(out[0], [np.nan, 2, 1])
    assert level[0] == 2.5


def test_ses_grid_picks_alpha_minimising_sse():
    rng = np.random.default_rng(0)
    noisy_flat = rng.poisson(5, 400).astype(float)
    shifted = np.r_[np.full(200, 1.0), np.full(200, 10.0)]
    h = _history(np.stack([noisy_flat, shifted]))
    alpha = SES().select_alpha(h)
    assert alpha[0] <= 0.05 and alpha[1] == 0.3


def test_naive_uses_last_valid_value():
    h = _history([[1, 5, 7]], [[1, 1, 0]])
    assert (Naive().mean_paths(h, _future(h, 4))[1] == 5).all()


def test_seasonal_naive_reproduces_value_seven_days_earlier():
    s = np.arange(1, 22, dtype=float)[None, :]
    h = _history(s)
    mean = SeasonalNaive().mean_paths(h, _future(h, 14))[1][0]
    np.testing.assert_array_equal(mean[:7], s[0, -7:])
    np.testing.assert_array_equal(mean[7:], s[0, -7:])
    # in-sample: exactly lag 7 once a week of history exists
    insample = SeasonalNaive().mean_paths(h, _future(h, 1))[0][0]
    np.testing.assert_array_equal(insample[7:], s[0, :-7])
    # a masked day falls back to the same weekday one week earlier
    v = np.ones_like(s, bool)
    v[0, -7] = False
    h2 = _history(s, v)
    assert SeasonalNaive().mean_paths(h2, _future(h2, 1))[1][0, 0] == s[0, -14]


def test_seasonal_naive_falls_back_to_naive_without_same_weekday():
    h = _history([[0, 0, 3, 5]], [[0, 0, 1, 1]])
    mean = SeasonalNaive().mean_paths(h, _future(h, 7))[1][0]
    # future weekdays seen in history (Wed=3, Thu=5) use them; others use the last value 5
    np.testing.assert_array_equal(mean, [5, 5, 5, 5, 5, 3, 5])


def test_trailing_valid_mean():
    s = np.array([[1, 2, 3, 100, 5]], float)
    v = np.array([[1, 1, 1, 0, 1]], bool)
    before, end = trailing_valid_mean(s, v, 2)
    np.testing.assert_allclose(before[0], [np.nan, 1, 1.5, 2.5, 2.5])
    assert end[0] == 4.0
    h = _history(s, v)
    assert (MovingAverage(k=2).mean_paths(h, _future(h, 3))[1] == 4.0).all()


def test_ma_dow_recovers_weekday_pattern():
    pattern = np.array([0.8, 0.8, 0.8, 0.8, 1.0, 1.4, 1.4])  # Mon..Sun, mean 1
    days = np.arange(364)
    s = np.stack([10 * pattern[days % 7], 20 * pattern[days % 7]])
    h = _history(s)
    m = MovingAverageDow()
    np.testing.assert_allclose(m.weekday_index(h)[0], pattern)
    mean = m.mean_paths(h, _future(h, 7))[1]
    np.testing.assert_allclose(mean[1], 20 * pattern)


@pytest.mark.parametrize(
    "model", [Naive(), SeasonalNaive(), MovingAverage(), MovingAverageDow(), SES(), Croston(), SBA(), TSB()]
)
def test_every_baseline_meets_the_forecast_contract(model):
    rng = np.random.default_rng(1)
    s = rng.poisson(rng.uniform(0.1, 4, (6, 1)), (6, 200)).astype(float)
    s[:, 0] = 1
    v = np.ones_like(s, bool)
    v[:, 50:80] = False
    h = _history(s, v, cats=["FOODS", "HOBBIES", "HOUSEHOLD"] * 2)
    fut = _future(h, 14, closed=[3])
    fc = model.fit_predict(h, fut, SPEC)
    validate_forecast(fc, 6, fut, SPEC, model.name)
