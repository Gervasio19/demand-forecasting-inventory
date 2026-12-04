"""NB1 distribution head: moments, monotone quantiles, calibration on known distributions."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from dfio.config import WindowSpec
from dfio.evaluation.metrics import coverage_bounds
from dfio.forecasting.base import ForecastSpec, FutureCalendar
from dfio.forecasting.heads import distribution_forecast, nb1_dispersion, nb1_quantiles

LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)


def _future(h, closed=()):
    is_closed = np.zeros(h, bool)
    is_closed[list(closed)] = True
    return FutureCalendar(pd.date_range("2015-01-05", periods=h), is_closed)


def _nb1_sample(rng, mean, d, size):
    r, p = mean / (d - 1.0), 1.0 / d
    return rng.negative_binomial(r, p, size)


def test_nb1_parametrisation_has_variance_d_times_mean():
    mean, d = 2.0, 3.0
    dist = stats.nbinom(mean / (d - 1), 1 / d)
    assert dist.mean() == pytest.approx(mean) and dist.var() == pytest.approx(d * mean)


def test_quantiles_monotone_integer_and_zero_for_zero_mean():
    mean = np.array([0.0, 0.05, 0.3, 2.0, 15.0])
    for d in (1.0, 1.5, 6.0):
        q = nb1_quantiles(mean, d, LEVELS)
        assert (np.diff(q, axis=-1) >= 0).all()
        np.testing.assert_array_equal(q, np.round(q))
        assert (q[0] == 0).all()
    # d = 1 is Poisson
    np.testing.assert_array_equal(nb1_quantiles(np.array([0.3]), 1.0, (0.9,)), [[1.0]])


@pytest.mark.parametrize("mean,d", [(0.3, 1.0), (1.2, 2.5), (6.0, 4.0)])
def test_daily_coverage_brackets_tau_on_known_distribution(mean, d):
    rng = np.random.default_rng(42)
    y = rng.poisson(mean, 100_000) if d == 1.0 else _nb1_sample(rng, mean, d, 100_000)
    q = nb1_quantiles(np.array([mean]), d, LEVELS)[0]
    for tau, qt in zip(LEVELS, q):
        lo, hi = coverage_bounds(y, np.full(y.shape, qt))
        assert lo - 0.005 <= tau <= hi + 0.005


def test_window_quantiles_are_exact_for_independent_days():
    rng = np.random.default_rng(7)
    spec = ForecastSpec.build(14, LEVELS, [WindowSpec("7d", 7), WindowSpec("14d", 14)])
    mean = np.linspace(0.2, 3.0, 14)[None, :]
    d = 2.0
    fc = distribution_forecast(mean, np.array([d]), _future(14), spec)
    # simulate independent NB1 days with the same d and sum per block
    days = np.stack([_nb1_sample(rng, m, d, 100_000) for m in mean[0]], axis=1)
    sums = days @ spec.block_matrix().T
    for w in range(len(spec.blocks)):
        assert fc.window_mean[0, w] == pytest.approx(mean[0] @ spec.block_matrix()[w], rel=1e-6)
        for k, tau in enumerate(LEVELS):
            lo, hi = coverage_bounds(sums[:, w], np.full(len(sums), fc.window_q[0, w, k]))
            assert lo - 0.005 <= tau <= hi + 0.005
    # summing daily quantiles over-states the window quantile
    assert fc.q[0, :7, 2].sum() > fc.window_q[0, 0, 2]


def test_closure_days_are_zero_and_excluded_from_windows():
    spec = ForecastSpec.build(7, LEVELS, [WindowSpec("7d", 7)])
    fc = distribution_forecast(np.full((1, 7), 2.0), np.array([1.5]), _future(7, closed=[3]), spec)
    assert fc.mean[0, 3] == 0 and (fc.q[0, 3] == 0).all()
    assert fc.window_mean[0, 0] == pytest.approx(12.0)


def test_poisson_head_ignores_dispersion():
    spec = ForecastSpec.build(7, LEVELS, [WindowSpec("7d", 7)])
    a = distribution_forecast(np.full((1, 7), 1.0), np.array([9.0]), _future(7), spec, head="poisson")
    b = distribution_forecast(np.full((1, 7), 1.0), np.array([1.0]), _future(7), spec)
    np.testing.assert_array_equal(a.q, b.q)


def test_dispersion_hand_example_and_window():
    y = np.array([[0, 2, 0, 4, 1, 1]], float)
    yhat = np.array([[np.nan, 1, 1, 1, 1, 1]], float)
    valid = np.array([[1, 1, 1, 1, 0, 1]], bool)
    # usable cells: idx 1,2,3,5 -> residuals 1,-1,3,0 -> 11 / 4
    assert nb1_dispersion(y, yhat, valid, 364, (1.0, 50.0))[0] == pytest.approx(11 / 4)
    # last 2 usable cells only: idx 3,5 -> 9 / 2
    assert nb1_dispersion(y, yhat, valid, 2, (1.0, 50.0))[0] == pytest.approx(4.5)
    # clipping and no-forecast rows
    assert nb1_dispersion(y, yhat, valid, 364, (1.0, 2.0))[0] == 2.0
    assert nb1_dispersion(y, np.full_like(yhat, np.nan), valid, 364, (1.0, 50.0))[0] == 1.0
