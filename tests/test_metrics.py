"""Metric functions against hand-calculated examples, including zero denominators."""

import math

import numpy as np
import pytest
from scipy import stats

from dfio.evaluation.metrics import (
    bias,
    coverage_bounds,
    mase,
    naive_scales,
    pinball,
    rmsse,
    wape,
    weighted_mean,
    wql,
)


def test_wape_and_bias_hand_example():
    y = np.array([0, 2, 4, 0])
    f = np.array([1, 1, 5, 0])
    # |e| = 1, 1, 1, 0 -> 3 / 6
    assert wape(y, f) == pytest.approx(0.5)
    # f - y = 1, -1, 1, 0 -> 1 / 6
    assert bias(y, f) == pytest.approx(1 / 6)


def test_zero_forecast_gives_wape_one_and_bias_minus_one():
    y = np.array([0, 0, 3, 0, 1])
    assert wape(y, np.zeros(5)) == pytest.approx(1.0)
    assert bias(y, np.zeros(5)) == pytest.approx(-1.0)


def test_all_zero_actuals_are_undefined_not_zero():
    y = np.zeros(4)
    assert math.isnan(wape(y, np.ones(4)))
    assert math.isnan(bias(y, np.ones(4)))
    assert math.isnan(wql(y, np.ones(4), 0.9))


def test_pinball_hand_example():
    # tau 0.9: under-forecast by 2 -> 0.9*2 = 1.8; over-forecast by 2 -> 0.1*2 = 0.2; exact -> 0
    np.testing.assert_allclose(pinball([5, 1, 3], [3, 3, 3], 0.9), [1.8, 0.2, 0.0])
    # wQL = 2 * 2.0 / 9
    assert wql([5, 1, 3], [3, 3, 3], 0.9) == pytest.approx(4.0 / 9)


def test_wql_at_median_equals_wape():
    rng = np.random.default_rng(1)
    y = rng.poisson(2, 50)
    q = rng.poisson(2, 50)
    assert wql(y, q, 0.5) == pytest.approx(wape(y, q))


def test_coverage_bounds_with_ties():
    y = np.array([0, 1, 1, 2])
    lo, hi = coverage_bounds(y, np.ones(4))
    assert (lo, hi) == (0.25, 0.75)
    assert all(math.isnan(v) for v in coverage_bounds(np.array([]), np.array([])))


def test_coverage_of_true_poisson_quantile_brackets_tau():
    # Poisson(0.3): q_0.9 = 1, P(Y<1) = e^-0.3 = 0.741, P(Y<=1) = 1.3 e^-0.3 = 0.963
    rng = np.random.default_rng(0)
    y = rng.poisson(0.3, 200_000)
    q = stats.poisson.ppf(0.9, 0.3)
    assert q == 1
    lo, hi = coverage_bounds(y, np.full(y.shape, q))
    assert lo == pytest.approx(math.exp(-0.3), abs=0.005)
    assert hi == pytest.approx(1.3 * math.exp(-0.3), abs=0.005)
    assert lo <= 0.9 <= hi


def test_naive_scales_skip_masked_days():
    sales = np.array([[1, 3, 99, 2, 2], [0, 0, 0, 0, 0], [5, 0, 0, 0, 0]])
    valid = np.array([[1, 1, 0, 1, 1], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], bool)
    sq, ab = naive_scales(sales, valid)
    # row 0 valid sequence 1, 3, 2, 2 -> diffs 2, -1, 0
    assert sq[0] == pytest.approx(5 / 3)
    assert ab[0] == pytest.approx(1.0)
    # row 1 constant -> scale 0 -> undefined; row 2 single valid day -> undefined
    assert np.isnan(sq[1:]).all() and np.isnan(ab[1:]).all()


def test_rmsse_and_mase_hand_example():
    y = np.array([[2, 0, 4], [1, 1, 1]])
    f = np.array([[1, 1, 1], [1, 1, 1]])
    mask = np.array([[1, 1, 0], [1, 1, 1]], bool)  # third cell of row 0 excluded
    scale_sq = np.array([4.0, np.nan])
    scale_abs = np.array([2.0, 1.0])
    r = rmsse(y, f, mask, scale_sq)
    assert r[0] == pytest.approx(math.sqrt((1 + 1) / 2 / 4))
    assert np.isnan(r[1])
    m = mase(y, f, mask, scale_abs)
    assert m[0] == pytest.approx(1 / 2) and m[1] == pytest.approx(0.0)
    assert np.isnan(rmsse(y, f, np.zeros_like(mask), np.ones(2))).all()


def test_weighted_mean_ignores_undefined():
    assert weighted_mean([1.0, np.nan, 3.0], [1, 5, 3]) == pytest.approx((1 + 9) / 4)
    assert math.isnan(weighted_mean([np.nan], [1.0]))
