"""Window quantile head ``nb1_window`` (D63–D66): pseudo-origin errors, pooling, calibration, causality."""

import numpy as np
import pandas as pd
import pytest
from helpers import make_backtest_data

from dfio.config import WindowSpec, load_segment_config
from dfio.evaluation.data import future_at, history_at
from dfio.evaluation.leakage import check_no_future_dependence, perturb_future
from dfio.evaluation.metrics import coverage_bounds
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
    trailing_valid_mean,
)
from dfio.forecasting.heads import WindowDispersionParams, nb1_dispersion, pseudo_window_errors, window_dispersion

START = pd.Timestamp("2015-01-05")  # a Monday
PARAMS = WindowDispersionParams()
SEG = load_segment_config()


def _history(sales, valid=None, cats=None):
    sales = np.atleast_2d(np.asarray(sales, float))
    valid = np.ones(sales.shape, bool) if valid is None else np.atleast_2d(np.asarray(valid, bool))
    n = sales.shape[0]
    return History.build(
        [f"I{i}" for i in range(n)], cats or ["FOODS"] * n, pd.date_range(START, periods=sales.shape[1]), sales, valid
    )


def _future(history, h, closed=()):
    is_closed = np.zeros(h, bool)
    is_closed[list(closed)] = True
    return FutureCalendar(pd.date_range(history.origin + pd.Timedelta(days=1), periods=h), is_closed)


def _truncate(h: History, t: int) -> History:
    """History as it was after 0-based day t."""
    return History.build(h.item_ids, h.cat_ids, h.dates[: t + 1], h.sales[:, : t + 1], h.fit_mask[:, : t + 1])


# --------------------------------------------------------------------------- pseudo-origin errors


def test_pseudo_window_errors_hand_example():
    # naive level: level after day t = y_t; series 1..6
    y = np.array([[1.0, 2, 3, 4, 5, 6]])
    level = y.copy()
    v = np.ones_like(y, bool)
    # block 1 of a 2-day window: pseudo-origins t = 0..3 (t + 2 ≤ 5 = origin)
    # Y = 5, 7, 9, 11; F = 2, 4, 6, 8 -> errors 3 each
    num, den, n = pseudo_window_errors(y, v, level, None, 0, 2, 364)
    assert (num[0], den[0], n[0]) == (36.0, 20.0, 4.0)
    # block 2 (days 3-4 after t): t = 0, 1; Y = 9, 11; F = 2, 4
    num, den, n = pseudo_window_errors(y, v, level, None, 2, 4, 364)
    assert (num[0], den[0], n[0]) == (98.0, 6.0, 2.0)
    # pseudo_days keeps the most recent pseudo-origins only (t = 2, 3)
    num, den, n = pseudo_window_errors(y, v, level, None, 0, 2, 2)
    assert (num[0], den[0], n[0]) == (18.0, 14.0, 2.0)


def test_pseudo_window_errors_skip_masked_days_and_apply_shape():
    y = np.array([[1.0, 2, 3, 4, 5, 6]])
    v = np.ones_like(y, bool)
    v[0, 3] = False  # day 3 masked: counts 0 in actual and forecast
    level = np.full_like(y, 2.0)
    shape = np.array([[1.0, 1, 1, 1, 1, 0.5]])
    num, den, n = pseudo_window_errors(y, v, level, shape, 0, 2, 364)
    # t=0: days 1,2 Y=5 F=4; t=1: days 2,(3) Y=3 F=2; t=2: (3),4 Y=5 F=2; t=3: 4,5 Y=11 F=2+1=3
    assert num[0] == pytest.approx(1 + 1 + 9 + 64) and den[0] == pytest.approx(11) and n[0] == 4


def test_pseudo_windows_end_at_the_origin_and_no_later():
    rng = np.random.default_rng(0)
    y = rng.poisson(3, (2, 40)).astype(float)
    v = np.ones_like(y, bool)
    level = np.full_like(y, 3.0)
    for start, end in ((0, 7), (7, 14), (0, 14)):
        _, _, n = pseudo_window_errors(y, v, level, None, start, end, 364)
        assert (n == 40 - end).all()  # pseudo-origins t = 0 .. T−1−end
        # the origin day itself is used (latest block ends exactly there) ...
        y2 = y.copy()
        y2[:, -1] += 50
        assert not np.array_equal(pseudo_window_errors(y2, v, level, None, start, end, 364)[0], pseudo_window_errors(y, v, level, None, start, end, 364)[0])
    # ... and a history too short for the block yields no evidence
    assert pseudo_window_errors(y[:, :10], v[:, :10], level[:, :10], None, 0, 14, 364)[2].sum() == 0


# --------------------------------------------------------------------------- dispersion and pooling


def test_window_dispersion_floor_pooling_and_fallback():
    d = np.array([2.0, 2.0, 2.0, 3.0, 1.5])
    cats = np.array(["A", "A", "A", "A", "B"])
    length = 7
    # raw ratios d_W/d: 4, 0.5 (floored to 1), 2, 9 (but too little evidence), no evidence
    den = np.array([100.0, 100.0, 100.0, 100.0, 0.0])
    num = np.array([4 * 2 * 100, 0.5 * 2 * 100, 2 * 2 * 100, 9 * 3 * 100, 0.0])
    n_pseudo = np.array([140.0, 70.0, 56.0, 49.0, 300.0])  # n_eff = 20, 10, 8, 7, 0
    out = window_dispersion(d, cats, num, den, n_pseudo, length, PARAMS)
    rho = np.log([4.0, 1.0, 2.0])
    m_a = np.median(rho)  # item 3 (n_eff 7 < 8) does not enter the median
    w = np.array([20, 10, 8]) / (np.array([20, 10, 8]) + 10.0)
    np.testing.assert_allclose(out[:3], d[:3] * np.exp(w * rho + (1 - w) * m_a))
    assert out[3] == pytest.approx(3.0 * np.exp(m_a))  # category fallback
    assert out[4] == pytest.approx(1.5)  # category without evidence: d (ratio 1)
    assert (out >= d).all()  # never narrower than independent days


def test_window_dispersion_cap():
    p = WindowDispersionParams(max_ratio=5.0, shrink_k=0.0)
    out = window_dispersion(np.array([2.0]), np.array(["A"]), np.array([1e6]), np.array([10.0]), np.array([700.0]), 7, p)
    assert out[0] == pytest.approx(10.0)


# --------------------------------------------------------------------------- level paths are causal


def _series(seed=4, n=5, t=160):
    rng = np.random.default_rng(seed)
    s = rng.poisson(rng.uniform(0.3, 6, (n, 1)), (n, t)).astype(float)
    s[:, 0] = 1
    v = np.ones_like(s, bool)
    v[1, 30:60] = False
    v[:, 100] = False  # a closure
    return s, v


@pytest.mark.parametrize(
    "model", [Naive(), MovingAverage(), SES(alpha_grid=(0.1,)), Croston(), SBA(), TSB()], ids=lambda m: m.name
)
def test_level_path_equals_forecast_from_truncated_history(model):
    """level[t] must be exactly what the model forecasts when the history ends at day t."""
    s, v = _series()
    h = _history(s, v)
    insample, _ = model.mean_paths(h, _future(h, 7))
    level, shape = model.pseudo_level_shape(h, insample)
    assert shape is None
    for t in (5, 45, 99, 100, 140):
        ht = _truncate(h, t)
        _, mean_t = model.mean_paths(ht, _future(ht, 7))
        np.testing.assert_allclose(level[:, t], mean_t[:, 0], equal_nan=True)


def test_ma_dow_level_path_is_the_trailing_mean_of_the_truncated_history():
    s, v = _series()
    h = _history(s, v)
    m = MovingAverageDow()
    level, shape = m.pseudo_level_shape(h, m.mean_paths(h, _future(h, 7))[0])
    np.testing.assert_allclose(shape, m.weekday_index(h)[:, h.weekday])
    for t in (5, 99, 140):
        ht = _truncate(h, t)
        _, end_level = trailing_valid_mean(ht.sales, ht.fit_mask, m.k)
        np.testing.assert_allclose(level[:, t], end_level, equal_nan=True)


# --------------------------------------------------------------------------- calibration on known level uncertainty


def _random_walk_panel(seed, n=3000, t=600, h=14):
    """Poisson demand around a log random-walk level: level error is shared by all window days."""
    rng = np.random.default_rng(seed)
    lam = rng.uniform(3, 30, n)[:, None] * np.exp(np.cumsum(rng.normal(0, 0.02, (n, t + h)), axis=1))
    return rng.poisson(lam).astype(float)


@pytest.mark.parametrize("model_cls,kw", [(MovingAverage, {}), (SES, {"alpha_grid": (0.1,)})], ids=["ma28", "ses"])
def test_window_head_recovers_nominal_coverage_where_nb1_under_covers(model_cls, kw):
    y = _random_walk_panel(0)
    t, hz = 600, 14
    spec = ForecastSpec.build(hz, (0.5, 0.9, 0.95), [WindowSpec("14d", 14)])
    h = _history(y[:, :t])
    fut = _future(h, hz)
    actual = y[:, t : t + hz].sum(axis=1)
    cov = {}
    for wh in ("nb1", "nb1_window"):
        fc = model_cls(window_head=wh, **kw).fit_predict(h, fut, spec)
        cov[wh] = {lv: coverage_bounds(actual, fc.window_q[:, 0, k]) for k, lv in enumerate(spec.levels) if lv > 0.5}
    # independence head: clearly below the 2 pp tolerance
    assert cov["nb1"][0.9][1] < 0.86 and cov["nb1"][0.95][1] < 0.91
    # window head: within 2 pp on both sides of τ
    for lv, (lo, hi) in cov["nb1_window"].items():
        assert hi >= lv - 0.02 and lo <= lv + 0.02, (lv, lo, hi)


# --------------------------------------------------------------------------- causality and plumbing


def test_window_head_does_not_see_data_after_the_origin():
    rng = np.random.default_rng(7)
    sales = rng.poisson(rng.uniform(0.5, 8, (6, 1)), (6, 500))
    sales[:, 0] = 1
    data = make_backtest_data(sales)
    spec = ForecastSpec.build(14, (0.5, 0.9, 0.95), [WindowSpec("7d", 7), WindowSpec("14d", 14)])
    origin = 450
    for factory in (lambda d: SES(window_head="nb1_window"), lambda d: MovingAverageDow(window_head="nb1_window"), lambda d: TSB(window_head="nb1_window")):
        check_no_future_dependence(factory, data, origin, spec, SEG)
    # explicit: shuffling post-origin sales leaves the head (window quantiles) bit-identical
    shuffled = data.replace_sales(np.concatenate([data.sales[:, :origin], rng.permuted(data.sales[:, origin:], axis=1)], axis=1))
    fut = future_at(data, origin, 14)
    outs = [SES(window_head="nb1_window").fit_predict(history_at(d, origin, "base", SEG).history, fut, spec) for d in (data, shuffled, perturb_future(data, origin))]
    for o in outs[1:]:
        np.testing.assert_array_equal(o.window_q, outs[0].window_q)


@pytest.mark.parametrize(
    "model",
    [Naive, MovingAverage, MovingAverageDow, SES, Croston, SBA, TSB],
    ids=lambda c: c.name,
)
def test_window_head_meets_contract_and_only_widens_upper_quantiles(model):
    rng = np.random.default_rng(1)
    s = rng.poisson(rng.uniform(0.1, 6, (9, 1)), (9, 500)).astype(float)
    s[:, 0] = 1
    v = np.ones_like(s, bool)
    v[:, 50:80] = False
    v[2, :470] = False  # a recent launch: no pseudo-origin evidence -> category median
    v[2, 469] = True
    h = _history(s, v, cats=["FOODS", "HOBBIES", "HOUSEHOLD"] * 3)
    fut = _future(h, 28, closed=[3])
    spec = ForecastSpec.build(28, (0.5, 0.9, 0.95, 0.99), [WindowSpec("7d", 7), WindowSpec("14d", 14), WindowSpec("28d", 28)])
    new = model(window_head="nb1_window").fit_predict(h, fut, spec)
    old = model(window_head="nb1").fit_predict(h, fut, spec)
    validate_forecast(new, 9, fut, spec, model.name)
    np.testing.assert_array_equal(new.mean, old.mean)
    np.testing.assert_array_equal(new.q, old.q)  # daily quantiles unchanged
    np.testing.assert_array_equal(new.window_mean, old.window_mean)
    # d_W ≥ d for every block (quantiles themselves need not move up: at tiny means a larger NB
    # dispersion moves mass to 0), and the recent launch takes its category's median ratio
    m = model(window_head="nb1_window")
    insample, _ = m.mean_paths(h, fut)
    d = nb1_dispersion(h.sales, insample, h.fit_mask, m.dispersion_window, m.dispersion_clip)
    wd = m.window_dispersions(h, insample, d, spec)
    assert wd.shape == (9, len(spec.blocks)) and (wd >= d[:, None] - 1e-12).all()


def test_models_without_a_level_path_refuse_the_window_head():
    with pytest.raises(ValueError, match="level path"):
        SeasonalNaive(window_head="nb1_window")
    with pytest.raises(ValueError, match="poisson"):
        TSB(head="poisson", window_head="nb1_window")
    with pytest.raises(ValueError, match="unknown window head"):
        SES(window_head="empirical")


# --------------------------------------------------------------------------- acceptance check


def test_calibration_check_is_two_sided():
    from dfio.evaluation.scoreboard import calibration_check, calibration_verdict

    rows = []
    # model "good": inside ±2 pp; "under": upper bound 3 pp short in ABC A; "wide": lower bound 3 pp above
    for model, (lo, hi) in {"good": (0.85, 0.905), "under": (0.80, 0.87), "wide": (0.93, 0.96)}.items():
        for dim, val in (("all", "all"), ("abc_class", "A")):
            for res in ("7d", "14d", "28d"):
                for lv in (0.9, 0.95):
                    shift = lv - 0.9
                    u = hi + shift if (model != "under" or dim == "abc_class") else 0.9 + shift
                    rows.append(dict(scenario="A", resolution=res, slice_dim=dim, slice_value=val, model=model,
                                     level=lv, cov_lower=lo + shift, cov_upper=u, n_obs=100.0))
    cal = pd.DataFrame(rows)
    check = calibration_check(cal, "A")
    assert set(check["resolution"]) == {"7d", "14d"}  # 28d is reported elsewhere, not gated
    v = calibration_verdict(check).set_index("model")
    assert v.loc["good", "pass"] and v.loc["good", "over"] == 0
    assert not v.loc["under", "pass"] and v.loc["under", "under"] == 4  # ABC A only, 2 windows x 2 levels
    assert v.loc["under", "max_shortfall_pp"] == pytest.approx(3.0)
    assert v.loc["wide", "pass"] and v.loc["wide", "over"] == 8  # flagged, not failed
