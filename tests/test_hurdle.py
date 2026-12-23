"""Hurdle head for dormant items: likelihoods, mixture quantiles, scope, causality, selection (D116-D120)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from lgbm_helpers import ANCHOR, FROZEN, N_DAYS, SEG, small_config, small_panel
from scipy.optimize import check_grad
from scipy.stats import nbinom

from dfio.config import load_backtest_config
from dfio.evaluation.data import future_at, history_at
from dfio.evaluation.leakage import perturb_future
from dfio.forecasting.base import ForecastSpec, LeakageError
from dfio.forecasting.hurdle import (
    Cases, HurdleInputs, HurdleParams, block_cases, fit_hurdle, hurdle_window_quantiles, logit_nll, mixture_quantiles, ztnb_nll, ztnb_quantile,
)  # fmt: skip
from dfio.forecasting.lgbm import LightGBMForecaster
from dfio.forecasting.oof import OofForecast
from dfio.forecasting.select_head import classifier_checks, rehearse_heads, select_head

BT = load_backtest_config()
SPEC28 = ForecastSpec.build(28, BT.quantiles, BT.windows)
SPEC14 = ForecastSpec.build(14, BT.quantiles, [w for w in BT.windows if w.length <= 14])
EASY = HurdleParams(min_restarts=3)


def draw_ztnb(rng, mean, d, n):
    y = np.zeros(n)
    while (k := y == 0).any():
        y[k] = rng.negative_binomial(np.broadcast_to(mean, n)[k] / (d - 1), 1 / d)
    return y


@pytest.mark.parametrize("mean,d", [(0.05, 3.0), (2.0, 1.5), (4.0, 60.0), (30.0, 900.0), (1e-7, 50.0)])
def test_truncated_quantile_is_the_smallest_integer_that_reaches_the_level(mean, d):
    r, p = mean / (d - 1), 1 / d
    for u in (1e-6, 0.3, 0.7, 0.95, 0.999):
        q = float(ztnb_quantile(np.array([mean]), np.array([d]), np.array([u]))[0])
        pmf = nbinom.pmf(np.arange(1, q + 1), r, p) / nbinom.sf(0, r, p)
        assert q >= 1 and pmf.sum() >= u - 1e-6 and pmf[:-1].sum() < u + 1e-6


def test_mixture_quantiles_match_the_distribution_and_the_rule():
    p0, mean, d = np.array([0.93, 0.9, 0.5, 0.1]), np.full(4, 6.0), np.full(4, 8.0)
    q = mixture_quantiles(p0, mean, d, (0.5, 0.9, 0.95, 0.99))
    assert q[0, 0] == q[0, 1] == q[1, 0] == q[1, 1] == q[2, 0] == 0  # P0 >= tau, equality included
    assert (q[0, 2:] >= 1).all() and (np.diff(q, axis=1) >= 0).all()
    y = np.arange(400)
    for i in range(4):
        pmf = nbinom.pmf(y, 6 / 7, 1 / 8)
        cdf = p0[i] + (1 - p0[i]) * np.cumsum(np.where(y > 0, pmf, 0)) / pmf[1:].sum()
        assert q[i].tolist() == [y[cdf >= t - 1e-12][0] for t in (0.5, 0.9, 0.95, 0.99)]


def test_gradients():
    rng = np.random.default_rng(0)
    g, x = np.eye(2)[rng.integers(0, 2, 60)], rng.normal(size=(60, 3))
    z, y = rng.random(60) < 0.4, 1.0 + rng.poisson(5, 60)
    for _ in range(3):
        a, b = rng.normal(size=5), rng.normal(size=7)
        assert check_grad(lambda t: logit_nll(t, g, x, z, 1.0)[0], lambda t: logit_nll(t, g, x, z, 1.0)[1], a) < 1e-3
        assert check_grad(lambda t: ztnb_nll(t, g, x, y, 1.0)[0], lambda t: ztnb_nll(t, g, x, y, 1.0)[1], b) < 1e-2


def test_fit_recovers_known_parameters():
    rng = np.random.default_rng(1)
    n = 12_000
    x, cat = rng.normal(size=(n, 3)), np.where(np.arange(n) % 2, "A", "B")
    p = 1 / (1 + np.exp(-(-1.2 + 0.8 * x[:, 0] + 0.5 * (cat == "A"))))
    mean = np.exp(1.5 + 0.6 * x[:, 1])
    y = np.where(rng.random(n) < p, draw_ztnb(rng, mean, 6.0, n), 0)
    fit = fit_hurdle(Cases(np.ones(n), cat, x, y), HurdleParams())
    known, p_hat, m_hat, d_hat = fit.predict(cat, x)
    assert known.all() and np.abs(p_hat - p).mean() < 0.015
    assert np.abs(np.log(m_hat / mean)).mean() < 0.12 and np.allclose(d_hat, 6.0, rtol=0.2)
    q = mixture_quantiles(1 - p_hat, m_hat, d_hat, (0.9, 0.95))
    assert np.allclose((y[:, None] <= q).mean(axis=0), (0.9, 0.95), atol=0.02)


def test_categories_with_few_restarts_are_pooled_and_too_few_give_no_fit():
    rng = np.random.default_rng(2)
    n = 900
    cat = np.repeat(["A", "B", "C"], 300)
    y = np.zeros(n)
    y[:120], y[300:330], y[600:625] = 3, 4, 5  # 120, 30 and 25 restarts
    cases = Cases(np.ones(n), cat, rng.normal(size=(n, 3)), y)
    fit = fit_hurdle(cases, HurdleParams())
    assert fit.groups == {"A": 0} and fit.pooled == 1 and fit.group(np.array(["A", "B", "C", "new"])).tolist() == [0, 1, 1, 1]
    assert fit.base_rate == {"A": 0.4, "B": 0.1, "C": pytest.approx(25 / 300)}
    assert fit_hurdle(cases.take(cat != "A"), HurdleParams()) is not None  # 55 restarts together
    assert fit_hurdle(cases.take(cat == "B"), HurdleParams()) is None


def test_cases_and_inputs_by_hand():
    sales = np.zeros((2, 60))
    sales[0, :20] = 2  # last sale on day 20
    sales[0, 45] = 9  # restart on day 46
    sales[1] = 1
    oof = [OofForecast(35, 28, 1, np.arange(2), np.full((2, 14), 0.5), np.array([True, False]))]
    valid = np.ones(sales.shape, bool)
    valid[0, 40] = False
    c = block_cases(oof, sales, valid, np.array(["A", "B"]), 60, 0, 14, HurdleInputs(sales, HurdleParams()))
    assert c.day.tolist() == [35] and c.cat.tolist() == ["A"] and c.y.tolist() == [9]
    assert np.allclose(c.x[0], np.log([13 * 0.5, 15, 2]))
    with pytest.raises(LeakageError):
        block_cases(oof, sales, valid, np.array(["A", "B"]), 48, 0, 14, HurdleInputs(sales, HurdleParams()))


# ---------------------------------------------------------------------- inside the forecaster


def many_dormant():
    """Half of the items stop for months; some of them come back at staggered dates."""
    data = small_panel(n_items=40)
    sales = data.sales.copy()
    for i in range(20):
        sales[i, 215:N_DAYS] = 0
        sales[i, 130:215] = np.maximum(sales[i, 130:215], 1)
        if i % 2:
            sales[i, 275 + 4 * i : 290 + 4 * i] = 3
    sales[:, 340] = 0
    return dataclasses.replace(data, sales=sales)


@pytest.fixture(scope="module")
def heads(tmp_path_factory):
    data, cache = many_dormant(), tmp_path_factory.mktemp("cache")
    models = {
        "base": LightGBMForecaster(config=small_config(cache), segment_config=SEG, dormant_head="base"),
        "hurdle": LightGBMForecaster(config=small_config(cache), segment_config=SEG, dormant_head="hurdle", hurdle_params=EASY),
    }

    def run(name, spec=SPEC28, d=data, day=ANCHOR):
        sl = history_at(d, day, "base", SEG)
        return models[name].fit_predict(sl.history, future_at(d, day, spec.horizon, sl.rows), spec), sl

    return data, cache, run


def test_only_window_quantiles_of_dormant_items_change(heads):
    _, _, run = heads
    (a, sl), (b, _) = run("base"), run("hurdle")
    k = sl.dormant_at_origin
    assert 5 < k.sum() < len(k)
    assert np.array_equal(a.window_q[~k], b.window_q[~k]) and not np.array_equal(a.window_q[k], b.window_q[k])
    assert all(np.array_equal(getattr(a, f), getattr(b, f)) for f in ("mean", "q", "window_mean"))


def test_the_future_changes_nothing(heads, tmp_path):
    data, _, run = heads
    a, _ = run("hurdle")
    cold = LightGBMForecaster(config=small_config(tmp_path), segment_config=SEG, dormant_head="hurdle", hurdle_params=EASY)
    other = perturb_future(data, ANCHOR)
    sl = history_at(other, ANCHOR, "base", SEG)
    b = cold.fit_predict(sl.history, future_at(other, ANCHOR, 28, sl.rows), SPEC28)
    assert np.array_equal(a.window_q, b.window_q)


def test_14_day_and_28_day_forecasts_agree(heads):
    _, _, run = heads
    a, b = run("hurdle", SPEC14)[0], run("hurdle", SPEC28)[0]
    names = [(x.name, x.block) for x in SPEC28.blocks]
    for i, x in enumerate(SPEC14.blocks):
        assert np.array_equal(a.window_q[:, i], b.window_q[:, names.index((x.name, x.block))])


def test_too_few_restarts_keep_the_base_head(heads):
    data, cache, run = heads
    strict = LightGBMForecaster(config=small_config(cache), segment_config=SEG, dormant_head="hurdle", hurdle_params=HurdleParams(min_restarts=10**6))
    sl = history_at(data, ANCHOR, "base", SEG)
    fc = strict.fit_predict(sl.history, future_at(data, ANCHOR, 28, sl.rows), SPEC28)
    assert np.array_equal(fc.window_q, run("base")[0].window_q)


def test_no_dormant_items_is_a_no_op():
    q = np.ones((3, len(SPEC14.blocks), 5))
    out = hurdle_window_quantiles(q, q[:, :, 0], [], np.ones((3, 9)), np.ones((3, 9), bool), np.array(["A"] * 3), np.zeros(3, bool), 9, SPEC14, EASY)
    assert np.array_equal(out, q)


def test_unknown_head_is_refused(tmp_path):
    with pytest.raises(ValueError, match="dormant_head"):
        LightGBMForecaster(config=small_config(tmp_path), segment_config=SEG, dormant_head="zinb")


# ---------------------------------------------------------------------- selection rule (D119)


def table(dormant_cov, other=0.95):
    rows = []
    for w in ("7d", "14d"):
        for lv in (0.9, 0.95):
            for dim, v in [("all", "all"), *(("abc_class", c) for c in "ABC"), ("state", "not_dormant"), ("state", "dormant")]:
                cov = dormant_cov if v == "dormant" else other
                rows.append((w, lv, dim, v, cov, cov < lv - 0.05 - 1e-12))
    return pd.DataFrame(rows, columns=["window", "level", "slice_dim", "slice_value", "cov_upper", "broken"])


@pytest.mark.parametrize(
    "hurdle,wql_hurdle,want,again",
    [
        (table(0.91), 0.8, "hurdle", False),
        (table(0.91), 0.9, "hurdle", False),  # equal wQL is "no worse"
        (table(0.91), 0.91, "base", True),  # condition 3
        (table(0.80), 0.8, "base", True),  # condition 1: not better
        (table(0.91, other=0.84), 0.8, "base", True),  # condition 2
        (table(0.82), 0.8, "hurdle", True),  # better but still short: D121
    ],
)
def test_selection_rule(hurdle, wql_hurdle, want, again):
    r = select_head({"base": table(0.80), "hurdle": hurdle}, {"base": 0.9, "hurdle": wql_hurdle})
    assert r["selected"] == want and r["stop_rule_again"] == again
    assert (want == "hurdle") == all(r["conditions"].values())


def test_classifier_checks_flag_a_biased_and_accept_a_calibrated_classifier():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.6, 20_000)
    z, cats, base = rng.random(len(p)) < p, np.where(np.arange(len(p)) % 2, "A", "B"), np.full(len(p), 0.325)
    assert not any(r["flag"] for r in classifier_checks(p, z, cats, base))
    bad = {(r["check"], r["group"]): r["flag"] for r in classifier_checks(p / 3, z, cats, base)}
    assert bad[("mean", "all")] and bad[("reliability", "fifth 5")]


def test_rehearsal_of_both_heads(tmp_path):
    data = many_dormant()
    segments = pd.DataFrame({"item_id": data.items, "abc_class": [*"ABC"] * 13 + ["A"]})
    cfg = dataclasses.replace(small_config(tmp_path), anchor=ANCHOR, rehearsal_origins=(300, 328))
    r = rehearse_heads(data, segments, cfg, BT, SEG, lambda *_: None, FROZEN, EASY)
    assert len(r["calibration"]["base"]) == 24 and r["selection"]["selected"] in ("base", "hurdle")
    assert {"mean", "reliability", "calibration slope", "Brier score", "size P(y <= q)"} <= set(r["classifier"]["check"])
