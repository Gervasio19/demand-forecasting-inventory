"""Savings at equal fill rate: interpolation, no extrapolation, verdict, paired bootstrap (D83, D86)."""

import numpy as np
import pandas as pd
import pytest

from dfio.simulation.tradeoff import saving_at_equal_service, tradeoff_table, verdict

LEVELS = (0.8, 0.9, 0.95)


def test_interpolates_between_points_and_never_extrapolates():
    s = saving_at_equal_service([0.8, 0.9, 1.0], [100, 200, 400], [0.7, 0.85, 0.9, 1.0, 1.01], [100, 200, 200, 200, 500])
    assert np.isnan(s[[0, 4]]).all()
    assert s[1:4] == pytest.approx([0.25, 0.0, -1.0])


def test_reference_points_may_come_in_any_order():
    assert saving_at_equal_service([1.0, 0.8], [400, 100], [0.9], [500])[0] == pytest.approx(0.5)


def _totals(stock_factor, n=40, seed=0):
    rng = np.random.default_rng(seed)
    demand = rng.integers(50, 150, n)[:, None] * np.ones((1, 3))
    served = demand * np.array([0.8, 0.9, 0.96])
    stock = demand * np.array([5.0, 8.0, 12.0]) * stock_factor
    ones = np.ones_like(demand)
    return {"demand": demand, "served": served, "ok": ones * [0.7, 0.8, 0.9], "cycles": ones, "on_hand_days": stock, "on_hand_value_days": 3 * stock}


def test_uniform_saving_is_recovered_with_a_degenerate_ci():
    t = tradeoff_table({"ses": _totals(1.0), "x": _totals(1.25)}, LEVELS, "ses", 10, 200, 1, 0.95)
    assert len(t) == 2 * 3
    assert np.allclose(t["saving"], 0.2) and np.allclose(t[["ci_low", "ci_high"]], 0.2)
    assert np.allclose(t["stock_reference"], 0.8 * t["stock_comparator"])
    assert verdict(t, "x") == "better"


def test_csl_axis_uses_cycles_not_units():
    better_csl = _totals(1.0)
    better_csl["ok"] = better_csl["ok"] + 0.05  # same stock and fill rate, higher CSL
    args = (LEVELS, "ses", 10, 20, 1, 0.95)
    totals = {"ses": _totals(1.0), "x": better_csl}
    fill, csl = tradeoff_table(totals, *args), tradeoff_table(totals, *args, service="csl")
    assert np.allclose(fill["saving"], 0) and (csl["saving"].dropna() < 0).all()
    assert csl["service_level"].iloc[:3].tolist() == pytest.approx([0.75, 0.85, 0.95])
    assert np.isnan(csl["saving"].iloc[2])  # 0.95 is above the reference curve


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    noisy = _totals(1.0)
    f = np.random.default_rng(2).uniform(0.7, 1.9, (40, 1))
    noisy = {**noisy, "on_hand_days": noisy["on_hand_days"] * f, "on_hand_value_days": noisy["on_hand_value_days"] * f}
    args = ({"ses": _totals(1.0), "x": noisy}, LEVELS, "ses", 10, 300, 7, 0.95)
    a, b = tradeoff_table(*args), tradeoff_table(*args)
    pd.testing.assert_frame_equal(a, b)
    assert (a["ci_low"] < a["saving"]).all() and (a["saving"] < a["ci_high"]).all()


def test_verdict_follows_the_preregistered_rule():
    t = pd.DataFrame({"comparator": ["x"] * 3 + ["y"], "saving": [0.1, np.nan, -0.01, np.nan]})
    assert verdict(t, "x") == "mixed"
    assert verdict(t.iloc[:2], "x") == "better"
    assert verdict(t, "y") == "not comparable"
