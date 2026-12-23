"""Cost model, critical ratio, window distributions and cost accounting on hand-worked cases (D127-D133, D140)."""

import dataclasses

import numpy as np
import pytest
from scipy import stats
from test_sim_kpis import make, weekly

from dfio.config import load_cost_config, load_policy_config
from dfio.forecasting.base import WindowDist
from dfio.forecasting.heads import nb1_quantiles
from dfio.forecasting.hurdle import mixture_quantiles
from dfio.inventory.costs import CostParams, critical_ratio
from dfio.inventory.window_dist import dist_cdf, dist_mean, dist_quantile, expected_loss
from dfio.simulation.costing import (
    CostReconciliationError, aged_units, cost_components, cost_quantities, daily_costs, reconcile, total_cost,
)  # fmt: skip
from dfio.simulation.kpis import in_kpi_window

BASE, CLIP = load_cost_config().base, load_policy_config().tau_clip


def dist(mean, d, p_zero=0.0, hurdle=False):
    mean, d, p_zero, hurdle = np.broadcast_arrays(np.atleast_1d(np.asarray(mean, float)), d, p_zero, hurdle)
    return WindowDist(mean, d.astype(float), p_zero.astype(float), hurdle)


# ------------------------------------------------------------------ critical ratio


def test_critical_ratio_by_hand():
    # Cu = 0.30 + 0.10; Co = 0.70 * 0.25 * 7 / 365
    assert critical_ratio(BASE, 7, CLIP) == pytest.approx(0.4 / (0.4 + 0.7 * 0.25 * 7 / 365))
    assert critical_ratio(BASE, 7, CLIP) == pytest.approx(0.99168, abs=5e-6)
    # margin 0.15: Cu 0.25, unit cost 0.85
    assert critical_ratio(BASE.scaled("margin", 0.5), 7, CLIP) == pytest.approx(0.98396, abs=5e-6)
    # write-off of half / all of the unit cost after 91 days
    assert critical_ratio(BASE, 7, CLIP, 0.5, 91) == pytest.approx(0.4 / (0.4 + 0.7 * (0.25 * 7 / 365 + 0.5 / 13)))
    assert critical_ratio(BASE, 7, CLIP, 1.0, 91) == pytest.approx(0.87488, abs=1e-5)


def test_critical_ratio_is_clipped():
    assert critical_ratio(BASE.scaled("holding_rate", 0.5), 7, CLIP) == 0.995
    assert critical_ratio(CostParams(0.0, 5.0, 0.01, 0.0), 7, CLIP) == 0.50


def test_scenarios_change_one_parameter():
    sc = load_cost_config().scenarios
    assert list(sc) == ["margin-50%", "margin+50%", "holding_rate-50%", "holding_rate+50%", "goodwill-50%", "goodwill+50%"]
    for name, c in sc.items():
        changed = [f.name for f in dataclasses.fields(c) if getattr(c, f.name) != getattr(BASE, f.name)]
        assert changed == [name[:-4]]
    assert sc["margin+50%"].margin == pytest.approx(0.45)


def test_invalid_costs_are_rejected():
    with pytest.raises(ValueError):
        CostParams(1.0, 0.25, 0.1, 0.2)
    with pytest.raises(ValueError):
        CostParams(0.3, -0.25, 0.1, 0.2)


# ------------------------------------------------------------------ distributions

GRID = [(70, 2.0), (3.5, 8.0), (0.2, 1.3), (12, 1.0), (40, 60.0)]


@pytest.mark.parametrize("mean,d", GRID)
def test_nb1_loss_and_cdf_match_direct_sums(mean, d):
    law = stats.poisson(mean) if d == 1 else stats.nbinom(mean / (d - 1), 1 / d)
    ks = np.arange(0, 20000)
    for s in (0, 1, 5, 30, 120):
        assert expected_loss(dist(mean, d), s)[0] == pytest.approx(law.sf(ks[s:]).sum(), rel=1e-7, abs=1e-10)
        assert dist_cdf(dist(mean, d), s)[0] == pytest.approx(law.cdf(s))


@pytest.mark.parametrize("p_zero", [0.2, 0.81, 0.995])
def test_hurdle_loss_and_mean_match_direct_sums(p_zero):
    mean, d = 10.0, 8.0
    ks = np.arange(0, 5000)
    pmf = stats.nbinom.pmf(ks, mean / (d - 1), 1 / d)
    pmf[0] = 0
    pmf = (1 - p_zero) * pmf / pmf.sum()
    x = dist(mean, d, p_zero, True)
    assert dist_mean(x)[0] == pytest.approx((ks * pmf).sum())
    for s in (0, 1, 10, 60):
        assert expected_loss(x, s)[0] == pytest.approx((np.maximum(ks - s, 0) * pmf).sum())
        assert dist_cdf(x, s)[0] == pytest.approx(p_zero + pmf[: s + 1].sum())


def test_quantiles_equal_the_forecast_heads():
    rng = np.random.default_rng(0)
    mean, d, p0 = rng.gamma(1, 10, 400), rng.uniform(1.02, 40, 400), rng.uniform(0, 1, 400)
    mean[:5] = 0
    for tau in (0.5, 0.95, 0.992):
        assert (dist_quantile(dist(mean, d), tau) == nb1_quantiles(mean, d, [tau])[:, 0]).all()
        assert (dist_quantile(dist(mean + 0.1, d, p0, True), tau) == mixture_quantiles(p0, mean + 0.1, d, [tau])[:, 0]).all()


def test_zero_demand_needs_nothing():
    x = dist(0.0, 3.0)
    assert dist_quantile(x, 0.99)[0] == 0 and expected_loss(x, 0)[0] == 0 and dist_cdf(x, 0)[0] == 1


# ------------------------------------------------------------------ accounting


@pytest.fixture()
def toy():
    """One item, price $2, S = 5, 5, 2; weekly demand 3, 4, 1, 1 on the third day of each week."""
    return make(weekly(3, 4, 1, 1)[None], [[[5, 5, 2]]], warmup=1)


def test_toy_costs_exactly(toy):
    led, inputs, cycles = toy
    # d0: S = 5, order 0. d2: sell 3 -> 2. d7: order 3 (arrives d14). d9: demand 4, sell 2, lose 2 -> 0.
    # d14: +3 -> 3, position 3 > S = 2, order 0. d16: sell 1 -> 2. d21: nothing arrives. d23: sell 1 -> 1.
    assert led.on_hand[0, 0].tolist() == [5] * 2 + [2] * 5 + [2] * 2 + [0] * 5 + [3] * 2 + [2] * 5 + [2] * 2 + [1] * 5
    assert led.lost.sum() == 2 and led.orders[0, 0][[0, 7, 14]].tolist() == [0, 3, 0]
    q = cost_quantities(led, inputs, age_days=10)
    # governed cycles are days 7-13, 14-20, 21-27; stock-days 4, 16, 9 at $2
    assert q["on_hand_value_days"].tolist() == [8, 32, 18]
    assert q["lost_value"].tolist() == [4, 0, 0] and q["order_lines"].tolist() == [0, 1, 0]
    # the opening 5 units: at day 10 all are sold; the 3 units received on d14 have 1 left on d24
    assert q["aged_value"].tolist() == [0, 0, 2]
    costs = CostParams(margin=0.25, holding_rate=0.365, goodwill=0.05, order_line=0.5)
    parts = cost_components(q.sum(), costs, 0.5)
    assert parts["holding"] == pytest.approx(58 * 0.75 * 0.001)
    assert parts["stockout"] == pytest.approx(4 * 0.30)
    assert parts["ordering"] == pytest.approx(0.5)
    assert parts["write_off"] == pytest.approx(2 * 0.75 * 0.5)
    assert total_cost(q.sum(), costs, 0.5) == pytest.approx(0.0435 + 1.2 + 0.5 + 0.75)


def test_aged_units_are_charged_once_first_in_first_out():
    led, *_ = make(weekly(1, 0, 2, 0, 0, 1)[None], [[[4, 6, 6, 6, 6]]])
    a = aged_units(led, 14)[0, 0]
    # opening 4 units: 1 sold on d2; by the end of d14 still 3 of them on hand -> 3 on d14
    # d7 orders 3 -> received d14; by d28 sales are 3, all from the opening stock -> 3 on d28
    # d21 orders 2 -> received d28; aged on d42, outside the simulation
    assert {int(t): int(a[t]) for t in np.flatnonzero(a)} == {14: 3, 28: 3}
    assert aged_units(led, 1000).sum() == 0


def test_daily_and_cycle_costs_reconcile_on_random_ledgers():
    rng = np.random.default_rng(4)
    led, inputs, cycles = make(
        rng.poisson(1.0, (6, 7 * 13)), rng.integers(4, 25, (1, 6, 12)), entry=[0, 0, 1, 2, 0, 5], price=rng.uniform(1, 9, (6, 7 * 13)), warmup=2
    )
    q = cost_quantities(led, inputs, 21)
    assert len(q) == len(cycles) and np.allclose(q["on_hand_value_days"], cycles["on_hand_value_days"])
    in_kpi = in_kpi_window(led, 2)
    daily = daily_costs(led, inputs, BASE, 21, 0.5, in_kpi)
    parts = cost_components(q[cycles["in_kpi"]].sum(), BASE, 0.5)
    assert min(daily.values()) > 0
    reconcile(daily, parts, "random")
    with pytest.raises(CostReconciliationError):
        reconcile(daily | {"holding": daily["holding"] * 1.001}, parts, "broken")
