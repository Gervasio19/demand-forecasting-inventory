"""Accounting of the stress test and the two-way bootstrap (D160, D166, D167, D172)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from dfio.config import load_cost_config
from dfio.simulation.costing import CostReconciliationError, cost_quantities
from dfio.simulation.engine import SimulationInvariantError, check_ledger, simulate, simulation_days
from dfio.simulation.kpis import cycle_frame, in_kpi_window
from dfio.simulation.policy_pipeline import Comparison, comparison_table
from dfio.simulation.stress_stats import Q, TwoWayBootstrap, check_transit, item_costs, kpis, reconcile_costs, weekly_quantities, worst_seeds
from dfio.simulation.targets import SimulationInputs

COSTS = load_cost_config()
R = L = 7


def make(lead, seed=0, n=15, v=20, k=2):
    rng = np.random.default_rng(seed)
    d = simulation_days(v, R, L)
    demand = rng.negative_binomial(0.5, 0.2, (n, d))
    entry = rng.integers(0, 3, n)
    target = rng.integers(0, 45, (k, n, v))
    dates = pd.date_range("2015-04-27", periods=d)
    price = rng.uniform(1, 9, (n, d)).astype(np.float32)
    inputs = SimulationInputs(
        np.array([f"I{i:02d}" for i in range(n)]), dates[np.arange(v) * R] - pd.Timedelta(days=1), dates, (0.9, 0.95), {}, entry,
        rng.random((n, v)) < 0.1, np.zeros((n, v), int), demand, price, np.zeros(d, bool), 0, 0,
    )  # fmt: skip
    led = simulate(demand, target, entry, R, L, target - 1, lead)
    check_ledger(led)
    return led, inputs


def test_weekly_quantities_equal_the_phase_6_cycles():
    led, inputs = make(None)
    q = weekly_quantities(led, inputs, 91)
    cycles, old = cycle_frame(led, inputs, 2, 1), cost_quantities(led, inputs, 91)
    on = np.broadcast_to(np.arange(20)[None, :] >= led.entry[:, None], led.target.shape)
    for name in ("on_hand_value_days", "lost_value", "order_lines", "aged_value"):
        assert np.allclose(q[..., Q[name]][on], old[name], rtol=1e-12)
    for name in ("demand", "served", "lost", "served_value"):
        assert np.allclose(q[..., Q[name]][on], cycles[name], rtol=1e-12)
    assert (q[..., Q["ok_weeks"]][on] == (cycles["lost"] == 0)).all()


def test_costs_reconcile_and_a_wrong_quantity_is_caught():
    lead = np.random.default_rng(2).choice([7, 10, 14], 20)
    led, inputs = make(lead)
    check_transit(led)
    kpi = in_kpi_window(led, 2)
    item = (weekly_quantities(led, inputs, 91) * kpi[None, :, :, None]).sum(axis=2)
    reconcile_costs(led, inputs, item, kpi, COSTS, 0.5, "ok")
    item[1, 0, Q["lost_value"]] += 1
    with pytest.raises(CostReconciliationError, match="policy 1: stockout"):
        reconcile_costs(led, inputs, item, kpi, COSTS, 0.5, "x")
    with pytest.raises(SimulationInvariantError, match="in transit"):
        check_transit(dataclasses.replace(led, lead=np.full(20, 7)))


def test_kpis_by_hand():
    """2 runs of 10 days: 90 of 100 units served, stock 700 USD-days at retail per run, 5 USD-days in transit."""
    t = np.zeros(len(Q))
    for name, value in dict(demand=100, served=90, lost=10, weeks=8, ok_weeks=6, order_lines=20, on_hand_value_days=1400, transit_value_days=10,
                            served_value=180, lost_value=30, aged_value=40).items():  # fmt: skip
        t[Q[name]] = value
    r = kpis(t, 10, 2, COSTS.base, (0.0, 0.5))
    assert r["fill_rate"] == 0.9 and r["csl"] == 0.75 and r["on_hand_cost"] == pytest.approx(49) and r["transit_cost"] == pytest.approx(0.35)
    assert r["turnover"] == pytest.approx(365 * 180 / 1400) and r["stockout"] == pytest.approx(6) and r["ordering"] == pytest.approx(2)
    assert r["holding"] == pytest.approx(1400 * 0.7 * 0.25 / 365 / 2) and r["write_off_0"] == 0 and r["write_off_50"] == pytest.approx(7)
    assert r["total_50"] - r["total_0"] == pytest.approx(7) and r["total_0"] == pytest.approx(r["holding"] + 8)
    assert item_costs(t, COSTS.base, 0.5) == pytest.approx(2 * r["total_50"])


def test_one_seed_is_the_phase_6_item_bootstrap():
    rng = np.random.default_rng(0)
    cols = ("on_hand_value_days", "lost_value", "order_lines", "aged_value")
    a, b = (pd.DataFrame(rng.gamma(1, 50, (80, 4)), columns=cols) for _ in "ab")
    c = COSTS.base
    old = comparison_table({("m", "a"): a, ("m", "b"): b}, [Comparison("P1", "base", ("m", "a"), ("m", "b"), c)], 300, 7, 0.95).iloc[0]
    from dfio.simulation.costing import total_cost

    x = (total_cost(a, c) - total_cost(b, c)).to_numpy()[:, None]
    assert TwoWayBootstrap(80, 1, 300, 7, 0.95).interval(x) == pytest.approx((old["difference"], old["ci_low"], old["ci_high"]), rel=1e-12)


def test_two_way_interval_covers_both_sources():
    rng = np.random.default_rng(1)
    items, seeds = rng.normal(0, 1, (200, 1)), rng.normal(0, 1, (1, 30))
    boot = TwoWayBootstrap(200, 30, 2000, 3, 0.95)

    def width(x):
        _, lo, hi = boot.interval(x)
        return hi - lo

    only_items, only_seeds, both = width(items + 0 * seeds), width(0 * items + seeds), width(items + seeds)
    assert only_items == pytest.approx(2 * 1.96 * items.std() * np.sqrt(200), rel=0.08)
    assert only_seeds == pytest.approx(2 * 1.96 * 200 * seeds.std() / np.sqrt(30), rel=0.08)
    assert both == pytest.approx(np.hypot(only_items, only_seeds), rel=0.08)
    m, *_ = boot.interval(items + seeds)
    assert m == pytest.approx((items + seeds).sum(axis=0).mean())


def test_worst_seeds():
    assert worst_seeds(np.array([3.0, 9.0, 1.0, 9.0, 4.0]), 3).tolist() == [1, 3, 4]
