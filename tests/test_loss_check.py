"""The synthetic loss check uses the event order of the engine and two correct formulas (D191-D193)."""

import dataclasses

import numpy as np

from dfio.config import load_cost_config
from dfio.inventory import loss_check as lc
from dfio.simulation.engine import simulate


def test_long_run_matches_the_engine():
    t = dataclasses.replace(lc.TYPES["fast"], weeks=60)
    rng = np.random.default_rng(5)
    x, grid, v = lc.draw_demand(t, rng, 40), np.arange(0, 50, 3), 58
    lead = rng.choice(lc.LEADS, (40, 60), p=lc.PROBS)
    lost, held = lc.long_run(x, lead, grid, warm_up=0)
    target = np.broadcast_to(grid[:, None, None], (len(grid), 40, v)).astype(np.int64)
    led = simulate(x[:, : (v - 1) * 7 + 14], target, np.zeros(40, int), 7, 7, None, lead[:, :v])
    np.testing.assert_allclose(led.lost[:, :, : v * 7].sum(axis=2) / v, lost)
    np.testing.assert_allclose(led.on_hand[:, :, : v * 7].mean(axis=2), held)


def test_formulas_at_zero_stock_and_costs():
    t = lc.TYPES["fast"]
    g = lc._shortfall(t, np.zeros((1, 1)))
    s = np.arange(40)
    f = lc.per_cycle_loss(g, s)
    assert abs(f[0] - 10) < 1e-6 and (np.diff(f) <= 1e-12).all()  # one week of demand, never rises
    assert np.diff(f)[0] > np.diff(f)[14]  # the first unit looks nearly worthless: not convex
    fix = lc.corrected_loss(g, s)
    assert (np.diff(fix, 2) > -1e-6).all()
    base = load_cost_config().base
    assert np.isclose(lc.UNDERAGE, base.underage / base.unit_cost) and np.isclose(lc.OVERAGE, base.overage(7) / base.unit_cost)
