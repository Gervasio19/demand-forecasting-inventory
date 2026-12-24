"""Random lead times: hand-computed late order, arrivals, common random numbers (D158-D160)."""

import dataclasses

import numpy as np
import pytest

from dfio.config import load_simulation_config, load_stress_config
from dfio.simulation.engine import SimulationInvariantError, check_ledger, in_transit, simulate, simulation_days
from dfio.simulation.leadtime import delivery_leads, department_leads

CFG = load_stress_config()
R = L = 7
FIELDS = ("initial", "receipts", "orders", "served", "lost", "on_hand", "position_before")


def test_config_is_the_registered_one():
    sim = load_simulation_config()
    assert (CFG.lead_days, CFG.lead_probs, CFG.n_seeds) == ((7, 10, 14), (0.8, 0.15, 0.05), 30)
    assert (CFG.shock_first, CFG.shock_last, CFG.shock_share) == (1690, 1717, 0.3) and CFG.scenarios == {"base": 0, "up": 1, "down": -1}
    assert CFG.criteria == {"R1": ("NV", "U95"), "R2": ("RSS", "NV")} and CFG.n_worst == 3 and CFG.resamples == 2000
    assert CFG.windows == tuple(sim.review_period + x for x in CFG.lead_days) and CFG.known_until == sim.last_review + 28
    assert CFG.lead_days[-1] - CFG.lead_days[0] <= sim.review_period  # orders never cross
    with pytest.raises(ValueError, match="add up to 1"):
        dataclasses.replace(CFG, lead_probs=(0.8, 0.1, 0.05))


def test_one_late_order_by_hand():
    """S = 10, one unit a day, L = 7, 14, 7. The order of review 1 is late and arrives with that of review 2.

    Day 0: stock 10. Day 7: stock 3 (+0 ordered at day 0) -> order 7, due day 21. Stock runs out after day 9.
    Day 14: position 0 + 7 -> order 3, due day 21. Day 21: 7 + 3 arrive together.
    """
    d = simulation_days(3, R, L)
    assert d == 28
    led = simulate(np.ones((1, d), int), np.full((1, 1, 3), 10), np.zeros(1, int), R, L, lead=np.array([7, 14, 7]))
    check_ledger(led)
    assert led.orders[0, 0, [0, 7, 14]].tolist() == [0, 7, 3]
    assert np.flatnonzero(led.receipts[0, 0]).tolist() == [21] and led.receipts[0, 0, 21] == 10
    assert led.on_hand[0, 0].tolist() == [9, 8, 7, 6, 5, 4, 3, 2, 1, 0] + [0] * 11 + [9, 8, 7, 6, 5, 4, 3]
    assert np.flatnonzero(led.lost[0, 0]).tolist() == list(range(10, 21))
    assert in_transit(led)[0, 0].tolist() == [0] * 7 + [7] * 7 + [10] * 7 + [0] * 7
    # fixed Monday weeks: 1 and 2 fail, 0 and 3 pass
    assert (led.lost[0, 0].reshape(4, 7).sum(axis=1) == 0).tolist() == [True, False, False, True]


def case(seed=3, n=40, v=12, k=2):
    rng = np.random.default_rng(seed)
    d = simulation_days(v, R, L)
    demand = rng.negative_binomial(0.5, 0.2, (n, d))
    target = rng.integers(0, 60, (k, n, v))
    reorder = np.maximum(target - rng.integers(1, 9, target.shape), -1)
    return demand, target, rng.integers(0, 3, n), reorder


def test_constant_lead_equals_the_fixed_engine():
    demand, target, entry, reorder = case()
    for s in (None, reorder):
        a = simulate(demand, target, entry, R, L, s)
        for lead in (np.full(12, 7), np.full((40, 12), 7)):
            b = simulate(demand, target, entry, R, L, s, lead)
            check_ledger(b)
            assert all((getattr(a, f) == getattr(b, f)).all() for f in FIELDS)


@pytest.mark.parametrize("per_item", [False, True])
def test_every_order_arrives_after_its_drawn_lead_time(per_item):
    demand, target, entry, reorder = case()
    rng = np.random.default_rng(5)
    lead = rng.choice([7, 10, 14], (40, 12) if per_item else 12)
    lead[..., -1] = 14
    led = simulate(demand, target, entry, R, L, reorder, lead)
    check_ledger(led)
    full = np.broadcast_to(lead, (40, 12))
    for i in range(0, 40, 7):  # slow, independent recount
        due = np.zeros(led.n_days, int)
        for r in range(12):
            if r * R + full[i, r] < led.n_days:
                due[r * R + full[i, r]] += led.orders[0, i, r * R]
        assert (led.receipts[0, i] == due).all()
    assert (in_transit(led)[:, :, -1] > 0).any()  # late orders are still on their way at the end


def test_reorder_below_target_is_order_up_to():
    demand, target, entry, _ = case()
    lead = np.random.default_rng(1).choice([7, 10, 14], 12)
    a, b = simulate(demand, target, entry, R, L, None, lead), simulate(demand, target, entry, R, L, target - 1, lead)
    assert all((getattr(a, f) == getattr(b, f)).all() for f in FIELDS)


def test_checks_catch_a_moved_receipt_and_bad_leads():
    demand, target, entry, _ = case()
    lead = np.full(12, 10)
    led = simulate(demand, target, entry, R, L, None, lead)
    with pytest.raises(SimulationInvariantError, match="drawn lead time"):
        check_ledger(dataclasses.replace(led, lead=np.full(12, 7)))
    for bad in (np.zeros(12, int), np.full(11, 7), np.full(12, 7.0)):
        with pytest.raises(ValueError, match="lead"):
            simulate(demand, target, entry, R, L, None, bad)


def test_draws_are_fixed_and_shared():
    a = delivery_leads(CFG, 51)
    assert a.shape == (30, 51) and (a == delivery_leads(CFG, 51)).all() and set(np.unique(a)) == {7, 10, 14}
    assert np.round([(a == x).mean() for x in (7, 10, 14)], 4).tolist() == [0.7948, 0.1549, 0.0503]  # as seen in the design
    late = np.sort((a == 14).sum(axis=1))
    assert late[0] == 0 and late[-1] == 8
    dept = np.array(["A", "B", "A", "C"])
    b = department_leads(CFG, 51, dept)
    assert b.shape == (30, 4, 51) and (b[:, 0] == b[:, 2]).all() and (b[:, 0] != b[:, 1]).any()
    assert (b == department_leads(CFG, 51, dept)).all()
