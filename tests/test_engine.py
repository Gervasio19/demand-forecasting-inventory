"""Simulator: hand-computed toy, event order, invariants, oracle (D77, D79)."""

import dataclasses

import numpy as np
import pytest

from dfio.simulation.engine import SimulationInvariantError, check_ledger, simulate, simulation_days

R = L = 7


def weekly(*units, day=2):
    """Demand that falls on one weekday of each week (default: Wednesday)."""
    out = np.zeros(7 * len(units), int)
    out[day::7] = units
    return out


@pytest.fixture()
def toy():
    """3 items x 4 weeks, 3 reviews (Mondays of weeks 0, 1, 2), one policy.

    A: S = 20, 20, 20; demand 12, 11, 10, 4   -> loses 3 in week 1
    B: S = 10, 10, 4;  demand 3, 0, 1, 2      -> the target falls, no order at review 2
    C: enters at review 1; S = -, 6, 6; demand (5 ignored), 6, 2, 1 -> sells out exactly, then loses 2
    """
    demand = np.stack([weekly(12, 11, 10, 4), weekly(3, 0, 1, 2), weekly(5, 6, 2, 1)])
    target = np.array([[[20, 20, 20], [10, 10, 4], [99, 6, 6]]])
    return simulate(demand, target, np.array([0, 0, 1]), R, L)


def test_toy_matches_hand_computation(toy):
    check_ledger(toy)
    mondays, sundays, wednesdays = np.arange(4) * 7, np.arange(4) * 7 + 6, np.arange(4) * 7 + 2
    # inventory position before each review: A 20 | 8+0 | 0+12;  B 10 | 7 | 7+3;  C - | 6 | 0
    assert toy.position_before[0].tolist() == [[20, 8, 12], [10, 7, 10], [0, 6, 0]]
    assert toy.orders[0][:, mondays].tolist() == [[0, 12, 8, 0], [0, 3, 0, 0], [0, 0, 6, 0]]
    assert toy.receipts[0][:, mondays].tolist() == [[0, 0, 12, 8], [0, 0, 3, 0], [0, 0, 0, 6]]
    assert toy.served[0][:, wednesdays].tolist() == [[12, 8, 10, 4], [3, 0, 1, 2], [0, 6, 0, 1]]
    assert toy.lost[0][:, wednesdays].tolist() == [[0, 3, 0, 0], [0, 0, 0, 0], [0, 0, 2, 0]]
    assert toy.on_hand[0][:, sundays].tolist() == [[8, 0, 2, 6], [7, 7, 9, 7], [0, 0, 0, 5]]
    # full daily path of item A
    a = [20, 20] + [8] * 7 + [0] * 5 + [12, 12] + [2] * 5 + [10, 10] + [6] * 5
    assert toy.on_hand[0, 0].tolist() == a
    assert toy.orders.sum() == 29 and toy.receipts.sum() == 29


def test_lost_units_do_not_consume_later_stock(toy):
    """Item A: demand of weeks 1-2 is 21 > S = 20, yet the cycle governed by review 1 loses nothing."""
    assert toy.demand[0, 7:21].sum() == 21
    assert toy.lost[0, 0, 14:21].sum() == 0


def test_event_order_covers_exactly_r_plus_l_days():
    """One unit a day and S = 14: end-of-day stock runs 6 -> 0 with no loss.

    An end-of-day review with start-of-day receipts would run 7 -> 1 (one hidden extra day)."""
    d = simulation_days(5, R, L)
    led = simulate(np.ones((1, d), int), np.full((1, 1, 5), 14), np.zeros(1, int), R, L)
    check_ledger(led)
    assert led.lost.sum() == 0
    assert led.on_hand[0, 0, 14:].tolist() == [6, 5, 4, 3, 2, 1, 0] * ((d - 14) // 7)


def test_receipts_can_serve_demand_of_the_same_day():
    demand = np.zeros((1, 21), int)
    demand[0, 6] = 5  # sells out on Sunday of week 0
    demand[0, 14] = 5  # the replacement ordered on Monday of week 1 arrives this morning
    led = simulate(demand, np.full((1, 1, 2), 5), np.zeros(1, int), R, L)
    assert led.receipts[0, 0, 14] == 5 and led.lost.sum() == 0


@pytest.fixture(scope="module")
def random_case():
    rng = np.random.default_rng(3)
    n, v = 60, 12
    d = simulation_days(v, R, L)
    demand = rng.negative_binomial(0.4, 0.2, (n, d)) * (rng.random((n, d)) < 0.5)
    entry = rng.integers(0, 4, n)
    return demand, entry, v, rng


def test_oracle_target_never_loses_a_unit(random_case):
    """Perfect foresight (S = realised demand of the next R + L days): exactly zero lost sales."""
    demand, entry, v, _ = random_case
    s = np.stack([demand[:, r * R : r * R + R + L].sum(axis=1) for r in range(v)], axis=1)
    led = simulate(demand, s[None], entry, R, L)
    check_ledger(led)
    assert led.demand.sum() > 0 and led.lost.sum() == 0


def test_covered_window_implies_no_stockout_in_the_governed_cycle(random_case):
    """D14 <= S_r is sufficient for the cycle governed by review r (CSL >= coverage)."""
    demand, entry, v, rng = random_case
    s = rng.integers(0, 40, (3, len(demand), v))
    led = simulate(demand, s, entry, R, L)
    check_ledger(led)
    seen = 0
    for r in range(v):
        d14 = led.demand[:, r * R : r * R + R + L].sum(axis=1)
        lost = led.lost[:, :, r * R + L : r * R + L + R].sum(axis=2)
        covered = (d14[None] <= s[:, :, r]) & (entry <= r)[None]
        assert (lost[covered] == 0).all()
        seen += covered.sum()
    assert seen > 100 and led.lost.sum() > 0


def test_lead_time_longer_than_the_review_period():
    v = 6
    d = simulation_days(v, 7, 14)
    led = simulate(np.ones((1, d), int), np.full((1, 1, v), 21), np.zeros(1, int), 7, 14)
    check_ledger(led)
    assert led.lost.sum() == 0 and led.on_hand[0, 0, 21:28].tolist() == [6, 5, 4, 3, 2, 1, 0]


def test_entry_ignores_earlier_demand_and_starts_with_the_target(toy):
    assert toy.demand[2, :7].sum() == 0
    assert toy.initial[0, 2, 7] == 6 and toy.initial[0, 2].sum() == 6


def _broken(led, name, index, delta):
    arr = getattr(led, name).copy()
    arr[index] += delta
    return dataclasses.replace(led, **{name: arr})


@pytest.mark.parametrize(
    "name, index, delta, message",
    [
        ("on_hand", (0, 0, 13), -1, "on hand is negative"),
        ("on_hand", (0, 0, 3), 1, "balance"),
        ("served", (0, 0, 3), 1, "served exceeds demand"),
        ("lost", (0, 0, 3), 1, "lost != demand - served"),
        ("lost", (0, 0, 3), -1, "lost units are negative"),
        ("orders", (0, 0, 0), -1, "order is negative"),
        ("orders", (0, 0, 3), 1, "outside a review day"),
        ("orders", (0, 0, 14), 1, "exactly L days later"),
        ("position_before", (0, 0, 1), 12, "max\\(0, S"),
        ("position_before", (0, 1, 2), 1, "recorded inventory position"),
    ],
)
def test_each_invariant_catches_a_corrupted_ledger(toy, name, index, delta, message):
    with pytest.raises(SimulationInvariantError, match=message):
        check_ledger(_broken(toy, name, index, delta))


def test_loss_with_stock_left_is_caught(toy):
    """Refusing a sale while stock is on the shelf keeps the balance but is not lost-sales logic."""
    led = _broken(_broken(toy, "served", (0, 1, 23), -1), "lost", (0, 1, 23), 1)
    on_hand = led.on_hand.copy()
    on_hand[0, 1, 23:] += 1
    with pytest.raises(SimulationInvariantError, match="while stock was left"):
        check_ledger(dataclasses.replace(led, on_hand=on_hand))


def test_inputs_are_validated():
    ok = np.zeros((1, 14), int)
    with pytest.raises(TypeError):
        simulate(ok.astype(float), np.zeros((1, 1, 1), int), np.zeros(1, int), R, L)
    with pytest.raises(ValueError, match="shape"):
        simulate(ok[:, :-1], np.zeros((1, 1, 1), int), np.zeros(1, int), R, L)
    with pytest.raises(ValueError, match="entry"):
        simulate(ok, np.zeros((1, 1, 1), int), np.array([1]), R, L)


# ------------------------------------------------------------------ (R, s, S), D130


def test_reorder_point_by_hand():
    """S = 10, s = 4, weekly demand 3: positions before the reviews are 10, 7, 4, 10 -> one order of 6."""
    led = simulate(weekly(3, 3, 3, 3, 3)[None], np.full((1, 1, 4), 10), np.zeros(1, int), R, L, np.full((1, 1, 4), 4))
    check_ledger(led)
    assert led.position_before[0, 0].tolist() == [10, 7, 4, 7]
    assert led.orders[0, 0][[0, 7, 14, 21]].tolist() == [0, 0, 6, 0]


def test_never_orders_above_the_reorder_point_and_s_minus_one_is_order_up_to():
    rng = np.random.default_rng(8)
    n, v = 30, 20
    demand = rng.poisson(rng.uniform(0.1, 4, (n, 1)), (n, simulation_days(v, R, L)))
    target, entry = rng.integers(0, 60, (1, n, v)), rng.integers(0, 5, n)
    s = np.maximum(-1, target - rng.integers(1, 20, target.shape))
    led = simulate(demand, target, entry, R, L, s)
    check_ledger(led)
    q = led.orders[:, :, np.arange(v) * R]
    assert (q[led.position_before > s] == 0).all() and (q > 0).any()
    base, same = simulate(demand, target, entry, R, L), simulate(demand, target, entry, R, L, target - 1)
    for name in ("orders", "on_hand", "lost"):
        assert (getattr(base, name) == getattr(same, name)).all()
    broken = dataclasses.replace(led, reorder=np.where(q > 0, led.position_before - 1, s))
    with pytest.raises(SimulationInvariantError, match="above the reorder point"):
        check_ledger(broken)


def test_reorder_point_is_validated():
    demand, target = np.zeros((1, 21), int), np.full((1, 1, 2), 5)
    for bad in (np.full((1, 1, 2), 5), np.full((1, 1, 2), -2), np.full((1, 2), 1), np.full((1, 1, 2), 1.0)):
        with pytest.raises(ValueError):
            simulate(demand, target, np.zeros(1, int), R, L, bad)
