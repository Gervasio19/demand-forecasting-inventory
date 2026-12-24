"""Unit steps, buying orders and the solver against brute force and MILP (D194-D199)."""

import itertools

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

from dfio.config import load_cost_config
from dfio.forecasting.base import WindowDist
from dfio.inventory.allocation import (
    ABC, BUDGET_TOLERANCE, CYC, GREEDY, PROP, UNI, Steps, allocate, allocate_with_floors, best_average, build_steps, buying_order,
    expected_fill, net_gain,
)  # fmt: skip
from dfio.inventory.costs import critical_ratio
from dfio.inventory.mixture import mixture_loss, mixture_target

COSTS = load_cost_config().base
K, H = COSTS.underage / COSTS.unit_cost, COSTS.overage(7) / COSTS.unit_cost
TAU = critical_ratio(COSTS, 7, (0.5, 0.995))
W = (0.8, 0.15, 0.05)
LONG, SHORT = (14, 17, 21), (7, 10, 14)


def windows(week, d, p_zero=None):
    week, d = np.asarray(week, float), np.asarray(d, float)
    hurdle = np.zeros(len(week), bool) if p_zero is None else np.asarray(p_zero) > 0
    p0 = np.zeros(len(week)) if p_zero is None else np.asarray(p_zero, float)
    make = lambda w: WindowDist(week * w / 7, d, np.where(hurdle, p0 ** (w / 14), 0.0), hurdle)  # noqa: E731
    return [make(w) for w in LONG], [make(w) for w in SHORT]


def steps_of(week, d, p_zero=None, tau=TAU):
    long, short = windows(week, d, p_zero)
    return build_steps(long, short, W, tau, np.ones(len(week), bool)), long, short


def flat(gains):
    """Steps with given gains (as pure loss gains)."""
    offset = np.concatenate([[0], np.cumsum([len(g) for g in gains])])
    g = np.concatenate(gains).astype(float)
    return Steps(offset, np.zeros(len(g)), g, np.array([sum(x) for x in gains], float), 0)


def solve(gains, cost, budget, position=None, method=CYC):
    st = flat(gains)
    pos = np.zeros(len(gains), np.int64) if position is None else np.asarray(position)
    return allocate(buying_order(method, st, 1.0, 0.0), st, pos, np.asarray(cost, float), budget)


def saving(gains, cost, level, position=None):
    pos = np.zeros(len(gains), int) if position is None else position
    return sum(c * sum(g[p:s]) for g, c, s, p in zip(gains, cost, level, pos))


def test_steps_are_differences_of_the_loss():
    st, long, short = steps_of([10, 2, 0.3, 2], [2, 8, 1.0, 2.5], [0, 0, 0, 0.7])
    level = np.arange(st.top.max() + 1)[:, None]

    def f(dists):
        return np.stack([mixture_loss(dists, W, np.full(4, s)) for s in level[:, 0]])

    loss = f(long) - f(short)
    for i in range(4):
        a, b = st.offset[i], st.offset[i + 1]
        want = loss[: b - a, i] - loss[1 : b - a + 1, i]
        np.testing.assert_allclose(st.loss[a:b], np.maximum(want, 0), atol=1e-9)
        assert st.loss_at_zero[i] == pytest.approx(loss[0, i])
    assert (st.top == mixture_target(long, W, TAU)).all()


def test_old_loss_without_budget_is_exactly_the_critical_ratio():
    """c [h E(S - D)+ + k E(D - S)+] with lambda = 0 gives tau* = Cu / (Cu + Co)."""
    assert TAU == pytest.approx(K / (K + H)) == pytest.approx(COSTS.underage / (COSTS.underage + COSTS.overage(7)))
    rng = np.random.default_rng(0)
    week, d = np.exp(rng.normal(0.7, 1.3, 300)), 1 + rng.gamma(2, 1, 300)
    st, long, _ = steps_of(week, d, rng.choice([0, 0, 0.5, 0.9], 300), tau=0.9995)  # room above tau*
    level = allocate(buying_order(CYC, st, K, H, old_loss=True), st, np.zeros(300, int), np.ones(300), np.inf).level
    assert (level == mixture_target(long, W, TAU)).all() and (level < st.top).any()
    # and the same S minimises the cost written in full
    cost = lambda s: H * (s - sum(w * x.mean for w, x in zip(W, long)) + mixture_loss(long, W, s)) + K * mixture_loss(long, W, s)  # noqa: E731
    plain = ~long[0].hurdle
    assert (cost(level)[plain] <= cost(level + 1)[plain] + 1e-12).all() and (cost(level) <= cost(np.maximum(level - 1, 0)) + 1e-12)[plain].all()


@pytest.mark.parametrize("budget", [50, 200, 600, 1500])
def test_old_loss_gives_the_uniform_solution_at_every_budget(budget):
    rng = np.random.default_rng(1)
    st, _, _ = steps_of(np.exp(rng.normal(0.5, 1.2, 60)), 1 + rng.gamma(2, 1, 60))
    c, pos = rng.uniform(0.5, 9, 60), rng.integers(0, 3, 60)
    pos = np.minimum(pos, st.top)
    a, b = (allocate(o, st, pos, c, budget) for o in (buying_order(CYC, st, K, H, old_loss=True), buying_order(UNI, st, K, H)))
    assert (a.level == b.level).all() and a.used == b.used


def test_best_average_against_brute_force():
    rng = np.random.default_rng(2)
    for _ in range(60):
        parts = [rng.normal(0, 1, rng.integers(0, 9)) if rng.random() < 0.5 else -np.sort(-rng.normal(0, 1, 6)) for _ in range(5)]
        offset = np.concatenate([[0], np.cumsum([len(p) for p in parts])])
        got = best_average(np.concatenate(parts), offset)
        want = [max(np.mean(p[s:t]) for t in range(s + 1, len(p) + 1)) for p in parts for s in range(len(p))]
        np.testing.assert_allclose(got, want, atol=1e-12)


def test_hand_computed_three_items():
    # a: $2, gains 5 3 1 per dollar; b: $5, gains 4 2; c: $3, gains 0 9 1 (the first unit alone is worthless)
    gains, cost = [[5, 3, 1], [4, 2], [0, 9, 1]], [2, 5, 3]
    # order by average gain per dollar: a1 5 ($2), c1+c2 4.5 ($6), b1 4 ($5), a2 3 ($2), b2 2 ($5), then the last units
    for budget, level, used, price in ((1, (0, 0, 0), 0, 5), (2, (1, 0, 0), 2, 4.5), (7, (1, 0, 0), 2, 4.5), (8, (1, 0, 2), 8, 4), (13, (1, 1, 2), 13, 3),
                                       (15, (2, 1, 2), 15, 2), (100, (3, 2, 3), 25, 0)):  # fmt: skip
        r = solve(gains, cost, budget)
        assert tuple(r.level) == level and r.used == used and r.price == price and not r.over
    assert tuple(solve(gains, cost, 13, method=GREEDY).level) == (2, 1, 0)  # never reaches the good second unit of c
    # c already holds one unit: its next unit is now the best buy
    assert tuple(solve(gains, cost, 6, position=[0, 0, 1]).level) == (0, 0, 2)


def test_position_above_the_budget_orders_nothing():
    r = solve([[5, 3], [4]], [10, 1], 15, position=[2, 0])
    assert r.over and tuple(r.level) == (2, 0) and r.used == 20
    r = solve([[5, 3], [4, 3]], [10, 1], 100, position=[7, 0])  # above its own target, inside the budget
    assert not r.over and tuple(r.level) == (7, 2) and r.used == 72


def exact(gains, cost, budget, position):
    """Multiple-choice knapsack: one level per item, at least the position."""
    level = [np.arange(p, len(g) + 1) for g, p in zip(gains, position)]
    value = np.concatenate([[c * sum(g[p:s]) for s in lv] for g, c, p, lv in zip(gains, cost, position, level)])
    weight = np.concatenate([c * lv for c, lv in zip(cost, level)])
    rows = np.zeros((len(gains), len(value)))
    at = 0
    for i, lv in enumerate(level):
        rows[i, at : at + len(lv)] = 1
        at += len(lv)
    res = milp(-value, constraints=[LinearConstraint(rows, 1, 1), LinearConstraint(weight[None], -np.inf, budget)], integrality=np.ones(len(value)),
               bounds=Bounds(0, 1), options={"mip_rel_gap": 0})  # fmt: skip
    assert res.success
    return -res.fun


@pytest.mark.parametrize("convex", [True, False])
def test_within_the_stated_gap_of_milp(convex):
    rng = np.random.default_rng(3 + convex)
    equal = 0
    for _ in range(40):
        n = int(rng.integers(3, 9))
        gains = [rng.uniform(0, 1, rng.integers(2, 9)) for _ in range(n)]
        gains = [np.sort(g)[::-1] for g in gains] if convex else [np.where(np.arange(len(g)) < rng.integers(0, 4), 0.02, g) for g in gains]
        cost, pos = rng.uniform(1, 6, n).round(2), np.array([rng.integers(0, 2) for g in gains])
        budget = float(rng.uniform(1.05, 1.0 + 2.5 * n) + pos @ cost)
        r = solve(gains, cost, budget, pos)
        mine, best = saving(gains, cost, r.level, pos), exact(gains, cost, budget, pos)
        assert r.used <= budget + BUDGET_TOLERANCE and (r.level >= pos).all()
        assert mine <= best + 1e-7 and best - mine <= r.price * (budget - r.used) + 1e-7  # shadow price x unused budget
        equal += best - mine < 1e-7
    assert equal > 0


def test_within_the_gap_on_the_real_loss_shape():
    st, _, _ = steps_of([10, 3, 0.5, 2, 6], [2, 2, 1.5, 6, 1.5])
    gain, cost = net_gain(st, K, H), np.array([2.0, 5, 9, 3, 1])
    gains = [gain[a:b] for a, b in itertools.pairwise(st.offset)]
    assert any((np.diff(g) > 1e-9).any() for g in gains)  # not convex
    order = buying_order(CYC, st, K, H)
    for budget in (30, 60, 100, 160):
        r = allocate(order, st, np.zeros(5, int), cost, budget)
        best = exact(gains, cost, budget, np.zeros(5, int))
        assert -1e-7 <= best - saving(gains, cost, r.level) <= r.price * (budget - r.used) + 1e-7


def test_prop_and_abc_orders():
    st, long, _ = steps_of([10, 3, 0.5, 2], [2, 2, 1.5, 6])
    top, c = st.top, np.array([2.0, 5, 9, 3])
    for budget in (40, 90, 150):
        level = allocate(buying_order(PROP, st, K, H), st, np.zeros(4, int), c, budget).level
        alphas = np.unique([(s + 1) / t for t in top for s in range(t)])
        fits = [a for a in alphas if np.floor(a * top + 1e-9) @ c <= budget]
        assert (level == np.floor(max(fits) * top + 1e-9)).all()
    klass = np.array([1, 0, 2, 0])  # items 1 and 3 are A, item 0 is B, item 2 is C
    full_a = top[[1, 3]] @ c[[1, 3]]
    level = allocate(buying_order(ABC, st, K, H, klass), st, np.zeros(4, int), c, full_a + 10.5).level
    assert (level[[1, 3]] == top[[1, 3]]).all() and level[0] == 5 and level[2] == 0
    for method in (UNI, PROP, ABC):
        assert (allocate(buying_order(method, st, K, H, klass), st, np.zeros(4, int), c, np.inf).level == mixture_target(long, W, TAU)).all()


def test_cyc_never_wants_more_than_the_cost_based_target():
    rng = np.random.default_rng(4)
    long, short = windows(np.exp(rng.normal(0.5, 1.2, 200)), 1 + rng.gamma(2, 1, 200), rng.choice([0, 0.8], 200))
    wide = build_steps(long, short, W, 0.9999, np.ones(200, bool))
    level = allocate(buying_order(CYC, wide, K, H), wide, np.zeros(200, int), np.ones(200), np.inf).level
    assert (level <= mixture_target(long, W, TAU)).all()


def floors_case(seed=6, n=90):
    rng = np.random.default_rng(seed)
    group = np.arange(n) % 3
    st, _, _ = steps_of(np.exp(rng.normal(0.8, 1, n) - group), 1 + rng.gamma(2, 1 + group, n))
    return st, rng.uniform(1, 9, n), group, buying_order(CYC, st, K, H)


def test_floors_are_met_when_they_fit():
    st, c, group, order = floors_case()
    zero = np.zeros(90, int)
    budget = 0.75 * allocate(order, st, zero, c, np.inf).used
    free = allocate(order, st, zero, c, budget)
    assert expected_fill(st, free.level, c, group).min() < 0.9
    r = allocate_with_floors(order, st, zero, c, budget, group, 0.9)
    fill = expected_fill(st, r.level, c, group)
    assert r.floor == 0.9 and fill.min() >= 0.9 - 1e-9 and r.used <= budget + BUDGET_TOLERANCE
    assert r.price >= free.price  # the money for the floor is missing elsewhere
    same = allocate_with_floors(order, st, zero, c, budget, group, 0.2)  # a floor that does not bind changes nothing
    assert (same.level == free.level).all() and same.price == free.price


def test_floors_that_do_not_fit_are_lowered_together():
    st, c, group, order = floors_case()
    zero = np.zeros(90, int)
    budget = 0.35 * allocate(order, st, zero, c, np.inf).used
    r = allocate_with_floors(order, st, zero, c, budget, group, 0.95)
    fill = expected_fill(st, r.level, c, group)
    assert 0 < r.floor < 0.95 and r.used <= budget + BUDGET_TOLERANCE
    assert (fill >= r.floor - 1e-9).all() and fill.max() - fill.min() < 0.05  # all categories end near the same level
    higher = allocate_with_floors(order, st, zero, c, budget * 1.1, group, 0.95)
    assert higher.floor > r.floor


def test_floors_count_stock_that_is_already_there():
    st, c, group, order = floors_case()
    rng = np.random.default_rng(7)
    pos = rng.integers(0, 6, 90)  # some items are above everything the methods want
    budget = float(pos @ c) + 60
    r = allocate_with_floors(order, st, pos, c, budget, group, 0.95)
    assert (r.level >= pos).all() and r.used <= budget + BUDGET_TOLERANCE
    assert (expected_fill(st, r.level, c, group) >= r.floor - 1e-9).all()
    over = allocate_with_floors(order, st, pos, c, float(pos @ c) - 1, group, 0.95)
    assert over.over and (over.level == pos).all()
