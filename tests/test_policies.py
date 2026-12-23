"""Phase 6 policies on known distributions (D128-D134, D141)."""

import numpy as np
import pytest
from scipy import stats
from test_costs import dist

from dfio.config import load_cost_config, load_policy_config
from dfio.forecasting.base import WindowDist
from dfio.inventory.costs import critical_ratio
from dfio.inventory.newsvendor import fill_rate_target, quantile_target
from dfio.inventory.policies import build_policies
from dfio.inventory.reorder import eoq, reorder_point
from dfio.inventory.smoothing import change_cap, smooth_targets
from dfio.inventory.window_dist import expected_loss

COSTS, CFG = load_cost_config(), load_policy_config()
TAU = critical_ratio(COSTS.base, 7, CFG.tau_clip)


def test_target_minimises_the_one_cycle_cost():
    cu, co = COSTS.base.underage, COSTS.base.overage(7)
    for x in (dist(70, 2.0), dist(3.5, 8.0), dist(10, 8.0, 0.81, True)):
        s = quantile_target(x, TAU)[0]
        ys = np.arange(0, 400)
        g = [co * y + (co + cu) * expected_loss(x, y)[0] for y in ys]
        assert np.argmin(g) == s


def test_dormant_item_is_stocked_only_when_the_restart_is_likely_enough():
    p0 = np.array([0.81, 0.95, 0.99, 0.995])
    x = dist(np.full(4, 10.0), 8.0, p0, True)
    s = quantile_target(x, TAU)
    assert (s > 0).tolist() == [True, True, True, False]
    assert (quantile_target(x, 0.93) > 0).tolist() == [True, False, False, False]


# ------------------------------------------------------------------ fill rate


@pytest.mark.parametrize("mean,d,p0,hurdle", [(70, 2.0, 0, False), (3.5, 8.0, 0, False), (1.0, 1.0, 0, False), (10, 8.0, 0.4, True)])
def test_fill_rate_target_is_the_smallest_sufficient_level(mean, d, p0, hurdle):
    x = dist(mean, d, p0, hurdle)
    s = fill_rate_target(x, 0.98, 7, 14)[0]
    e = expected_loss(x, 0)[0]  # = E[D]
    assert expected_loss(x, s)[0] <= 0.02 * e / 2 < expected_loss(x, s - 1)[0]


def test_fill_rate_target_achieves_the_target_when_the_distribution_is_right():
    from dfio.simulation.engine import simulate, simulation_days

    rng = np.random.default_rng(1)
    n, v, mean, d = 200, 80, 3.5, 4.0  # a lumpy item: 14-day mean 3.5, NB1 days
    days = simulation_days(v, 7, 7)
    demand = stats.nbinom.rvs(mean / 14 / (d - 1), 1 / d, size=(n, days), random_state=rng)
    s = int(fill_rate_target(dist(mean, d), 0.98, 7, 14)[0])
    for level, low, high in ((s, 0.98, 0.995), (int(quantile_target(dist(mean, d), 0.80)[0]), 0.0, 0.95)):
        led = simulate(demand, np.full((1, n, v), level), np.zeros(n, int), 7, 7)
        fill = led.served[0, :, 56:].sum() / demand[:, 56:].sum()
        assert low <= fill <= high


def test_restart_probability_cancels_in_the_fill_rate_rule():
    s = fill_rate_target(dist(np.full(3, 10.0), 8.0, np.array([0.1, 0.8, 0.999]), True), 0.98, 7, 14)
    assert len(set(s.tolist())) == 1  # the reason why dormant weeks are excluded (D131)


# ------------------------------------------------------------------ (R, s, S)


def test_free_order_lines_give_the_order_up_to_policy():
    rng = np.random.default_rng(2)
    x = WindowDist(rng.gamma(1, 12, 500), rng.uniform(1.05, 9, 500), np.zeros(500), np.zeros(500, bool))
    s_up = quantile_target(x, TAU)
    s = reorder_point(x, s_up, rng.uniform(0.5, 20, 500), COSTS.base.scaled("order_line", 0), 7)
    assert (s == s_up - 1).all()


def test_reorder_point_by_enumeration():
    c = COSTS.base
    for mean, d, price in ((14, 2.5, 1.0), (14, 2.5, 20.0), (3.5, 8.0, 3.0), (70, 2.0, 3.0)):
        x = dist(mean, d)
        s_up = int(quantile_target(x, TAU)[0])
        g = np.array([price * (c.overage(7) * y + (c.overage(7) + c.underage) * expected_loss(x, y)[0]) for y in range(s_up + 1)])
        want = np.flatnonzero(g[:-1] - g[-1] > c.order_line).max()
        assert reorder_point(x, np.array([s_up]), price, c, 7)[0] == want
    assert reorder_point(dist(14, 2.5), np.array([31]), 1.0, c, 7)[0] == 20  # worked example, D145
    assert reorder_point(dist(14, 2.5), np.array([31]), 20.0, c, 7)[0] == 27


def test_reorder_point_floor_and_empty_target():
    dear = COSTS.base.scaled("order_line", 1000)
    assert reorder_point(dist([1.0, 1.0], 1.5), np.array([5, 0]), 1.0, dear, 7).tolist() == [0, -1]
    with pytest.raises(ValueError):
        reorder_point(dist(1.0, 1.5), np.array([5]), np.nan, dear, 7)


def test_eoq_by_hand():
    lot, days = eoq(np.array([182.5, 0.0]), np.array([3.0, 3.0]), COSTS.base)
    assert lot[0] == pytest.approx(np.sqrt(2 * 0.2 * 182.5 / (0.175 * 3)))
    assert days[0] == pytest.approx(365 * lot[0] / 182.5) and lot[1] == 0 and np.isnan(days[1])


# ------------------------------------------------------------------ smoothing


def test_smoothing_by_hand():
    raw = np.array([[20, 40, 40, 5, 5, 5], [2, 9, 9, 0, 0, 9]])
    dormant = np.array([[0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0]], bool)
    out = smooth_targets(raw, dormant, np.zeros(2, int), 0.2, 1)
    assert out.tolist() == [[20, 24, 28, 23, 19, 16], [2, 3, 4, 0, 0, 9]]


def test_smoothing_obeys_its_cap_except_at_restarts():
    rng = np.random.default_rng(3)
    raw, dormant = rng.integers(0, 60, (50, 30)), rng.random((50, 30)) < 0.1
    entry = rng.integers(0, 10, 50)
    raw[np.arange(30)[None, :] < entry[:, None]] = 0
    out = smooth_targets(raw, dormant, entry, 0.2, 1)
    free = np.zeros(raw.shape, bool)
    free[:, 1:] = dormant[:, 1:] != dormant[:, :-1]
    free |= np.arange(30)[None, :] <= entry[:, None]
    step, cap = np.abs(np.diff(out, axis=1)), change_cap(out[:, :-1], 0.2, 1)
    assert (step <= cap)[~free[:, 1:]].all() and (out == raw)[free].all()
    assert (step > cap)[free[:, 1:]].any()


# ------------------------------------------------------------------ the whole set


@pytest.fixture(scope="module")
def policies():
    rng = np.random.default_rng(7)
    n, v = 40, 12
    entered = np.arange(v)[None, :] >= np.where(np.arange(n) < 35, 0, 4)[:, None]
    dormant = (rng.random((n, v)) < 0.2) & entered
    x = WindowDist(
        np.where(entered, rng.gamma(1, 12, (n, v)) + 0.5, 0), rng.uniform(1.1, 9, (n, v)), np.where(dormant, rng.uniform(0.6, 1, (n, v)), 0), dormant
    )
    fill = np.arange(n) < 10
    built = build_policies(x, entered, dormant, fill, np.full((n, v), 3.0), COSTS, CFG, 7, 14, True)
    return {p.name: p for p in built}, entered, dormant, fill


def test_policy_set(policies):
    p, entered, dormant, fill = policies
    assert list(p) == [
        "U95", "NV", "NV[margin-50%]", "NV[margin+50%]", "NV[holding_rate-50%]", "NV[holding_rate+50%]", "NV[goodwill-50%]",
        "NV[goodwill+50%]", "RSS[K=0.00]", "RSS", "RSS[K=0.40]", "FR98", "DZ", "WO50", "WO100", "SM",
    ]  # fmt: skip
    nv = p["NV"].target
    for q in p.values():
        assert (q.target[~entered] == 0).all() and (q.target >= 0).all()
    assert (nv >= p["U95"].target).all()
    assert (p["DZ"].target[dormant] == 0).all() and (p["DZ"].target[~dormant] == nv[~dormant]).all()
    assert (p["WO100"].target <= p["WO50"].target).all() and (p["WO50"].target <= nv).all()
    assert (p["WO50"].target[~dormant] == nv[~dormant]).all()
    changed = p["FR98"].target != nv
    assert changed.any() and not changed[~fill].any() and not changed[dormant].any()
    assert (p["RSS[K=0.40]"].reorder <= p["RSS"].reorder).all() and (p["RSS"].reorder < nv)[entered & (nv > 0)].all()
    assert (p["RSS[K=0.00]"].reorder == nv - 1)[entered].all()
