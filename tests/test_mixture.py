"""Aware planner: mixture quantile, mixture loss and the four policies (D161)."""

import numpy as np
import pytest
from scipy.stats import nbinom

from dfio.config import load_cost_config, load_policy_config, load_stress_config
from dfio.forecasting.base import WindowDist
from dfio.inventory.mixture import mixture_loss, mixture_target
from dfio.inventory.newsvendor import quantile_target
from dfio.inventory.policies import build_policies
from dfio.inventory.stress_policies import planner_weights, stress_targets
from dfio.inventory.window_dist import dist_cdf, expected_loss

P = (0.8, 0.15, 0.05)
COSTS, POLICY, NAMES = load_cost_config(), load_policy_config(), load_stress_config().policies
TAU = 0.4 / (0.4 + 0.7 * 0.25 * 7 / 365)


def grids(n=60, v=5, seed=0):
    rng = np.random.default_rng(seed)
    mean = rng.gamma(0.5, 20, (n, v)) + 0.02
    mean[0] = 0.0
    hurdle = rng.random((n, v)) < 0.25
    hurdle[0] = False
    d = rng.uniform(1.05, 9, (n, v))
    d[1] = 1.0  # Poisson
    hurdle[1] = False
    p0 = np.where(hurdle, rng.uniform(0.3, 0.999, (n, v)), 0.0)
    dists = [WindowDist(mean * f, d * g, p0**f, hurdle) for f, g in ((1, 1), (17 / 14, 1.05), (21 / 14, 1.1))]
    return dists, hurdle, rng.uniform(0.5, 12, (n, v))


def test_quantile_and_loss_match_direct_enumeration():
    dists, *_ = grids(8, 3)
    x = np.arange(6000)
    for tau in (0.5, 0.93, 0.95, TAU):
        s = mixture_target(dists, P, tau)
        for i in np.ndindex(s.shape):
            one = [WindowDist(*(np.full(len(x), getattr(d, f)[i]) for f in ("mean", "d", "p_zero", "hurdle"))) for d in dists]
            cdf = sum(w * dist_cdf(d, x) for w, d in zip(P, one))
            assert s[i] == np.argmax(cdf >= tau)
            pmf = np.diff(np.concatenate([[0.0], cdf]))
            assert mixture_loss(dists, P, s)[i] == pytest.approx((pmf * np.maximum(x - s[i], 0)).sum(), abs=1e-6)


def test_worked_example_of_the_design():
    """5 units a day, d = 2: S = 101 for 14 days and 120 for the mixture; averaging the three S gives less."""
    d = [WindowDist(*(np.array([z]) for z in (5.0 * n, 2.0, 0.0, False))) for n in (14, 17, 21)]
    each = [int(quantile_target(x, TAU)[0]) for x in d]
    assert each[0] == 101 == mixture_target(d, (1, 0, 0), TAU)[0]
    assert mixture_target(d, P, TAU)[0] == 120 > np.dot(P, each)
    cover = [nbinom.cdf(101, 5 * n, 0.5) for n in (14, 17, 21)]
    assert np.round(cover, 3).tolist() == [0.993, 0.894, 0.417] and np.dot(P, cover) == pytest.approx(0.949, abs=1e-3)


def test_unaware_weights_give_exactly_the_phase_6_policies():
    dists, dormant, price = grids()
    entered = np.ones(dormant.shape, bool)
    entered[3, :2] = False
    old = {p.name: p for p in build_policies(dists[0], entered, dormant, np.zeros(len(price), bool), price, COSTS, POLICY, 7, 14, True)}
    s_up, s = stress_targets(NAMES, dists, planner_weights("unaware", P), entered, dormant, price, COSTS, POLICY, 7)
    for k, name in enumerate(("U95", "NV", "RSS")):
        assert (s_up[k] == old[name].target).all()
        assert (s[k] == (old[name].target - 1 if old[name].reorder is None else old[name].reorder)).all()
    assert (s_up[3] == old["WO50"].target).all()  # RSS+WO50 orders up to the WO50 target
    awake = ~dormant
    assert (s_up[3][awake] == s_up[2][awake]).all() and (s[3][awake] == s[2][awake]).all()
    assert (s[:, 3, :2] == -1).all() and (s_up[:, 3, :2] == 0).all()
    assert (s < np.maximum(s_up, 1)).all() and (s >= -1).all()


def test_dormant_reorder_point_charges_the_write_off():
    """By definition: s is the largest y < S with G(y) - G(S) > K, G with the Co of D133."""
    dists, dormant, price = grids()
    entered = np.ones(dormant.shape, bool)
    s_up, s = stress_targets(NAMES, dists, P, entered, dormant, price, COSTS, POLICY, 7)
    b = COSTS.base
    checked = 0
    for i in zip(*np.nonzero(dormant)):
        co = b.unit_cost * (0.25 * 7 / 365 + 0.5 * 7 / 91)
        y = np.arange(s_up[3][i] + 1)
        one = [WindowDist(*(np.full(len(y), getattr(d, f)[i]) for f in ("mean", "d", "p_zero", "hurdle"))) for d in dists]
        loss = sum(w * expected_loss(d, y) for w, d in zip(P, one))
        g = price[i] * (co * y + (co + b.underage) * loss)
        ok = np.flatnonzero(g[:-1] - g[-1] > b.order_line)
        assert s[3][i] == (-1 if s_up[3][i] == 0 else max(ok[-1] if len(ok) else -1, 0))
        checked += s_up[3][i] > 0
    assert checked > 10


def test_aware_targets_cover_the_true_mixture():
    dists, dormant, price = grids()
    entered = np.ones(dormant.shape, bool)
    una, _ = stress_targets(NAMES, dists, planner_weights("unaware", P), entered, dormant, price, COSTS, POLICY, 7)
    awa, _ = stress_targets(NAMES, dists, planner_weights("aware", P), entered, dormant, price, COSTS, POLICY, 7)
    assert (awa >= una).all() and (awa > una).any()  # longer windows only add demand in this example
    cover = sum(w * dist_cdf(d, awa[1]) for w, d in zip(P, dists))
    assert (cover >= TAU).all()


def test_invalid_weights_and_names():
    dists, dormant, price = grids(4, 2)
    with pytest.raises(ValueError, match="add up to 1"):
        mixture_target(dists, (0.8, 0.1, 0.05), 0.9)
    with pytest.raises(ValueError, match="planner"):
        planner_weights("guess", P)
    with pytest.raises(ValueError, match="unknown policy"):
        stress_targets(["XX"], dists, P, ~dormant, dormant, price, COSTS, POLICY, 7)
