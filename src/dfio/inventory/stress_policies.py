"""S and s of the four Phase 7 policies for one planner (D157, D161)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from dfio.config import CostConfig, PolicyConfig
from dfio.forecasting.base import WindowDist
from dfio.inventory.costs import critical_ratio
from dfio.inventory.mixture import mixture_loss, mixture_target
from dfio.inventory.policies import COST, REORDER, UNIFORM
from dfio.inventory.reorder import largest_reorder

COMBINED = "RSS+WO50"
COMBINED_SHARE = 0.5  # write-off share behind the dormant target of WO50 (D133)
UNAWARE, AWARE = "unaware", "aware"


def planner_weights(planner: str, probabilities: Sequence[float]) -> tuple[float, ...]:
    """Unaware: the shortest lead time is taken as certain. Aware: the true probabilities."""
    if planner == UNAWARE:
        return (1.0, *(0.0 for _ in probabilities[1:]))
    if planner == AWARE:
        return tuple(probabilities)
    raise ValueError(f"unknown planner {planner!r}")


def stress_targets(
    names: Sequence[str], dists: Sequence[WindowDist], weights: Sequence[float], entered: np.ndarray, dormant: np.ndarray, price: np.ndarray,
    costs: CostConfig, cfg: PolicyConfig, review_period: int,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(K, n, V) targets S and reorder points s; an order-up-to policy has s = S - 1."""
    base = costs.base
    share = np.where(dormant, COMBINED_SHARE, 0.0)
    tau_nv = critical_ratio(base, review_period, cfg.tau_clip)
    tau_wo = critical_ratio(base, review_period, cfg.tau_clip, COMBINED_SHARE, costs.write_off_days)
    co_wo = np.where(dormant, base.overage(review_period, COMBINED_SHARE, costs.write_off_days), base.overage(review_period))

    def quantile(tau):
        return np.where(entered, mixture_target(dists, weights, tau), 0)

    def reorder(target, overage):
        s = largest_reorder(lambda y: mixture_loss(dists, weights, y), target, price, base.underage, overage, base.order_line)
        return np.where(entered, s, -1)

    nv = quantile(tau_nv)
    out = {}
    for name in names:
        if name == UNIFORM:
            s_up = quantile(cfg.uniform_tau)
            out[name] = s_up, s_up - 1
        elif name == COST:
            out[name] = nv, nv - 1
        elif name == REORDER:
            out[name] = nv, reorder(nv, base.overage(review_period))
        elif name == COMBINED:
            s_up = quantile(np.where(share > 0, tau_wo, tau_nv))
            out[name] = s_up, reorder(s_up, co_wo)
        else:
            raise ValueError(f"unknown policy {name!r}")
    return tuple(np.stack([out[n][i] for n in names]).astype(np.int32) for i in (0, 1))
