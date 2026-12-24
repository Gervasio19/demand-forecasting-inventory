"""Reorder point of the (R, s, S) policy and the EOQ benchmark (D130)."""

from __future__ import annotations

import numpy as np

from dfio.forecasting.base import WindowDist
from dfio.inventory.costs import DAYS_PER_YEAR, CostParams
from dfio.inventory.window_dist import expected_loss


def largest_reorder(loss, target: np.ndarray, price: np.ndarray, underage: float, overage, order_line: float) -> np.ndarray:
    """Largest s < S with G(s) - G(S) > K, at least 0 when S >= 1, and -1 (never order) when S = 0.

    G(y) = Co E[(y - D)+] + Cu E[(D - y)+] is the cost of one cycle that starts at inventory position y
    (D145), with ``loss(y)`` = E[(D - y)+] and Cu, Co per USD of price; ``overage`` may differ by cell. G is
    convex and S is its integer minimiser, so the condition holds up to one point and fails after it. The
    code uses E[(y - D)+] = y - E[D] + E[(D - y)+] and drops the constant.
    """
    s_up = np.asarray(target, np.int64)
    price = np.broadcast_to(np.asarray(price, np.float64), s_up.shape)
    if not np.isfinite(price[s_up > 0]).all():
        raise ValueError("the reorder point needs a price for every stocked item")

    def g(y):
        return price * (overage * y + (overage + underage) * loss(np.maximum(y, 0)))

    limit = np.where(s_up > 0, g(s_up), 0.0) + order_line
    lo = np.full(s_up.shape, -1, np.int64)  # the condition holds here (or nowhere)
    hi = s_up.copy()  # the condition fails here
    while (hi - lo > 1).any():
        mid = (lo + hi) // 2
        holds, open_ = g(mid) > limit, hi - lo > 1
        lo, hi = np.where(open_ & holds, mid, lo), np.where(open_ & ~holds, mid, hi)
    return np.where(s_up > 0, np.maximum(lo, 0), -1)


def reorder_point(dist: WindowDist, target: np.ndarray, price: np.ndarray, costs: CostParams, review_period: int) -> np.ndarray:
    """Reorder point s of D130 for one window distribution."""
    return largest_reorder(lambda y: expected_loss(dist, y), target, price, costs.underage, costs.overage(review_period), costs.order_line)


def eoq(annual_demand: np.ndarray, price: np.ndarray, costs: CostParams) -> tuple[np.ndarray, np.ndarray]:
    """(lot size, days between orders) of the textbook EOQ; a reference only, never simulated."""
    demand = np.asarray(annual_demand, np.float64)
    holding = np.asarray(price, np.float64) * costs.unit_cost * costs.holding_rate
    with np.errstate(divide="ignore", invalid="ignore"):
        lot = np.sqrt(2 * costs.order_line * demand / holding)
        return lot, np.where(demand > 0, DAYS_PER_YEAR * lot / demand, np.nan)
