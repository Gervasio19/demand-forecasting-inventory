"""Periodic-review order-up-to policy (R, S) with a quantile target (D76), and its (R, s, S) variant (D130).

Every R days the inventory position (on hand + on order; no backorders, D05) is raised to
S = q_tau of demand over the protection interval R + L. S comes from the forecaster's *window*
quantile: quantiles of a sum are not sums of daily quantiles.
"""

from __future__ import annotations

import numpy as np

INTEGER_TOL = 1e-6


def target_level(window_quantile: np.ndarray) -> np.ndarray:
    """Order-up-to level S in whole units: the smallest integer >= the window quantile.

    The NB1 heads already return integers; the tolerance only absorbs float noise.
    """
    q = np.asarray(window_quantile, np.float64)
    if not np.isfinite(q).all() or (q < 0).any():
        raise ValueError("window quantiles must be finite and non-negative")
    return np.ceil(q - INTEGER_TOL).astype(np.int64)


def inventory_position(on_hand: np.ndarray, on_order: np.ndarray) -> np.ndarray:
    """On hand + on order (lost sales: there are no backorders to subtract)."""
    return np.asarray(on_hand) + np.asarray(on_order)


def order_quantity(target: np.ndarray, position: np.ndarray, reorder: np.ndarray | None = None) -> np.ndarray:
    """max(0, S - inventory position). The policy cannot return stock when S falls.

    With a reorder point s, (R, s, S), nothing is ordered while the position is above s.
    """
    order = np.maximum(0, np.asarray(target) - np.asarray(position))
    return order if reorder is None else np.where(np.asarray(position) <= np.asarray(reorder), order, 0)
