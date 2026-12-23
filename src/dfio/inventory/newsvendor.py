"""Order-up-to levels from the window distribution: cost-based and fill-rate targets (D128, D131, D132)."""

from __future__ import annotations

import numpy as np

from dfio.forecasting.base import WindowDist
from dfio.inventory.policy import target_level
from dfio.inventory.window_dist import dist_mean, dist_quantile, expected_loss


def quantile_target(dist: WindowDist, tau) -> np.ndarray:
    """S = smallest integer with P(D <= S) >= tau; ``tau`` broadcasts (one value per item is allowed)."""
    return target_level(dist_quantile(dist, tau))


def fill_rate_target(dist: WindowDist, fill_rate: float, review_period: int, protection: int) -> np.ndarray:
    """Smallest S with E[(D - S)+] <= (1 - fill_rate) * E[D] * R / (R + L) (D131).

    The left side counts every unit short over the R + L window, an upper bound of the units lost in
    the governed cycle, so the achieved fill rate is at least the target when the distribution is right.
    """
    allowed = (1.0 - fill_rate) * dist_mean(dist) * review_period / protection
    lo = np.full(allowed.shape, -1, np.int64)  # not enough
    hi = np.zeros(allowed.shape, np.int64)
    while (short := expected_loss(dist, hi) > allowed).any():
        lo, hi = np.where(short, hi, lo), np.where(short, 2 * hi + 1, hi)
    while (hi - lo > 1).any():
        mid = np.maximum((lo + hi) // 2, 0)
        enough = expected_loss(dist, mid) <= allowed
        open_ = hi - lo > 1
        lo, hi = np.where(open_ & ~enough, mid, lo), np.where(open_ & enough, mid, hi)
    return hi
