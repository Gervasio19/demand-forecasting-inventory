"""Demand until the next delivery when the lead time is random (D161).

The next order arrives after R + L days, with L drawn from a known distribution. Its demand is a
mixture: with probability p_L it is the demand of R + L days. Probabilities and expected losses mix
linearly; quantiles do not, so S is found on the mixed distribution function.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from dfio.forecasting.base import WindowDist
from dfio.inventory.policy import target_level
from dfio.inventory.window_dist import dist_cdf, dist_quantile, expected_loss


def _parts(dists: Sequence[WindowDist], weights: Sequence[float]) -> list[tuple[float, WindowDist]]:
    if len(dists) != len(weights) or min(weights) < 0 or abs(sum(weights) - 1) > 1e-9:
        raise ValueError("weights must be non-negative, one per distribution, and add up to 1")
    return [(float(w), d) for w, d in zip(weights, dists) if w > 0]


def mixture_loss(dists: Sequence[WindowDist], weights: Sequence[float], level) -> np.ndarray:
    """E[(D - S)+] of the mixture."""
    return sum(w * expected_loss(d, level) for w, d in _parts(dists, weights))


def mixture_target(dists: Sequence[WindowDist], weights: Sequence[float], tau) -> np.ndarray:
    """Smallest integer S with sum p_L P(D_L <= S) >= tau; ``tau`` broadcasts."""
    parts = _parts(dists, weights)
    q = [target_level(dist_quantile(d, tau)) for _, d in parts]
    lo, hi = np.minimum.reduce(q) - 1, np.maximum.reduce(q)  # below every quantile: not enough; at the largest: enough
    while (hi - lo > 1).any():
        open_ = hi - lo > 1
        mid = np.where(open_, (lo + hi) // 2, hi)
        enough = sum(w * dist_cdf(d, mid) for w, d in parts) >= tau
        lo, hi = np.where(open_ & ~enough, mid, lo), np.where(open_ & enough, mid, hi)
    return hi
