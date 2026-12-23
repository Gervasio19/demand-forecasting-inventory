"""Cap on the week-to-week change of the order-up-to level (D134)."""

from __future__ import annotations

import numpy as np


def change_cap(previous: np.ndarray, max_change: float, min_units: int) -> np.ndarray:
    return np.maximum(min_units, np.floor(max_change * np.asarray(previous) + 1e-9).astype(np.int64))


def smooth_targets(target: np.ndarray, dormant: np.ndarray, entry: np.ndarray, max_change: float, min_units: int) -> np.ndarray:
    """(n, V) smoothed targets: each stays within ``change_cap`` of the previous smoothed one.

    The level restarts at the raw target when the item enters or its dormant flag changes.
    """
    target = np.asarray(target, np.int64)
    out = target.copy()
    for r in range(1, target.shape[1]):
        prev = out[:, r - 1]
        cap = change_cap(prev, max_change, min_units)
        restart = (entry >= r) | (dormant[:, r] != dormant[:, r - 1])
        out[:, r] = np.where(restart, target[:, r], np.clip(target[:, r], prev - cap, prev + cap))
    return out
