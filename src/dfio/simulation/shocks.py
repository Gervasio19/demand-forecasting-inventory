"""Fixed integer demand shocks (D163).

One draw B ~ Binomial(D, share) per item-day of the shock window. The up scenario sells D + B, the
down scenario D - B, with the same B; everything outside the window is untouched.
"""

from __future__ import annotations

import numpy as np

from dfio.config import StressConfig


def shock_units(sales: np.ndarray, cfg: StressConfig) -> np.ndarray:
    """(n, days of the window) units added or removed; one fixed random path (D173)."""
    window = sales[:, cfg.shock_first - 1 : cfg.shock_last]
    if window.shape[1] != cfg.shock_last - cfg.shock_first + 1:
        raise ValueError("the shock window is not inside the data")
    return np.random.default_rng(cfg.shock_seed).binomial(window, cfg.shock_share).astype(sales.dtype)


def shocked_sales(sales: np.ndarray, closed: np.ndarray, cfg: StressConfig, scenario: str) -> np.ndarray:
    """Sales of a demand scenario; the base scenario returns the input itself."""
    sign = cfg.scenarios[scenario]
    if sign == 0:
        return sales
    if closed[cfg.shock_first - 1 : cfg.shock_last].any():
        raise ValueError("the shock window contains a closure day (D163)")
    out = sales.copy()
    out[:, cfg.shock_first - 1 : cfg.shock_last] += sign * shock_units(sales, cfg)
    return out
