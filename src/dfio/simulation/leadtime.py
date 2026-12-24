"""Fixed random lead times of the stress test (D158).

Seed k gives one lead time per weekly review, shared by the whole delivery. The draws depend only on
the configuration, so every policy, planner and demand scenario meets the same late deliveries.
"""

from __future__ import annotations

import numpy as np

from dfio.config import StressConfig


def delivery_leads(cfg: StressConfig, n_reviews: int) -> np.ndarray:
    """(seeds, V) lead time of the order placed at each review."""
    return np.stack(
        [np.random.default_rng([cfg.lead_seed, k]).choice(cfg.lead_days, n_reviews, p=cfg.lead_probs) for k in range(cfg.n_seeds)]
    ).astype(np.int64)


def department_leads(cfg: StressConfig, n_reviews: int, departments: np.ndarray) -> np.ndarray:
    """(seeds, n, V) lead times drawn once per department and review (report-only sensitivity)."""
    names, code = np.unique(np.asarray(departments).astype(str), return_inverse=True)
    draws = [
        np.random.default_rng([cfg.lead_seed, k, 1]).choice(cfg.lead_days, (len(names), n_reviews), p=cfg.lead_probs) for k in range(cfg.n_seeds)
    ]
    return np.stack([x[code] for x in draws]).astype(np.int64)
