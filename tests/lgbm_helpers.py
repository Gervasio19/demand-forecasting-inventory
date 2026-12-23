"""Small, fast LightGBM set-up shared by the Phase 5 tests."""

import dataclasses

import numpy as np
from helpers import make_backtest_data

from dfio.config import FrozenParams, load_lgbm_config, load_segment_config

SEG = load_segment_config()
N_DAYS = 420
ANCHOR = 356  # origins 356 and 384; residual cutoffs 300, 328
FROZEN = FrozenParams({"tweedie_variance_power": 1.3, "num_leaves": 7, "min_data_in_leaf": 20}, (12, 9), True)


def small_config(cache_dir, **kw):
    cfg = load_lgbm_config()
    params = {**cfg.base_params, "num_threads": 2}
    return dataclasses.replace(
        cfg, anchor=ANCHOR, train_weeks=20, pseudo_days=56, base_params=params, processes=1, cache_dir=cache_dir, frozen=FROZEN, **kw
    )


def small_panel(seed=0, n_items=12):
    rng = np.random.default_rng(seed)
    rate = rng.uniform(0.3, 5, (n_items, 1)) * (1 + 0.4 * np.sin(2 * np.pi * np.arange(N_DAYS) / 7))
    s = rng.poisson(rate)
    s[:, 0] = 1
    s[3, 290:372] = 0  # dormant at the first origin, restarts after it
    s[3, 180:289] = np.maximum(s[3, 180:289], 1)
    s[5, 255:] = 0  # stops for good
    s[5, 140:255] = np.maximum(s[5, 140:255], 1)
    s[7, :310] = 0  # first sale on day 311: unseen by the model of cutoff 300
    s[7, 310] = 3
    s[:, 340] = 0
    price = np.round(rng.uniform(1, 5, (n_items, 1)) * np.ones((1, N_DAYS)), 2)
    price[:, 330:350] *= 0.8
    return make_backtest_data(s, closed_days=[340], price=price)
