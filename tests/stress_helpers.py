"""Small synthetic set-up of the stress test: 12 items, 420 days, shock on days 358-371."""

import dataclasses

import numpy as np
from lgbm_helpers import ANCHOR

from dfio.config import load_backtest_config, load_simulation_config, load_stress_config
from dfio.evaluation.data import data_until, future_at, history_at
from dfio.evaluation.known import KnownAhead
from dfio.forecasting.registry import build_model

LAST = ANCHOR + 35  # six reviews


def known_from(data) -> KnownAhead:
    return KnownAhead(data.dates, data.closed, data.days, data.price)


def configs(root, **kw):
    bt = dataclasses.replace(load_backtest_config(), first_origin=ANCHOR, last_origin=ANCHOR + 28, output_dir=root / "none", holdout_start=LAST + 15)
    sim = dataclasses.replace(
        load_simulation_config(), output_dir=root / "old", first_review=ANCHOR, last_review=LAST, warmup_weeks=2,
        warmup_sensitivity_weeks=1, n_jobs=1, bootstrap_resamples=40, drivers=("ses", "lgbm"),
    )  # fmt: skip
    base = dict(output_dir=root / "phase7", shock_first=ANCHOR + 2, shock_last=ANCHOR + 15, n_seeds=5, resamples=60, n_jobs=1, known_until=420)
    return bt, sim, dataclasses.replace(load_stress_config(), **{**base, **kw})


def split(full):
    """(panel that ends 14 days after the last review, calendar and prices of all days)."""
    return data_until(full, LAST + 14), known_from(full)


def train_all(full, bt, seg):
    """Train every model of the original series, as Phase 5 did."""
    model = build_model("lgbm", bt)
    for t in range(ANCHOR, LAST + 1, 7):
        sl = history_at(full, t, "base", seg)
        from dfio.forecasting.frozen import window_spec

        model.fit_predict(sl.history, future_at(full, t, 28, sl.rows), window_spec((14,), (0.5, 0.9)))


def scramble_after(sales, day, seed=0):
    out = sales.copy()
    out[:, day:] = np.random.default_rng(seed).integers(0, 40, out[:, day:].shape)
    return out
