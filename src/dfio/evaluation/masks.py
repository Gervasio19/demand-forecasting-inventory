"""Fit masks and evaluation flags (D46–D48, D51).

Everything that feeds a forecaster is computed from history **≤ origin** only:

- ``base_fit_mask``: active (priced), open (not a closure day) and on/after the first sale seen so far.
- ``causal_dormant``: the Phase 2 detector (D34/D35) re-run on the history truncated at the
  origin. A run that is still going at the origin is judged on its observed length only, so a
  dormant run is recognised once it has lasted > ``max_stockout_days`` days *and* is improbable
  under the item's recent zero rate. Returns the dormant days (fit mask for ``causal``) and
  whether the item is dormant *at* the origin (scenario B excludes the whole item-origin).

The retrospective flags (``retro_day_flags``) come from ``stockout_runs.parquet``, which uses the
whole series (future information): they are evaluation-only exclusions (scenarios C and S) and are
never passed to a forecaster.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dfio.analysis.intermittency import first_sale_index
from dfio.analysis.panel import Panel
from dfio.analysis.stockouts import flag_runs, run_day_mask, zero_runs
from dfio.config import SegmentConfig


def base_fit_mask(sales: np.ndarray, active: np.ndarray, closed: np.ndarray) -> np.ndarray:
    """(n, T) True where a history day may be used for fitting (no dormant masking)."""
    fs = first_sale_index(sales)
    cols = np.arange(sales.shape[1])
    after_first_sale = (fs[:, None] >= 0) & (cols[None, :] >= fs[:, None])
    return np.asarray(active, bool) & ~np.asarray(closed, bool)[None, :] & after_first_sale


def _panel(items: pd.Index, dates: pd.DatetimeIndex, sales: np.ndarray) -> Panel:
    n, t = sales.shape
    return Panel(
        items=items,
        dates=dates,
        weeks=np.zeros(t, np.int16),
        sales=sales,
        active=np.ones((n, t), bool),
        price=np.empty((0, 0), np.float32),
    )


def causal_dormant(
    items: pd.Index, dates: pd.DatetimeIndex, sales: np.ndarray, closed: np.ndarray, cfg: SegmentConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Dormant days ≤ origin and the dormant-at-origin flag, from history only.

    ``sales`` / ``dates`` must already end at the origin (the caller truncates).
    """
    panel = _panel(items, dates, sales)
    runs = zero_runs(panel, closed, cfg)
    dormant = flag_runs(runs, cfg.stockout_alpha, cfg.max_stockout_days)
    dormant = dormant[dormant["run_type"] == "dormant"]
    days = run_day_mask(panel, closed, dormant)
    at_origin = np.zeros(len(items), bool)
    open_ended = dormant.loc[dormant["is_open_ended"], "item_id"].astype(str)
    at_origin[items.get_indexer(open_ended)] = True
    return days, at_origin


def retro_day_flags(
    items: pd.Index, dates: pd.DatetimeIndex, closed: np.ndarray, runs: pd.DataFrame
) -> dict[str, np.ndarray]:
    """(n, T) retrospective ``dormant_retro`` / ``stockout_retro`` day flags from Phase 2 runs.

    Runs are clipped to ``dates`` (the backtest panel ends before the holdout, the runs do not).
    """
    panel = _panel(items, dates, np.zeros((len(items), len(dates)), np.int8))
    runs = runs[runs["item_id"].astype(str).isin(items) & (runs["start_date"] <= dates[-1])].copy()
    runs["end_date"] = runs["end_date"].clip(upper=dates[-1])
    return {
        "dormant_retro": run_day_mask(panel, closed, runs, "dormant"),
        "stockout_retro": run_day_mask(panel, closed, runs, "stockout"),
    }
