"""Suspected-stockout flags from sales alone (flag only, never modify sales: D27).

Method (D34):
1. Store closure days are removed first, so a closure inside a zero run neither
   breaks the run nor counts towards its length.
2. Every run of consecutive zero-sales days after the item's first sale is a candidate.
3. ``p0`` = share of zero days in the ``lookback_days`` open days before the run
   (history since first sale only, Laplace-smoothed: (zeros + 1) / (n + 2)).
   Runs with fewer than ``min_history_days`` days of history are not tested.
4. Under independent days, P(run of k zeros) = p0 ** k. Flag when it is below ``alpha``.
   The empirical p0 (rather than Poisson e^{-λk}) respects over-dispersion.
5. Flagged runs longer than ``max_stockout_days`` are "dormant" (likely off-shelf,
   seasonal or delisted), the rest "stockout".

Caveats: days are not independent (demand autocorrelation makes long runs more
likely than p0**k), so the detector leans towards over-flagging; slow movers are
almost never flagged (low power); partial-day stockouts are invisible. The flag uses
the whole run (future information) and must not be used as a model feature as is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dfio.analysis.intermittency import first_sale_index
from dfio.analysis.panel import Panel
from dfio.config import SegmentConfig

RUN_TYPES = ["stockout", "dormant"]
STOCKOUT_RUN_COLUMNS = [
    "item_id",
    "run_type",
    "start_date",
    "end_date",
    "length_days",
    "p0",
    "log10_p",
    "is_open_ended",
]


def zero_runs(panel: Panel, closed: np.ndarray, cfg: SegmentConfig) -> pd.DataFrame:
    """Every zero run after first sale (closure days removed), with its test statistic.

    ``log10_p`` is NaN for runs with too little history to be tested.
    """
    open_cols = np.flatnonzero(~np.asarray(closed))
    sales = panel.sales[:, open_cols]
    dates = panel.dates[open_cols]
    n_items, n_open = sales.shape

    fs = first_sale_index(sales)
    cols = np.arange(n_open)
    in_window = (fs[:, None] >= 0) & (cols[None, :] >= fs[:, None])
    zero = (sales == 0) & in_window

    padded = np.zeros((n_items, n_open + 2), dtype=np.int8)
    padded[:, 1:-1] = zero
    step = np.diff(padded, axis=1)
    rows, starts = np.nonzero(step == 1)
    _, ends = np.nonzero(step == -1)  # exclusive; row-major order keeps pairs aligned
    lengths = ends - starts

    cum_zero = np.concatenate([np.zeros((n_items, 1), np.int64), np.cumsum(sales == 0, axis=1)], axis=1)
    hist_lo = np.maximum(fs[rows], starts - cfg.stockout_lookback_days)
    n_hist = starts - hist_lo
    zeros_hist = cum_zero[rows, starts] - cum_zero[rows, hist_lo]
    p0 = (zeros_hist + 1) / (n_hist + 2)
    tested = n_hist >= cfg.stockout_min_history_days
    log10_p = np.where(tested, lengths * np.log10(p0), np.nan)

    return pd.DataFrame(
        {
            "item_id": panel.items.to_numpy()[rows],
            "start_date": dates[starts],
            "end_date": dates[ends - 1],
            "length_days": lengths.astype(np.int16),
            "history_days": n_hist.astype(np.int16),
            "p0": p0.astype(np.float32),
            "log10_p": log10_p.astype(np.float32),
            "is_open_ended": ends == n_open,
        }
    )


def flag_runs(runs: pd.DataFrame, alpha: float, max_stockout_days: int) -> pd.DataFrame:
    """Runs whose probability under the item's recent zero rate is below ``alpha``."""
    flagged = runs[runs["log10_p"] < np.log10(alpha)].copy()
    flagged["run_type"] = pd.Categorical(
        np.where(flagged["length_days"] <= max_stockout_days, "stockout", "dormant"), categories=RUN_TYPES
    )
    flagged["item_id"] = flagged["item_id"].astype(str).astype("category")
    return flagged[STOCKOUT_RUN_COLUMNS].sort_values(["item_id", "start_date"]).reset_index(drop=True)


def run_day_mask(panel: Panel, closed: np.ndarray, runs: pd.DataFrame, run_type: str | None = None) -> np.ndarray:
    """(n_items, n_days) mask of open days covered by ``runs`` (optionally one run_type)."""
    if run_type is not None:
        runs = runs[runs["run_type"] == run_type]
    rows = panel.items.get_indexer(runs["item_id"].astype(str))
    start = panel.dates.searchsorted(runs["start_date"].to_numpy())
    end = panel.dates.searchsorted(runs["end_date"].to_numpy())  # inclusive
    diff = np.zeros((panel.shape[0], panel.shape[1] + 1), np.int32)
    np.add.at(diff, (rows, start), 1)
    np.add.at(diff, (rows, end + 1), -1)
    return (np.cumsum(diff[:, :-1], axis=1) > 0) & ~np.asarray(closed)[None, :]


def stockout_day_rates(panel: Panel, closed: np.ndarray, flagged: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Stockout and dormant days as a share of active open days, per group (e.g. cat_id)."""
    open_active = panel.active & ~np.asarray(closed)[None, :]
    so = run_day_mask(panel, closed, flagged, "stockout")
    do = run_day_mask(panel, closed, flagged, "dormant")
    per_item = pd.DataFrame(
        {
            "group": groups.reindex(panel.items).to_numpy(),
            "active_open_days": open_active.sum(axis=1),
            "stockout_days": (so & open_active).sum(axis=1),
            "dormant_days": (do & open_active).sum(axis=1),
        }
    )
    out = per_item.groupby("group", observed=True).sum()
    out.loc["ALL"] = out.sum()
    out["stockout_day_rate"] = out["stockout_days"] / out["active_open_days"]
    out["dormant_day_rate"] = out["dormant_days"] / out["active_open_days"]
    return out


def alpha_sensitivity(
    panel: Panel, closed: np.ndarray, runs: pd.DataFrame, alphas: tuple[float, ...], max_stockout_days: int
) -> pd.DataFrame:
    """Flagged runs, stockout/dormant days and stockout-day rate for several alphas."""
    open_active_days = int((panel.active & ~np.asarray(closed)[None, :]).sum())
    rows = []
    for alpha in alphas:
        f = flag_runs(runs, alpha, max_stockout_days)
        so = f[f["run_type"] == "stockout"]
        rows.append(
            {
                "alpha": alpha,
                "tested_runs": int(runs["log10_p"].notna().sum()),
                "flagged_runs": len(f),
                "stockout_runs": len(so),
                "stockout_days": int(so["length_days"].sum()),
                "dormant_days": int(f.loc[f["run_type"] == "dormant", "length_days"].sum()),
                "stockout_day_rate": so["length_days"].sum() / open_active_days,
                "expected_false_runs": alpha * runs["log10_p"].notna().sum(),
            }
        )
    return pd.DataFrame(rows)


def stockout_runs_schema(alpha: float, max_stockout_days: int):
    """Contract of ``stockout_runs.parquet``."""
    import pandera.pandas as pa

    return pa.DataFrameSchema(
        {
            "item_id": pa.Column("category"),
            "run_type": pa.Column("category", pa.Check.isin(RUN_TYPES)),
            "start_date": pa.Column("datetime64[ns]"),
            "end_date": pa.Column("datetime64[ns]"),
            "length_days": pa.Column("int16", pa.Check.ge(1)),
            "p0": pa.Column("float32", pa.Check.in_range(0, 1, include_min=False, include_max=False)),
            "log10_p": pa.Column("float32", pa.Check.lt(np.log10(alpha))),
            "is_open_ended": pa.Column("bool"),
        },
        checks=[
            pa.Check(lambda df: df["end_date"] >= df["start_date"], error="end_date before start_date"),
            pa.Check(
                lambda df: (df["run_type"] == "stockout") == (df["length_days"] <= max_stockout_days),
                error="run_type must follow the stockout/dormant length split",
            ),
        ],
        unique=["item_id", "start_date"],
        strict=True,
        ordered=True,
        name="stockout_runs",
    )
