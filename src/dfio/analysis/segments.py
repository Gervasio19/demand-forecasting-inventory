"""Per-item segment table: launch dates, volume, ABC, SBC classes, stockout counts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa

from dfio.analysis.intermittency import SBC_CLASSES, first_sale_dates, sbc_daily, sbc_weekly
from dfio.analysis.panel import Panel
from dfio.analysis.stockouts import run_day_mask
from dfio.config import SegmentConfig

ABC_CLASSES = ["A", "B", "C"]


def last_full_weeks_mask(panel: Panel, n_weeks: int) -> np.ndarray:
    """Day mask (over panel.dates) for the last ``n_weeks`` complete Walmart weeks."""
    weeks, counts = np.unique(panel.weeks, return_counts=True)
    full = weeks[counts == 7]
    return np.isin(panel.weeks, full[-n_weeks:])


def abc_classes(revenue: pd.Series, cuts: tuple[float, float]) -> pd.Series:
    """A/B/C by cumulative revenue share (descending; ties broken by item id).

    The item that crosses a boundary belongs to the higher class; zero revenue is C.
    """
    ranked = revenue.sort_index().sort_values(ascending=False, kind="stable")
    total = ranked.sum()
    share = ranked / total if total > 0 else ranked * 0.0
    before = share.cumsum() - share  # cumulative share of strictly higher-ranked items
    cls = np.select([before < cuts[0], before < cuts[1]], ["A", "B"], default="C")
    cls = np.where(ranked.to_numpy() > 0, cls, "C")
    return pd.Series(pd.Categorical(cls, categories=ABC_CLASSES), index=ranked.index).reindex(revenue.index)


def build_item_segments(
    long: pd.DataFrame, panel: Panel, closed: np.ndarray, flagged_runs: pd.DataFrame, cfg: SegmentConfig
) -> pd.DataFrame:
    """One row per item; see docs/data_dictionary.md for every column's window."""
    closed = np.asarray(closed)
    ids = (
        long[["item_id", "dept_id", "cat_id"]]
        .drop_duplicates("item_id")
        .astype({"item_id": str})
        .set_index("item_id")
        .reindex(panel.items)
    )
    dates = panel.dates.to_numpy()
    any_active = panel.active.any(axis=1)
    first_price = np.where(any_active, dates[panel.active.argmax(axis=1)], np.datetime64("NaT"))
    first_sale = first_sale_dates(panel)

    open_active = panel.active & ~closed[None, :]
    n_open_active = open_active.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_daily = np.where(open_active, panel.sales, 0).sum(axis=1) / n_open_active
        zero_share = (open_active & (panel.sales == 0)).sum(axis=1) / n_open_active

    in_abc = last_full_weeks_mask(panel, cfg.abc_window_weeks)
    revenue = pd.Series(
        np.nansum(np.where(in_abc[None, :], panel.sales * panel.price.astype(np.float64), 0.0), axis=1),
        index=panel.items,
    )
    total_rev = revenue.sum()

    so_days = run_day_mask(panel, closed, flagged_runs, "stockout").sum(axis=1)
    dormant_days = run_day_mask(panel, closed, flagged_runs, "dormant").sum(axis=1)
    n_runs = (
        flagged_runs[flagged_runs["run_type"] == "stockout"]["item_id"].astype(str).value_counts().reindex(panel.items)
    )

    seg = pd.DataFrame(
        {
            "item_id": panel.items.astype(str),
            "dept_id": ids["dept_id"].astype(str).to_numpy(),
            "cat_id": ids["cat_id"].astype(str).to_numpy(),
            "first_price_date": pd.DatetimeIndex(first_price),
            "first_sale_date": first_sale.to_numpy(),
            "total_sales": panel.sales.sum(axis=1).astype(np.int32),
            "mean_daily_sales": mean_daily.astype(np.float32),
            "zero_share": zero_share.astype(np.float32),
            "revenue_52w": revenue.to_numpy(),
            "revenue_share": (revenue / total_rev).to_numpy() if total_rev > 0 else 0.0,
            "abc_class": pd.Categorical(abc_classes(revenue, cfg.abc_cuts), categories=ABC_CLASSES),
        }
    )
    seg["days_price_to_first_sale"] = (seg["first_sale_date"] - seg["first_price_date"]).dt.days.astype("Int16")
    seg = seg.join(sbc_daily(panel, closed, cfg).reset_index(drop=True))
    seg = seg.join(sbc_weekly(panel, cfg).reset_index(drop=True))
    seg["n_suspected_stockout_days"] = so_days.astype(np.int32)
    seg["n_stockout_runs"] = n_runs.fillna(0).to_numpy().astype(np.int32)
    seg["n_dormant_days"] = dormant_days.astype(np.int32)
    seg = seg.astype({"item_id": "category", "dept_id": "category", "cat_id": "category"})
    return seg[SEGMENT_COLUMNS]


def causal_classes(panel: Panel, closed: np.ndarray, day: int, cfg: SegmentConfig) -> pd.DataFrame:
    """ABC and both SBC classes per item from sales up to 1-based ``day`` only (D184, D243)."""
    p = Panel(panel.items, panel.dates[:day], panel.weeks[:day], panel.sales[:, :day], panel.active[:, :day], panel.price[:, :day])
    use = last_full_weeks_mask(p, cfg.abc_window_weeks)
    revenue = np.nansum(p.sales[:, use] * p.price[:, use].astype(np.float64), axis=1)
    return pd.DataFrame(
        {
            "abc_class": abc_classes(pd.Series(revenue, index=p.items), cfg.abc_cuts).to_numpy(),
            "demand_class": sbc_daily(p, np.asarray(closed)[:day], cfg)["demand_class"].to_numpy(),
            "demand_class_weekly": sbc_weekly(p, cfg)["demand_class_weekly"].to_numpy(),
        }
    )


SEGMENT_COLUMNS = [
    "item_id",
    "dept_id",
    "cat_id",
    "first_price_date",
    "first_sale_date",
    "days_price_to_first_sale",
    "total_sales",
    "mean_daily_sales",
    "zero_share",
    "revenue_52w",
    "revenue_share",
    "abc_class",
    "window_days",
    "n_nonzero",
    "adi",
    "cv2",
    "demand_class",
    "window_weeks",
    "n_nonzero_weeks",
    "adi_weekly",
    "cv2_weekly",
    "demand_class_weekly",
    "n_suspected_stockout_days",
    "n_stockout_runs",
    "n_dormant_days",
]


def item_segments_schema(categories: tuple[str, ...]) -> pa.DataFrameSchema:
    """Contract of ``item_segments.parquet``."""
    nonneg = pa.Check.ge(0)
    sbc = pa.Check.isin(SBC_CLASSES)
    return pa.DataFrameSchema(
        {
            "item_id": pa.Column("category", unique=True),
            "dept_id": pa.Column("category"),
            "cat_id": pa.Column("category", pa.Check.isin(list(categories))),
            "first_price_date": pa.Column("datetime64[ns]"),
            "first_sale_date": pa.Column("datetime64[ns]", nullable=True),
            "days_price_to_first_sale": pa.Column("Int16", nonneg, nullable=True),
            "total_sales": pa.Column("int32", nonneg),
            "mean_daily_sales": pa.Column("float32", nonneg),
            "zero_share": pa.Column("float32", pa.Check.in_range(0, 1)),
            "revenue_52w": pa.Column("float64", nonneg),
            "revenue_share": pa.Column("float64", pa.Check.in_range(0, 1)),
            "abc_class": pa.Column("category", pa.Check.isin(ABC_CLASSES)),
            "window_days": pa.Column("int16", nonneg),
            "n_nonzero": pa.Column("int16", nonneg),
            "adi": pa.Column("float32", pa.Check.ge(1), nullable=True),
            "cv2": pa.Column("float32", nonneg, nullable=True),
            "demand_class": pa.Column("category", sbc),
            "window_weeks": pa.Column("int16", nonneg),
            "n_nonzero_weeks": pa.Column("int16", nonneg),
            "adi_weekly": pa.Column("float32", pa.Check.ge(1), nullable=True),
            "cv2_weekly": pa.Column("float32", nonneg, nullable=True),
            "demand_class_weekly": pa.Column("category", sbc),
            "n_suspected_stockout_days": pa.Column("int32", nonneg),
            "n_stockout_runs": pa.Column("int32", nonneg),
            "n_dormant_days": pa.Column("int32", nonneg),
        },
        checks=[
            pa.Check(
                lambda df: bool(np.isclose(df["revenue_share"].sum(), 1.0) or df["revenue_share"].sum() == 0),
                error="revenue_share must sum to 1",
            ),
            pa.Check(
                lambda df: df["cv2"].notna() | (df["n_nonzero"] < 2),
                error="cv2 may be null only with fewer than 2 non-zero days",
            ),
            pa.Check(
                lambda df: df["first_sale_date"].isna() | (df["first_sale_date"] >= df["first_price_date"]),
                error="first sale cannot precede the first priced day",
            ),
        ],
        strict=True,
        ordered=True,
        name="item_segments",
    )


def dormant_sensitivity(
    panel: Panel, closed: np.ndarray, flagged_runs: pd.DataFrame, segments: pd.DataFrame, cfg: SegmentConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How many items change SBC class when dormant days are excluded (D27 keeps the
    primary classification; this only measures its sensitivity).

    Daily: dormant days are dropped from the window. Weekly: weeks containing any
    dormant day are dropped. Returns (counts per category, daily class transition table).
    """
    dormant = run_day_mask(panel, closed, flagged_runs, "dormant")
    alt_daily = sbc_daily(panel, closed, cfg, exclude=dormant)["demand_class"].to_numpy()
    alt_weekly = sbc_weekly(panel, cfg, exclude=dormant)["demand_class_weekly"].to_numpy()
    seg = segments.set_index(segments["item_id"].astype(str)).reindex(panel.items)
    has_dormant = dormant.any(axis=1)
    frame = pd.DataFrame(
        {
            "cat_id": seg["cat_id"].astype(str).to_numpy(),
            "has_dormant": has_dormant,
            "changed_daily": seg["demand_class"].astype(str).to_numpy() != alt_daily.astype(str),
            "changed_weekly": seg["demand_class_weekly"].astype(str).to_numpy() != alt_weekly.astype(str),
        }
    )
    out = frame.groupby("cat_id").agg(
        items=("has_dormant", "size"),
        items_with_dormant=("has_dormant", "sum"),
        changed_daily=("changed_daily", "sum"),
        changed_weekly=("changed_weekly", "sum"),
    )
    out.loc["ALL"] = out.sum()
    transitions = pd.crosstab(
        pd.Series(seg["demand_class"].astype(str).to_numpy(), name="primary"),
        pd.Series(alt_daily.astype(str), name="without_dormant"),
    )
    return out, transitions
