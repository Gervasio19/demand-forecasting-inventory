"""First-sale detection and Syntetos–Boylan (SBC) demand classification.

Definitions (decisions D28, D31, D33):
- Measurement window starts at the item's first non-zero sale and runs to the end
  of the data; store closure days are excluded (daily resolution).
- ADI = periods in window / periods with demand > 0 (count-based, always >= 1).
- CV² = (std / mean)² of the non-zero demand sizes, population variance (ddof=0);
  undefined (NaN) with fewer than 2 non-zero periods.
- Classes: smooth (ADI < c_adi, CV² < c_cv2), erratic (ADI < c_adi, CV² >= c_cv2),
  intermittent (ADI >= c_adi, CV² < c_cv2), lumpy (both >=); "insufficient" when the
  window is too short or has too few non-zero periods.
- Weekly resolution uses full Walmart weeks only, starting with the first week that
  lies entirely on/after the first sale.

All functions work on (n_items, n_periods) matrices; 1-D inputs are promoted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dfio.analysis.panel import Panel
from dfio.config import SegmentConfig

SBC_CLASSES = ["smooth", "erratic", "intermittent", "lumpy", "insufficient"]


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    return x[None, :] if x.ndim == 1 else x


def first_sale_index(sales: np.ndarray) -> np.ndarray:
    """Column index of each row's first non-zero value; -1 if the row has none."""
    sales = _as_2d(sales)
    has = (sales > 0).any(axis=1)
    return np.where(has, (sales > 0).argmax(axis=1), -1)


def sbc_stats(sales: np.ndarray, window: np.ndarray, ddof: int = 0) -> dict[str, np.ndarray]:
    """Window length, non-zero count, ADI and CV² per row, restricted to ``window``."""
    sales = _as_2d(sales).astype(np.float64)
    window = _as_2d(window).astype(bool)
    nz = (sales > 0) & window
    n_window = window.sum(axis=1)
    n_nz = nz.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        adi = np.where(n_nz > 0, n_window / n_nz, np.nan)
        mean = np.where(nz, sales, 0.0).sum(axis=1) / n_nz
        sq = np.where(nz, (sales - mean[:, None]) ** 2, 0.0).sum(axis=1)
        var = sq / (n_nz - ddof)
        cv2 = np.where(n_nz >= 2, var / mean**2, np.nan)
    return {"window": n_window, "n_nonzero": n_nz, "adi": adi, "cv2": cv2}


def classify_sbc(
    adi: np.ndarray,
    cv2: np.ndarray,
    n_nonzero: np.ndarray,
    window: np.ndarray,
    adi_cutoff: float,
    cv2_cutoff: float,
    min_nonzero: int,
    min_window: int,
) -> np.ndarray:
    """SBC class per row. Values exactly at a cut-off fall in the 'high' side."""
    adi, cv2 = np.asarray(adi, float), np.asarray(cv2, float)
    insufficient = (
        (np.asarray(n_nonzero) < min_nonzero) | (np.asarray(window) < min_window) | np.isnan(adi) | np.isnan(cv2)
    )
    high_adi = adi >= adi_cutoff
    high_cv2 = cv2 >= cv2_cutoff
    return np.select(
        [insufficient, ~high_adi & ~high_cv2, ~high_adi & high_cv2, high_adi & ~high_cv2],
        ["insufficient", "smooth", "erratic", "intermittent"],
        default="lumpy",
    )


def _class_series(values: np.ndarray, items: pd.Index, name: str) -> pd.Series:
    return pd.Series(pd.Categorical(values, categories=SBC_CLASSES), index=items, name=name)


# --------------------------------------------------------------------------- per item


def first_sale_dates(panel: Panel) -> pd.Series:
    idx = first_sale_index(panel.sales)
    dates = np.where(idx >= 0, panel.dates.to_numpy()[np.maximum(idx, 0)], np.datetime64("NaT"))
    return pd.Series(pd.DatetimeIndex(dates), index=panel.items, name="first_sale_date")


def daily_window(panel: Panel, closed: np.ndarray, exclude: np.ndarray | None = None) -> np.ndarray:
    """(n_items, n_days) mask: on/after first sale, store open, and not excluded."""
    fs = first_sale_index(panel.sales)
    cols = np.arange(panel.shape[1])
    window = (fs[:, None] >= 0) & (cols[None, :] >= fs[:, None]) & ~np.asarray(closed)[None, :]
    if exclude is not None:
        window &= ~exclude
    return window


def sbc_daily(
    panel: Panel, closed: np.ndarray, cfg: SegmentConfig, exclude: np.ndarray | None = None
) -> pd.DataFrame:
    """Daily ADI/CV²/class per item. ``exclude`` drops extra days (e.g. dormant runs)."""
    st = sbc_stats(panel.sales, daily_window(panel, closed, exclude), cfg.ddof)
    cls = classify_sbc(
        st["adi"], st["cv2"], st["n_nonzero"], st["window"],
        cfg.adi_cutoff, cfg.cv2_cutoff, cfg.daily_min_nonzero, cfg.daily_min_window,
    )  # fmt: skip
    return pd.DataFrame(
        {
            "window_days": st["window"].astype(np.int16),
            "n_nonzero": st["n_nonzero"].astype(np.int16),
            "adi": st["adi"].astype(np.float32),
            "cv2": st["cv2"].astype(np.float32),
            "demand_class": _class_series(cls, panel.items, "demand_class"),
        },
        index=panel.items,
    )


def weekly_matrix(panel: Panel, exclude: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weekly sums and the per-item eligibility mask.

    Returns ``(week_ids, weekly_sales, eligible)``. A week is eligible for an item when
    it has all 7 days in the data (drops a partial final week), starts on/after the
    item's first sale, and contains no excluded day.
    """
    weeks, starts, counts = np.unique(panel.weeks, return_index=True, return_counts=True)
    order = np.argsort(starts)
    weeks, starts, counts = weeks[order], starts[order], counts[order]
    weekly = np.add.reduceat(panel.sales, starts, axis=1)

    fs = first_sale_index(panel.sales)
    week_start_col = starts[None, :]
    eligible = (counts == 7)[None, :] & (fs[:, None] >= 0) & (week_start_col >= fs[:, None])
    if exclude is not None:
        eligible &= np.add.reduceat(exclude.astype(np.int32), starts, axis=1) == 0
    return weeks, weekly, eligible


def sbc_weekly(panel: Panel, cfg: SegmentConfig, exclude: np.ndarray | None = None) -> pd.DataFrame:
    """Weekly (Walmart week) ADI/CV²/class per item."""
    _, weekly, eligible = weekly_matrix(panel, exclude)
    st = sbc_stats(weekly, eligible, cfg.ddof)
    cls = classify_sbc(
        st["adi"], st["cv2"], st["n_nonzero"], st["window"],
        cfg.adi_cutoff, cfg.cv2_cutoff, cfg.weekly_min_nonzero, cfg.weekly_min_window,
    )  # fmt: skip
    return pd.DataFrame(
        {
            "window_weeks": st["window"].astype(np.int16),
            "n_nonzero_weeks": st["n_nonzero"].astype(np.int16),
            "adi_weekly": st["adi"].astype(np.float32),
            "cv2_weekly": st["cv2"].astype(np.float32),
            "demand_class_weekly": _class_series(cls, panel.items, "demand_class_weekly"),
        },
        index=panel.items,
    )
