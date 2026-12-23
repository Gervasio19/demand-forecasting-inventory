"""Shared synthetic M5-like test data: 2 stores x 3 items x 10 days.

Layout (mirrors the real files' quirks):
- calendar has 12 days (2011-01-29 is a Saturday): week 11101 = d_1..d_7,
  week 11102 = d_8..d_12. Sales cover only d_1..d_10, so the last week is partial
  and the calendar is longer than the sales file, like the real d_1969 vs d_1941.
- sell_prices contain a week (11103) beyond the horizon.
- CA_1 HOBBIES_1_001 launches in week 11102: no price and zero sales on d_1..d_7.
- Sales values encode (store, item, day) so cells can be spot-checked:
  ``sales = store_offset + 10 * item_index + day``; d_10 is deliberately present
  to catch string-sorted day columns (d_1, d_10, d_2, ...).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

STORES = {"CA_1": 0, "TX_1": 500}
ITEMS = ["FOODS_1_001", "HOBBIES_1_001", "HOUSEHOLD_1_001"]
N_DAYS = 10
N_CAL_DAYS = 12
LAUNCH_LATE = ("CA_1", "HOBBIES_1_001")  # first priced week is 11102


def week_of_day(day: int) -> int:
    return 11101 if day <= 7 else 11102


def expected_sales(store: str, item: str, day: int) -> int:
    if (store, item) == LAUNCH_LATE and week_of_day(day) == 11101:
        return 0
    return STORES[store] + 10 * ITEMS.index(item) + day


def make_calendar() -> pd.DataFrame:
    dates = pd.date_range("2011-01-29", periods=N_CAL_DAYS, freq="D")
    cal = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": [week_of_day(i) for i in range(1, N_CAL_DAYS + 1)],
            "weekday": dates.day_name(),
            "wday": range(1, N_CAL_DAYS + 1),
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i}" for i in range(1, N_CAL_DAYS + 1)],
            "event_name_1": None,
            "event_type_1": None,
            "event_name_2": None,
            "event_type_2": None,
            "snap_CA": [1 if i in (3, 4, 9) else 0 for i in range(1, N_CAL_DAYS + 1)],
            "snap_TX": [1 if i in (5, 6) else 0 for i in range(1, N_CAL_DAYS + 1)],
            "snap_WI": 0,
        }
    )
    cal.loc[2, ["event_name_1", "event_type_1"]] = ["SuperBowl", "Sporting"]
    return cal


def make_sales_wide() -> pd.DataFrame:
    rows = []
    for store in STORES:
        for item in ITEMS:
            dept = item.rsplit("_", 1)[0]
            row = {
                "id": f"{item}_{store}_evaluation",
                "item_id": item,
                "dept_id": dept,
                "cat_id": dept.split("_")[0],
                "store_id": store,
                "state_id": store.split("_")[0],
            }
            row.update({f"d_{d}": expected_sales(store, item, d) for d in range(1, N_DAYS + 1)})
            rows.append(row)
    return pd.DataFrame(rows)


def price_of(store: str, item: str, week: int) -> float:
    return round(1.0 + ITEMS.index(item) + (week - 11101) * 0.25 + (2.0 if store == "TX_1" else 0.0), 2)


def make_sell_prices() -> pd.DataFrame:
    rows = []
    for store in STORES:
        for item in ITEMS:
            for week in (11101, 11102, 11103):
                if (store, item) == LAUNCH_LATE and week == 11101:
                    continue
                rows.append((store, item, week, price_of(store, item, week)))
    return pd.DataFrame(rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])


def write_config(root: Path, absolute: bool = False) -> Path:
    """Write a data.yaml for the fixture. ``absolute=True`` writes absolute paths so
    the config works without a ``root`` override (as the CLI loads it)."""
    base = f"{root.resolve()}/" if absolute else ""
    cfg = {
        "paths": {
            "raw_dir": f"{base}data/raw",
            "interim_dir": f"{base}data/interim",
            "processed_dir": f"{base}data/processed",
        },
        "raw_files": {
            "calendar": "calendar.csv",
            "sell_prices": "sell_prices.csv",
            "sales": "sales_train_evaluation.csv",
        },
        "subset": {"store_id": "CA_1", "categories": ["FOODS", "HOBBIES", "HOUSEHOLD"]},
        "expected": {
            "n_series": len(ITEMS),
            "n_days": N_DAYS,
            "first_date": "2011-01-29",
            "last_date": "2011-02-07",
        },
        "outputs": {
            "sales_long": "ca1_sales_long.parquet",
            "validation_report": f"{base}reports/phase1_data_validation.md",
        },
    }
    path = root / "data.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def make_long(
    series: dict[str, list[int]],
    start: str = "2011-01-29",
    launch_day: dict[str, int] | None = None,
    store_id: str = "CA_1",
) -> pd.DataFrame:
    """Minimal Phase-1-shaped long table from per-item daily sales lists.

    Items are categorised by their prefix (``FOODS_1_001`` -> cat FOODS, dept FOODS_1).
    ``launch_day[item] = i`` makes the item inactive (no price) before day index ``i``.
    Weeks follow the Walmart convention: 7-day blocks starting at ``start`` (a Saturday).
    """
    launch_day = launch_day or {}
    n_days = len(next(iter(series.values())))
    dates = pd.date_range(start, periods=n_days, freq="D")
    frames = []
    for item, values in sorted(series.items()):
        assert len(values) == n_days
        dept = item.rsplit("_", 1)[0]
        active = [i >= launch_day.get(item, 0) for i in range(n_days)]
        frames.append(
            pd.DataFrame(
                {
                    "id": f"{item}_{store_id}_evaluation",
                    "item_id": item,
                    "dept_id": dept,
                    "cat_id": dept.split("_")[0],
                    "store_id": store_id,
                    "date": dates,
                    "wm_yr_wk": [11101 + i // 7 for i in range(n_days)],
                    "sales": values,
                    "sell_price": [2.0 if a else float("nan") for a in active],
                    "is_active": active,
                }
            )
        )
    long = pd.concat(frames, ignore_index=True)
    return long.astype(
        {
            "id": "category",
            "item_id": "category",
            "dept_id": "category",
            "cat_id": "category",
            "store_id": "category",
            "wm_yr_wk": "int16",
            "sales": "int16",
            "sell_price": "float32",
        }
    )


SYNTH_CATS = ["FOODS", "HOBBIES", "HOUSEHOLD"]


def synth_item_ids(n: int) -> list[str]:
    """Item ids cycling through the three categories: FOODS_1_000, HOBBIES_1_001, ..."""
    return [f"{SYNTH_CATS[i % 3]}_1_{i:03d}" for i in range(n)]


def make_backtest_data(
    sales,
    closed_days=(),
    launch_day: dict[int, int] | None = None,
    runs: pd.DataFrame | None = None,
    holdout_start: int | None = None,
    price=None,
):
    """``BacktestData`` from an (n_items, n_days) sales matrix (rows named by ``synth_item_ids``).

    ``closed_days`` are 0-based column indices; ``launch_day`` maps row -> first active column.
    ``price`` is an optional (n_items, n_days) price matrix (default 2.0 everywhere).
    """
    import numpy as np

    from dfio.evaluation.data import build_backtest_data

    sales = np.asarray(sales)
    ids = synth_item_ids(sales.shape[0])
    launch = {ids[r]: c for r, c in (launch_day or {}).items()}
    long = make_long({i: list(map(int, row)) for i, row in zip(ids, sales)}, launch_day=launch)
    dates = pd.date_range("2011-01-29", periods=sales.shape[1], freq="D")
    # calendar columns: SNAP on the first ten days of a month, a "Fest" on every 15th, "Match" on every 28th
    dom = long["date"].dt.day
    long["snap"] = dom <= 10
    long["event_name_1"] = dom.map({15: "Fest", 28: "Match"})
    long["event_type_1"] = dom.map({15: "Cultural", 28: "Sporting"})
    if price is not None:
        long["sell_price"] = np.where(long["is_active"], np.asarray(price, np.float32)[[ids.index(i) for i in sorted(ids)]].ravel(), np.nan).astype("float32")
    closures = pd.DataFrame({"date": dates[list(closed_days)]})
    if runs is None:
        runs = pd.DataFrame(
            {
                "item_id": pd.Series([], dtype=str),
                "run_type": pd.Categorical([], categories=["stockout", "dormant"]),
                "start_date": pd.Series([], dtype="datetime64[ns]"),
                "end_date": pd.Series([], dtype="datetime64[ns]"),
            }
        )
    return build_backtest_data(long, closures, runs, holdout_start or sales.shape[1] + 1)
