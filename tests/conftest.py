"""Synthetic M5-like fixture: 2 stores x 3 items x 10 days.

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
import pytest
import yaml

from dfio.config import DataConfig, load_data_config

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
            "snap_TX": 0,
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


@pytest.fixture
def synth_cfg(tmp_path: Path) -> DataConfig:
    """Config pointing at freshly written synthetic raw CSVs under ``tmp_path``."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    make_calendar().to_csv(raw / "calendar.csv", index=False)
    make_sell_prices().to_csv(raw / "sell_prices.csv", index=False)
    make_sales_wide().to_csv(raw / "sales_train_evaluation.csv", index=False)
    return load_data_config(write_config(tmp_path), root=tmp_path)
