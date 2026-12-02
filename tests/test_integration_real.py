"""Integration test on the real M5 files. Skipped when data/raw/ is incomplete.

Writes to a temporary directory, never to data/interim/ or reports/.
"""

import dataclasses

import pandas as pd
import pytest

from dfio.config import load_data_config
from dfio.data.prepare import prepare

CFG = load_data_config()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not all(p.is_file() for p in CFG.raw_files.values()),
        reason="real M5 files not found in data/raw/ (see docs/data_acquisition.md)",
    ),
]


def test_prepare_on_real_data(tmp_path):
    cfg = dataclasses.replace(
        CFG,
        sales_long_path=tmp_path / "ca1_sales_long.parquet",
        validation_report_path=tmp_path / "report.md",
    )
    report = prepare(cfg)
    assert report.n_rows == 5_918_109 == 3_049 * 1_941
    assert report.n_items == 3_049
    assert (report.first_date, report.last_date) == ("2011-01-29", "2016-05-22")
    assert report.n_active_missing_price == 0

    # Independent conservation check straight from the CSV (no shared code path).
    raw = pd.read_csv(CFG.sales_path)
    raw_total = int(raw.loc[raw["store_id"] == "CA_1"].filter(regex=r"^d_\d+$").to_numpy().sum())
    assert report.total_sales == raw_total

    out = pd.read_parquet(cfg.sales_long_path, columns=["store_id", "item_id", "date"])
    assert set(out["store_id"]) == {"CA_1"}
    assert not out.duplicated(["item_id", "date"]).any()
