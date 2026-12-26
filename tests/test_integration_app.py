"""App data of the real mode and proof that the demo holds no M5 values (auto-skipped without the local files)."""

import json

import numpy as np
import pandas as pd
import pytest
from app_helpers import assert_no_holdout_sales, assert_recosting_is_exact

from dfio.app.build import check_orders, default_sources, study_results
from dfio.app.store import open_store
from dfio.config import REPO_ROOT, load_data_config

REAL_DIR, DEMO = REPO_ROOT / "artifacts" / "app", REPO_ROOT / "app" / "demo_data"
SALES = load_data_config().sales_long_path
pytestmark = [pytest.mark.integration]
needs_app = pytest.mark.skipif(not (REAL_DIR / "manifest.json").is_file(), reason="run `python -m dfio build-app-data` first")
needs_m5 = pytest.mark.skipif(not SALES.is_file(), reason="no M5 files")


@needs_app
def test_orders_costs_and_holdout_of_the_real_app_data():
    app = open_store(REAL_DIR)
    assert app.manifest["last_sales_day"] == "2016-04-24" and app.sales().shape == (3049, 1913)
    assert_no_holdout_sales(app)
    assert_recosting_is_exact(app)
    assert "51 reviews x 5 stock situations" in check_orders(REAL_DIR)


@needs_app
def test_findings_table_comes_from_the_saved_results():
    saved = json.loads((REPO_ROOT / "app" / "study_results.json").read_text(encoding="utf-8"))
    assert saved == study_results(default_sources())
    assert {c["id"] for c in saved["criteria"] if not c["passed"]} == {"C4", "P2"}
    assert {c["id"] for c in saved["audit"]["tests"] if not c["passed"]} == {"T2", "S6"}


def windows(sales: np.ndarray, length: int = 28, min_days: int = 14) -> np.ndarray:
    """Hashes of all runs of ``length`` days with at least ``min_days`` selling days."""
    factor = np.random.default_rng(1).integers(1, 2**63, length, dtype=np.uint64) | np.uint64(1)
    s, n = sales.astype(np.uint64), sales.shape[1] - length + 1
    h, sold = np.zeros((len(s), n), np.uint64), np.zeros((len(s), n), np.uint8)
    for j in range(length):
        h += s[:, j : j + n] * factor[j]
        sold += sales[:, j : j + n] > 0
    return h[sold >= min_days]


@needs_m5
def test_the_demo_shares_no_item_and_no_sales_series_with_m5():
    m5 = pd.read_parquet(SALES, columns=["item_id", "date", "sales"], filters=[("date", "<", pd.Timestamp("2016-04-25"))]).sort_values(["item_id", "date"])
    ids = m5["item_id"].astype(str).unique()
    real = m5["sales"].to_numpy(np.int32).reshape(len(ids), -1)
    demo = open_store(DEMO)
    assert not set(demo.table("items")["item_id"]) & set(ids)
    mine = np.asarray(demo.sales()).astype(np.int32)
    assert np.isin(windows(real[:3]), windows(real)).all() and len(windows(mine)) > 10_000  # the check can find a match
    assert not np.isin(windows(mine), windows(real)).any()
