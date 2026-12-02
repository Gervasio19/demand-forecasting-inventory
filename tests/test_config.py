"""Tests for configuration loading and path resolution."""

import pandas as pd

from dfio.config import REPO_ROOT, load_data_config


def test_default_config_resolves_against_repo_root():
    cfg = load_data_config()
    assert cfg.raw_dir == REPO_ROOT / "data" / "raw"
    assert cfg.sales_path == REPO_ROOT / "data" / "raw" / "sales_train_evaluation.csv"
    assert cfg.sales_long_path == REPO_ROOT / "data" / "interim" / "ca1_sales_long.parquet"
    assert cfg.store_id == "CA_1"
    assert cfg.n_series == 3049 and cfg.n_days == 1941
    assert cfg.first_date == pd.Timestamp("2011-01-29")
    # Expected day count must agree with the date range.
    assert (cfg.last_date - cfg.first_date).days + 1 == cfg.n_days


def test_root_override(tmp_path):
    cfg = load_data_config(root=tmp_path)
    assert cfg.calendar_path == tmp_path.resolve() / "data" / "raw" / "calendar.csv"
    assert set(cfg.raw_files) == {"calendar", "sell_prices", "sales"}


def test_segment_config_loads():
    from dfio.config import load_segment_config

    seg = load_segment_config()
    assert seg.item_segments_path == REPO_ROOT / "data" / "processed" / "item_segments.parquet"
    assert (seg.adi_cutoff, seg.cv2_cutoff, seg.ddof) == (1.32, 0.49, 0)
    assert seg.stockout_alpha == 1e-4 and seg.max_stockout_days == 28
    assert seg.abc_cuts == (0.80, 0.95) and seg.hac_maxlags == 14
