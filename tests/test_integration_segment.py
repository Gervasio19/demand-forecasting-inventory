"""Integration: segmentation on the real CA_1 table. Skipped without Phase 1 output.

Writes to a temporary directory, never to data/processed/.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from dfio.analysis.pipeline import segment
from dfio.config import load_data_config, load_segment_config

DATA = load_data_config()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not DATA.sales_long_path.is_file(),
        reason="Phase 1 output missing (run `python -m dfio prepare`)",
    ),
]


def test_segment_on_real_data(tmp_path):
    cfg = load_segment_config(root=tmp_path)
    report = segment(DATA, cfg)
    seg = pd.read_parquet(cfg.item_segments_path)

    assert len(seg) == 3_049 and seg["item_id"].is_unique
    assert (seg["adi"] >= 1).all() and (seg["cv2"].dropna() >= 0).all()
    for col in ("demand_class", "demand_class_weekly", "abc_class"):
        assert seg[col].notna().all()
        assert seg[col].value_counts(normalize=True).sum() == pytest.approx(1.0)
    assert seg["revenue_share"].sum() == pytest.approx(1.0)
    assert (seg["first_sale_date"] >= seg["first_price_date"]).all()

    assert report.closure_dates == [f"{y}-12-25" for y in range(2011, 2016)]
    runs = pd.read_parquet(cfg.stockout_runs_path)
    assert (runs["log10_p"] < np.log10(cfg.stockout_alpha)).all()
    assert ((runs["run_type"] == "stockout") == (runs["length_days"] <= cfg.max_stockout_days)).all()
    assert seg["n_suspected_stockout_days"].sum() == report.stockout_days
