"""End-to-end segmentation on a synthetic Phase-1-shaped table, and the CLI."""

import dataclasses
import hashlib

import numpy as np
import pandas as pd
import pytest
from helpers import make_long, write_config

from dfio.__main__ import main
from dfio.analysis.pipeline import load_sales_long, segment
from dfio.config import load_data_config, load_segment_config
from dfio.data.errors import MissingInputError


@pytest.fixture
def cfgs(tmp_path):
    n = 420
    rng = np.random.default_rng(7)
    series = {
        "FOODS_1_001": list(rng.poisson(6, n).clip(1)),
        "FOODS_1_002": list(rng.poisson(2, n)),
        "HOBBIES_1_001": [1 if i % 5 == 0 else 0 for i in range(n)],
        "HOUSEHOLD_1_001": [0] * 40 + list(rng.poisson(1, n - 40)),
    }
    for s in series.values():
        s[300] = 0  # closure
    series["FOODS_1_001"][100:104] = [0] * 4  # stockout
    series["FOODS_1_001"][200:250] = [0] * 50  # dormant
    long = make_long(series, launch_day={"HOUSEHOLD_1_001": 35})
    data_cfg = dataclasses.replace(
        load_data_config(root=tmp_path), n_series=4, sales_long_path=tmp_path / "long.parquet"
    )
    long.to_parquet(data_cfg.sales_long_path, index=False)
    return data_cfg, load_segment_config(root=tmp_path)


def test_segment_end_to_end(cfgs):
    data_cfg, cfg = cfgs
    report = segment(data_cfg, cfg)
    assert report.n_items == 4 and len(report.closure_dates) == 1
    assert report.stockout_runs >= 1 and report.dormant_days >= 50
    seg = pd.read_parquet(cfg.item_segments_path)
    runs = pd.read_parquet(cfg.stockout_runs_path)
    assert len(seg) == 4 and seg["item_id"].is_unique
    assert set(runs["run_type"]) == {"stockout", "dormant"}
    assert pd.read_parquet(cfg.closure_days_path)["date"].tolist() == [pd.Timestamp("2011-01-29") + pd.Timedelta(days=300)]


def test_segment_outputs_are_deterministic(cfgs):
    data_cfg, cfg = cfgs
    paths = [cfg.item_segments_path, cfg.stockout_runs_path, cfg.closure_days_path]
    segment(data_cfg, cfg)
    first = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    segment(data_cfg, cfg)
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths] == first


def test_missing_phase1_output(tmp_path):
    with pytest.raises(MissingInputError, match="python -m dfio prepare"):
        load_sales_long(load_data_config(root=tmp_path))


def test_cli_segment_missing_input(tmp_path, capsys):
    assert main(["segment", "--config", str(write_config(tmp_path, absolute=True))]) == 1
    assert "MissingInputError" in capsys.readouterr().err
