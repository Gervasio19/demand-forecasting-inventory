"""Integration: Phase 3 forecasts and Phase 4 targets are unchanged after the Phase 5 interface additions.

Compares fresh forecasts with the saved outputs of the earlier phases. Skipped if they are missing.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from dfio.config import load_backtest_config, load_data_config, load_segment_config, load_simulation_config
from dfio.evaluation.backtest import run_backtest
from dfio.evaluation.origins import OriginSchedule
from dfio.evaluation.pipeline import load_inputs
from dfio.forecasting.base import ForecastSpec
from dfio.forecasting.registry import build_model
from dfio.simulation.targets import build_inputs, targets_frame

DATA, SEG, BT, SIM = load_data_config(), load_segment_config(), load_backtest_config(), load_simulation_config()
MODELS = ("ses", "ma28_dow", "snaive7", "tsb")

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def loaded():
    if not (DATA.sales_long_path.is_file() and SEG.item_segments_path.is_file()):
        pytest.skip("Phase 1/2 outputs missing")
    return load_inputs(DATA, SEG, BT)[0]


@pytest.mark.skipif(
    not all((BT.output_dir / "forecasts_window" / f"model={m}").is_dir() for m in MODELS), reason="Phase 3 outputs missing"
)
def test_phase3_forecasts_are_byte_identical(loaded, tmp_path):
    spec = ForecastSpec.build(BT.horizon, BT.quantiles, BT.windows)
    models = {m: build_model(m, BT) for m in MODELS}
    masks = {m: ("base", "causal") for m in MODELS}
    run_backtest(loaded, OriginSchedule((1773,), 28, 1914), spec, models, masks, SEG, tmp_path, lambda *_: None)
    files = [p.relative_to(tmp_path) for p in tmp_path.rglob("origin=*.parquet")]
    assert len(files) == 2 * len(MODELS)
    for f in files:
        assert (tmp_path / f).read_bytes() == (BT.output_dir / f).read_bytes(), f


@pytest.mark.skipif(not (SIM.output_dir / "targets.parquet").is_file(), reason="Phase 4 outputs missing")
def test_phase4_targets_are_identical(loaded):
    cfg = dataclasses.replace(SIM, first_review=1773, last_review=1780, n_jobs=1)
    new = targets_frame(build_inputs(loaded, cfg, BT, SEG))
    old = pd.read_parquet(SIM.output_dir / "targets.parquet")
    if not set(cfg.drivers) <= set(old["driver"].astype(str)):
        pytest.skip("the saved simulation has other drivers")
    key = ["driver", "review", "item_id"]
    old = old[old["review"].isin(new["review"].unique())]
    both = [t.astype({"driver": str, "item_id": str}).sort_values(key).reset_index(drop=True) for t in (new, old)]
    assert len(both[0]) == len(both[1]) > 0
    for col in [*key, "s50", "s80", "s90", "s95", "s99", "window_demand", "dormant_at_review"]:
        assert np.array_equal(both[0][col], both[1][col]), col
