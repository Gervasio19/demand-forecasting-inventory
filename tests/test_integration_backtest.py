"""Integration: backtest on the real CA_1 data (2 origins, fast models). Skipped without inputs.

Writes to a temporary directory, never to data/processed/backtest/.
"""

import dataclasses

import numpy as np
import pytest

from dfio.config import load_backtest_config, load_data_config, load_segment_config
from dfio.evaluation.backtest import read_model
from dfio.evaluation.leakage import check_no_future_dependence
from dfio.evaluation.pipeline import load_inputs, run_and_score
from dfio.forecasting.base import ForecastSpec
from dfio.forecasting.registry import build_model

DATA = load_data_config()
SEG = load_segment_config()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (DATA.sales_long_path.is_file() and SEG.item_segments_path.is_file() and SEG.stockout_runs_path.is_file()),
        reason="Phase 1/2 outputs missing (run `python -m dfio prepare` and `python -m dfio segment`)",
    ),
]


@pytest.fixture(scope="module")
def inputs():
    cfg = load_backtest_config()
    return cfg, *load_inputs(DATA, SEG, cfg)


def test_holdout_is_not_loaded(inputs):
    cfg, data, _ = inputs
    assert data.n_days == cfg.holdout_start - 1 == 1913
    assert str(data.dates[-1].date()) == "2016-04-24"


def test_real_models_do_not_read_the_future(inputs):
    cfg, data, _ = inputs
    spec = ForecastSpec.build(cfg.horizon, cfg.quantiles, cfg.windows)
    for name in ("snaive7", "ma28_dow", "tsb", "ses"):  # ma28_dow / tsb / ses use the nb1_window head
        check_no_future_dependence(lambda d, n=name: build_model(n, cfg), data, 1773, spec, SEG, fit_mask="causal")


def test_two_origin_backtest_on_real_data(inputs, tmp_path):
    cfg, data, segments = inputs
    cfg = dataclasses.replace(cfg, output_dir=tmp_path / "bt", first_origin=1857, last_origin=1885)
    run, tables = run_and_score(data, segments, cfg, SEG, ["snaive7", "tsb"], log=lambda *_: None)
    d = read_model(cfg.output_dir, "forecasts_daily", "tsb")
    assert d["item_id"].nunique() == 3049
    assert len(d) == 2 * 2 * 3049 * 28
    sb = tables["scoreboard"]
    a = sb[(sb.scenario == "A") & (sb.resolution == "daily") & (sb.slice_dim == "all") & (sb.metric == "wape")]
    assert a["value"].between(0.3, 2.0).all()
    lo = sb[(sb.scenario == "A") & (sb.resolution == "14d") & (sb.slice_dim == "all") & (sb.metric == "cov_lo_q90")]
    assert np.isfinite(lo["value"]).all()
    assert tables["exclusions"].set_index("scenario").loc["A", "excluded_item_days"] == 0
