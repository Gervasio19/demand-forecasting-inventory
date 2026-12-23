"""Integration: Phase 4 on the real CA_1 data (few reviews). Skipped without Phase 1/2 outputs.

Writes to a temporary directory, never to data/processed/simulation/.
"""

import dataclasses

import numpy as np
import pytest

from dfio.config import load_backtest_config, load_data_config, load_segment_config, load_simulation_config
from dfio.evaluation.leakage import check_no_future_dependence
from dfio.evaluation.pipeline import load_inputs
from dfio.forecasting.registry import build_model
from dfio.simulation.engine import check_ledger, simulate
from dfio.simulation.pipeline import run_simulation
from dfio.simulation.targets import build_inputs, crosscheck_phase3, review_spec

DATA, SEG, BT = load_data_config(), load_segment_config(), load_backtest_config()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (DATA.sales_long_path.is_file() and SEG.item_segments_path.is_file() and SEG.stockout_runs_path.is_file()),
        reason="Phase 1/2 outputs missing (run `python -m dfio prepare` and `python -m dfio segment`)",
    ),
]


@pytest.fixture(scope="module")
def loaded():
    return load_inputs(DATA, SEG, BT)


@pytest.fixture(scope="module")
def short_cfg():
    # 5 reviews; d_1773 and d_1801 are also Phase 3 origins
    return dataclasses.replace(load_simulation_config(), first_review=1773, last_review=1801, n_jobs=3)


def test_drivers_do_not_read_the_future(loaded, short_cfg):
    for name in ("naive", "ses_indep"):  # ses and snaive7: test_integration_backtest.py
        check_no_future_dependence(lambda d, n=name: build_model(n, BT), loaded[0], 1773, review_spec(short_cfg), SEG)


def test_short_real_run(loaded, short_cfg, tmp_path):
    data, segments = loaded
    cfg = dataclasses.replace(short_cfg, output_dir=tmp_path / "sim", warmup_weeks=2, warmup_sensitivity_weeks=1)
    rep = run_simulation(data, segments, cfg, BT, SEG, log=lambda *_: None)
    k = rep.tables["kpis"]
    k = k[k["slice_dim"] == "all"]
    assert rep.n_items == int((data.sales[:, :1801] > 0).any(axis=1).sum())
    assert k["fill_rate"].between(0.3, 1).all() and (k["csl"] >= k["coverage"]).all()
    for d, c in rep.crosscheck.items():  # empty when the backtest was not run
        assert c["mismatches"] == 0 and c["compared"] > 0, d


def test_oracle_has_no_stockouts_on_real_demand(loaded, short_cfg):
    inputs = build_inputs(loaded[0], dataclasses.replace(short_cfg, drivers=("snaive7",), reference="snaive7"), BT, SEG)
    led = simulate(inputs.demand, inputs.window_demand[None].astype(np.int64), inputs.entry, 7, 7)
    check_ledger(led)
    assert led.lost.sum() == 0 and led.served.sum() == led.demand.sum() > 0
    assert set(crosscheck_phase3(inputs, BT.output_dir, "base")) <= {"snaive7"}
