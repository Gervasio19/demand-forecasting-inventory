"""Integration: the frozen LightGBM forecaster on the real CA_1 data. Skipped without inputs or frozen values.

Uses the shared model cache (keys are content hashes, so a stale entry cannot be picked up); a cold
cache trains the 28 models of one origin first, which takes about 20 minutes.
"""

import numpy as np
import pytest

from dfio.config import load_backtest_config, load_data_config, load_lgbm_config, load_segment_config
from dfio.evaluation.backtest import qcol, read_model
from dfio.evaluation.data import future_at, history_at
from dfio.evaluation.leakage import perturb_future
from dfio.evaluation.pipeline import load_inputs
from dfio.forecasting.base import ForecastSpec
from dfio.forecasting.registry import build_model

DATA, SEG, BT, LGBM = load_data_config(), load_segment_config(), load_backtest_config(), load_lgbm_config()
PHASE5 = DATA.sales_long_path.parents[1] / "processed" / "phase5" / "backtest"
ORIGIN = 1773

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        LGBM.frozen is None or not (PHASE5 / "forecasts_window" / "model=lgbm").is_dir(),
        reason="Phase 5 backtest missing (run `python -m dfio backtest --models ... --output-dir data/processed/phase5/backtest`)",
    ),
]


@pytest.fixture(scope="module")
def data():
    return load_inputs(DATA, SEG, BT)[0]


def _forecast(data, name, horizon=28):
    windows = [w for w in BT.windows if w.length <= horizon]
    spec = ForecastSpec.build(horizon, BT.quantiles, windows)
    sl = history_at(data, ORIGIN, "base", SEG)
    return build_model(name, BT).fit_predict(sl.history, future_at(data, ORIGIN, horizon, sl.rows), spec), sl, spec


@pytest.mark.parametrize("name", ["lgbm", "lgbm_noprice"])
def test_changed_future_sales_change_nothing_and_saved_results_are_reproduced(data, name):
    fc, sl, spec = _forecast(perturb_future(data, ORIGIN), name)
    saved = read_model(PHASE5, "forecasts_window", name)
    saved = saved[saved["origin"] == data.dates[ORIGIN - 1]]
    names = saved.drop_duplicates("item_id")["item_id"].astype(str).to_numpy()
    assert sorted(names) == sorted(sl.history.item_ids.astype(str))
    saved = saved.astype({"item_id": str, "window": str}).set_index(["item_id", "window", "block"])
    for i, b in enumerate(spec.blocks):
        cell = saved.xs((b.name, b.block), level=("window", "block")).loc[sl.history.item_ids.astype(str)]
        for k, lv in enumerate(spec.levels):
            assert np.array_equal(cell[qcol(lv)].to_numpy(np.float32), fc.window_q[:, i, k])
        assert np.array_equal(cell["mean"].to_numpy(np.float32), fc.window_mean[:, i])


def test_14_day_forecast_equals_the_first_half_of_the_28_day_one(data):
    a, _, _ = _forecast(data, "lgbm", 14)
    b, _, _ = _forecast(data, "lgbm", 28)
    assert np.array_equal(a.mean, b.mean[:, :14]) and np.array_equal(a.q, b.q[:, :14])
