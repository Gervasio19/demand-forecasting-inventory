"""Gain and SHAP importance (D108)."""

import dataclasses

import numpy as np
from lgbm_helpers import ANCHOR, SEG, small_config, small_panel

from dfio.config import load_backtest_config
from dfio.evaluation.explain import explain, feature_group
from dfio.features.builder import FEATURES
from dfio.forecasting.lgbm import LightGBMForecaster

BT = load_backtest_config()


def test_every_feature_has_a_group():
    groups = {f: feature_group(f) for f in FEATURES}
    assert groups["snap_cat"] == "events and SNAP" and groups["max_91"] == "sales level"
    assert groups["price_target_change"] == "future price [H]" and groups["price_now"] == "price known at the origin"
    assert groups["zero_run_open"] == "zeros and restart" and groups["weekday_mean_8w"] == "season and weekday"


def test_explain_is_deterministic_and_normalised(tmp_path):
    model = LightGBMForecaster(config=small_config(tmp_path), segment_config=SEG)
    args = (model, small_panel(), (ANCHOR, ANCHOR + 28), SEG, BT)
    t = explain(*args, sample_rows=100)
    assert t.equals(explain(*args, sample_rows=100))
    assert set(t["bucket"]) == {"1-14", "15-28"} and len(t) == 2 * len(model.features)
    for _, g in t.groupby("bucket"):
        assert np.isclose(g["gain_share"].sum(), 1) and np.isclose(g["shap_share"].sum(), 1)
        assert (g["n_rows"] == 100).all() and (g["n_dormant_rows"] > 0).all()
    assert t.loc[t["feature"] == "item", "direction"].isna().all()


def test_shap_values_add_up_to_the_log_forecast(tmp_path):
    from dfio.evaluation.data import future_at, history_at
    from dfio.features.builder import FeatureSource, Lookahead
    from dfio.forecasting.lgbm import history_digests

    model = LightGBMForecaster(config=dataclasses.replace(small_config(tmp_path)), segment_config=SEG)
    data = small_panel()
    sl = history_at(data, ANCHOR, "base", SEG)
    dig = history_digests(sl.history, [ANCHOR])
    model.ensure_models(sl.history, [ANCHOR], [0], dig)
    m = model.load_model(dig[ANCHOR], 0)
    x = FeatureSource(sl.history).rows(ANCHOR, [1, 8], Lookahead.from_future(future_at(data, ANCHOR, 28, sl.rows), 14), m.vocab)
    x = x.reshape(-1, x.shape[2])[:, [FEATURES.index(f) for f in model.features]]
    assert np.allclose(np.exp(m.booster.predict(x, pred_contrib=True).sum(axis=1)), m.booster.predict(x))
