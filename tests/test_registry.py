"""Model registry builds every configured model."""

import pytest

from dfio.config import load_backtest_config
from dfio.forecasting.registry import build_model, model_fit_masks

CFG = load_backtest_config()


def test_every_default_and_sensitivity_model_builds():
    for name in list(CFG.default_models) + list(CFG.sensitivity_models):
        m = build_model(name, CFG)
        assert m.name == name


def test_params_reach_the_model():
    assert build_model("tsb_poisson", CFG).head == "poisson"
    assert build_model("tsb_a020", CFG).alpha_b == 0.2
    assert build_model("sba", CFG).alpha == 0.1 and build_model("sba", CFG).correction


def test_ets_runs_with_base_fit_mask_only():
    assert model_fit_masks("ets_ana", CFG) == ("base",)
    assert model_fit_masks("tsb", CFG) == ("base", "causal")


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        build_model("prophet", CFG)
