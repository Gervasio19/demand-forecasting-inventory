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


def test_window_head_defaults_and_exceptions():
    assert CFG.window_head == "nb1_window"
    assert build_model("ses", CFG).window_head == "nb1_window"
    assert build_model("ma28_dow", CFG).window_head == "nb1_window"
    for name in ("snaive7", "tsb_poisson", "ets_ana"):  # no level path / Poisson diagnostic / optional
        assert build_model(name, CFG).window_head == "nb1"
    p = build_model("tsb", CFG).window_params
    assert (p.pseudo_days, p.min_eff, p.shrink_k) == (364, 8.0, 10.0)  # pre-registered (D64, D65)


def test_comparison_variants_inherit_base_params_with_the_old_head():
    old, new = build_model("ses_indep", CFG), build_model("ses", CFG)
    assert old.window_head == "nb1" and old.alpha_grid == new.alpha_grid and old.fit_days == new.fit_days
    assert build_model("ma28_dow_indep", CFG).profile_days == 364
    assert build_model("tsb_indep", CFG).alpha_b == 0.1


def test_ets_is_optional_and_model_groups_resolve():
    from dfio.evaluation.pipeline import resolve_models

    assert "ets_ana" not in CFG.default_models and CFG.optional_models == ("ets_ana",)
    names = resolve_models(CFG, None, sensitivity=False, optional=True, comparison=True)
    assert names[: len(CFG.default_models)] == list(CFG.default_models)
    assert {"ets_ana", "ses_indep", "ma28_dow_indep", "tsb_indep"} <= set(names)
    assert "tsb_a005" not in names
    for name in list(CFG.optional_models) + list(CFG.comparison_models):
        assert build_model(name, CFG).name == name
