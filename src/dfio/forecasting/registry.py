"""Model registry: name in ``configs/backtest.yaml`` -> configured forecaster instance."""

from __future__ import annotations

from dfio.config import BacktestConfig
from dfio.forecasting import baselines
from dfio.forecasting.base import Forecaster

MODEL_CLASSES = {
    "naive": baselines.Naive,
    "snaive7": baselines.SeasonalNaive,
    "ma28": baselines.MovingAverage,
    "ma28_dow": baselines.MovingAverageDow,
    "ses": baselines.SES,
    "croston": baselines.Croston,
    "sba": baselines.SBA,
    "tsb": baselines.TSB,
    "tsb_poisson": baselines.TSB,
}

# keys in a model's params that configure the harness, not the model constructor
HARNESS_KEYS = {"model", "fit_masks"}


def _ets_class():
    from dfio.forecasting.ets import HoltWintersETS

    return HoltWintersETS


def _lgbm_class():
    from dfio.forecasting.lgbm import LightGBMForecaster

    return LightGBMForecaster


LAZY_CLASSES = {"ets_ana": _ets_class, "lgbm": _lgbm_class}  # imported only when used


def model_params(name: str, cfg: BacktestConfig) -> dict:
    """Params of ``name``. A variant (sensitivity / comparison) starts from its base model's params
    (``model: <base>``) and overrides them, so e.g. ``ses_indep`` keeps the SES alpha grid."""
    if name in cfg.model_params:
        return dict(cfg.model_params[name] or {})
    for group in (cfg.sensitivity_models, cfg.comparison_models):
        if name in group:
            variant = dict(group[name])
            base = variant.get("model", name)
            return {**dict(cfg.model_params.get(base) or {}), **variant}
    return {}


def model_fit_masks(name: str, cfg: BacktestConfig) -> tuple[str, ...]:
    """Fit masks a model runs with (ETS: base only, D55)."""
    allowed = model_params(name, cfg).get("fit_masks")
    return tuple(m for m in cfg.fit_masks if allowed is None or m in allowed)


def build_model(name: str, cfg: BacktestConfig) -> Forecaster:
    params = model_params(name, cfg)
    base = params.get("model", name)
    cls = LAZY_CLASSES[base]() if base in LAZY_CLASSES else MODEL_CLASSES.get(base)
    if cls is None:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODEL_CLASSES) + sorted(LAZY_CLASSES)}")
    kwargs = {k: v for k, v in params.items() if k not in HARNESS_KEYS}
    kwargs.setdefault("dispersion_window", cfg.dispersion_window)
    kwargs.setdefault("dispersion_clip", cfg.dispersion_clip)
    kwargs.setdefault("window_head", cfg.window_head)
    kwargs.setdefault("window_params", cfg.window_params)
    model = cls(**kwargs)
    model.name = name
    return model
