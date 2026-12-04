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


def model_params(name: str, cfg: BacktestConfig) -> dict:
    if name in cfg.model_params:
        return dict(cfg.model_params[name] or {})
    if name in cfg.sensitivity_models:
        return dict(cfg.sensitivity_models[name])
    return {}


def model_fit_masks(name: str, cfg: BacktestConfig) -> tuple[str, ...]:
    """Fit masks a model runs with (ETS: base only, D55)."""
    allowed = model_params(name, cfg).get("fit_masks")
    return tuple(m for m in cfg.fit_masks if allowed is None or m in allowed)


def build_model(name: str, cfg: BacktestConfig) -> Forecaster:
    params = model_params(name, cfg)
    base = params.get("model", name)
    cls = _ets_class() if base == "ets_ana" else MODEL_CLASSES.get(base)
    if cls is None:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODEL_CLASSES) + ['ets_ana']}")
    kwargs = {k: v for k, v in params.items() if k not in HARNESS_KEYS}
    kwargs.setdefault("dispersion_window", cfg.dispersion_window)
    kwargs.setdefault("dispersion_clip", cfg.dispersion_clip)
    model = cls(**kwargs)
    model.name = name
    return model
