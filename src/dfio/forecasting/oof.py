"""State-dependent dispersion from causal out-of-fold residuals (D101, D102).

``OofForecast`` holds the mean forecast made on a past Sunday s by a model trained on data ≤ its
cutoff ≤ s. A forecast made at day t may only use residuals whose target days are ≤ t. The collector
enforces it: it refuses a forecast whose steps reach beyond t.

- Not dormant at t: the item's own residuals from Sundays on which it was not dormant; window
  dispersion pooled toward the category median by ``heads.window_dispersion`` (D64, D65, unchanged).
- Dormant at t: residuals of all dormant item-Sundays of the category, pooled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dfio.forecasting.base import ForecastSpec, LeakageError
from dfio.forecasting.heads import WindowDispersionParams, window_dispersion

DAILY_STEPS = 7  # daily dispersion uses steps 1..7, so every past day is used once


@dataclass(frozen=True)
class OofForecast:
    origin: int  # s, 1-based day
    cutoff: int  # last training day of the model
    first_step: int  # steps first_step .. first_step + mean.shape[1] - 1
    rows: np.ndarray  # row indices into the history of the forecast being made
    mean: np.ndarray  # (len(rows), steps)
    dormant: np.ndarray  # (len(rows),) causal state at s

    @property
    def last_step(self) -> int:
        return self.first_step + self.mean.shape[1] - 1


@dataclass
class _Sums:
    num: np.ndarray
    den: np.ndarray
    count: np.ndarray

    @classmethod
    def zeros(cls, n: int) -> _Sums:
        return cls(np.zeros(n), np.zeros(n), np.zeros(n))


def check_causal(f: OofForecast, t: int) -> None:
    if f.cutoff > f.origin:
        raise LeakageError(f"out-of-fold model of d_{f.cutoff} was trained after its forecast day d_{f.origin}")
    if f.origin + f.last_step > t:
        raise LeakageError(f"residuals of d_{f.origin} reach d_{f.origin + f.last_step}, after the origin d_{t}")


def residual_sums(
    oof: list[OofForecast], sales: np.ndarray, valid: np.ndarray, t: int, start: int, end: int, windowed: bool
) -> tuple[_Sums, _Sums]:
    """Per-row Σ(Y−F)², ΣF and residual counts over steps start+1..end: (not dormant, dormant).

    ``windowed``: Y and F are sums over the block (one residual per item and Sunday); otherwise daily.
    Masked and closed days count as zero in both, as in the backtest.
    """
    n = len(sales)
    out = (_Sums.zeros(n), _Sums.zeros(n))
    for f in oof:
        check_causal(f, t)
        if start + 1 < f.first_step or end > f.last_step:
            continue
        cols = np.arange(f.origin + start, f.origin + end)
        ok = valid[np.ix_(f.rows, cols)]
        y = np.where(ok, sales[np.ix_(f.rows, cols)], 0.0)
        m = np.where(ok, f.mean[:, start + 1 - f.first_step : end + 1 - f.first_step], 0.0).astype(np.float64)
        used = ok.any(axis=1).astype(np.float64) if windowed else ok.sum(axis=1).astype(np.float64)
        if windowed:
            y, m = y.sum(axis=1, keepdims=True), m.sum(axis=1, keepdims=True)
        se, fc = ((y - m) ** 2).sum(axis=1), m.sum(axis=1)
        for state, sums in enumerate(out):
            k = f.dormant == bool(state)
            sums.num[f.rows[k]] += se[k]
            sums.den[f.rows[k]] += fc[k]
            sums.count[f.rows[k]] += used[k]
    return out


def _pool(sums: _Sums, cats: np.ndarray) -> np.ndarray:
    """(n,) Σnum / Σden per category (NaN without evidence)."""
    out = np.full(len(cats), np.nan)
    for c in np.unique(cats):
        k = cats == c
        den = sums.den[k].sum()
        if den > 0:
            out[k] = sums.num[k].sum() / den
    return out


def state_dispersions(
    oof: list[OofForecast],
    sales: np.ndarray,
    valid: np.ndarray,
    cat_ids: np.ndarray,
    dormant: np.ndarray,
    t: int,
    spec: ForecastSpec,
    clip: tuple[float, float],
    params: WindowDispersionParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Daily (n,) and window (n, W) dispersions for a forecast made at day t."""
    cats = np.asarray(cat_ids).astype(str)
    awake, asleep = residual_sums(oof, sales, valid, t, 0, DAILY_STEPS, windowed=False)
    pooled = np.nan_to_num(_pool(awake, cats), nan=clip[0])
    with np.errstate(invalid="ignore", divide="ignore"):
        own = np.where(awake.den > 0, awake.num / awake.den, pooled)
    d_awake = np.clip(own, *clip)
    d_asleep = np.clip(np.where(np.isfinite(p := _pool(asleep, cats)), p, d_awake), *clip)
    d = np.where(dormant, d_asleep, d_awake)
    window = np.empty((len(cats), len(spec.blocks)))
    for i, b in enumerate(spec.blocks):
        awake, asleep = _block_sums(oof, sales, valid, t, b.start, b.end)
        length = b.end - b.start
        w_awake = window_dispersion(d_awake, cats, awake.num, awake.den, awake.count * 7, length, params)
        p = _pool(asleep, cats)
        w_asleep = np.where(np.isfinite(p), np.clip(p, d_asleep, params.max_ratio * d_asleep), w_awake)
        window[:, i] = np.where(dormant, w_asleep, w_awake)
    return d, window


def _block_sums(oof, sales, valid, t, start, end) -> tuple[_Sums, _Sums]:
    return residual_sums(block_forecasts(oof, start, end), sales, valid, t, start, end, windowed=True)


def block_forecasts(oof: list[OofForecast], start: int, end: int) -> list[OofForecast]:
    """Forecasts covering a block; one that spans both step buckets joins the two forecasts of a Sunday."""
    first = {f.origin: f for f in oof if f.first_step == 1}
    if end <= 14:
        return list(first.values())
    second = {f.origin: f for f in oof if f.first_step > 1}
    if start + 1 >= 15:
        return list(second.values())
    return [
        OofForecast(s, max(first[s].cutoff, g.cutoff), 1, g.rows, np.concatenate([first[s].mean, g.mean], axis=1), g.dormant)
        for s, g in second.items()
        if s in first
    ]
