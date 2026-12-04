"""Forecast accuracy metrics (pure numpy, no pandas).

Conventions (D53):
- ``y`` = actuals, ``f`` = point forecast (the mean), ``q`` = a quantile forecast.
- Ratios whose denominator is zero are **NaN** (undefined), never 0 or inf; callers count them.
- WAPE and bias are *aggregate* ratios over all cells passed in (sum / sum), not means of per-cell
  ratios, so all-zero cells are harmless as long as some actual is positive.
- wQL uses the factor 2 convention (GluonTS): wQL at tau = 0.5 equals the WAPE of the median.
- Coverage is reported as a pair of bounds because demand is discrete: a calibrated forecaster
  satisfies P(y < q_tau) <= tau <= P(y <= q_tau).
- RMSSE / MASE scale every item by the in-sample one-step naive error of its fit-valid history
  (from first sale to origin, masked days skipped). The scale is NaN with fewer than two valid
  days or when it is 0 (constant history); such items are excluded from RMSSE / MASE only.
"""

from __future__ import annotations

import numpy as np


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def wape(y: np.ndarray, f: np.ndarray) -> float:
    """Σ|y − f| / Σy (NaN when Σy = 0)."""
    y, f = np.asarray(y, np.float64), np.asarray(f, np.float64)
    return _ratio(np.abs(y - f).sum(), y.sum())


def bias(y: np.ndarray, f: np.ndarray) -> float:
    """Σ(f − y) / Σy: positive = over-forecast (NaN when Σy = 0)."""
    y, f = np.asarray(y, np.float64), np.asarray(f, np.float64)
    return _ratio((f - y).sum(), y.sum())


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    """Element-wise pinball (quantile) loss: tau·(y − q) if y ≥ q else (1 − tau)·(q − y)."""
    diff = np.asarray(y, np.float64) - np.asarray(q, np.float64)
    return np.where(diff >= 0, tau * diff, (tau - 1.0) * diff)


def wql(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    """Weighted quantile loss 2·Σ pinball / Σy (NaN when Σy = 0)."""
    y = np.asarray(y, np.float64)
    return _ratio(2.0 * pinball(y, q, tau).sum(), y.sum())


def coverage_bounds(y: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    """(P(y < q), P(y ≤ q)); NaN for empty input."""
    y, q = np.asarray(y, np.float64), np.asarray(q, np.float64)
    if y.size == 0:
        return float("nan"), float("nan")
    return float((y < q).mean()), float((y <= q).mean())


def naive_scales(sales: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-item squared and absolute one-step naive errors over fit-valid days.

    Differences are taken between consecutive *valid* days of each row (masked days are
    skipped, not treated as zeros). Returns ``(mean squared diff, mean absolute diff)``;
    NaN where a row has fewer than two valid days or the scale is 0.
    """
    sales = np.asarray(sales, np.float64)
    valid = np.asarray(valid, bool)
    n, t = sales.shape
    idx = np.where(valid, np.arange(t)[None, :], -1)
    last = np.maximum.accumulate(idx, axis=1)  # index of the latest valid day up to t
    prev = np.empty_like(last)
    prev[:, 0] = -1
    prev[:, 1:] = last[:, :-1]  # latest valid day strictly before t
    has_pair = valid & (prev >= 0)
    prev_val = np.take_along_axis(sales, np.maximum(prev, 0), axis=1)
    diff = np.where(has_pair, sales - prev_val, 0.0)
    n_pairs = has_pair.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sq = (diff**2).sum(axis=1) / n_pairs
        ab = np.abs(diff).sum(axis=1) / n_pairs
    bad = n_pairs == 0
    sq[bad | (sq == 0)] = np.nan
    ab[bad | (ab == 0)] = np.nan
    return sq, ab


def rmsse(y: np.ndarray, f: np.ndarray, mask: np.ndarray, scale_sq: np.ndarray) -> np.ndarray:
    """Per-row sqrt(mean over masked-in cells of (y − f)² / scale²); NaN if no cell or no scale."""
    e2 = (np.asarray(y, np.float64) - np.asarray(f, np.float64)) ** 2
    mask = np.asarray(mask, bool)
    cnt = mask.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mse = np.where(mask, e2, 0.0).sum(axis=1) / cnt
        return np.sqrt(mse / scale_sq)


def mase(y: np.ndarray, f: np.ndarray, mask: np.ndarray, scale_abs: np.ndarray) -> np.ndarray:
    """Per-row mean over masked-in cells of |y − f| / scale; NaN if no cell or no scale."""
    e = np.abs(np.asarray(y, np.float64) - np.asarray(f, np.float64))
    mask = np.asarray(mask, bool)
    cnt = mask.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mask, e, 0.0).sum(axis=1) / cnt / scale_abs


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Σ w·v / Σ w over entries where v is defined (NaN if no weight remains)."""
    values, weights = np.asarray(values, np.float64), np.asarray(weights, np.float64)
    ok = np.isfinite(values)
    return _ratio((values[ok] * weights[ok]).sum(), weights[ok].sum())
