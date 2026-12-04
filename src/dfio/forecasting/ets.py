"""ETS(A,N,A) baseline: statsmodels Holt-Winters, additive weekday seasonality, no trend (D55).

Per item the model is fitted on the last ``fit_days`` days from the first fit-valid day.
Holt-Winters needs a gap-free series, so masked days inside that window (closure days under the
``base`` fit mask) are imputed with the value 7 days earlier (or the latest valid value). This
is why ETS runs with the ``base`` fit mask only: dormant runs inside the history (``causal``)
cannot be imputed sensibly.

Fallbacks (counted in ``last_fallbacks``): an all-zero window forecasts 0; fewer than
``min_obs`` days or a statsmodels failure falls back to the mean of the window.

Parallelism: items are split into contiguous chunks and fitted in ``n_jobs`` *spawned* worker
processes; results are reassembled in order, so output does not depend on ``n_jobs``. BLAS /
OpenMP thread counts are pinned to 1 through the environment **before** the workers start
(a spawned worker imports NumPy before any initializer could run).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np

from dfio.forecasting.base import FutureCalendar, History
from dfio.forecasting.baselines import MeanForecaster

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

STATUS_OK, STATUS_ZERO, STATUS_FALLBACK = 0, 1, 2


@contextmanager
def single_threaded_env():
    """Temporarily set BLAS / OpenMP thread variables to 1 (inherited by spawned children)."""
    old = {k: os.environ.get(k) for k in THREAD_ENV_VARS}
    os.environ.update({k: "1" for k in THREAD_ENV_VARS})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def impute_masked(y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill masked days with the value 7 days earlier if available, else the latest valid value."""
    out = y.astype(np.float64).copy()
    last = np.nan
    for j in range(len(out)):
        if valid[j]:
            last = out[j]
            continue
        out[j] = out[j - 7] if j >= 7 else last
        if np.isnan(out[j]):
            out[j] = 0.0
    return out


def fit_one(y: np.ndarray, horizon: int, min_obs: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit one gap-free series. Returns (one-step in-sample fitted values, forecast, status)."""
    if not (y > 0).any():
        return np.zeros_like(y), np.zeros(horizon), STATUS_ZERO
    if len(y) < min_obs:
        return np.full_like(y, np.nan), np.full(horizon, y.mean()), STATUS_FALLBACK
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ExponentialSmoothing(
                y, trend=None, seasonal="add", seasonal_periods=7, initialization_method="estimated"
            ).fit()
            fitted, fc = np.asarray(res.fittedvalues), np.asarray(res.forecast(horizon))
        if not (np.isfinite(fitted).all() and np.isfinite(fc).all()):
            raise ValueError("non-finite fit")
        return fitted, fc, STATUS_OK
    except Exception:  # noqa: BLE001 - any statsmodels failure falls back, and is counted
        return np.full_like(y, np.nan), np.full(horizon, y.mean()), STATUS_FALLBACK


def fit_chunk(args) -> list[tuple[np.ndarray, np.ndarray, int]]:
    series, horizon, min_obs = args
    return [fit_one(y, horizon, min_obs) for y in series]


class HoltWintersETS(MeanForecaster):
    name = "ets_ana"

    def __init__(self, fit_days: int = 728, n_jobs: int = 1, min_obs: int = 28, **kw):
        super().__init__(**kw)
        self.fit_days = fit_days
        self.n_jobs = n_jobs
        self.min_obs = min_obs
        self.last_fallbacks = 0
        self.last_zero = 0

    def _series(self, history: History) -> tuple[list[np.ndarray], np.ndarray]:
        n, t = history.sales.shape
        valid = history.fit_mask
        first_valid = np.where(valid.any(axis=1), valid.argmax(axis=1), t)
        starts = np.maximum(first_valid, t - self.fit_days)
        series = [impute_masked(history.sales[i, s:], valid[i, s:]) for i, s in enumerate(starts)]
        return series, starts

    def _run(self, series: list[np.ndarray], horizon: int):
        if self.n_jobs <= 1 or len(series) < 2:
            return fit_chunk((series, horizon, self.min_obs))
        n_chunks = min(len(series), self.n_jobs * 4)
        bounds = np.linspace(0, len(series), n_chunks + 1).astype(int)
        tasks = [(series[a:b], horizon, self.min_obs) for a, b in zip(bounds[:-1], bounds[1:])]
        with single_threaded_env():
            with ProcessPoolExecutor(self.n_jobs, mp_context=mp.get_context("spawn")) as pool:
                chunks = list(pool.map(fit_chunk, tasks))
        return [r for chunk in chunks for r in chunk]

    def mean_paths(self, history: History, future: FutureCalendar):
        n, t = history.sales.shape
        h = len(future.dates)
        series, starts = self._series(history)
        results = self._run(series, h)
        insample = np.full((n, t), np.nan)
        mean = np.zeros((n, h))
        status = np.empty(n, int)
        for i, (fitted, fc, st) in enumerate(results):
            insample[i, starts[i] :] = fitted
            mean[i] = fc
            status[i] = st
        insample = np.where(history.fit_mask, np.clip(insample, 0.0, None), np.nan)
        self.last_fallbacks = int((status == STATUS_FALLBACK).sum())
        self.last_zero = int((status == STATUS_ZERO).sum())
        return insample, np.clip(mean, 0.0, None)
