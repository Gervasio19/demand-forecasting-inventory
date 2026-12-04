"""ETS(A,N,A) baseline: contract, imputation, fallbacks, n_jobs invariance."""

import os

import numpy as np
import pandas as pd

from dfio.config import WindowSpec
from dfio.forecasting.base import ForecastSpec, FutureCalendar, History, validate_forecast
from dfio.forecasting.ets import THREAD_ENV_VARS, HoltWintersETS, impute_masked, single_threaded_env

SPEC = ForecastSpec.build(14, (0.5, 0.9, 0.99), [WindowSpec("7d", 7), WindowSpec("14d", 14)])


def _panel(n=16, t=200, seed=0):
    rng = np.random.default_rng(seed)
    days = np.arange(t)
    weekly = 1 + 0.4 * np.sin(2 * np.pi * days / 7)
    s = rng.poisson(rng.uniform(0.3, 6, (n, 1)) * weekly).astype(float)
    s[:, 0] = 1
    s[1] = 0
    s[1, 0] = 1  # sells once then nothing: all-zero fit window after the first day
    valid = np.ones_like(s, bool)
    valid[:, 100] = False  # a closure day inside the window
    valid[2, :185] = False  # launched 15 days before the origin: too short for HW
    h = History.build([f"I{i}" for i in range(n)], ["FOODS"] * n, pd.date_range("2015-01-05", periods=t), s, valid)
    fut = FutureCalendar(pd.date_range(h.origin + pd.Timedelta(days=1), periods=14), np.zeros(14, bool))
    return h, fut


def test_impute_masked_uses_value_seven_days_earlier():
    y = np.arange(10, dtype=float)
    v = np.ones(10, bool)
    v[[2, 8]] = False
    out = impute_masked(y, v)
    assert out[8] == 1.0 and out[2] == 1.0  # j >= 7 -> y[j-7]; j < 7 -> latest valid


def test_ets_contract_and_fallbacks():
    h, fut = _panel()
    m = HoltWintersETS(fit_days=180, n_jobs=1)
    fc = m.fit_predict(h, fut, SPEC)
    validate_forecast(fc, 16, fut, SPEC, "ets")
    assert m.last_fallbacks == 1  # item 2: too short
    assert fc.mean[1].sum() == 0.0  # item 1: nothing sold in the window


def test_n_jobs_does_not_change_results():
    h, fut = _panel()
    a = HoltWintersETS(fit_days=180, n_jobs=1).fit_predict(h, fut, SPEC)
    b = HoltWintersETS(fit_days=180, n_jobs=8).fit_predict(h, fut, SPEC)
    for attr in ("mean", "q", "window_mean", "window_q"):
        np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))


def test_single_threaded_env_restores_environment():
    before = {k: os.environ.get(k) for k in THREAD_ENV_VARS}
    with single_threaded_env():
        assert all(os.environ[k] == "1" for k in THREAD_ENV_VARS)
    assert {k: os.environ.get(k) for k in THREAD_ENV_VARS} == before
