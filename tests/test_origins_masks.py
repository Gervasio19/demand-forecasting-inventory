"""Origin schedule and fit / evaluation masks."""

import numpy as np
import pandas as pd
import pytest

from dfio.config import load_backtest_config, load_segment_config
from dfio.evaluation.masks import base_fit_mask, causal_dormant, retro_day_flags
from dfio.evaluation.origins import OriginSchedule, day_to_date

FIRST = pd.Timestamp("2011-01-29")
SEG = load_segment_config()


def test_default_schedule_matches_d45():
    sched = OriginSchedule.from_config(load_backtest_config())
    assert len(sched.origins) == 13
    assert sched.origins[0] == 1549 and sched.origins[-1] == 1885
    assert list(sched.horizon_days(1885))[-1] == 1913
    dates = sched.to_dates(FIRST)
    assert dates[0] == pd.Timestamp("2015-04-26") and dates[-1] == pd.Timestamp("2016-03-27")
    assert all(d.day_name() == "Sunday" for d in dates)
    # one origin covers Dec 25 2015 (closure) in its horizon
    xmas = (pd.Timestamp("2015-12-25") - FIRST).days + 1
    assert sum(xmas in sched.horizon_days(o) for o in sched.origins) == 1


def test_schedule_rejects_holdout_overlap_and_disorder():
    with pytest.raises(ValueError, match="holdout"):
        OriginSchedule((1886,), 28, 1914)
    with pytest.raises(ValueError, match="increasing"):
        OriginSchedule((10, 5), 28, 1914)
    assert day_to_date(1, FIRST) == FIRST


def test_base_fit_mask():
    sales = np.array([[0, 0, 3, 0, 1], [0, 0, 0, 0, 0]])
    active = np.array([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]], bool)
    closed = np.array([0, 0, 0, 1, 0], bool)
    m = base_fit_mask(sales, active, closed)
    np.testing.assert_array_equal(m[0], [0, 0, 1, 0, 1])  # from first sale, closure removed
    assert not m[1].any()  # never sold -> nothing usable


def _steady_then_gap(n_days, gap_start):
    s = np.ones(n_days, np.int32) * 3
    s[gap_start:] = 0
    return s


def _ctx(sales):
    n, t = sales.shape
    items = pd.Index([f"I{i}" for i in range(n)], name="item_id")
    return items, pd.date_range(FIRST, periods=t), np.zeros(t, bool)


def test_causal_dormant_needs_more_than_28_observed_days():
    full = np.stack([_steady_then_gap(200, 150)])
    items, dates, closed = _ctx(full)
    # origin after 10 zero days: not yet dormant, nothing masked
    days, at = causal_dormant(items, dates[:160], full[:, :160], closed[:160], SEG)
    assert not days.any() and not at[0]
    # origin after 29 zero days: dormant at origin, the 29 days are masked
    days, at = causal_dormant(items, dates[:179], full[:, :179], closed[:179], SEG)
    assert at[0] and days[0].sum() == 29 and days[0, 150:].all()


def test_causal_dormant_ignores_slow_movers():
    rng = np.random.default_rng(0)
    slow = (rng.random(400) < 0.03).astype(np.int32)  # ~97 % zeros: long zero runs are normal
    slow[0] = 1
    items, dates, closed = _ctx(slow[None, :])
    days, at = causal_dormant(items, dates, slow[None, :], closed, SEG)
    assert not days.any() and not at[0]


def test_completed_dormant_run_is_masked_but_not_at_origin():
    s = _steady_then_gap(200, 100)
    s[140:] = 2  # 40-day gap, then sales resume
    items, dates, closed = _ctx(s[None, :])
    days, at = causal_dormant(items, dates, s[None, :], closed, SEG)
    assert days[0].sum() == 40 and not at[0]


def test_retro_flags_from_runs():
    items, dates, closed = _ctx(np.zeros((2, 10), np.int32))
    closed[4] = True
    runs = pd.DataFrame(
        {
            "item_id": ["I0", "I1"],
            "run_type": pd.Categorical(["dormant", "stockout"]),
            "start_date": [dates[2], dates[0]],
            "end_date": [dates[6], dates[1]],
        }
    )
    f = retro_day_flags(items, dates, closed, runs)
    np.testing.assert_array_equal(f["dormant_retro"][0], [0, 0, 1, 1, 0, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(f["stockout_retro"][1], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert not f["dormant_retro"][1].any()


def test_retro_flags_clip_runs_beyond_the_panel():
    items, dates, closed = _ctx(np.zeros((1, 10), np.int32))
    runs = pd.DataFrame(
        {
            "item_id": ["I0", "I0"],
            "run_type": pd.Categorical(["dormant", "dormant"]),
            "start_date": [dates[7], dates[-1] + pd.Timedelta(days=3)],  # second run starts after the panel
            "end_date": [dates[-1] + pd.Timedelta(days=20), dates[-1] + pd.Timedelta(days=9)],
        }
    )
    f = retro_day_flags(items, dates, closed, runs)
    np.testing.assert_array_equal(f["dormant_retro"][0], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
