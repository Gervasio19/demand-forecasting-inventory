"""Causal ABC labels and the re-check of earlier criteria (Phase 8, step 0)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from lgbm_helpers import small_panel
from stress_helpers import configs, scramble_after

from dfio.analysis.segments import abc_classes
from dfio.config import load_segment_config
from dfio.evaluation.data import BacktestData
from dfio.evaluation.label_check import LabelCheckError, _assert_saved, _with_labels, causal_abc, old_head_checks

WEEKS = 60


def small(revenue_per_day=(80, 15, 4, 1)):
    n, t = len(revenue_per_day), 7 * WEEKS
    dates = pd.date_range("2011-01-29", periods=t)
    sales = np.tile(np.array(revenue_per_day, np.int32)[:, None], (1, t))
    ones = np.ones((n, t))
    return BacktestData(pd.Index([f"i{k}" for k in range(n)]), np.array(["FOODS"] * n), dates, sales, ones.astype(bool), ones.astype(np.float32),
                        np.zeros(t, bool), {})  # fmt: skip


def test_hand_computed_classes():
    # cumulative share before each item: 0, 0.80, 0.95, 0.99 with cuts at 0.80 and 0.95
    assert causal_abc(small(), 7 * WEEKS, load_segment_config()).tolist() == ["A", "B", "C", "C"]


def test_labels_ignore_everything_after_the_day():
    data, day = small(), 7 * 55
    want = causal_abc(data, day, load_segment_config())
    changed = data.replace_sales(scramble_after(data.sales, day))
    assert (causal_abc(changed, day, load_segment_config()) == want).all()
    assert (causal_abc(changed, 7 * WEEKS, load_segment_config()) != want).any()


def test_only_full_weeks_count_and_unpriced_days_are_skipped():
    data, cfg = small(), load_segment_config()
    sales = data.sales.copy()
    sales[3, 7 * 55 : 7 * 55 + 3] = 10**6  # an incomplete week at the end
    assert (causal_abc(data.replace_sales(sales), 7 * 55 + 3, cfg) == causal_abc(data, 7 * 55, cfg)).all()
    price = data.price.copy()
    price[0] = np.nan
    assert causal_abc(dataclasses.replace(data, price=price), 7 * WEEKS, cfg)[0] == "C"


def test_day_must_leave_enough_history():
    for day in (7 * 52 - 1, 7 * WEEKS + 1):
        with pytest.raises(ValueError):
            causal_abc(small(), day, load_segment_config())


def test_agrees_with_the_phase_2_rule():
    data = small((5, 9, 40, 3))
    want = abc_classes(pd.Series([5.0, 9, 40, 3], index=data.items), load_segment_config().abc_cuts).astype(str)
    assert causal_abc(data, 7 * WEEKS, load_segment_config()).tolist() == want.tolist()


def test_a_value_that_differs_from_the_registered_one_stops_the_check():
    now = pd.DataFrame({"k": ["a", "b"], "v": [0.1, 0.2]})
    _assert_saved(now, now.copy(), ["k"], ["v"], "x")
    for saved in (now.assign(v=[0.1, 0.3]), now.iloc[:1]):  # changed, missing
        with pytest.raises(LabelCheckError):
            _assert_saved(now, saved, ["k"], ["v"], "x")


def test_relabelling_moves_only_the_class_cells(tmp_path):
    data, seg = small_panel(), load_segment_config()
    bt = dataclasses.replace(configs(tmp_path)[0], holdout_start=data.n_days + 1)
    ids = data.items.astype(str)
    old = pd.DataFrame({"item_id": ids, "abc_class": np.resize(["A", "B", "C"], len(ids))})
    new = _with_labels(old, np.resize(["C", "A", "B"], len(ids)), data.items)
    t = old_head_checks(data, old, new, bt, seg, models=("ses_indep",))
    assert len(t) == 3 * 2 * 4  # windows x levels x (all + ABC)
    everyone = t[t["abc_class"] == "all"]
    assert (everyone["old_value"] == everyone["new_value"]).all()
    # the labels are only permuted, so the same cells come back under other names
    wide = t[t["abc_class"] != "all"].pivot(index="check", columns="abc_class", values=["old_value", "new_value"])
    for before, after in zip("ABC", "CAB"):
        np.testing.assert_allclose(wide["old_value"][before], wide["new_value"][after])
