"""SBC / ADI / CV² against hand-calculated examples and edge cases."""

import numpy as np
import pandas as pd
import pytest
from helpers import make_long

from dfio.analysis.closures import detect_closure_days
from dfio.analysis.intermittency import (
    classify_sbc,
    first_sale_dates,
    first_sale_index,
    sbc_daily,
    sbc_stats,
    sbc_weekly,
    weekly_matrix,
)
from dfio.analysis.panel import to_panel
from dfio.config import load_segment_config

CFG = load_segment_config()
HAND = np.array([0, 0, 5, 0, 0, 0, 2, 0, 3, 0])


def stats_from_first_sale(x, ddof=0):
    fs = first_sale_index(x)[0]
    window = np.arange(len(x)) >= fs
    return {k: v[0] for k, v in sbc_stats(x, window, ddof).items()}


def test_hand_example_from_first_sale():
    st = stats_from_first_sale(HAND)
    # window [5,0,0,0,2,0,3,0]: 8 periods, 3 non-zero; sizes 5,2,3: mean 10/3, var 14/9
    assert st["window"] == 8 and st["n_nonzero"] == 3
    assert st["adi"] == pytest.approx(8 / 3)
    assert st["cv2"] == pytest.approx((14 / 9) / (10 / 3) ** 2)  # = 0.14
    assert st["cv2"] == pytest.approx(0.14)


def test_window_from_start_inflates_adi():
    st = sbc_stats(HAND, np.ones(10, bool))
    assert st["adi"][0] == pytest.approx(10 / 3)


def test_ddof_changes_cv2():
    assert stats_from_first_sale(HAND, ddof=1)["cv2"] == pytest.approx((14 / 6) / (10 / 3) ** 2)


def test_all_zeros():
    x = np.zeros(70, int)
    assert first_sale_index(x)[0] == -1
    st = sbc_stats(x, np.zeros(70, bool))
    assert st["window"][0] == 0 and np.isnan(st["adi"][0]) and np.isnan(st["cv2"][0])
    cls = classify_sbc(st["adi"], st["cv2"], st["n_nonzero"], st["window"], 1.32, 0.49, 10, 56)
    assert cls[0] == "insufficient"


def test_single_sale_has_undefined_cv2():
    x = np.zeros(70, int)
    x[5] = 4
    st = stats_from_first_sale(x)
    assert st["n_nonzero"] == 1 and st["adi"] == 65 and np.isnan(st["cv2"])


def test_constant_demand_is_smooth():
    x = np.full(60, 2)
    st = stats_from_first_sale(x)
    assert st["adi"] == 1 and st["cv2"] == 0
    cls = classify_sbc([st["adi"]], [st["cv2"]], [st["n_nonzero"]], [st["window"]], 1.32, 0.49, 10, 56)
    assert cls[0] == "smooth"


@pytest.mark.parametrize(
    ("adi", "cv2", "expected"),
    [
        (1.0, 0.0, "smooth"),
        (1.3199, 0.4899, "smooth"),
        (1.3199, 0.49, "erratic"),
        (1.32, 0.4899, "intermittent"),
        (1.32, 0.49, "lumpy"),
        (5.0, 3.0, "lumpy"),
    ],
)
def test_cutoffs_belong_to_the_high_side(adi, cv2, expected):
    assert classify_sbc([adi], [cv2], [100], [500], 1.32, 0.49, 10, 56)[0] == expected


def test_insufficient_rules():
    assert classify_sbc([1.0], [0.1], [9], [500], 1.32, 0.49, 10, 56)[0] == "insufficient"
    assert classify_sbc([1.0], [0.1], [50], [55], 1.32, 0.49, 10, 56)[0] == "insufficient"
    assert classify_sbc([1.0], [0.1], [10], [56], 1.32, 0.49, 10, 56)[0] == "smooth"


# --------------------------------------------------------------------------- on a panel


def make_panel_and_closures():
    n = 120
    steady = [3] * n
    steady[50] = 0  # a closure day
    slow = [1 if i % 3 == 0 else 0 for i in range(n)]
    slow[50] = 0
    late = [0] * 10 + [2] * (n - 10)  # first sale on day index 10 (a Tuesday)
    late[50] = 0
    long = make_long({"FOODS_1_001": steady, "HOBBIES_1_001": slow, "HOUSEHOLD_1_001": late}, launch_day={"HOUSEHOLD_1_001": 7})
    return to_panel(long), detect_closure_days(long, 0.05)


def test_closure_detected_and_excluded_from_window():
    panel, closures = make_panel_and_closures()
    assert list(closures["date"]) == [pd.Timestamp("2011-01-29") + pd.Timedelta(days=50)]
    closed = panel.dates.isin(closures["date"])
    daily = sbc_daily(panel, closed, CFG)
    assert daily.loc["FOODS_1_001", "adi"] == 1.0  # the closure zero is not a demand zero
    assert daily.loc["FOODS_1_001", "window_days"] == 119
    assert daily.loc["FOODS_1_001", "demand_class"] == "smooth"
    assert daily.loc["HOBBIES_1_001", "demand_class"] == "intermittent"
    assert daily.loc["HOUSEHOLD_1_001", "window_days"] == 110 - 1


def test_first_sale_dates():
    panel, _ = make_panel_and_closures()
    fs = first_sale_dates(panel)
    assert fs["HOUSEHOLD_1_001"] == pd.Timestamp("2011-02-08")
    assert fs["FOODS_1_001"] == pd.Timestamp("2011-01-29")


def test_weekly_drops_partial_week_and_starts_after_first_sale():
    panel, _ = make_panel_and_closures()  # 120 days = 17 full weeks + 1 day
    weeks, weekly, eligible = weekly_matrix(panel)
    assert len(weeks) == 18 and not eligible[:, -1].any()  # partial last week never used
    row = list(panel.items).index("HOUSEHOLD_1_001")
    assert not eligible[row, :2].any() and eligible[row, 2]  # first sale mid-week 2 -> start week 3
    row = list(panel.items).index("FOODS_1_001")
    assert eligible[row, 0]  # first sale on the week's Saturday -> week 1 counts
    assert weekly[row, 0] == 21

    wk = sbc_weekly(panel, CFG)
    assert wk.loc["FOODS_1_001", "window_weeks"] == 17
    assert wk.loc["HOUSEHOLD_1_001", "window_weeks"] == 15


def test_weekly_exclusion_drops_whole_weeks():
    panel, _ = make_panel_and_closures()
    exclude = np.zeros(panel.shape, bool)
    exclude[:, 8] = True  # one day in week 2
    wk = sbc_weekly(panel, CFG, exclude=exclude)
    assert wk.loc["FOODS_1_001", "window_weeks"] == 16


def test_to_panel_rejects_non_rectangular():
    long = make_long({"FOODS_1_001": [1] * 10, "FOODS_1_002": [1] * 10})
    with pytest.raises(ValueError, match="rectangular"):
        to_panel(long.drop(index=3))
