"""Suspected-stockout heuristic on constructed series."""

import numpy as np
import pandas as pd
from helpers import make_long

from dfio.analysis.closures import detect_closure_days
from dfio.analysis.panel import to_panel
from dfio.analysis.stockouts import (
    STOCKOUT_RUN_COLUMNS,
    alpha_sensitivity,
    flag_runs,
    run_day_mask,
    stockout_day_rates,
    zero_runs,
)
from dfio.config import load_segment_config

CFG = load_segment_config()
N = 300
START = pd.Timestamp("2011-01-29")


def day(i):
    return START + pd.Timedelta(days=i)


def build():
    rng = np.random.default_rng(0)
    steady = list(rng.poisson(5, N).clip(1))  # never zero by itself
    steady[150:155] = [0] * 5  # true stockout: 5 days
    steady[200:260] = [0] * 60  # long gap: dormant
    slow = [1 if i % 10 == 0 else 0 for i in range(N)]  # p0 ~ 0.9, runs of 9 zeros
    slow[100:121] = [0] * 21  # a 20+-day gap: still plausible for a slow mover
    early = [0] * 5 + [4] * (N - 5)
    early[12:15] = [0, 0, 0]  # 7 days after first sale: too little history to test
    tail = [3] * N
    tail[-10:] = [0] * 10  # open-ended run at the end of the data
    closure = [6] * N
    closure[120:126] = [0] * 6  # run spanning the store closure on day 123
    series = {
        "FOODS_1_001": steady,
        "HOBBIES_1_001": slow,
        "HOUSEHOLD_1_001": early,
        "HOUSEHOLD_1_002": tail,
        "FOODS_1_002": closure,
    }
    for s in series.values():
        s[123] = 0  # store closed for everyone
    long = make_long(series)
    panel = to_panel(long)
    closures = detect_closure_days(long, CFG.closure_max_ratio)
    closed = panel.dates.isin(closures["date"])
    return panel, closed, zero_runs(panel, closed, CFG)


def flagged():
    panel, closed, runs = build()
    return panel, closed, runs, flag_runs(runs, CFG.stockout_alpha, CFG.max_stockout_days)


def test_true_stockout_flagged():
    _, _, _, f = flagged()
    r = f[f["item_id"] == "FOODS_1_001"]
    so = r[r["run_type"] == "stockout"].iloc[0]
    assert (so["start_date"], so["end_date"], so["length_days"]) == (day(150), day(154), 5)
    assert so["log10_p"] < np.log10(CFG.stockout_alpha)


def test_long_gap_is_dormant_not_stockout():
    _, _, _, f = flagged()
    r = f[(f["item_id"] == "FOODS_1_001") & (f["run_type"] == "dormant")]
    assert len(r) == 1 and r.iloc[0]["length_days"] == 60


def test_slow_item_not_over_flagged():
    _, _, runs, f = flagged()
    assert (runs["item_id"] == "HOBBIES_1_001").sum() > 20  # many runs were tested...
    assert not (f["item_id"] == "HOBBIES_1_001").any()  # ...none flagged, not even the 21-day gap


def test_short_history_not_tested():
    _, _, runs, _ = flagged()
    r = runs[(runs["item_id"] == "HOUSEHOLD_1_001") & (runs["start_date"] == day(12))].iloc[0]
    assert r["history_days"] == 7 and np.isnan(r["log10_p"])


def test_zeros_before_first_sale_are_not_runs():
    _, _, runs, _ = flagged()
    assert not ((runs["item_id"] == "HOUSEHOLD_1_001") & (runs["start_date"] < day(5))).any()


def test_open_ended_run():
    _, _, _, f = flagged()
    r = f[f["item_id"] == "HOUSEHOLD_1_002"].iloc[0]
    assert r["is_open_ended"] and r["end_date"] == day(N - 1) and r["length_days"] == 10


def test_closure_neither_breaks_nor_lengthens_a_run():
    _, _, runs, f = flagged()
    r = runs[runs["item_id"] == "FOODS_1_002"]
    assert len(r) == 1  # one run 120..125: the closure on day 123 does not split it
    spanning = r[r["start_date"] == day(120)].iloc[0]
    assert spanning["end_date"] == day(125) and spanning["length_days"] == 5
    # a lone closure day is never a run on its own
    assert not ((runs["start_date"] == day(123)) & (runs["length_days"] == 1)).any()


def test_output_columns_and_day_mask():
    panel, closed, _, f = flagged()
    assert list(f.columns) == STOCKOUT_RUN_COLUMNS
    mask = run_day_mask(panel, closed, f, "stockout")
    row = list(panel.items).index("FOODS_1_002")
    assert mask[row, 120:126].sum() == 5 and not mask[row, 123]  # closure day not counted


def test_rates_and_sensitivity():
    panel, closed, runs, f = flagged()
    cats = pd.Series({i: i.split("_")[0] for i in panel.items})
    rates = stockout_day_rates(panel, closed, f, cats)
    assert rates.loc["ALL", "stockout_days"] == f.loc[f["run_type"] == "stockout", "length_days"].sum()
    assert 0 < rates.loc["ALL", "stockout_day_rate"] < 1
    sens = alpha_sensitivity(panel, closed, runs, (1e-3, 1e-4, 1e-5), CFG.max_stockout_days)
    assert sens["flagged_runs"].is_monotonic_decreasing  # stricter alpha, fewer flags
