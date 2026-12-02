"""Segment table, ABC and the item_segments schema."""

import numpy as np
import pandas as pd
import pytest
from helpers import make_long

from dfio.analysis.closures import detect_closure_days
from dfio.analysis.panel import to_panel
from dfio.analysis.segments import abc_classes, build_item_segments, item_segments_schema, last_full_weeks_mask
from dfio.analysis.stockouts import flag_runs, zero_runs
from dfio.config import load_segment_config
from dfio.data.validate import DataContractError, validate_frame

CFG = load_segment_config()
CATS = ("FOODS", "HOBBIES", "HOUSEHOLD")


def test_abc_hand_example():
    rev = pd.Series({"a": 50.0, "b": 30.0, "c": 10.0, "d": 6.0, "e": 4.0, "f": 0.0})
    # cumulative share before each item: a 0, b .50, c .80, d .90, e .96, f 1.0
    assert abc_classes(rev, (0.80, 0.95)).astype(str).to_dict() == {
        "a": "A", "b": "A", "c": "B", "d": "B", "e": "C", "f": "C",
    }  # fmt: skip


def test_abc_ties_are_deterministic():
    # a and z tie at 10; before-shares: m 0, a .75, z .85, q .95 -> a wins the tie by id
    rev = pd.Series({"z": 10.0, "q": 5.0, "a": 10.0, "m": 75.0})
    assert abc_classes(rev, (0.80, 0.95)).astype(str).to_dict() == {"z": "B", "q": "C", "a": "A", "m": "A"}


@pytest.fixture
def segments():
    n = 420  # 60 weeks
    rng = np.random.default_rng(1)
    series = {
        "FOODS_1_001": list(rng.poisson(8, n)),
        "FOODS_1_002": [3] * n,
        "HOBBIES_1_001": [1 if i % 4 == 0 else 0 for i in range(n)],
        "HOUSEHOLD_1_001": [0] * 30 + list(rng.poisson(0.5, n - 30)),
    }
    for s in series.values():
        s[100] = 0  # closure
    series["FOODS_1_002"][200:205] = [0] * 5  # stockout
    long = make_long(series, launch_day={"HOUSEHOLD_1_001": 21})
    panel = to_panel(long)
    closed = panel.dates.isin(detect_closure_days(long, CFG.closure_max_ratio)["date"])
    flagged = flag_runs(zero_runs(panel, closed, CFG), CFG.stockout_alpha, CFG.max_stockout_days)
    return build_item_segments(long, panel, closed, flagged, CFG), panel


def test_segments_valid_and_consistent(segments):
    seg, _ = segments
    validate_frame(seg, item_segments_schema(CATS), "item_segments")
    assert len(seg) == 4 and seg["item_id"].is_unique
    assert seg["revenue_share"].sum() == pytest.approx(1.0)
    shares = seg["demand_class"].value_counts(normalize=True)
    assert shares.sum() == pytest.approx(1.0)
    row = seg.set_index("item_id").loc["FOODS_1_002"]
    # 420 days - 1 closure = 419 open days, 5 of them zero (the stockout) -> 414 non-zero
    assert row["demand_class"] == "smooth" and row["adi"] == pytest.approx(419 / 414, rel=1e-6)
    assert row["n_suspected_stockout_days"] == 5 and row["n_stockout_runs"] == 1
    hh = seg.set_index("item_id").loc["HOUSEHOLD_1_001"]
    assert hh["first_price_date"] == pd.Timestamp("2011-02-19")
    assert hh["days_price_to_first_sale"] >= 9  # first sale on/after day 30
    # zero_share window (active, open days) differs from the ADI window (from first sale)
    assert hh["zero_share"] != pytest.approx(1 - 1 / hh["adi"])


def test_abc_uses_last_52_full_weeks(segments):
    _, panel = segments
    mask = last_full_weeks_mask(panel, 52)
    assert mask.sum() == 52 * 7 and mask[-1] and not mask[0]


def test_schema_rejects_violations(segments):
    seg, _ = segments
    schema = item_segments_schema(CATS)
    bad = seg.copy()
    bad.loc[0, "adi"] = 0.5
    with pytest.raises(DataContractError, match="adi"):
        validate_frame(bad, schema, "item_segments")
    dup = pd.concat([seg, seg.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataContractError, match="item_id"):
        validate_frame(dup, schema, "item_segments")
    bad = seg.copy()
    bad["demand_class"] = bad["demand_class"].cat.add_categories("weird")
    bad.loc[0, "demand_class"] = "weird"
    with pytest.raises(DataContractError, match="demand_class"):
        validate_frame(bad, schema, "item_segments")
    bad = seg.copy()
    bad.loc[0, "revenue_share"] = 0.0
    with pytest.raises(DataContractError, match="sum to 1"):
        validate_frame(bad, schema, "item_segments")
