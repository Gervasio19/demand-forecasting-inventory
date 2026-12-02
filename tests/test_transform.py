"""Tests for the wide-to-long transform, joins, is_active and the output schema."""

import numpy as np
import pandas as pd
import pytest
from helpers import ITEMS, LAUNCH_LATE, N_DAYS, expected_sales, price_of, week_of_day

from dfio.data.load import load_calendar, load_sales_wide, load_sell_prices
from dfio.data.transform import OUTPUT_COLS, build_sales_long
from dfio.data.validate import (
    DataContractError,
    check_active_prices,
    check_conservation,
    check_inactive_no_sales,
    check_sales_long_contract,
    sales_long_schema,
    validate_frame,
)


@pytest.fixture
def inputs(synth_cfg):
    cal = load_calendar(synth_cfg.calendar_path, synth_cfg.n_days, "CA")
    wide = load_sales_wide(synth_cfg.sales_path, "CA_1", synth_cfg.n_days)
    prices = load_sell_prices(synth_cfg.sell_prices_path, "CA_1", cal["wm_yr_wk"].unique())
    return synth_cfg, cal, wide, prices


@pytest.fixture
def long(inputs):
    cfg, cal, wide, prices = inputs
    return build_sales_long(wide, cal, prices, cfg.n_days)


def cell(long, item, d):
    row = long[(long["item_id"] == item) & (long["d"] == d)]
    assert len(row) == 1
    return row.iloc[0]


def test_row_count_and_columns(long):
    assert len(long) == len(ITEMS) * N_DAYS
    assert list(long.columns) == OUTPUT_COLS


def test_only_target_store(long):
    assert set(long["store_id"]) == {"CA_1"}
    assert list(long["store_id"].cat.categories) == ["CA_1"]


def test_sales_conserved(inputs, long):
    cfg, _, wide, _ = inputs
    assert check_conservation(wide, long, cfg.n_days) == sum(
        expected_sales("CA_1", i, d) for i in ITEMS for d in range(1, N_DAYS + 1)
    )


@pytest.mark.parametrize("day", [1, 2, 9, 10])
def test_spot_check_cells_against_wide(inputs, long, day):
    """Each (item, d) cell lands on the right date. d_10 vs d_1/d_2 catches string sorting."""
    _, _, wide, _ = inputs
    for item in ITEMS:
        row = cell(long, item, f"d_{day}")
        wide_value = int(wide.loc[wide["item_id"] == item, f"d_{day}"].iloc[0])
        assert row["sales"] == wide_value == expected_sales("CA_1", item, day)
        assert row["date"] == pd.Timestamp("2011-01-29") + pd.Timedelta(days=day - 1)
        assert row["wm_yr_wk"] == week_of_day(day)


def test_column_order_of_input_does_not_matter(inputs, long):
    cfg, cal, wide, prices = inputs
    shuffled = wide[list(wide.columns[:6]) + sorted(wide.columns[6:])]  # string-sorted d columns
    assert list(shuffled.columns[6:9]) == ["d_1", "d_10", "d_2"]
    pd.testing.assert_frame_equal(build_sales_long(shuffled, cal, prices, cfg.n_days), long)


def test_sorted_by_id_then_date(long):
    assert long["id"].is_monotonic_increasing
    assert long.groupby("id", observed=True)["date"].apply(lambda s: s.is_monotonic_increasing).all()
    assert long["d"].cat.ordered and list(long["d"].cat.categories)[9] == "d_10"


def test_price_join_uses_store_and_week(long):
    for item in ITEMS:
        for day in (1, 10):
            row = cell(long, item, f"d_{day}")
            if (("CA_1", item) == LAUNCH_LATE) and day == 1:
                assert np.isnan(row["sell_price"])
            else:
                assert row["sell_price"] == pytest.approx(price_of("CA_1", item, week_of_day(day)))


def test_is_active_from_first_priced_week(long):
    late = long[long["item_id"] == LAUNCH_LATE[1]].set_index("d")
    assert not late.loc[[f"d_{i}" for i in range(1, 8)], "is_active"].any()
    assert late.loc[["d_8", "d_9", "d_10"], "is_active"].all()
    others = long[long["item_id"] != LAUNCH_LATE[1]]
    assert others["is_active"].all()
    # Null price exactly where inactive.
    assert (long["sell_price"].isna() == ~long["is_active"]).all()


def test_calendar_fields(long):
    assert cell(long, ITEMS[0], "d_3")["event_name_1"] == "SuperBowl"
    assert pd.isna(cell(long, ITEMS[0], "d_4")["event_name_1"])
    assert cell(long, ITEMS[0], "d_9")["snap"] is np.True_
    assert cell(long, ITEMS[0], "d_10")["snap"] is np.False_


def test_output_passes_full_contract(inputs, long):
    cfg = inputs[0]
    validate_frame(long, sales_long_schema(cfg), "sales_long")
    check_sales_long_contract(long, cfg)
    check_active_prices(long)


# --------------------------------------------------------------------------- violations


def test_output_negative_sales_raise(inputs, long):
    bad = long.copy()
    bad.loc[0, "sales"] = -3
    with pytest.raises(DataContractError, match="sales"):
        validate_frame(bad, sales_long_schema(inputs[0]), "sales_long")


def test_output_duplicate_key_raises(inputs, long):
    bad = pd.concat([long, long.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataContractError, match="sales_long"):
        validate_frame(bad, sales_long_schema(inputs[0]), "sales_long")
    with pytest.raises(DataContractError, match="row count"):
        check_sales_long_contract(bad, inputs[0])


def test_output_missing_column_raises(inputs, long):
    with pytest.raises(DataContractError, match="sell_price"):
        validate_frame(long.drop(columns="sell_price"), sales_long_schema(inputs[0]), "sales_long")


def test_missing_day_breaks_contract(inputs, long):
    with pytest.raises(DataContractError, match="exactly"):
        check_sales_long_contract(long.drop(index=5), inputs[0])


def test_price_gap_after_launch_fails_hard(inputs):
    cfg, cal, wide, prices = inputs
    gap = prices[~((prices["item_id"] == ITEMS[0]) & (prices["wm_yr_wk"] == 11102))]
    long = build_sales_long(wide, cal, gap, cfg.n_days)
    with pytest.raises(DataContractError, match=rf"3 active row\(s\) across 1 item\(s\).*{ITEMS[0]}"):
        check_active_prices(long)


def test_price_lookup_ignores_out_of_scope_keys_and_rejects_duplicates(inputs, long):
    cfg, cal, wide, prices = inputs
    extra = pd.DataFrame(
        {"store_id": "CA_1", "item_id": ["FOODS_9_999", ITEMS[0]], "wm_yr_wk": [11101, 11199], "sell_price": [9.0, 9.0]}
    ).astype({"store_id": "category", "item_id": "category", "wm_yr_wk": "int16", "sell_price": "float32"})
    noisy = pd.concat([prices.astype({"item_id": str}), extra.astype({"item_id": str})], ignore_index=True)
    noisy["item_id"] = noisy["item_id"].astype("category")
    pd.testing.assert_frame_equal(build_sales_long(wide, cal, noisy, cfg.n_days), long)

    dup = pd.concat([prices, prices.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="one row per"):
        build_sales_long(wide, cal, dup, cfg.n_days)


def test_build_does_not_mutate_inputs(inputs):
    cfg, cal, wide, prices = inputs
    before = [df.copy() for df in (cal, wide, prices)]
    build_sales_long(wide, cal, prices, cfg.n_days)
    for b, a in zip(before, (cal, wide, prices)):
        pd.testing.assert_frame_equal(b, a)


def test_day_misalignment_caught_by_inactive_check_not_conservation(inputs, long):
    """Shift each series by one day: totals are unchanged, but the late item's
    first priced-week sale lands on an inactive day."""
    cfg = inputs[0]
    shifted = long.copy()
    shifted["sales"] = shifted.groupby("id", observed=True)["sales"].transform(lambda s: np.roll(s.to_numpy(), -1))
    check_conservation(inputs[2], shifted, cfg.n_days)  # still passes
    with pytest.raises(DataContractError, match="inactive row"):
        check_inactive_no_sales(shifted)
