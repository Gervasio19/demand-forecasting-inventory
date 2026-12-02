"""Tests for raw-input schemas and the row/table-level contract checks.

Output-table schema violations are tested in test_transform.py, where a valid
long table can be built from the fixture.
"""

import pandas as pd
import pytest

from dfio.data.load import load_calendar, load_sales_wide, load_sell_prices
from dfio.data.validate import (
    DataContractError,
    calendar_schema,
    check_active_prices,
    check_conservation,
    check_inactive_no_sales,
    sales_wide_schema,
    sell_prices_schema,
    single_state,
    validate_frame,
)


@pytest.fixture
def raw(synth_cfg):
    cal = load_calendar(synth_cfg.calendar_path, synth_cfg.n_days, "CA")
    wide = load_sales_wide(synth_cfg.sales_path, "CA_1", synth_cfg.n_days)
    prices = load_sell_prices(synth_cfg.sell_prices_path, "CA_1", cal["wm_yr_wk"].unique())
    return synth_cfg, cal, wide, prices


def test_valid_raw_inputs_pass(raw):
    cfg, cal, wide, prices = raw
    validate_frame(cal, calendar_schema(cfg.n_days, cfg.first_date), "calendar")
    validate_frame(wide, sales_wide_schema(cfg.n_days, "CA_1", cfg.categories), "sales_wide")
    validate_frame(prices, sell_prices_schema("CA_1"), "sell_prices")


def test_negative_sales_raise(raw):
    cfg, _, wide, _ = raw
    wide.loc[0, "d_5"] = -1
    with pytest.raises(DataContractError, match="d_5"):
        validate_frame(wide, sales_wide_schema(cfg.n_days, "CA_1", cfg.categories), "sales_wide")


def test_missing_day_column_raises(raw):
    cfg, _, wide, _ = raw
    with pytest.raises(DataContractError, match="d_10"):
        validate_frame(wide.drop(columns="d_10"), sales_wide_schema(cfg.n_days, "CA_1", cfg.categories), "w")


def test_duplicate_price_key_raises(raw):
    _, _, _, prices = raw
    dup = pd.concat([prices, prices.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataContractError, match="sell_prices"):
        validate_frame(dup, sell_prices_schema("CA_1"), "sell_prices")


def test_non_positive_price_raises(raw):
    _, _, _, prices = raw
    prices.loc[0, "sell_price"] = 0.0
    with pytest.raises(DataContractError, match="sell_price"):
        validate_frame(prices, sell_prices_schema("CA_1"), "sell_prices")


def test_calendar_gap_raises(raw):
    cfg, cal, _, _ = raw
    cal.loc[4, "date"] = cal.loc[4, "date"] + pd.Timedelta(days=30)
    with pytest.raises(DataContractError, match="continuous"):
        validate_frame(cal, calendar_schema(cfg.n_days, cfg.first_date), "calendar")


def test_calendar_wrong_start_raises(raw):
    cfg, cal, _, _ = raw
    with pytest.raises(DataContractError, match="d_1 must be"):
        validate_frame(cal, calendar_schema(cfg.n_days, cfg.first_date + pd.Timedelta(days=1)), "calendar")


def test_active_row_without_price_raises():
    long = pd.DataFrame(
        {
            "item_id": ["A", "A", "B", "B"],
            "is_active": [False, True, True, True],
            "sell_price": [None, None, 1.0, None],
        }
    )
    with pytest.raises(DataContractError, match=r"2 active row\(s\) across 2 item\(s\)"):
        check_active_prices(long)
    check_active_prices(long.assign(sell_price=[None, 1.0, 1.0, 1.0]))


def test_conservation_detects_mismatch(raw):
    cfg, _, wide, _ = raw
    total = int(wide[[f"d_{i}" for i in range(1, cfg.n_days + 1)]].to_numpy().sum())
    long = pd.DataFrame({"sales": [total]})
    assert check_conservation(wide, long, cfg.n_days) == total
    with pytest.raises(DataContractError, match="not conserved"):
        check_conservation(wide, pd.DataFrame({"sales": [total - 1]}), cfg.n_days)


def test_unknown_event_type_is_rejected_not_dropped(synth_cfg):
    raw_cal = pd.read_csv(synth_cfg.calendar_path, dtype={"event_name_2": object, "event_type_2": object})
    raw_cal.loc[5, ["event_name_2", "event_type_2"]] = ["Mystery", "Alien"]
    raw_cal.to_csv(synth_cfg.calendar_path, index=False)
    cal = load_calendar(synth_cfg.calendar_path, synth_cfg.n_days, "CA")
    assert cal.loc[5, "event_type_2"] == "Alien"  # survives loading...
    # ...and event names share one category set across both columns.
    assert list(cal["event_name_1"].cat.categories) == list(cal["event_name_2"].cat.categories)
    with pytest.raises(DataContractError, match="event_type_2"):
        validate_frame(cal, calendar_schema(synth_cfg.n_days, synth_cfg.first_date), "calendar")


def test_inactive_row_with_sales_raises():
    long = pd.DataFrame(
        {"item_id": ["A", "A", "B"], "is_active": [False, False, True], "sales": [0, 4, 7]}
    )
    with pytest.raises(DataContractError, match=r"1 inactive row\(s\) across 1 item\(s\).*A \(1 rows\)"):
        check_inactive_no_sales(long)
    check_inactive_no_sales(long.assign(sales=[0, 0, 7]))


def test_single_state(raw):
    _, _, wide, _ = raw
    assert single_state(wide) == "CA"
    mixed = wide.assign(state_id=pd.Categorical(["CA", "TX", "CA"]))
    with pytest.raises(DataContractError, match="exactly one state_id"):
        single_state(mixed)
