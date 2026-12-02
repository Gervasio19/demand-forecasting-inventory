"""Tests for raw-file loading."""

import pytest

from dfio.data.errors import DataContractError
from dfio.data.load import (
    RawDataMissingError,
    check_raw_files,
    day_columns,
    load_calendar,
    load_sales_wide,
    load_sell_prices,
)


def test_day_columns_are_numerically_ordered():
    cols = day_columns(12)
    assert cols[:3] == ["d_1", "d_2", "d_3"]
    assert cols[9] == "d_10"
    assert sorted(cols) != cols  # string sort would misorder them


def test_missing_raw_file_gives_clear_error(synth_cfg):
    synth_cfg.sell_prices_path.unlink()
    synth_cfg.sales_path.unlink()
    with pytest.raises(RawDataMissingError) as exc:
        check_raw_files(synth_cfg)
    msg = str(exc.value)
    assert "sell_prices.csv" in msg and "sales_train_evaluation.csv" in msg
    assert "calendar.csv" not in msg
    assert "docs/data_acquisition.md" in msg


def test_present_raw_files_pass(synth_cfg):
    check_raw_files(synth_cfg)


def test_load_calendar_truncates_to_horizon(synth_cfg):
    cal = load_calendar(synth_cfg.calendar_path, synth_cfg.n_days, "CA")
    assert list(cal["d"]) == day_columns(synth_cfg.n_days)
    assert cal["date"].iloc[0] == synth_cfg.first_date
    assert cal["date"].iloc[-1] == synth_cfg.last_date
    assert str(cal["wm_yr_wk"].dtype) == "int16"


def test_load_sales_wide_filters_store(synth_cfg):
    wide = load_sales_wide(synth_cfg.sales_path, "CA_1", synth_cfg.n_days, chunksize=2)
    assert len(wide) == 3
    assert set(wide["store_id"]) == {"CA_1"}
    # Unused categories (TX_1) are gone because categories are built after filtering.
    assert list(wide["store_id"].cat.categories) == ["CA_1"]
    assert list(wide.columns[-synth_cfg.n_days :]) == day_columns(synth_cfg.n_days)
    assert all(str(wide[c].dtype) == "int16" for c in day_columns(synth_cfg.n_days))


def test_load_sell_prices_filters_store_and_horizon(synth_cfg):
    prices = load_sell_prices(synth_cfg.sell_prices_path, "CA_1", weeks=[11101, 11102])
    assert set(prices["store_id"]) == {"CA_1"}
    assert list(prices["store_id"].cat.categories) == ["CA_1"]
    assert set(prices["wm_yr_wk"]) == {11101, 11102}
    assert len(prices) == 5  # 3 items x 2 weeks minus the late launch's first week
    assert str(prices["sell_price"].dtype) == "float32"


def test_snap_column_follows_state(synth_cfg):
    ca = load_calendar(synth_cfg.calendar_path, synth_cfg.n_days, "CA")
    tx = load_calendar(synth_cfg.calendar_path, synth_cfg.n_days, "TX")
    assert "snap" in ca and not any(c.startswith("snap_") for c in ca.columns)
    assert list(ca.index[ca["snap"] == 1]) == [2, 3, 8]  # d_3, d_4, d_9
    assert list(tx.index[tx["snap"] == 1]) == [4, 5]  # d_5, d_6


def test_missing_snap_column_for_state_raises(synth_cfg):
    with pytest.raises(DataContractError, match="snap_NY"):
        load_calendar(synth_cfg.calendar_path, synth_cfg.n_days, "NY")
