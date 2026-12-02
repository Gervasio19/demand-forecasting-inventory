"""End-to-end tests of the prepare pipeline and CLI on the synthetic fixture."""

import dataclasses
import hashlib

import pandas as pd
import pytest
from helpers import ITEMS, N_DAYS, make_calendar, write_config

from dfio.__main__ import main
from dfio.data.prepare import prepare


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_prepare_end_to_end(synth_cfg):
    report = prepare(synth_cfg)
    assert synth_cfg.sales_long_path.is_file()
    assert report.n_rows == len(ITEMS) * N_DAYS
    assert report.n_items == len(ITEMS)
    assert report.inactive_share == pytest.approx(7 / 30)  # one item inactive for one 7-day week
    assert report.n_items_launched_late == 1
    assert report.n_active_missing_price == 0
    assert report.n_inactive_rows_with_sales == 0
    assert report.peak_memory_mb is None or report.peak_memory_mb > 0

    out = pd.read_parquet(synth_cfg.sales_long_path)
    assert out["d"].cat.ordered and str(out["sales"].dtype) == "int16"

    text = synth_cfg.validation_report_path.read_text(encoding="utf-8")
    assert "Data contract" in text and f"{report.total_sales:,}" in text


def test_prepare_twice_gives_identical_output(synth_cfg):
    prepare(synth_cfg)
    first = pd.read_parquet(synth_cfg.sales_long_path)
    first_hash = sha256(synth_cfg.sales_long_path)
    prepare(synth_cfg)
    pd.testing.assert_frame_equal(pd.read_parquet(synth_cfg.sales_long_path), first)
    assert sha256(synth_cfg.sales_long_path) == first_hash


def test_cli_prepare_success(synth_cfg, tmp_path, capsys):
    config = write_config(tmp_path, absolute=True)
    assert main(["prepare", "--config", str(config)]) == 0
    assert "prepare: OK" in capsys.readouterr().out


def test_cli_prepare_missing_file(synth_cfg, tmp_path, capsys):
    synth_cfg.calendar_path.unlink()
    config = write_config(tmp_path, absolute=True)
    assert main(["prepare", "--config", str(config)]) == 1
    err = capsys.readouterr().err
    assert "RawDataMissingError" in err and "calendar.csv" in err and "docs/data_acquisition.md" in err
    assert not synth_cfg.sales_long_path.exists()


def test_cli_prepare_contract_violation(synth_cfg, tmp_path, capsys):
    wide = pd.read_csv(synth_cfg.sales_path)
    wide.loc[0, "d_4"] = -2
    wide.to_csv(synth_cfg.sales_path, index=False)
    config = write_config(tmp_path, absolute=True)
    assert main(["prepare", "--config", str(config)]) == 1
    err = capsys.readouterr().err
    assert "DataContractError" in err and "d_4" in err
    assert not synth_cfg.sales_long_path.exists()


def test_prepare_other_store_uses_its_state_snap(synth_cfg):
    tx = dataclasses.replace(synth_cfg, store_id="TX_1")
    prepare(tx)
    out = pd.read_parquet(tx.sales_long_path)
    assert set(out["store_id"]) == {"TX_1"}
    expected = make_calendar()["snap_TX"].iloc[:N_DAYS].astype(bool).tolist()
    per_day = out.groupby("d", observed=True)["snap"].first().tolist()
    assert per_day == expected


def test_validation_report_is_deterministic(synth_cfg):
    prepare(synth_cfg)
    first = synth_cfg.validation_report_path.read_bytes()
    prepare(synth_cfg)
    assert synth_cfg.validation_report_path.read_bytes() == first
    text = first.decode("utf-8")
    assert "Runtime" not in text and "memory" not in text.lower()
