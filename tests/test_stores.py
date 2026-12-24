"""A second store changes folders and data only, and can never write to a path of CA_1 (D243, D248, D249)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
import yaml
from helpers import N_DAYS, make_backtest_data, make_long

from dfio.analysis.closures import causal_closure_days
from dfio.analysis.panel import to_panel
from dfio.analysis.pipeline import segment
from dfio.analysis.segments import causal_classes
from dfio.config import REPO_ROOT, load_data_config, load_segment_config
from dfio.data.prepare import prepare
from dfio.evaluation.data import without_closed_sales
from dfio.evaluation.known import KNOWN_COLUMNS, load_known_inputs
from dfio.evaluation.label_check import causal_abc
from dfio.forecasting.registry import build_model
from dfio.stores import STORE_DIR, StoreConfigError, base_settings, check_separate, differences, load_store

SEG = load_segment_config()
FOLDER_FIELDS = {
    "seg.item_segments_path", "seg.stockout_runs_path", "seg.closure_days_path", "seg.figures_dir", "bt.output_dir", "sim.output_dir", "policy.policy_dir",
    "policy.simulation_dir", "policy.regression_dir", "stress.output_dir", "allocation.output_dir", "allocation.regression_dir", "lgbm.cache_dir", "lgbm.tuning_report",
}  # fmt: skip


def edited(tmp_path, **changes):
    raw = yaml.safe_load((STORE_DIR / "TX_1.yaml").read_text(encoding="utf-8")) | changes
    path = tmp_path / "store.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_only_folders_and_data_differ_from_ca1():
    tx, ca = load_store("TX_1"), base_settings()
    diff = set(differences(tx, ca))
    assert {d for d in diff if not d.startswith("data.")} == FOLDER_FIELDS | {"bt.model_params"}
    # the model parameters differ only by the settings objects that carry the folders
    for name, p in tx.bt.model_params.items():
        assert {k: v for k, v in (p or {}).items() if k not in ("config", "segment_config")} == (ca.bt.model_params[name] or {})
    assert set(differences(tx.lgbm, ca.lgbm)) == {"cache_dir", "tuning_report"}


def test_no_output_is_shared_with_ca1():
    tx, ca = load_store("TX_1"), base_settings()
    mine = {p.resolve() for p in tx.outputs().values()}
    assert not mine & {p.resolve() for p in ca.outputs().values()}
    assert all("TX_1" in p.relative_to(REPO_ROOT).parts for p in mine)
    assert tx.data.sales_path.name == "sales_train_validation.csv" and tx.data.n_days == tx.bt.holdout_start - 1


def test_the_forecaster_gets_the_folders_of_the_store():
    tx = load_store("TX_1")
    for name in ("lgbm", "lgbm_noprice"):
        model = build_model(name, tx.bt)
        assert model.cache.root == tx.lgbm.cache_dir and model.seg == tx.seg
        assert model.frozen == base_settings().lgbm.frozen and model.dormant_head == "hurdle"


@pytest.mark.parametrize("changes", [{"tau": 0.9}, {"store_id": "CA_1"}, {"n_days": 1941, "last_date": "2016-05-22"}, {"labels_until": "d_1700"}, {"n_days": 1912}])
def test_a_store_file_may_not_change_more(tmp_path, changes):
    with pytest.raises(StoreConfigError):
        load_store(edited(tmp_path, **changes))


@pytest.mark.parametrize(
    "folders",
    [
        {"interim": "data/interim", "processed": "data/processed", "figures": "reports/figures"},
        {"interim": "data/interim/TX_1", "processed": "data/processed/phase7", "figures": "reports/figures/TX_1"},
        {"interim": "data/interim/TX_1", "processed": "data/processed/lgbm_cache/x", "figures": "reports/figures/TX_1"},
        {"interim": "data/interim/TX_1", "processed": "data/processed/TX_1", "figures": "reports/figures"},
    ],
)
def test_ca1_folders_are_refused(tmp_path, folders):
    with pytest.raises(StoreConfigError):
        load_store(edited(tmp_path, folders=folders))


def test_an_output_outside_the_folders_is_refused():
    tx = load_store("TX_1")
    moved = dataclasses.replace(tx, stress=dataclasses.replace(tx.stress, output_dir=REPO_ROOT / "data" / "processed" / "elsewhere"))
    with pytest.raises(StoreConfigError, match="outside"):
        check_separate(moved, base_settings(), [tx.data.interim_dir, tx.data.processed_dir, tx.seg.figures_dir])


# ---------------------------------------------------------------------- data without holdout sales


def test_known_ahead_table_has_later_prices_and_no_sales(synth_cfg, tmp_path):
    cfg = dataclasses.replace(
        synth_cfg, store_id="TX_1", n_days=N_DAYS - 2, last_date=synth_cfg.last_date - pd.Timedelta(days=2), sales_long_path=tmp_path / "tx.parquet",
        known_ahead_path=tmp_path / "ahead.parquet", known_days=N_DAYS,
    )  # fmt: skip
    prepare(cfg)
    full = dataclasses.replace(synth_cfg, store_id="TX_1", sales_long_path=tmp_path / "full.parquet")
    prepare(full)
    ahead, long = pd.read_parquet(cfg.known_ahead_path), pd.read_parquet(full.sales_long_path)
    assert list(ahead.columns) == KNOWN_COLUMNS and "sales" not in ahead
    for c in KNOWN_COLUMNS:
        assert ahead[c].astype(object).where(ahead[c].notna(), None).tolist() == long[c].astype(object).where(long[c].notna(), None).tolist()
    assert pd.read_parquet(cfg.sales_long_path)["date"].max() == cfg.last_date


# ---------------------------------------------------------------------- closures and labels


def world(n=1100, christmas_units=0):
    rng = np.random.default_rng(3)
    s = rng.poisson(5, (6, n)) + 1
    dates = pd.date_range("2011-01-29", periods=n)
    xmas = np.flatnonzero((dates.month == 12) & (dates.day == 25))
    s[:, xmas] = 0
    s[0, xmas] = christmas_units
    return s, dates, xmas


def long_of(s):
    return make_long({f"FOODS_1_{i:03d}": list(map(int, row)) for i, row in enumerate(s)})


def test_christmas_is_known_ahead_and_other_late_closures_are_not():
    s, dates, xmas = world()
    s[:, 500], s[:, 1000] = 0, 0  # one closure before and one after the label day
    counts, later = causal_closure_days(long_of(s), 0.05, dates[799])
    assert len(xmas) == 3 and xmas[2] > 799
    assert list(counts["date"]) == sorted([*dates[xmas], dates[500]])
    assert list(later["date"]) == [dates[1000]]


def test_an_open_christmas_is_not_announced():
    s, dates, xmas = world()
    s[:, xmas[0]] = 6
    counts, later = causal_closure_days(long_of(s), 0.05, dates[799])
    assert list(counts["date"]) == [dates[xmas[1]]] and list(later["date"]) == [dates[xmas[2]]]


def test_labels_do_not_depend_on_later_sales():
    s, _, _ = world(500)
    other = s.copy()
    other[:, 400:] = np.random.default_rng(9).integers(0, 90, (6, 100))
    a, b = (causal_classes(to_panel(long_of(x)), np.zeros(500, bool), 400, SEG) for x in (s, other))
    pd.testing.assert_frame_equal(a, b)
    data = make_backtest_data(s)
    assert causal_classes(to_panel(long_of(s)), data.closed, 400, SEG)["abc_class"].tolist() == causal_abc(dataclasses.replace(data, items=to_panel(long_of(s)).items), 400, SEG).tolist()


def test_segment_of_a_second_store_uses_the_causal_rules(tmp_path):
    s, dates, xmas = world(900, christmas_units=1)
    s[:, 850] = 0
    long = long_of(s)
    data_cfg = dataclasses.replace(
        load_data_config(root=tmp_path), n_series=6, n_days=900, sales_long_path=tmp_path / "long.parquet", labels_until=800, known_ahead_path=tmp_path / "ahead.parquet"
    )
    long.assign(snap=False, event_name_1=None, event_type_1=None).to_parquet(data_cfg.sales_long_path, index=False)
    seg_cfg = load_segment_config(root=tmp_path)
    r = segment(data_cfg, seg_cfg)
    assert r.units_on_closed_days == 2 and len(r.unannounced_closures) == 1 and str(dates[850].date()) in r.unannounced_closures[0]
    saved = pd.read_parquet(seg_cfg.item_segments_path)
    want = causal_classes(to_panel(long), dates.isin(dates[xmas]), 800, seg_cfg)
    for c in want:
        assert saved[c].astype(str).tolist() == want[c].astype(str).tolist()


def test_units_on_closed_days_are_dropped_for_another_store_only():
    s, _, xmas = world(400, christmas_units=2)
    data = make_backtest_data(s, closed_days=list(xmas))
    ca = load_data_config()
    assert without_closed_sales(data, ca) is data
    out = without_closed_sales(data, dataclasses.replace(ca, labels_until=300))
    assert out.sales[:, xmas].sum() == 0 and out.sales.sum() == data.sales.sum() - 2


def test_missing_validation_file_stops(tmp_path):
    from dfio.data.errors import RawDataMissingError

    tx = load_store("TX_1")
    with pytest.raises(RawDataMissingError, match="validation"):
        prepare(dataclasses.replace(tx.data, sales_path=tmp_path / "sales_train_validation.csv", sales_long_path=tmp_path / "x.parquet"))


@pytest.mark.integration
def test_loader_takes_prices_from_the_separate_table(tmp_path):
    ca = base_settings()
    if not ca.data.sales_long_path.is_file():
        pytest.skip("no local M5 data")
    folder = REPO_ROOT / "data" / "processed" / "phase10" / "reproduction"
    if not (folder / "known_ahead.parquet").is_file():
        pytest.skip("run `python -m dfio reproduce --steps data` first")
    from dfio.evaluation.reproduce import reproduction_settings

    new = load_known_inputs(reproduction_settings(folder).data, ca.seg, ca.bt, ca.stress.known_until)
    old = load_known_inputs(ca.data, ca.seg, ca.bt, ca.stress.known_until)
    assert np.array_equal(new[0].sales, old[0].sales) and np.array_equal(new[1].price, old[1].price, equal_nan=True)
    assert np.array_equal(new[1].days.event_name, old[1].days.event_name) and np.array_equal(new[1].closed, old[1].closed)
