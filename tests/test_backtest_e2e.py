"""End-to-end backtest on a small synthetic panel: outputs, metrics, scenarios, determinism."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from helpers import make_backtest_data, synth_item_ids

from dfio.config import load_backtest_config, load_segment_config
from dfio.evaluation import metrics
from dfio.evaluation.backtest import read_model
from dfio.evaluation.pipeline import TABLES, run_and_score

SEG = load_segment_config()
N_ITEMS, N_DAYS = 9, 260
MODELS = ["naive", "snaive7", "ma28_dow", "ses", "croston", "tsb", "ets_ana", "ses_indep"]


def _panel():
    rng = np.random.default_rng(5)
    rate = rng.uniform(0.2, 5, (N_ITEMS, 1)) * (1 + 0.3 * np.sin(2 * np.pi * np.arange(N_DAYS) / 7))
    s = rng.poisson(rate)
    s[:, 0] = 1
    s[3, 150:230] = 0  # long gap straddling the first origin -> dormant at origin 2
    s[8, :180] = 0  # launches after the first origin
    s[8, 180] = 2
    runs = pd.DataFrame(
        {
            "item_id": [synth_item_ids(N_ITEMS)[3], synth_item_ids(N_ITEMS)[0]],
            "run_type": pd.Categorical(["dormant", "stockout"], categories=["stockout", "dormant"]),
            "start_date": pd.to_datetime(["2011-06-28", "2011-08-20"]),  # day 151 .. 230 / a 3-day run
            "end_date": pd.to_datetime(["2011-09-15", "2011-08-22"]),
        }
    )
    return make_backtest_data(s, closed_days=[200], launch_day={8: 170}, runs=runs, holdout_start=240)


def _segments():
    ids = synth_item_ids(N_ITEMS)
    return pd.DataFrame(
        {
            "item_id": ids,
            "cat_id": [i.split("_")[0] for i in ids],
            "demand_class": ["smooth", "intermittent", "lumpy"] * 3,
            "demand_class_weekly": ["smooth"] * 9,
            "abc_class": list("AABBCCAAB"),
        }
    )


def _cfg(tmp_path):
    cfg = load_backtest_config()
    params = dict(cfg.model_params)
    params["ets_ana"] = {**params["ets_ana"], "n_jobs": 1, "fit_days": 140}
    # origins d_183 and d_211 (28 apart), horizon 28 -> last day d_239; holdout from d_240
    return dataclasses.replace(
        cfg, output_dir=tmp_path / "bt", first_origin=183, last_origin=211, holdout_start=240, holdout_end=260, model_params=params
    )


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    cfg = _cfg(tmp)
    run, tables = run_and_score(_panel(), _segments(), cfg, SEG, MODELS, log=lambda *_: None)
    return cfg, run, tables


def test_outputs_exist_with_expected_rows(result):
    cfg, run, tables = result
    out = cfg.output_dir
    for t in TABLES:
        assert (out / f"{t}.parquet").is_file()
    d = read_model(out, "forecasts_daily", "tsb")
    # 2 origins x 2 fit masks x 9 items (item 8 first sells on d_181, before both origins) x 28 steps
    assert len(d) == 2 * 2 * 9 * 28
    assert d["step"].min() == 1 and d["step"].max() == 28
    assert len(read_model(out, "forecasts_daily", "ets_ana")) == 2 * 1 * 9 * 28  # base fit mask only
    w = read_model(out, "forecasts_window", "tsb")
    assert len(w) == 2 * 2 * 9 * (4 + 2 + 1)
    assert not (out.parent / "bt.tmp").exists()


def test_closure_day_forecast_is_zero(result):
    cfg, _, _ = result
    d = read_model(cfg.output_dir, "forecasts_daily", "snaive7")
    closed = d[d["is_closed"]]
    assert len(closed) > 0 and (closed["mean"] == 0).all() and (closed["q99"] == 0).all()


def test_scoreboard_wape_matches_direct_computation(result):
    cfg, _, tables = result
    d = read_model(cfg.output_dir, "forecasts_daily", "naive")
    cells = d[(d["fit_mask"] == "base") & ~d["is_closed"]]
    sb = tables["scoreboard"]
    pick = lambda m: sb[(sb.scenario == "A") & (sb.resolution == "daily") & (sb.slice_dim == "all") & (sb.model == "naive") & (sb.metric == m)]["value"].item()
    assert pick("wape") == pytest.approx(metrics.wape(cells["actual"], cells["mean"]))
    assert pick("bias") == pytest.approx(metrics.bias(cells["actual"], cells["mean"]))
    assert pick("wql_q90") == pytest.approx(metrics.wql(cells["actual"], cells["q90"], 0.9))
    lo, hi = metrics.coverage_bounds(cells["actual"], cells["q90"])
    assert (pick("cov_lo_q90"), pick("cov_hi_q90")) == pytest.approx((lo, hi))


def test_scenarios_and_exclusions(result):
    cfg, _, tables = result
    ex = tables["exclusions"].set_index("scenario")
    assert ex.loc["A", "excluded_item_days"] == 0
    assert ex.loc["B", "excluded_item_origins"] >= 1  # item 3 is dormant at the second origin
    assert ex.loc["C", "excluded_item_days"] > 0 and ex.loc["S", "excluded_item_days"] > 0
    sb = tables["scoreboard"]
    ets = sb[sb.model == "ets_ana"]
    assert set(ets["scenario"].astype(str)) == {"A", "S"}  # ETS absent from B/C (D55)
    assert {"daily", "7d", "14d", "28d"} <= set(sb["resolution"].astype(str))
    assert {"cat_id", "demand_class", "demand_class_weekly", "abc_class"} <= set(sb["slice_dim"].astype(str))


def test_rerun_is_identical(result, tmp_path):
    cfg, _, tables = result
    cfg2 = dataclasses.replace(cfg, output_dir=tmp_path / "bt2")
    _, tables2 = run_and_score(_panel(), _segments(), cfg2, SEG, MODELS, log=lambda *_: None)
    for name in TABLES:
        pd.testing.assert_frame_equal(tables[name], tables2[name])
    for model in MODELS:
        for table in ("forecasts_daily", "forecasts_window"):
            pd.testing.assert_frame_equal(read_model(cfg.output_dir, table, model), read_model(cfg2.output_dir, table, model))


def test_figures_render_from_backtest_tables(result, tmp_path):
    from dfio.evaluation.plots import write_figures

    cfg, _, _ = result
    paths = write_figures(cfg.output_dir, tmp_path / "figs")
    assert len(paths) == 7 and all(p.stat().st_size > 10_000 for p in paths)  # 7 = head comparison (ses_indep)


def test_window_head_variant_shares_mean_and_daily_quantiles(result):
    cfg, _, tables = result
    new, old = (read_model(cfg.output_dir, "forecasts_daily", m) for m in ("ses", "ses_indep"))
    pd.testing.assert_frame_equal(new, old)  # the head only changes window quantiles
    chk = tables["calibration_check"]
    assert set(chk["resolution"]) <= {"7d", "14d"} and {"under", "over"} <= set(chk.columns)
