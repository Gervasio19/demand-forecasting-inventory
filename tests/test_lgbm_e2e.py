"""lgbm through the unchanged harness and simulator on synthetic data, up to the criteria table."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from lgbm_helpers import ANCHOR, SEG, small_config, small_panel

from dfio.config import load_backtest_config, load_simulation_config
from dfio.evaluation.backtest import read_model
from dfio.evaluation.ml_report import evaluate, write_figures, write_tables
from dfio.evaluation.pipeline import run_and_score
from dfio.simulation.pipeline import run_simulation

MODELS = ["ses", "ma28_dow", "snaive7", "lgbm", "lgbm_noprice", "lgbm_diag_hurdle"]


def promo_panel():
    """Every fourth week costs 30 % less and sells three times as much."""
    data = small_panel(n_items=12)
    promo = (np.arange(data.n_days) // 7) % 4 == 3
    sales, price = data.sales.copy(), data.price.copy()
    sales[:, promo] *= 3
    price[:, promo] *= 0.7
    return dataclasses.replace(data, sales=sales, price=price)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase5")
    data = promo_panel()
    segments = pd.DataFrame(
        {"item_id": data.items.astype(str), "cat_id": data.cat_ids, "demand_class": "smooth", "demand_class_weekly": "smooth", "abc_class": list("ABC") * 4}
    )
    bt = dataclasses.replace(
        load_backtest_config(), output_dir=root / "backtest", first_origin=ANCHOR, last_origin=ANCHOR + 28, holdout_start=415, holdout_end=420
    )
    sim = dataclasses.replace(
        load_simulation_config(), output_dir=root / "simulation", first_review=ANCHOR, last_review=ANCHOR + 42, warmup_weeks=2,
        warmup_sensitivity_weeks=1, n_jobs=1, bootstrap_resamples=30, drivers=("ses", "snaive7", "lgbm", "lgbm_noprice", "lgbm_diag_hurdle"),
    )  # fmt: skip
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("dfio.forecasting.lgbm.load_lgbm_config", lambda: small_config(root / "cache"))
        run_and_score(data, segments, bt, SEG, MODELS, log=lambda *_: None)
        report = run_simulation(data, segments, sim, bt, SEG, log=lambda *_: None)
    tables = evaluate(bt.output_dir, sim.output_dir, segments, bt)
    write_tables(tables, root / "evaluation")
    return root, bt, sim, report, tables


def test_simulator_targets_equal_backtest_quantiles(result):
    """The 14-day simulation forecast and the 28-day backtest forecast of the same origin agree (D99)."""
    _, _, _, report, _ = result
    for m in ("lgbm", "lgbm_noprice", "ses"):
        assert report.crosscheck[m]["compared"] > 0 and report.crosscheck[m]["mismatches"] == 0


def test_lgbm_runs_in_the_base_mask_only(result):
    _, bt, _, _, _ = result
    assert set(read_model(bt.output_dir, "forecasts_daily", "lgbm")["fit_mask"].astype(str)) == {"base"}


def test_criteria_for_candidate_and_ablation(result):
    _, _, _, _, t = result
    assert set(t["criteria"]["model"]) == {"lgbm", "lgbm_noprice"}
    s = t["criteria_summary"].set_index(["model", "criterion"])
    assert s.loc[("lgbm", "C2a"), "checks"] == 16 and s.loc[("lgbm", "C2b"), "checks"] == 8 and s.loc[("lgbm", "C4"), "checks"] == 15
    assert not s.loc[("lgbm", "C4"), "passed"]  # two origins cannot win seven
    assert set(t["dormant_calibration"]["model"]) == {"ses", "lgbm", "lgbm_noprice", "lgbm_diag_hurdle"}
    assert (t["stability"]["volatility"] >= 0).all() and set(t["stability"]["driver"]) == {"ses", "snaive7", "lgbm", "lgbm_noprice", "lgbm_diag_hurdle"}
    assert set(t["side_effects"]["model"]) == {"ses", "lgbm", "lgbm_noprice", "lgbm_diag_hurdle"}  # D120, not in the criteria


def test_figures(result, tmp_path):
    root, bt, sim, _, _ = result
    paths = write_figures(bt.output_dir, sim.output_dir, root / "evaluation", tmp_path, bt, sim.headline_level)
    assert len(paths) == 4 and all(p.stat().st_size > 5000 for p in paths)


def test_ablation_differs_from_the_candidate(result):
    _, bt, _, _, _ = result
    a, b = (read_model(bt.output_dir, "forecasts_daily", m)["mean"].to_numpy() for m in ("lgbm", "lgbm_noprice"))
    assert not np.array_equal(a, b)
    d = read_model(bt.output_dir, "forecasts_daily", "lgbm")
    y = d["actual"].to_numpy()
    assert np.abs(y - a).sum() < np.abs(y - b).sum()  # planned promotions are information
