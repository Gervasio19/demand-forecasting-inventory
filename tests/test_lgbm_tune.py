"""Tuning and rehearsal of the LightGBM forecaster (D103, D104)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from lgbm_helpers import ANCHOR, FROZEN, SEG, small_config, small_panel

from dfio.config import load_backtest_config, load_lgbm_config
from dfio.evaluation.data import data_until
from dfio.evaluation.metrics import wql
from dfio.forecasting.heads import nb1_quantiles
from dfio.forecasting.tune import Tuner, calibration_cells, config_spec, draw_configs, fold_score, rehearse

BT = load_backtest_config()
SPACE = {"tweedie_variance_power": [1.1, 1.5], "num_leaves": [4, 7], "min_data_in_leaf": [20], "item_id": [True, False]}


def tune_config(cache, **kw):
    base = dict(
        tuning_folds=(272, 300, 328), screen_folds=(300,), n_configs=4, n_finalists=2, round_grid=(3, 6, 9), space=SPACE,
        rehearsal_origins=(300, 328),
    )  # fmt: skip
    return dataclasses.replace(small_config(cache), **{**base, **kw})


def quiet(_):
    pass


@pytest.fixture(scope="module")
def tuned(tmp_path_factory):
    cfg = tune_config(tmp_path_factory.mktemp("tune"))
    return cfg, Tuner(small_panel(), cfg, SEG, BT.quantiles, quiet).run()


def strip(report):
    return {k: v for k, v in report.items() if k != "runtime_s"}


def test_draws_are_distinct_fixed_and_inside_the_space():
    cfg = load_lgbm_config()
    a, b = draw_configs(cfg), draw_configs(cfg)
    assert a == b and len(a) == cfg.n_configs == 16
    assert len({tuple(sorted(c.items())) for c in a}) == 16
    assert all(c[k] in cfg.space[k] for c in a for k in cfg.space)
    assert {c["item_id"] for c in a} == {True, False}


def test_item_id_switch_changes_the_features():
    cfg = load_lgbm_config()
    c = draw_configs(cfg)[0]
    on, off = (config_spec(cfg, {**c, "item_id": v}, 0) for v in (True, False))
    assert "item" in on.features and "item" not in off.features and on.key() != off.key()
    assert "item_id" not in on.params and on.rounds == 800


def test_protocol(tuned):
    cfg, rep = tuned
    assert rep["last_day_used"] == f"d_{ANCHOR}"
    assert len(rep["screen"]) == 4 and len(rep["final"]) == 2
    assert [r["config"] for r in rep["screen"][:2]] == sorted(
        (r["config"] for r in rep["final"]), key=lambda i: [r["config"] for r in rep["screen"]].index(i)
    )
    scores = [r["score"] for r in rep["final"]]
    assert scores == sorted(scores)
    win = rep["final"][0]
    assert win["score"] == min(win["score_by_rounds"].values()) == pytest.approx(np.mean(list(win["fold_scores"].values())))
    assert set(win["fold_scores"]) == {"d_272", "d_300", "d_328"}
    f = rep["frozen"]
    assert f["rounds"] == [win["rounds"], rep["bucket2"]["rounds"]] and f["item_id"] == win["item_id"]
    assert f["params"] == {k: win[k] for k in SPACE if k != "item_id"}
    assert rep["bucket2"]["config"] == win["config"]


def test_days_after_the_anchor_do_not_change_the_selection(tuned, tmp_path):
    """Cold cache, every sale and price after the first backtest origin replaced: same report."""
    data = small_panel()
    sales, price = data.sales.copy(), data.price.copy()
    sales[:, ANCHOR:] = 99
    price[:, ANCHOR:] = 7
    other = dataclasses.replace(data, sales=sales, price=price)
    cfg = dataclasses.replace(tuned[0], cache_dir=tmp_path, processes=2)  # also: 2 processes = 1 process
    assert strip(Tuner(other, cfg, SEG, BT.quantiles, quiet).run()) == strip(tuned[1])


def test_tuner_panel_ends_on_the_anchor(tmp_path):
    t = Tuner(small_panel(), tune_config(tmp_path), SEG, BT.quantiles, quiet)
    assert t.data.n_days == ANCHOR and t.data.sales.shape[1] == t.data.price.shape[1] == len(t.data.days.snap) == ANCHOR
    with pytest.raises(ValueError, match="goes beyond"):
        Tuner(small_panel(), tune_config(tmp_path, tuning_folds=(ANCHOR - 14,)), SEG, BT.quantiles, quiet)


def test_real_config_folds_end_before_the_backtest():
    cfg = load_lgbm_config()
    assert max(cfg.tuning_folds) + 28 <= cfg.anchor == BT.first_origin
    assert max(cfg.rehearsal_origins) + 28 <= cfg.anchor
    assert all(cfg.cutoff(f) == f for f in (*cfg.tuning_folds, *cfg.rehearsal_origins))


def test_data_until_cuts_every_array():
    d = data_until(small_panel(), 100)
    assert d.n_days == 100 and d.active.shape[1] == len(d.closed) == 100
    assert all(v.shape[1] == 100 for v in d.retro.values())


def test_fold_score_by_hand():
    y = np.array([0.0, 4.0, 0.0, 9.0])
    mean = np.array([2.0, 2.0, 1.0, 1.0])
    dormant = np.array([False, False, True, True])
    d = np.array([4 / 2] * 2 + [(1 + 64) / 2] * 2)  # (4 + 4) / 4 = 2 and 65 / 2
    levels = (0.5, 0.9)
    q = nb1_quantiles(mean, d, levels)
    want = np.mean([wql(y, q[:, i], lv) for i, lv in enumerate(levels)])
    assert fold_score(y, mean, np.array(["A"] * 4), dormant, levels) == pytest.approx(want)


def test_calibration_cells_use_the_stop_rule():
    y = np.arange(100)
    cells = pd.DataFrame({"window": "7d", "level": 0.9, "y": y, "q": np.where(y < 85, 1000, 0), "state": np.where(y < 50, "a", "b")})
    t = calibration_cells(cells, ["state"], 0.05).set_index("slice_value")
    assert t.loc["all", "cov_upper"] == 0.85 and not t.loc["all", "broken"]  # exactly 5 pp below is allowed
    assert t.loc["b", "cov_upper"] == 0.70 and t.loc["b", "broken"] and not t.loc["a", "broken"]


def test_rehearsal_runs_the_whole_forecaster(tmp_path):
    data = small_panel()
    segments = pd.DataFrame({"item_id": data.items, "abc_class": np.where(np.arange(len(data.items)) < 4, "A", "B")})
    table, summary = rehearse(data, segments, tune_config(tmp_path), BT, SEG, quiet, FROZEN)
    assert set(table["window"]) == {"7d", "14d"} and set(table["level"]) == {0.9, 0.95}
    assert {("all", "all"), ("abc_class", "A"), ("state", "dormant")} <= set(zip(table["slice_dim"], table["slice_value"], strict=True))
    assert summary["cells"] == len(table) and 0 < summary["wql_14d_lgbm"] < 2 and summary["wql_14d_ses"] > 0
