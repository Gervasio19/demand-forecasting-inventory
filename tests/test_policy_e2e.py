"""optimize -> simulate --policy-config on a synthetic panel: consistency, regression, determinism (D137-D142)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from lgbm_helpers import ANCHOR, SEG, small_config, small_panel

from dfio.config import load_backtest_config, load_cost_config, load_policy_config, load_simulation_config
from dfio.inventory.optimize import causal_demand_class, format_optimize_summary, run_optimize
from dfio.simulation.costing import total_cost
from dfio.simulation.pipeline import run_simulation
from dfio.simulation.policy_pipeline import RegressionError, check_regression, format_policy_summary, run_policies
from dfio.simulation.policy_plots import write_policy_figures

COSTS = load_cost_config()


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase6")
    data = small_panel()
    segments = pd.DataFrame({"item_id": data.items.astype(str), "cat_id": data.cat_ids, "demand_class_weekly": "smooth", "abc_class": list("ABC") * 4})
    bt = dataclasses.replace(load_backtest_config(), first_origin=ANCHOR, last_origin=ANCHOR + 28, output_dir=root / "none")
    sim = dataclasses.replace(
        load_simulation_config(), output_dir=root / "old", first_review=ANCHOR, last_review=ANCHOR + 42, warmup_weeks=2,
        warmup_sensitivity_weeks=1, n_jobs=1, bootstrap_resamples=40, drivers=("ses", "lgbm"),
    )  # fmt: skip
    cfg = dataclasses.replace(
        load_policy_config(), policy_dir=root / "policy", simulation_dir=root / "sim", regression_dir=root / "old", fill_class="smooth"
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("dfio.forecasting.lgbm.load_lgbm_config", lambda: small_config(root / "cache"))
        run_simulation(data, segments, sim, bt, SEG, log=lambda *_: None)
        opt = run_optimize(data, segments, sim, bt, SEG, COSTS, cfg, log=lambda *_: None)
        rep = run_policies(data, segments, sim, COSTS, cfg, log=lambda *_: None)
        yield root, data, segments, bt, sim, cfg, opt, rep


def test_uniform_target_reproduces_the_earlier_simulation(setup):
    root, *_, cfg, opt, rep = setup
    assert opt.checked > 0 and all(v.startswith("identical") for v in rep.regression.values()) and set(rep.regression) == {"lgbm", "ses"}
    path = root / "old" / "daily" / "driver=lgbm.parquet"
    daily = pd.read_parquet(path)
    daily.loc[5, "on_hand"] += 1
    with pytest.raises(RegressionError, match="on_hand"):
        check_regression(daily, path)


def test_slices_add_up_and_costs_agree_with_items(setup):
    rep = setup[-1]
    k = rep.tables["policy_kpis"]
    for col in ("total", "holding", "stockout", "ordering", "write_off_50", "lost_units", "n_orders"):
        s = k.groupby(["driver", "policy", "slice_dim"])[col].sum().unstack()
        assert np.allclose(s, s[["all"]].to_numpy())
    items = rep.tables["item_costs"].groupby(["driver", "policy"])[["on_hand_value_days", "lost_value", "order_lines", "aged_value"]].sum()
    total = k[k["slice_dim"] == "all"].set_index(["driver", "policy"])["total"]
    assert np.allclose(total_cost(items, COSTS.base).sort_index(), total.sort_index())


def test_comparisons_and_verdicts(setup):
    rep = setup[-1]
    c = rep.tables["comparisons"]
    assert c["kind"].value_counts().to_dict() == {"P2": 6, "misspecified": 6, "write_off": 12, "K": 3, "driver": 3, "policy": 2, "P1": 1}
    assert (c["ci_low"] <= c["ci_high"]).all() and np.allclose(c["difference"], c["cost_a"] - c["cost_b"])
    k0 = c[(c["kind"] == "K") & (c["scenario"] == "K=0.00")].iloc[0]
    assert k0["difference"] == 0 == k0["ci_low"]  # free order lines: (R, s, S) is (R, S)
    lines = rep.tables["item_costs"].groupby(["driver", "policy"])["order_lines"].sum()["lgbm"]
    assert lines["RSS[K=0.40]"] <= lines["RSS"] <= lines["NV"]
    assert rep.p1 == bool(c[c["kind"] == "P1"]["ci_high"].iloc[0] < 0) and rep.p2_count == (c[c["kind"] == "P2"]["difference"] < 0).sum()


def test_changed_settings_are_refused(setup):
    _, data, segments, _, sim, cfg, *_ = setup
    other = dataclasses.replace(COSTS, base=COSTS.base.scaled("margin", 0.9))
    with pytest.raises(ValueError, match="other settings"):
        run_policies(data, segments, sim, other, cfg, log=lambda *_: None)


def test_rerun_is_byte_identical(setup, tmp_path):
    _, data, segments, bt, sim, cfg, *_ = setup
    again = dataclasses.replace(cfg, policy_dir=tmp_path / "policy", simulation_dir=tmp_path / "sim")
    run_optimize(data, segments, sim, bt, SEG, COSTS, again, log=lambda *_: None)
    run_policies(data, segments, sim, COSTS, again, log=lambda *_: None)
    for a, b in ((cfg.policy_dir, again.policy_dir), (cfg.simulation_dir, again.simulation_dir)):
        files = sorted(p.relative_to(a) for p in a.rglob("*.*"))
        assert len(files) >= 6
        for f in files:
            assert (a / f).read_bytes() == (b / f).read_bytes(), f


def test_lumpy_labels_use_the_past_only(setup):
    data = setup[1]
    changed = data.sales.copy()
    changed[:, ANCHOR:] = 50
    assert (causal_demand_class(data, ANCHOR, SEG) == causal_demand_class(dataclasses.replace(data, sales=changed), ANCHOR, SEG)).all()


def test_summaries_and_figures(setup, tmp_path):
    *_, cfg, opt, rep = setup
    assert "optimize: OK" in format_optimize_summary(opt) and "P1 " in format_policy_summary(rep)
    c = opt.coverage
    assert set(c["window"]) == {"7d", "14d"} and c["coverage"].between(0, 1).all() and not c.loc[c["tau"] == 0.95, "materially_below"].any()
    assert len(opt.eoq) == 12 and (opt.eoq["eoq_units"] >= 0).all()
    paths = write_policy_figures(cfg.simulation_dir, tmp_path, "lgbm", "ses")
    assert len(paths) == 3 and all(p.stat().st_size > 5000 for p in paths)
