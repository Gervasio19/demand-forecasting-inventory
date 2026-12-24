"""stress on a synthetic panel: regression against Phase 6, common random numbers, determinism (D157-D175)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from lgbm_helpers import SEG, small_config, small_panel
from stress_helpers import LAST, configs, scramble_after, split, train_all

from dfio.__main__ import main
from dfio.config import load_cost_config, load_policy_config
from dfio.inventory.optimize import run_optimize
from dfio.simulation import stress
from dfio.simulation.engine import simulate
from dfio.simulation.policy_pipeline import RegressionError, run_policies
from dfio.simulation.stress import format_stress_summary, run_stress
from dfio.simulation.stress_plots import write_stress_figures

COSTS = load_cost_config()


def quiet(*_):
    pass


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase7")
    full = small_panel()
    segments = pd.DataFrame({"item_id": full.items.astype(str), "cat_id": full.cat_ids, "demand_class_weekly": "smooth", "abc_class": list("ABC") * 4})
    bt, sim, cfg = configs(root)
    policy = dataclasses.replace(load_policy_config(), policy_dir=root / "policy", simulation_dir=root / "sim", regression_dir=root / "none", fill_class="smooth")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("dfio.forecasting.lgbm.load_lgbm_config", lambda: small_config(root / "cache"))
        train_all(full, bt, SEG)
        run_optimize(full, segments, sim, bt, SEG, COSTS, policy, log=quiet)
        run_policies(full, segments, sim, COSTS, policy, log=quiet, regression=False)
        data, known = split(full)
        args = (data, known, segments, sim, bt, SEG, COSTS, policy)
        yield root, args, cfg, run_stress(*args, cfg, log=quiet)


def test_regression_and_run_count(world):
    _, _, cfg, rep = world
    assert len(rep.regression) == 4 and sum("identical" in x for x in rep.regression) == 4
    assert rep.n_simulations == 4 * (3 * 2 * cfg.n_seeds + 3 + cfg.n_seeds)
    c = rep.tables["comparisons"]
    fixed = c[(c["design"] == "fixed") & (c["scenario"] == "base") & (c["policy_a"] == "NV") & (c["policy_b"] == "U95")]
    old = pd.read_parquet(world[1][7].simulation_dir / "comparisons.parquet")
    old = old[(old["policy_a"] == "NV") & (old["policy_b"] == "U95") & (old["driver_a"] == "lgbm") & (old["driver_b"] == "lgbm")]
    for w in (0.0, 0.5):
        want = old[old["write_off_share"] == w]["difference"].iloc[0]
        assert fixed.loc[fixed["write_off_share"] == w, "difference"].iloc[0] == pytest.approx(want, rel=1e-12)


def test_changed_phase_6_outputs_stop_the_run(world, tmp_path):
    _, args, cfg, _ = world
    policy = args[7]
    for name in ("daily/driver=lgbm_policy=NV.parquet", "item_costs.parquet"):
        import shutil

        copy = tmp_path / name.replace("/", "_")
        shutil.copytree(policy.simulation_dir, copy)
        t = pd.read_parquet(copy / name)
        t.loc[t.index[(t["policy"] == "RSS") & (t["driver"] == "lgbm")][0] if "policy" in t else 5, "lost"] += 1
        t.to_parquet(copy / name)
        out = dataclasses.replace(cfg, output_dir=copy / "out")
        with pytest.raises(RegressionError):
            run_stress(*args[:7], dataclasses.replace(policy, simulation_dir=copy), out, log=quiet)
        assert not (copy / "out").exists()  # nothing is written


def test_every_policy_meets_the_same_lead_times(world, monkeypatch):
    """Record the lead times handed to the engine: one set per seed, the same in every batch."""
    _, args, cfg, _ = world
    seen = []

    def spy(demand, target, entry, r, lt, reorder=None, lead=None):
        if lead is not None and lead.ndim == 1:
            seen.append((target.shape[0], tuple(lead)))
        return simulate(demand, target, entry, r, lt, reorder, lead)

    monkeypatch.setattr(stress, "simulate", spy)
    run_stress(*args, dataclasses.replace(cfg, output_dir=cfg.output_dir.with_name("spy")), log=quiet)
    random = [x for x in seen if set(x[1]) != {7}]
    assert all(k == 4 for k, _ in seen)  # the four policies share one call
    count = pd.Series([x[1] for x in random]).value_counts()
    leads = pd.read_parquet(cfg.output_dir / "lead_times.parquet").drop(columns="seed").to_numpy()
    varied = {tuple(x) for x in leads if set(x) != {7}}
    assert set(count.index) == varied and (count >= 6).all() and (count % 6 == 0).all()  # 3 scenarios x 2 planners


def test_tables_are_consistent(world):
    _, _, cfg, rep = world
    t = rep.tables
    s = t["summary"]
    keys = ["design", "scenario", "planner", "policy"]
    for col in ("total_0", "total_50", "on_hand_cost", "transit_cost", "lost_units"):
        x = s.groupby([*keys, "slice_dim"])[col].sum().unstack()
        assert np.allclose(x, x[["all"]].to_numpy())
    mean = t["runs"].groupby(keys)["total_50"].mean()
    assert np.allclose(mean, s[s["slice_dim"] == "all"].set_index(keys)["total_50"].sort_index())
    c = t["comparisons"]
    assert np.allclose(c["difference"], c["cost_a"] - c["cost_b"]) and (c["ci_low"] <= c["ci_high"]).all()
    for r in t["criteria"].itertuples():
        m = c[(c["design"] == "random") & (c["planner"] == "unaware") & (c["write_off_share"] == 0) & (c["scenario"] == r.scenario)
              & (c["policy_a"] == r.policy_a) & (c["policy_b"] == r.policy_b)].iloc[0]  # fmt: skip
        assert (r.difference, r.ci_high) == (m["difference"], m["ci_high"]) and r.passed == (m["ci_high"] < 0)
    a = t["aware_unaware"]
    assert len(a) == 3 * 4 * 2 and np.allclose(a["difference"], a["cost_aware"] - a["cost_unaware"])
    w = t["worst"]
    assert (w["worst_cost"] >= w["mean_cost"] - 1e-9)[w["ranking"] == "own"].all()
    assert (w[w["ranking"] == "common"].groupby("scenario")["seeds"].nunique() == 1).all()
    cov = t["coverage"]
    assert cov["coverage"].between(0, 1).all() and cov[cov["window"] == "21d"]["n_reviews"].max() == 5  # the sixth would reach past the data
    assert "stress: OK" in format_stress_summary(rep)


def test_later_sales_change_nothing_before_them(world):
    """Sales after the last review only change what happens after it: the targets stay the same."""
    root, args, cfg, rep = world
    data = args[0]
    changed = dataclasses.replace(data, sales=scramble_after(data.sales, LAST))
    from dfio.inventory.stress_policies import planner_weights, stress_targets
    from dfio.simulation.stress_forecast import fit_scenario

    sim, bt, policy = args[3], args[4], args[7]
    price = data.price[:, [r - 1 for r in sim.reviews]].astype(float)
    out = []
    for d in (data, changed):
        base = fit_scenario(d, args[1], "base", sim, cfg, bt, SEG)
        up = fit_scenario(d, args[1], "up", sim, cfg, bt, SEG, base)
        out.append([stress_targets(cfg.policies, p.dists, planner_weights("aware", cfg.lead_probs), p.entered, p.dormant, price, COSTS, policy, 7) for p in (base, up)])
    assert all((a == b).all() for x, y in zip(*out) for a, b in zip(x, y))


def test_rerun_is_byte_identical_and_figures(world, tmp_path):
    _, args, cfg, _ = world
    again = dataclasses.replace(cfg, output_dir=tmp_path / "again")
    run_stress(*args, again, log=quiet)
    files = sorted(p.relative_to(cfg.output_dir) for p in cfg.output_dir.rglob("*.*"))
    assert len(files) > 15
    for f in files:
        assert (cfg.output_dir / f).read_bytes() == (again.output_dir / f).read_bytes(), f
    paths = write_stress_figures(cfg.output_dir, tmp_path / "fig")
    assert len(paths) == 4 and all(p.stat().st_size > 5000 for p in paths)


def test_holdout_in_the_panel_is_refused(world):
    _, args, cfg, _ = world
    bt = dataclasses.replace(args[4], holdout_start=args[0].n_days)
    with pytest.raises(ValueError, match="holdout"):
        run_stress(*args[:4], bt, *args[5:], cfg, log=quiet)


def test_cli_without_results(tmp_path, capsys):
    assert main(["stress", "--figures-only", "--output-dir", str(tmp_path)]) == 1
    assert "no tables" in capsys.readouterr().err
