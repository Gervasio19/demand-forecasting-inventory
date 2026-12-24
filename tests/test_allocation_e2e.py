"""allocate on a synthetic panel: regression, budget, common lead times, determinism (D193-D205)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from lgbm_helpers import SEG, small_config, small_panel
from stress_helpers import ANCHOR, LAST, configs, split, train_all

from dfio.__main__ import main
from dfio.config import load_allocation_config, load_cost_config, load_policy_config
from dfio.inventory.allocation import METHODS
from dfio.inventory.optimize import run_optimize
from dfio.simulation import allocation_loop as loop
from dfio.simulation import allocation_run as run_module
from dfio.simulation.allocation_plots import write_allocation_figures
from dfio.simulation.allocation_run import References, format_allocation_summary, run_allocation
from dfio.simulation.policy_pipeline import RegressionError, run_policies
from dfio.simulation.stress import run_stress

COSTS = load_cost_config()


def quiet(*_):
    pass


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase8")
    full = small_panel()
    segments = pd.DataFrame({"item_id": full.items.astype(str), "cat_id": full.cat_ids, "demand_class_weekly": "smooth", "abc_class": list("ABC") * 4})
    bt, sim, stress = configs(root)
    policy = dataclasses.replace(load_policy_config(), policy_dir=root / "policy", simulation_dir=root / "sim", regression_dir=root / "none", fill_class="smooth")
    seg = dataclasses.replace(SEG, abc_window_weeks=20)
    cfg = dataclasses.replace(load_allocation_config(), output_dir=root / "phase8", regression_dir=stress.output_dir, abc_until=ANCHOR, n_jobs=1)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("dfio.forecasting.lgbm.load_lgbm_config", lambda: small_config(root / "cache"))
        train_all(full, bt, SEG)
        run_optimize(full, segments, sim, bt, SEG, COSTS, policy, log=quiet)
        run_policies(full, segments, sim, COSTS, policy, log=quiet, regression=False)
        data, known = split(full)
        args = (data, known, segments, sim, bt, seg, COSTS, policy, stress)
        run_stress(data, known, segments, sim, bt, SEG, COSTS, policy, stress, log=quiet)
        refs = References(stress.output_dir, policy.policy_dir / "coverage.parquet", None)
        yield args, cfg, refs, run_allocation(*args, cfg, refs, log=quiet)


def test_unconstrained_uni_is_the_aware_nv_of_phase_7(world):
    args, _, _, rep = world
    assert any("unconstrained UNI = aware NV" in x for x in rep.regression) and any("coverage of 7d, 14d identical" in x for x in rep.regression)
    old = pd.read_parquet(args[8].output_dir / "summary.parquet")
    old = old[(old["scenario"] == "base") & (old["planner"] == "aware") & (old["policy"] == "NV") & (old["slice_dim"] == "all")].iloc[0]
    new = rep.tables["summary"]
    new = new[(new["budget"] == "none") & (new["policy"] == "UNI") & (new["slice_dim"] == "all")].iloc[0]
    for col in ("total_0", "total_50", "fill_rate", "csl", "on_hand_cost", "transit_cost"):
        assert new[col] == old[col]


def test_every_configuration_ran_once_per_seed(world):
    args, _, _, rep = world
    count = rep.tables["runs"].groupby(["budget", "policy"])["seed"].nunique()
    assert len(count) == 28 and (count == args[8].n_seeds).all() and rep.n_simulations == 28 * args[8].n_seeds
    assert set(rep.tables["runs"]["policy"]) == set(METHODS)


def test_no_order_breaks_the_budget_and_use_is_reported(world):
    t = world[3].tables["trace"]
    bought = t["used"] > t["held"] + 1e-9
    assert (t["used"][bought] <= t["budget_usd"][bought] + 1e-5).all()
    assert (t["used"][t["over"]] == t["held"][t["over"]]).all() and (t["held"][t["over"]] > t["budget_usd"][t["over"]]).all()
    b = world[3].tables["budget"].set_index(["budget", "policy"])
    assert (b["used_share"].drop("none") <= 1.2).all() and b.loc[("60", "UNI"), "budget_usd"] == pytest.approx(0.6 * world[3].full_budget)
    kpi = t[(t["budget"] == "none") & (t["policy"] == "UNI") & (t["review"] >= t["review"].min() + pd.Timedelta(days=7))]
    assert kpi["used"].mean() == pytest.approx(world[3].full_budget)  # two weeks of warm-up: the second review governs the first KPI week


def test_a_plan_above_the_budget_is_caught(world, monkeypatch):
    args, cfg, refs, _ = world
    real = loop.allocate

    def generous(order, steps, position, cost, budget):
        return real(order, steps, position, cost, budget * 1.3)

    monkeypatch.setattr(loop, "allocate", generous)
    with pytest.raises(loop.BudgetError):
        run_allocation(*args, dataclasses.replace(cfg, output_dir=cfg.output_dir.with_name("bad")), refs, log=quiet)
    assert not cfg.output_dir.with_name("bad").exists()


def test_changed_phase_7_results_stop_the_run(world, tmp_path):
    import shutil

    args, cfg, refs, _ = world
    for name, col in (("targets.parquet", "target_NV"), ("coverage.parquet", "coverage"), ("items/design=random_scenario=base_planner=aware.parquet", "lost")):
        copy = tmp_path / col
        shutil.copytree(refs.phase7, copy)
        t = pd.read_parquet(copy / name)
        rows = t.index[(t["scenario"] == "base") & (t["planner"] == "aware")] if "planner" in t else t.index[t["policy"] == "NV"] if "policy" in t else t.index
        t.loc[rows[1], col] += 1
        t.to_parquet(copy / name)
        with pytest.raises(RegressionError):
            run_allocation(*args, dataclasses.replace(cfg, output_dir=copy / "out"), dataclasses.replace(refs, phase7=copy), log=quiet)
        assert not (copy / "out").exists()


def test_criterion_and_comparisons_are_consistent(world):
    _, cfg, _, rep = world
    c, s = rep.tables["comparisons"], rep.tables["summary"]
    total = s[s["slice_dim"] == "all"].set_index(["budget", "policy"])
    for r in c.itertuples():
        col = f"total_{100 * r.write_off_share:.0f}"
        assert r.difference == pytest.approx(total.loc[(r.budget, r.policy_a), col] - total.loc[(r.budget, r.policy_b), col], abs=1e-6)
    a1 = rep.tables["criteria"]
    assert list(a1["budget"]) == ["60", "70", "80", "90"] and (a1["passed"] == (a1["ci_high"] < 0)).all()
    assert (a1["worth_it_in_practice"] == (a1["relative"] <= -0.01)).all()
    text = format_allocation_summary(rep)
    assert "A1 " in text and "allocate: OK" in text


def test_floor_and_shadow_price_are_recorded(world):
    b = world[3].tables["budget"].set_index(["budget", "policy"])
    assert b["floor_mean"].notna().groupby("policy").any().to_dict() == {m: m == "CYC-MIN" for m in METHODS}
    price = b.xs("CYC", level="policy")["shadow_price"]
    assert price["60"] > price["90"] > 0 and price["none"] == 0
    for m in ("UNI", "PROP", "ABC"):  # their order keys are not dollars
        assert b.xs(m, level="policy")["shadow_price"].isna().all()
    tau = b.xs("UNI", level="policy")["implied_tau"]
    assert 0 < tau["60"] < tau["90"] < 0.992 and np.isnan(tau["none"])


def test_rerun_is_byte_identical_with_two_workers_and_figures(world, tmp_path, monkeypatch):
    args, cfg, refs, rep = world
    # the small model settings are patched in this process only, so just the simulations use workers
    fit = run_module.fit_scenario
    monkeypatch.setattr(run_module, "fit_scenario", lambda d, k, s, sim, st, *a: fit(d, k, s, sim, dataclasses.replace(st, n_jobs=1), *a))
    again = dataclasses.replace(cfg, output_dir=tmp_path / "again", n_jobs=2)
    run_allocation(*args, again, refs, log=quiet)
    files = sorted(p.relative_to(rep.out_dir) for p in rep.out_dir.rglob("*.*"))
    assert len(files) == 13 and not (rep.out_dir / "_orders").exists()
    for f in files:
        assert (rep.out_dir / f).read_bytes() == (again.output_dir / f).read_bytes(), f
    paths = write_allocation_figures(rep.out_dir, tmp_path / "fig")
    assert len(paths) == 4 and all(p.stat().st_size > 5000 for p in paths)


def test_holdout_in_the_panel_is_refused(world):
    args, cfg, refs, _ = world
    bt = dataclasses.replace(args[4], holdout_start=args[0].n_days)
    with pytest.raises(ValueError, match="holdout"):
        run_allocation(*args[:4], bt, *args[5:], cfg, refs, log=quiet)


def test_cli_without_results(tmp_path, capsys):
    assert main(["allocate", "--figures-only", "--output-dir", str(tmp_path)]) == 1
    assert "no tables" in capsys.readouterr().err


def test_last_day_is_before_the_synthetic_holdout():
    assert LAST > ANCHOR and np.isfinite(ANCHOR)
