"""End-to-end simulation on a small synthetic panel: outputs, consistency, determinism, figures."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from helpers import make_backtest_data

from dfio.config import load_backtest_config, load_segment_config, load_simulation_config
from dfio.simulation.pipeline import TABLES, format_simulation_summary, run_simulation
from dfio.simulation.plots import write_figures

SEG = load_segment_config()
N_ITEMS, N_DAYS = 9, 304


def _panel():
    rng = np.random.default_rng(5)
    rate = rng.uniform(0.2, 5, (N_ITEMS, 1)) * (1 + 0.3 * np.sin(2 * np.pi * np.arange(N_DAYS) / 7))
    s = rng.poisson(rate)
    s[:, 0] = 1
    s[3, 200:265] = 0  # goes dormant inside the KPI window, restarts later
    s[8, :180] = 0  # enters late
    s[8, 180] = 2
    s[:, 210] = 0
    return make_backtest_data(s, closed_days=[210], launch_day={8: 170})


def _run(out, **kw):
    cfg = dataclasses.replace(
        load_simulation_config(), output_dir=out, first_review=150, last_review=290, warmup_weeks=4,
        warmup_sensitivity_weeks=2, n_jobs=1, bootstrap_resamples=50, **kw,
    )  # fmt: skip
    bt = dataclasses.replace(load_backtest_config(), output_dir=out / "no_backtest")
    data = _panel()
    segments = pd.DataFrame(
        {
            "item_id": data.items.astype(str),
            "cat_id": data.cat_ids,
            "abc_class": list("AABBCCAAB"),
            "demand_class_weekly": ["smooth", "lumpy", "smooth"] * 3,
        }
    )
    return cfg, run_simulation(data, segments, cfg, bt, SEG, log=lambda *_: None)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("sim") / "simulation")


def test_all_outputs_are_written(result):
    cfg, rep = result
    for t in (*TABLES, "targets"):
        assert (cfg.output_dir / f"{t}.parquet").is_file()
    for sub in ("cycles", "daily"):
        assert sorted(p.name for p in (cfg.output_dir / sub).iterdir()) == sorted(f"driver={d}.parquet" for d in cfg.drivers)
    assert not cfg.output_dir.with_name("simulation.tmp").exists()
    assert "simulate: OK" in format_simulation_summary(rep, cfg)


def test_slices_add_up_to_the_total(result):
    cfg, rep = result
    k = rep.tables["kpis"]
    for col in ("demand_units", "lost_units", "avg_on_hand", "avg_value", "n_orders", "n_cycles"):
        by_dim = k.groupby(["driver", "tau", "slice_dim"])[col].sum().unstack()
        for dim in cfg.slices:
            assert np.allclose(by_dim[dim], by_dim["all"])
    d = rep.tables["dormant"]
    split = d[d["group"] != "dormant_all"].groupby(["driver", "tau"])["demand_units"].sum()
    total = k[k["slice_dim"] == "all"].set_index(["driver", "tau"])["demand_units"]
    assert (split.sort_index() == total.sort_index()).all()


def test_service_and_stock_rise_with_the_target(result):
    k = result[1].tables["kpis"]
    for _, g in k[k["slice_dim"] == "all"].groupby("driver"):
        g = g.sort_values("tau")
        assert (g["avg_on_hand"].diff().dropna() >= 0).all() and (g["fill_rate"].diff().dropna() >= 0).all()
        assert (g["csl"] >= g["coverage"]).all()


def test_daily_ledger_agrees_with_the_cycles(result):
    cfg, _ = result
    daily = pd.read_parquet(cfg.output_dir / "daily" / "driver=ses.parquet")
    cyc = pd.read_parquet(cfg.output_dir / "cycles" / "driver=ses.parquet")
    c = cyc[np.isclose(cyc["tau"], cfg.headline_level) & (cyc["item_id"].astype(str) == "FOODS_1_000")].iloc[10]
    lo = c["review"] + pd.Timedelta(days=8)
    days = daily[(daily["item_id"].astype(str) == "FOODS_1_000") & daily["date"].between(lo, lo + pd.Timedelta(days=6))]
    assert len(days) == 7
    assert (days["lost"].sum(), days["served"].sum(), days["on_hand"].sum()) == (c["lost"], c["served"], c["on_hand_days"])


def test_dormant_item_is_followed(result):
    s = result[1].tables["spells"]
    assert set(s["item_id"]) == {"FOODS_1_003"}
    assert (s["stock_start"] == s[["sold_in_spell", "sold_later", "still_on_hand"]].sum(axis=1)).all()


def test_rerun_is_byte_identical(result, tmp_path):
    cfg, _ = result
    cfg2, _ = _run(tmp_path / "simulation")
    files = sorted(p.relative_to(cfg.output_dir) for p in cfg.output_dir.rglob("*.parquet"))
    assert len(files) == len(TABLES) + 1 + 2 * len(cfg.drivers)
    for f in files:
        assert (cfg.output_dir / f).read_bytes() == (cfg2.output_dir / f).read_bytes(), f


def test_figures_are_written(result, tmp_path):
    cfg, _ = result
    paths = write_figures(cfg.output_dir, tmp_path, cfg.headline_level, cfg.levels, cfg.reference)
    assert len(paths) == 4 and all(p.stat().st_size > 10_000 for p in paths)


def test_single_driver_run_has_no_comparison(tmp_path):
    _, rep = _run(tmp_path / "one", drivers=("ses",))
    assert rep.verdicts == {} and rep.tables["tradeoff"].empty


def test_cli_figures_only_without_tables_fails(tmp_path, capsys):
    import yaml

    from dfio.__main__ import main
    from dfio.config import DEFAULT_SIMULATION_CONFIG

    raw = yaml.safe_load(DEFAULT_SIMULATION_CONFIG.read_text())
    raw["outputs"]["dir"] = str(tmp_path / "none")
    path = tmp_path / "sim.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert main(["simulate", "--figures-only", "--simulation-config", str(path)]) == 1
    assert "FAILED" in capsys.readouterr().err
