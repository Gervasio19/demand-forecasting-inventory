"""Shocks, the holdout-free loader and forecasts with frozen models (D162-D164, D171)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from helpers import make_long
from lgbm_helpers import ANCHOR, SEG, small_config, small_panel
from stress_helpers import LAST, configs, known_from, scramble_after, split, train_all

from dfio.config import load_backtest_config, load_data_config, load_stress_config
from dfio.evaluation import known as known_module
from dfio.evaluation.data import build_backtest_data, future_at, history_at
from dfio.evaluation.known import load_known_inputs
from dfio.forecasting.base import ForecastSpec, WindowBlock
from dfio.forecasting.frozen import FrozenLightGBM, FrozenModelError, window_spec
from dfio.forecasting.registry import build_model
from dfio.simulation.shocks import shock_units, shocked_sales
from dfio.simulation.stress_forecast import DIST_FIELDS, _fit, fit_scenario

LEVELS = (0.5, 0.9, 0.95)


# ---------------------------------------------------------------- shocks


def test_shock_changes_only_its_window_and_mirrors_itself():
    cfg = load_stress_config()
    s = np.random.default_rng(0).poisson(2.0, (300, 1913)).astype(np.int32)
    closed = np.zeros(1913, bool)
    up, down = (shocked_sales(s, closed, cfg, x) for x in ("up", "down"))
    window = np.zeros(1913, bool)
    window[1689:1717] = True
    assert window.sum() == 28 and (up[:, ~window] == s[:, ~window]).all() and (down[:, ~window] == s[:, ~window]).all()
    assert (up - s == s - down).all() and ((up - s)[:, window] == shock_units(s, cfg)).all()
    assert (up[s == 0] == 0).all() and (down >= 0).all() and up.dtype == s.dtype
    assert abs(up[:, window].sum() / s[:, window].sum() - 1.3) < 0.01
    assert shocked_sales(s, closed, cfg, "base") is s and (up == shocked_sales(s, closed, cfg, "up")).all()
    closed[1700] = True
    with pytest.raises(ValueError, match="closure day"):
        shocked_sales(s, closed, cfg, "up")


# ---------------------------------------------------------------- loader


@pytest.fixture()
def files(tmp_path):
    n_days, holdout = 60, 41
    rng = np.random.default_rng(1)
    long = make_long({f"FOODS_1_{i:03d}": rng.integers(0, 9, n_days).tolist() for i in range(4)}, launch_day={"FOODS_1_002": 5})
    long["snap"], long["event_name_1"], long["event_type_1"] = long["date"].dt.day <= 10, None, None
    long.loc[long["date"].dt.day == 14, ["event_name_1", "event_type_1"]] = ["Fest", "Cultural"]
    closures = pd.DataFrame({"date": pd.to_datetime(["2011-02-10", "2011-03-20"])})  # the second is inside the holdout
    paths = {k: tmp_path / f"{k}.parquet" for k in ("long", "closures", "segments")}
    long.to_parquet(paths["long"])
    closures.to_parquet(paths["closures"])
    pd.DataFrame({"item_id": ["x"]}).to_parquet(paths["segments"])
    d = dataclasses.replace(load_data_config(), sales_long_path=paths["long"], n_days=n_days)
    s = dataclasses.replace(SEG, closure_days_path=paths["closures"], item_segments_path=paths["segments"])
    return d, s, dataclasses.replace(load_backtest_config(), holdout_start=holdout), long, closures


def test_loader_equals_the_old_panel_and_never_sees_holdout_sales(files, monkeypatch):
    d, s, bt, long, closures = files
    reads, real = [], pd.read_parquet

    def spy(path, *a, **kw):
        out = real(path, *a, **kw)
        reads.append((kw.get("columns"), out))
        return out

    monkeypatch.setattr(known_module.pd, "read_parquet", spy)
    data, known, _ = load_known_inputs(d, s, bt, 54)
    cut = pd.Timestamp("2011-01-29") + pd.Timedelta(days=40)
    with_sales = [f for c, f in reads if c is None or "sales" in c]
    assert len([f for f in with_sales if "sales" in f]) == 1 and all(f["date"].max() < cut for f in with_sales if "sales" in f)

    runs = pd.DataFrame({"item_id": pd.Series([], dtype=str), "run_type": pd.Categorical([], categories=["stockout", "dormant"]),
                         "start_date": pd.Series([], dtype="datetime64[ns]"), "end_date": pd.Series([], dtype="datetime64[ns]")})  # fmt: skip
    old = build_backtest_data(long, closures, runs, 41)
    for f in ("sales", "active", "price", "closed", "cat_ids", "dept_ids"):
        a, b = getattr(data, f), getattr(old, f)
        assert a.dtype.kind == b.dtype.kind and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), f
    assert data.items.equals(old.items) and data.dates.equals(old.dates)
    for f in ("is_closed", "snap", "event_name", "event_type"):
        assert np.array_equal(getattr(data.days, f), getattr(old.days, f)), f
    assert len(known.dates) == 54 and known.price.shape == (4, 54) and not known.closed[40:].any()  # 20 March came from sales

    poisoned = long.copy()
    poisoned.loc[poisoned["date"] >= cut, "sales"] = 999
    poisoned.to_parquet(d.sales_long_path)
    again, known2, _ = load_known_inputs(d, s, bt, 54)
    assert (again.sales == data.sales).all() and np.array_equal(known.price, known2.price, equal_nan=True)


# ---------------------------------------------------------------- frozen forecasts


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("frozen")
    full = small_panel()
    bt, sim, cfg = configs(root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("dfio.forecasting.lgbm.load_lgbm_config", lambda: small_config(root / "cache"))
        train_all(full, bt, SEG)
        data, ahead = split(full)
        base = fit_scenario(data, ahead, "base", sim, cfg, bt, SEG)
        yield root, full, data, ahead, bt, sim, cfg, base


def models_on_disk(root):
    return sorted(p.name for p in (root / "cache" / "models").iterdir())


def test_14_day_part_equals_the_phase_5_forecast(world):
    _, full, data, ahead, bt, sim, cfg, base = world
    model = build_model("lgbm", bt)
    for r, t in enumerate(sim.reviews):
        sl = history_at(full, t, "base", SEG)
        fc = model.fit_predict(sl.history, future_at(full, t, 14, sl.rows), ForecastSpec(14, LEVELS, (WindowBlock("14d", 1, 0, 14),)))
        for f in DIST_FIELDS:
            assert (getattr(base.dists[0], f)[sl.rows, r] == getattr(fc.window_dist, f)[:, 0]).all(), (t, f)
        assert (base.dormant[sl.rows, r] == sl.dormant_at_origin).all() and base.entered[:, r].sum() == len(sl.rows)


def test_shock_uses_the_old_models_and_new_features(world):
    root, _, data, ahead, bt, sim, cfg, base = world
    before = models_on_disk(root)
    up = fit_scenario(data, ahead, "up", sim, cfg, bt, SEG, base)
    assert models_on_disk(root) == before  # nothing was trained
    early = np.array(sim.reviews) < cfg.shock_first
    assert early.sum() == 1 and (up.dists[0].mean[:, early] == base.dists[0].mean[:, early]).all()
    assert (up.dists[0].mean[:, ~early] != base.dists[0].mean[:, ~early]).any()
    assert (up.sales >= base.sales).all() and up.sales.sum() > base.sales.sum()
    late = [t for t in sim.reviews if t >= ANCHOR + 28]
    assert late  # these reviews need the model whose cutoff lies after the shock
    with pytest.raises(FrozenModelError, match="never trains"):
        _fit(dataclasses.replace(data, sales=up.sales), ahead, late[:1], cfg, LEVELS, bt, SEG, {})


@pytest.mark.parametrize("scenario", ["base", "up", "down"])
def test_sales_after_the_review_do_not_matter(world, scenario):
    _, _, data, ahead, bt, sim, cfg, base = world
    panel = base if scenario == "base" else fit_scenario(data, ahead, scenario, sim, cfg, bt, SEG, base)
    current = dataclasses.replace(data, sales=panel.sales)
    remap = {}
    if scenario != "base":
        from dfio.forecasting.frozen import model_remap

        h = [history_at(x, LAST, "base", SEG).history for x in (data, current)]
        remap = model_remap(build_model("lgbm", bt), *h, cfg.shock_first)
    for t in (ANCHOR + 7, ANCHOR + 28):
        changed = dataclasses.replace(current, sales=scramble_after(current.sales, t))
        ((_, rows, dormant, dist, _),) = _fit(changed, ahead, [t], cfg, sim.all_levels, bt, SEG, remap)
        r = list(sim.reviews).index(t)
        assert (dormant == panel.dormant[rows, r]).all()
        for i in range(3):
            for f in DIST_FIELDS:
                assert (getattr(dist, f)[:, i] == getattr(panel.dists[i], f)[rows, r]).all()


def test_missing_models_and_unknown_days_fail(world, tmp_path):
    _, full, data, ahead, bt, sim, cfg, _ = world
    sl = history_at(data, ANCHOR, "base", SEG)
    empty = FrozenLightGBM.of(build_model("lgbm", bt).with_config(cache_dir=tmp_path))
    with pytest.raises(FrozenModelError):
        empty.fit_predict(sl.history, known_from(full).future(ANCHOR, 28, sl.rows), window_spec((14, 17, 21), LEVELS))
    with pytest.raises(ValueError, match="calendar may be read"):
        ahead.future(400, 28, sl.rows)
