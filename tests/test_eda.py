"""EDA estimators on synthetic data with known answers, and figure determinism."""

import hashlib

import numpy as np
import pandas as pd
import pytest
from helpers import make_long

from dfio.analysis import eda
from dfio.analysis import plots as P
from dfio.analysis.panel import to_panel


def synthetic_daily(snap_uplift=0.12, n_days=730, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2012-01-01", periods=n_days, freq="D")
    dow_eff = np.array([0.0, -0.1, -0.15, -0.1, 0.0, 0.25, 0.3])[dates.dayofweek]
    snap = (dates.day <= 10).astype(int)
    log_mu = np.log(1000) + dow_eff + np.log1p(snap_uplift) * snap + rng.normal(0, 0.05, n_days)
    frames = []
    for cat in ("FOODS", "HOBBIES", "HOUSEHOLD"):
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "cat_id": cat,
                    "wm_yr_wk": 0,
                    "sales": np.exp(log_mu).round().astype(int),
                    "snap": snap.astype(bool),
                    "event_name_1": None,
                    "event_type_1": None,
                    "event_type_2": None,
                    "is_closed": False,
                }
            )
        )
    d = pd.concat(frames, ignore_index=True)
    d.loc[d["date"].dt.strftime("%m-%d") == "02-14", ["event_name_1", "event_type_1"]] = ["Valentines", "Cultural"]
    return d


def test_uplift_recovers_known_snap_effect():
    up = eda.estimate_uplift(synthetic_daily(0.12), hac_maxlags=14, pre_event_days=3)
    snap = up[(up["cat_id"] == "FOODS") & (up["term"] == "snap")].iloc[0]
    assert snap["uplift"] == pytest.approx(0.12, abs=0.02)
    assert snap["ci_low"] < 0.12 < snap["ci_high"]
    none = eda.estimate_uplift(synthetic_daily(0.0), hac_maxlags=14, pre_event_days=3)
    assert abs(none.loc[none["term"] == "snap", "uplift"]).max() < 0.02


def test_dow_profile_index_averages_to_one():
    prof = eda.dow_profile(synthetic_daily())
    assert list(prof.index) == eda.WEEKDAYS
    assert prof.mean().to_numpy() == pytest.approx([1, 1, 1])
    assert prof["FOODS"].idxmax() == "Sun"


def test_aggregation_shrinks_noise_and_zeros():
    rng = np.random.default_rng(0)
    series = {f"FOODS_1_{i:03d}": list(rng.poisson(0.7, 400)) for i in range(30)}
    long = make_long(series)
    panel = to_panel(long)
    groups = long[["item_id", "dept_id", "cat_id"]].drop_duplicates("item_id")
    agg = eda.aggregation_effect(panel, np.zeros(panel.shape[1], bool), groups).set_index("level")
    assert agg.loc["item", "median_zero_share"] > 0.4 and agg.loc["store", "median_zero_share"] == 0
    assert agg.loc["store", "median_cv"] < agg.loc["item", "median_cv"] / 4  # ~ 1/sqrt(30)


def test_price_change_summary_counts_and_temporary():
    weeks = list(range(11101, 11111))
    price = [2.0, 2.0, 1.5, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5, 2.5]  # temp cut, then permanent rise
    p = pd.DataFrame({"item_id": "FOODS_1_001", "cat_id": "FOODS", "wm_yr_wk": weeks, "price": price})
    p["prev_price"] = p["price"].shift()
    summary, changes = eda.price_change_summary(p)
    assert len(changes) == 3  # 2.0->1.5, 1.5->2.0, 2.0->2.5
    first = changes.iloc[0]
    assert first["pct_change"] == pytest.approx(-0.25) and first["temporary"]
    assert not changes.iloc[-1]["temporary"]
    assert summary.loc["FOODS", "n_changes"] == 3


def test_extreme_spikes():
    s = [1] * 100
    s[50] = 40
    panel = to_panel(make_long({"FOODS_1_001": s}))
    sp = eda.extreme_spikes(panel, np.zeros(100, bool), pd.DataFrame({"item_id": ["FOODS_1_001"], "cat_id": ["FOODS"]}))
    assert len(sp) == 1 and sp.iloc[0]["sales"] == 40


def test_figures_are_deterministic(tmp_path):
    prof = eda.dow_profile(synthetic_daily())
    paths = [P.save_figure(P.plot_dow_profile(prof), tmp_path / f"f{i}.png") for i in range(2)]
    h = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    assert h[0] == h[1]
    assert b"Software" not in paths[0].read_bytes()[:400]
