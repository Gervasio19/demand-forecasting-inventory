"""Checks that run on the demo data (always) and on the M5 app data (integration)."""

import dataclasses

import pandas as pd

from dfio.app.core import recost

KEYS = ["family", "planner", "budget", "policy"]


def assert_recosting_is_exact(app):
    q, stored = app.table("scenarios"), app.table("stored_costs")
    for share in (0.0, 0.5):
        inputs = dataclasses.replace(app.base_inputs, write_off=dict.fromkeys(q["cat_id"].unique(), share))
        mine = pd.concat([q, recost(q, inputs)], axis=1).groupby(KEYS)[["total", "stock_on_hand", "served", "demand", "ok_weeks", "weeks"]].sum()
        saved = stored[stored["write_off_share"] == share].set_index(KEYS).reindex(mine.index)
        assert len(mine) == 35 and saved["total"].notna().all()
        assert (mine["total"] / saved["total"] - 1).abs().max() < 1e-12 and (mine["stock_on_hand"] / saved["on_hand_cost"] - 1).abs().max() < 1e-12
        assert (mine["served"] / mine["demand"] - saved["fill_rate"]).abs().max() < 1e-12 and (mine["ok_weeks"] / mine["weeks"] - saved["csl"]).abs().max() < 1e-12


def assert_no_holdout_sales(app):
    """Sales stop the day before the holdout, and no other file carries a day or a sales column."""
    holdout = pd.Timestamp(app.manifest["holdout_start"])
    assert app.dates[-1] == holdout - pd.Timedelta(days=1) and app.sales().shape == (app.manifest["n_items"], len(app.dates))
    assert max(map(pd.Timestamp, app.reviews)) + pd.Timedelta(days=14) < holdout
    assert sorted(p.relative_to(app.folder).as_posix() for p in app.folder.rglob("*.*")) == sorted([*app.manifest["files"], "manifest.json"])
    for f in app.manifest["files"]:
        if f.endswith(".parquet"):
            t = pd.read_parquet(app.folder / f)
            assert not {"sales", "actual", "date", "y"} & set(t.columns) and not any(pd.api.types.is_datetime64_any_dtype(t[c]) for c in t), f
