"""App data: identical to the engine, no holdout sales, refused when incomplete (D218, D223, D225)."""

import json
import shutil

import pytest
from app_helpers import assert_no_holdout_sales, assert_recosting_is_exact

from dfio.__main__ import main
from dfio.app.build import check_orders
from dfio.app.store import ArtifactError, open_store
from dfio.config import REPO_ROOT
from dfio.simulation.policy_pipeline import RegressionError

DEMO = REPO_ROOT / "app" / "demo_data"


@pytest.fixture
def copy(tmp_path):
    shutil.copytree(DEMO, tmp_path / "app")
    return tmp_path / "app"


def test_order_list_equals_the_engine_for_every_week_and_state():
    assert "27 reviews x 5 stock situations" in check_orders(DEMO)


def test_a_changed_engine_order_is_caught(copy):
    import pandas as pd

    f = sorted((copy / "weeks").iterdir())[3]
    w = pd.read_parquet(f)
    w.loc[w["entered"].to_numpy().argmax(), "engine_80"] += 1
    w.to_parquet(f)
    with pytest.raises(RegressionError, match="stock situation 80"):
        check_orders(copy)


def test_recosting_at_base_inputs_returns_the_stored_costs():
    assert_recosting_is_exact(open_store(DEMO))


def test_no_holdout_sales_in_any_artifact():
    assert_no_holdout_sales(open_store(DEMO))


def test_dormant_days_use_nothing_after_the_review():
    """Same result as the detector run on sales that end on the review day."""
    import numpy as np
    import pandas as pd

    from dfio.config import load_segment_config
    from dfio.evaluation.masks import causal_dormant

    app = open_store(DEMO)
    closed = app.dates.isin(pd.DatetimeIndex(app.manifest["closed_days"]))
    changed = 0
    for review in app.reviews[::4]:
        n = app.dates.get_loc(pd.Timestamp(review)) + 1
        days, _ = causal_dormant(pd.Index(app.table("items")["item_id"]), app.dates[:n], np.asarray(app.sales())[:, :n].astype(np.int32), closed[:n], load_segment_config())
        assert (app.dormant_at(review, app.dormant(), app.week(review)["dormant"].to_numpy()) == days).all()
        changed += (app.dormant()[:, :n] != days).sum()
    assert changed > 0  # without the correction the test would fail


@pytest.mark.parametrize("change, message", [({"last_sales_day": "2031-09-15"}, "holdout"), ({"schema": 99}, "another version"), ({"source": "x"}, "unknown source")])
def test_bad_manifests_are_refused(copy, change, message):
    path = copy / "manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | change), encoding="utf-8")
    with pytest.raises(ArtifactError, match=message):
        open_store(copy)


def test_missing_files_give_a_clear_message(copy, tmp_path):
    with pytest.raises(ArtifactError, match="no app data"):
        open_store(tmp_path / "nothing")
    (copy / "sales.npy").unlink()
    with pytest.raises(ArtifactError, match="sales.npy"):
        open_store(copy)


def test_the_command_fails_clearly_without_the_study(tmp_path, monkeypatch, capsys):
    import dataclasses

    from dfio.app import build

    src = build.default_sources()
    monkeypatch.setattr(build, "default_sources", lambda: dataclasses.replace(src, data=dataclasses.replace(src.data, sales_long_path=tmp_path / "none.parquet")))
    assert main(["build-app-data", "--output-dir", str(tmp_path / "out")]) == 1
    assert "FAILED" in capsys.readouterr().err and not (tmp_path / "out").exists()
