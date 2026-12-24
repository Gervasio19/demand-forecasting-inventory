"""The registered verdict rules and statistics of Phase 10 (D240-D246)."""

import re

import numpy as np
import pandas as pd
import pytest

from dfio.config import REPO_ROOT
from dfio.evaluation.audit import (
    FAIL, PASS, TIE, budget_costs, equivalence, less_stock, load_audit_config, lowest, paired_wql, store_tests, verdict, window_losses,
)  # fmt: skip
from dfio.stores import base_settings


def test_verdict_and_side():
    assert [verdict(-2, -1), verdict(-1, 1), verdict(1, 2)] == [PASS, TIE, FAIL]
    assert [verdict(-2, -1, 1), verdict(-1, 1, 1), verdict(1, 2, 1)] == [FAIL, TIE, PASS]
    assert verdict(-1, 0) == TIE and verdict(0, 1, 1) == TIE  # touching 0 is not a pass
    for bad in ((2, 1), (np.nan, 1)):
        with pytest.raises(ValueError):
            verdict(*bad)


def test_equivalence():
    assert equivalence(-0.02, 0.02, 0.02) == "EQUIVALENT"
    assert equivalence(0.001, 0.01, 0.02) == "EQUIVALENT"  # different from 0, but inside the margin
    assert equivalence(-0.021, 0.01, 0.02) == "NOT SETTLED"
    assert equivalence(0.01, 0.03, 0.02) == "DIFFERENT"


def test_lowest():
    costs = {"60": 9.0, "80": 5.0, "none": 6.0}
    assert lowest(costs, {"60": (-5, -3), "none": (-2, -0.5)}, "80") == PASS
    assert lowest(costs, {"60": (-5, -3), "none": (-2, 0.5)}, "80") == TIE
    assert lowest(costs | {"none": 5.0}, {"60": (-5, -3), "none": (-2, -1)}, "80") == FAIL


def savings(unit, value, low):
    rows = [(t, b, s, low if (t, b) == (0.95, "units") else np.nan) for t, u, v in zip((0.9, 0.95), unit, value) for b, s in (("units", u), ("value", v))]
    return pd.DataFrame(rows, columns=["tau", "basis", "saving", "ci_low"]).assign(ci_high=0.2)


def test_less_stock():
    nan = float("nan")
    assert less_stock(savings((0.1, 0.1), (0.1, 0.1), 0.02), 0.95)[0] == PASS
    assert less_stock(savings((nan, 0.1), (nan, 0.1), 0.02), 0.95)[0] == PASS  # a point without a match is not compared
    assert less_stock(savings((0.1, 0.1), (0.1, 0.1), -0.02), 0.95)[0] == TIE
    assert less_stock(savings((0.1, 0.1), (-0.01, 0.1), 0.02), 0.95)[0] == FAIL
    assert less_stock(savings((0.1, nan), (0.1, nan), nan), 0.95)[0] == FAIL


def losses():
    idx = pd.MultiIndex.from_product([[1, 2], ["a", "b", "c"]], names=["origin", "item_id"])
    return pd.DataFrame({"actual": [4.0, 0, 2, 6, 1, 3], "m": [1.0, 0.5, 1, 1, 0.5, 1], "s": [2.0, 0.5, 1, 2, 1, 1]}, index=idx)


def test_paired_wql_by_hand_and_antisymmetric():
    r = paired_wql(losses(), "m", "s", 200, 1, 0.95)
    assert r["value_a"] == pytest.approx(5 / 16) and r["value_b"] == pytest.approx(7.5 / 16) and r["difference"] == pytest.approx(-2.5 / 16)
    assert (r["n_items"], r["n_windows"], r["origins_better"], r["n_origins"]) == (3, 6, 2, 2)
    back = paired_wql(losses(), "s", "m", 200, 1, 0.95)
    assert back["ci_low"] == pytest.approx(-r["ci_high"]) and back["ci_high"] == pytest.approx(-r["ci_low"])


def test_items_are_resampled_with_all_their_windows():
    """Doubling the number of identical windows must not make the interval narrower."""
    one = losses().loc[[2]]  # every item sells something, so no resample is empty
    two = pd.concat([one, one.rename(index={2: 3}, level=0)])
    a, b = (paired_wql(x, "m", "s", 500, 1, 0.95) for x in (one, two))
    assert (a["ci_low"], a["ci_high"]) == pytest.approx((b["ci_low"], b["ci_high"]))


def test_constants_agree_with_the_registration():
    cfg = load_audit_config()
    text = re.sub(r"\s+", " ", (REPO_ROOT / cfg.registration).read_text(encoding="utf-8"))
    assert (cfg.pair, cfg.window, cfg.labels_until) == (("lgbm", "ses"), "14d", 1549)
    assert [cfg.holdout_end - k for k in cfg.reviews_before_end] == [1913, 1920, 1927] and "Reviews d_1913, d_1920 and d_1927" in text
    assert cfg.holdout_end - cfg.first_review_before_end == 1857 and "weekly reviews d_1857 to d_1927" in text
    assert [cfg.rehearsal_end - k for k in cfg.reviews_before_end] == [1885, 1892, 1899] and "reviews d_1885, d_1892 and d_1899" in text
    assert (cfg.store, cfg.allocation_method, cfg.planner) == ("TX_1", "UNI", "aware") and "**the allocation method is UNI**" in text
    assert cfg.equivalence_margin == 0.02 and "within ±2 %" in text
    assert f"{cfg.resamples:,} times, seed {cfg.seed}" in text


@pytest.mark.integration
def test_the_registered_ca1_values_come_out_of_this_code():
    root, s, cfg = REPO_ROOT / "data" / "processed", base_settings(), load_audit_config()
    if not (root / "phase8" / "allocation" / "items").is_dir():
        pytest.skip("no saved results")
    criteria = pd.read_parquet(root / "phase5" / "evaluation" / "criteria.parquet")
    t, cells = store_tests(s.bt.output_dir, s.sim.output_dir, criteria, s.stress.output_dir, s.allocation.output_dir, s.costs, s.stress, cfg, s.bt.quantiles, 0.95)
    first = t.drop_duplicates("test").set_index("test")
    assert round(first.loc["T1", "difference"], 4) == -0.0253 and first.loc["T1", "origins_better"] == 13
    assert (first.loc["T2", "points_better"], round(first.loc["T2", "difference"], 3)) == (12, 0.078)
    assert first.loc["S1", "overall"] == "16/16 and 8/8"
    saved = {"S2a": -12193, "S2b": 13037, "S3a": -5762, "S3b": -11058, "S4": -8747, "S6": -359}
    assert {k: round(first.loc[k, "difference"]) for k in saved} == saved
    assert round(first.loc["S6", "relative_low"], 4) == -0.0157 and first.loc["S6", "verdict"] == "EQUIVALENT"
    assert t[t["test"] == "S7"]["difference"].round().tolist() == [-58153, -13456, -3493, -14878]
    assert len(cells["s1_cells"]) == 24


@pytest.mark.integration
def test_losses_equal_the_scoreboard():
    s = base_settings()
    if not (s.bt.output_dir / "scoreboard.parquet").is_file():
        pytest.skip("no saved results")
    x = window_losses(s.bt.output_dir, ("lgbm", "ses"), "14d", s.bt.quantiles)
    sb = pd.read_parquet(s.bt.output_dir / "scoreboard.parquet")
    sb = sb[(sb["scenario"] == "A") & (sb["resolution"] == "14d") & (sb["slice_dim"] == "all") & (sb["metric"] == "wql_mean")].set_index("model")["value"]
    for m in ("lgbm", "ses"):
        assert x[m].sum() / x["actual"].sum() == pytest.approx(sb[m], rel=1e-12)


@pytest.mark.integration
def test_budget_costs_equal_the_saved_comparisons():
    s = base_settings()
    folder = s.allocation.output_dir
    if not (folder / "comparisons.parquet").is_file():
        pytest.skip("no saved results")
    c = pd.read_parquet(folder / "comparisons.parquet")
    c = c[(c["policy_a"] == "PROP") & (c["policy_b"] == "UNI") & (c["write_off_share"] == 0.5)].set_index("budget")
    uni, prop = (budget_costs(folder, m, 0.5, s.costs) for m in ("UNI", "PROP"))
    assert "none" in uni and "none" not in prop
    for k in prop:
        assert uni[k].sum(axis=1).mean() == pytest.approx(c.loc[k, "cost_b"], rel=1e-12) and prop[k].sum(axis=1).mean() == pytest.approx(c.loc[k, "cost_a"], rel=1e-12)
