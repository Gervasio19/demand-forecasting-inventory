"""Pre-registered criteria and reported diagnostics of Phase 5 (D106, D108)."""

import numpy as np
import pandas as pd
import pytest

from dfio.data.prepare import write_parquet
from dfio.evaluation.criteria import criteria_summary, criteria_table, dormant_calibration, target_stability

ORIGINS = pd.date_range("2015-04-26", periods=13, freq="28D")
CHECKS = {"C1": 1, "C2a": 16, "C2b": 8, "C3": 13, "C4": 15}


def tables():
    """Inputs in which ``lgbm`` passes everything."""
    metrics = {("7d", "wql_mean"): "ses", ("14d", "wql_mean"): "ses", ("daily", "rmsse_mean"): "ma28_dow"}
    slices = [("all", "all"), ("abc_class", "A"), ("abc_class", "B"), ("abc_class", "C")]
    sb = [
        ("A", res, dim, val, m, metric, 0.9 if m == "lgbm" else 1.0)
        for (res, metric), base in metrics.items() for dim, val in slices for m in ("lgbm", base)
    ]  # fmt: skip
    po = [
        ("A", res, o, m, metric, 0.9 if m == "lgbm" else 1.0)
        for (res, metric), base in metrics.items() for o in ORIGINS for m in ("lgbm", base)
    ]  # fmt: skip
    cal = [("lgbm", r, lv, d, v, lv, False) for r in ("7d", "14d") for lv in (0.9, 0.95) for d, v in slices]
    dorm = [("lgbm", r, lv, s, v, lv, False) for r in ("7d", "14d") for lv in (0.9, 0.95) for s in ("dormant", "not_dormant") for v in ("all", "A")]
    sav = [("lgbm", "ses", "fill_rate", t, b, 0.05, 0.01) for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99) for b in ("units", "value")]
    return {
        "scoreboard": pd.DataFrame(sb, columns=["scenario", "resolution", "slice_dim", "slice_value", "model", "metric", "value"]),
        "per_origin": pd.DataFrame(po, columns=["scenario", "resolution", "origin", "model", "metric", "value"]),
        "calibration_check": pd.DataFrame(cal, columns=["model", "resolution", "level", "slice_dim", "slice_value", "cov_upper", "under"]),
        "dormant": pd.DataFrame(dorm, columns=["model", "resolution", "level", "state", "abc_class", "cov_upper", "under"]),
        "savings": pd.DataFrame(sav, columns=["reference", "comparator", "service", "tau", "basis", "saving", "ci_low"]),
    }


def verdict(t):
    c = criteria_table("lgbm", "A", **t)
    return c, criteria_summary(c).set_index("criterion")["passed"].to_dict()


def test_all_checks_are_present_and_pass():
    c, v = verdict(tables())
    assert c.groupby("criterion").size().to_dict() == CHECKS
    assert v == dict.fromkeys(CHECKS, True)


def test_equal_scores_do_not_beat_the_baseline():
    t = tables()
    t["scoreboard"]["value"] = 1.0
    assert verdict(t)[1] == {"C1": False, "C2a": True, "C2b": True, "C3": True, "C4": False}


def test_one_abc_class_or_too_few_origins_fail_c4():
    t = tables()
    s = t["scoreboard"]
    s.loc[(s["model"] == "lgbm") & (s["resolution"] == "daily") & (s["slice_value"] == "C"), "value"] = 1.1
    assert verdict(t)[1]["C4"] is np.False_ or not verdict(t)[1]["C4"]
    for wins, ok in ((7, True), (6, False)):
        t = tables()
        p = t["per_origin"]
        k = p[(p["model"] == "lgbm") & (p["resolution"] == "7d")].index[: 13 - wins]
        p.loc[k, "value"] = 1.1
        assert bool(verdict(t)[1]["C4"]) is ok


def test_a_single_calibration_cell_fails_its_criterion_only():
    t = tables()
    t["dormant"].loc[(t["dormant"]["state"] == "dormant") & (t["dormant"]["abc_class"] == "all") & (t["dormant"]["level"] == 0.95), "under"] = True
    v = verdict(t)[1]
    assert not v["C2b"] and v["C2a"] and v["C1"] and v["C3"] and v["C4"]
    t = tables()
    t["dormant"].loc[t["dormant"]["abc_class"] == "A", "under"] = True  # reported, not gated (D108)
    assert verdict(t)[1]["C2b"]


@pytest.mark.parametrize(
    ("tau", "basis", "column", "value", "passed"),
    [
        (0.5, "value", "saving", -0.01, False),  # every comparable point counts, both bases
        (0.99, "units", "saving", np.nan, True),  # not comparable: skipped
        (0.95, "units", "ci_low", -0.001, False),
        (0.95, "value", "ci_low", -0.001, True),  # the CI condition is on units only
        (0.95, "units", "ci_low", np.nan, False),  # headline point not comparable: cannot pass
    ],
)
def test_c3(tau, basis, column, value, passed):
    t = tables()
    s = t["savings"]
    s.loc[(s["tau"] == tau) & (s["basis"] == basis), column] = value
    assert bool(verdict(t)[1]["C3"]) is passed


def test_missing_cells_are_an_error():
    t = tables()
    t["calibration_check"] = t["calibration_check"].iloc[1:]
    with pytest.raises(ValueError, match="expected 16"):
        verdict(t)


def test_dormant_calibration_by_hand(tmp_path):
    n = 10
    w = pd.DataFrame(
        {
            "fit_mask": "base", "origin": ORIGINS[0], "item_id": [f"I{i}" for i in range(n)], "window": "7d", "block": 1, "n_open_days": 7,
            "actual": [0, 0, 0, 5, 1, 1, 1, 1, 1, 9], "q90": [0, 0, 0, 1, 1, 1, 2, 2, 2, 2], "dormant_at_origin": [True] * 4 + [False] * 6,
        }
    )  # fmt: skip
    other = w.assign(block=2, actual=99)
    causal = w.assign(fit_mask="causal", actual=99)
    write_parquet(pd.concat([w, other, causal]), tmp_path / "forecasts_window" / "model=m" / "origin=x.parquet")
    seg = pd.DataFrame({"item_id": [f"I{i}" for i in range(n)], "abc_class": ["A"] * 5 + ["B"] * 5})
    t = dormant_calibration(tmp_path, ["m"], seg, [0.9]).set_index(["state", "abc_class"])
    assert t.loc[("dormant", "all"), ["cov_lower", "cov_upper"]].tolist() == [0, 0.75] and t.loc[("dormant", "all"), "under"]
    assert t.loc[("not_dormant", "all"), "cov_upper"] == pytest.approx(5 / 6)
    assert t.loc[("not_dormant", "all"), "cov_lower"] == pytest.approx(3 / 6)
    assert t.loc[("not_dormant", "A"), "n_obs"] == 1 and ("dormant", "B") not in t.index


def test_stability_by_hand(tmp_path):
    c = pd.DataFrame(
        {
            "tau": 0.95, "item_id": ["a"] * 4 + ["b"] * 2, "review": list(ORIGINS[:4]) + list(ORIGINS[:2]),
            "target": [100, 10, 12, 8, 5, 5], "position_before": [0, 11, 12, 9, 6, 5], "in_kpi": [False] + [True] * 5,
        }
    )  # fmt: skip
    write_parquet(c.sample(frac=1, random_state=0), tmp_path / "cycles" / "driver=x.parquet")
    r = target_stability(tmp_path, ["x"]).iloc[0]
    assert r["volatility"] == pytest.approx((2 + 4) / (10 + 12 + 8 + 5 + 5))  # the warm-up step and item borders do not count
    assert r["share_position_above_target"] == pytest.approx(3 / 5)
