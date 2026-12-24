"""Live arithmetic of the app: orders, one capital price, reasons, review flags and re-costing (D219-D224)."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from dfio.app.core import CHECKS, LABELS, REASONS, Inputs, distribution, plan_orders, recost, target_levels, unconstrained
from dfio.config import load_cost_config
from dfio.inventory.allocation import UNI, allocate, buying_order
from dfio.inventory.mixture import mixture_loss
from dfio.simulation.costing import cost_components

LONG, SHORT, PROBS = (14, 17, 21), (7, 10, 14), (0.8, 0.15, 0.05)
B = load_cost_config().base
BASE = Inputs(B.margin, B.holding_rate, B.goodwill, B.order_line)
CATS = np.array(["Pantry", "Leisure", "Home care"])


def week(n=60, seed=0):
    rng = np.random.default_rng(seed)
    out = pd.DataFrame({"item_id": [f"DEMO_{i:03d}" for i in range(n)], "cat_id": CATS[np.arange(n) % 3], "dept_id": "x", "price": rng.uniform(1, 9, n).astype(np.float32),
                        "entered": np.arange(n) != 5, "dormant": np.arange(n) % 11 == 0, "new_item": np.arange(n) == 7})  # fmt: skip
    rate, d = rng.uniform(0.1, 4, n), rng.uniform(1.2, 3, n)
    for w in (7, 10, 14, 17, 21):
        out[f"mean_{w}"], out[f"d_{w}"], out[f"p_zero_{w}"], out[f"hurdle_{w}"] = rate * w, d, np.where(out["dormant"], 0.8, 0.0), out["dormant"]
    out["on_hand_x"] = np.where(out["new_item"] | ~out["entered"], 0, rng.integers(0, 25, n))
    out["on_order_x"] = np.where(out["on_hand_x"] > 15, 4, 0)
    return out


def orders(w, inputs, budget, **kw):
    return plan_orders(w, "x", inputs, budget, unconstrained(w, inputs, LONG, SHORT, PROBS), **kw)


def position_value(w, inputs=BASE):
    return float(((w["on_hand_x"] + w["on_order_x"]) * np.where(w["entered"], w["price"].astype(float), 0) * (1 - inputs.margin)).sum())


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_equal_write_off_gives_exactly_the_uni_orders(share):
    w = week()
    inputs = Inputs(B.margin, B.holding_rate, B.goodwill, B.order_line, dict.fromkeys(CATS, share))
    steps = unconstrained(w, inputs, LONG, SHORT, PROBS)
    pos = (w["on_hand_x"] + w["on_order_x"]).to_numpy(np.int64)
    c = np.where(w["entered"], w["price"].to_numpy(np.float64), 0.0) * B.unit_cost
    for extra in (0, 40, 120, 300, 1e9):
        budget = position_value(w) + extra
        expected = allocate(buying_order(UNI, steps, 1, 1), steps, pos, c, budget)
        plan = plan_orders(w, "x", inputs, budget, steps)
        assert (plan.allocation.level == expected.level).all() and plan.allocation.used == expected.used
        assert plan.allocation.used <= budget + 1e-5


def test_one_capital_price_sets_the_tau_of_every_category():
    """With different write-offs: tau = 1 - (h + lambda) / (h + k), and lambda is the smallest that fits."""
    w = week(300, 1)
    w["on_hand_x"] = w["on_order_x"] = 0
    inputs = Inputs(B.margin, B.holding_rate, B.goodwill, B.order_line, {"Pantry": 0.5, "Leisure": 0.1})
    free = orders(w, inputs, np.inf)
    assert free.price == 0 and free.tau["Pantry"] < free.tau["Leisure"] < free.tau["Home care"]
    budget = 0.7 * free.allocation.used
    plan = orders(w, inputs, budget)
    k = (B.margin + B.goodwill) / (1 - B.margin)
    tau = {}
    for c in CATS:
        h = B.holding_rate * 7 / 365 + inputs.write_off.get(c, 0) * 7 / 91
        tau[c] = 1 - (h + plan.price) / (h + k)
        assert plan.tau[c] == pytest.approx(tau[c])

    def used(price):
        t = {c: 1 - (B.holding_rate * 7 / 365 + inputs.write_off.get(c, 0) * 7 / 91 + price) / (B.holding_rate * 7 / 365 + inputs.write_off.get(c, 0) * 7 / 91 + k) for c in CATS}
        from dfio.app.core import distribution
        from dfio.inventory.mixture import mixture_target

        s = np.where(w["entered"], mixture_target([distribution(w, x) for x in LONG], PROBS, w["cat_id"].map(t).to_numpy()), 0)
        return float((s * w["price"].astype(float) * (1 - B.margin)).sum())

    assert used(plan.price * 1.001) <= budget < used(plan.price * 0.98)


def test_reasons_labels_and_review_flags():
    w = week()
    free = orders(w, BASE, np.inf).lines.set_index("item_id")
    assert len(free) == 59 and set(free["reason"]) <= set(REASONS) and free.loc["DEMO_007", "reason"] == "NEW_ITEM"
    assert not free.loc["DEMO_007", list(LABELS)[1:]].any() and not free.loc["DEMO_007", "review"]
    assert (free["quantity"] == free["wanted"]).all() and (free.loc[free["reason"] == "TOP_UP", "quantity"] > 0).all()
    assert (free["on_hand"] + free["on_order"] + free["quantity"] >= free["target"]).all()

    tight = orders(w, BASE, position_value(w) + 60).lines.set_index("item_id")
    assert {"BUDGET_ZERO", "BUDGET_CUT"} <= set(tight["reason"])
    cut = tight[tight["reason"] == "BUDGET_CUT"]
    assert (cut["quantity"] < cut["wanted"]).all()
    # a cut needs a look exactly if it leaves less than the typical demand of 14 days (D234)
    held = tight["on_hand"] + tight["on_order"] + tight["quantity"]
    assert (tight["SHORT"] == ((tight["quantity"] < tight["wanted"]) & (held < tight["typical_14d"]) & (tight["reason"] != "NEW_ITEM"))).all()
    quiet = tight[~tight["ZERO_STOCK"] & ~tight["DORMANT"] & (tight["quantity"] < tight["wanted"])]
    assert (quiet["review"] == quiet["SHORT"]).all() and quiet["SHORT"].any() and not quiet["SHORT"].all()
    assert not free["SHORT"].any()
    assert (tight["review"] == tight[list(CHECKS)].any(axis=1)).all()

    over = orders(w, BASE, position_value(w) - 1)
    assert over.allocation.over and (over.lines["quantity"] == 0).all() and "BUDGET_FULL" in set(over.lines["reason"]) and np.isnan(over.price)


def test_what_the_budget_removed():
    """Value, lines and the lost-sales estimate of the cut, against the closed form of the expected loss (D235)."""
    w = week()
    inputs = Inputs(0.4, B.holding_rate, 0.05, B.order_line)
    free, over = orders(w, inputs, np.inf), orders(w, inputs, position_value(w, inputs) - 1)
    assert (free.lines[["cut", "cut_value", "lost_units", "lost_cost"]] == 0).all().all()
    e = w[w["entered"]].reset_index(drop=True)

    def lost(level):  # units lost between the arrival of this order and of the next one
        return mixture_loss([distribution(e, x) for x in LONG], PROBS, level) - mixture_loss([distribution(e, x) for x in SHORT], PROBS, level)

    sums = []
    for plan in (orders(w, inputs, position_value(w, inputs) + 200), orders(w, inputs, position_value(w, inputs) + 60), over):
        x = plan.lines
        assert (x["cut"] == x["wanted"] - x["quantity"]).all() and (x["cut"] >= 0).all()
        assert x["cut_value"].sum() == pytest.approx(free.lines["value"].sum() - x["value"].sum())
        held = x["on_hand"] + x["on_order"] + x["quantity"]
        expected = np.where(x["cut"] > 0, lost(held.to_numpy()) - lost(x["target_no_budget"].to_numpy()), 0)
        assert x["lost_units"].to_numpy() == pytest.approx(expected, abs=1e-9)
        assert x["lost_cost"].to_numpy() == pytest.approx(expected * e["price"].to_numpy(np.float64) * (0.4 + 0.05), abs=1e-9)
        sums.append(x["lost_cost"].sum())
    assert 0 < sums[0] < sums[1] < sums[2]  # a smaller budget loses more


def test_target_changes():
    w = week()
    now = target_levels(w, BASE, LONG, PROBS)
    before = now.copy()
    before[10], before[12], before[13] = now[10] * 3, round(now[12] / 1.25), now[13]
    lines = orders(w, BASE, np.inf, last_target=before).lines.set_index("item_id")
    assert lines.loc["DEMO_010", "TARGET_DOWN"] and lines.loc["DEMO_010", "review"]
    assert lines.loc["DEMO_012", "TARGET_UP"] and not lines.loc["DEMO_013", ["TARGET_UP", "TARGET_DOWN"]].any()


def test_recosting_equals_the_cost_model_and_is_linear():
    q = pd.DataFrame({"cat_id": ["a", "b"], "on_hand_value_days": [1000.0, 500], "lost_value": [30.0, 10], "order_lines": [20, 4], "aged_value": [8.0, 6],
                      "transit_value_days": [100.0, 40], "n_days": 10})  # fmt: skip
    x = Inputs(0.4, 0.3, 0.05, 0.2, {"a": 0.5})
    out = recost(q, x)
    for i, share in enumerate((0.5, 0.0)):
        parts = cost_components(q.iloc[i], x.costs, share)
        assert out.loc[i, list(parts)].tolist() == pytest.approx(list(parts.values())) and out.loc[i, "total"] == pytest.approx(sum(parts.values()))
    assert out.loc[0, "stock_on_hand"] == pytest.approx(1000 * 0.6 / 10)


def test_the_app_code_does_not_import_the_pipeline():
    code = "import sys, dfio.app.core, dfio.app.store; print([m for m in ('lightgbm', 'dfio.simulation', 'dfio.forecasting.lgbm', 'pandera', 'duckdb', 'statsmodels', 'matplotlib') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
