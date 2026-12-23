"""KPIs on hand-computed ledgers: cycles, warm-up, closure days, dormant group, stranded stock (D80-D82, D87)."""

import numpy as np
import pandas as pd
import pytest

from dfio.simulation.engine import simulate, simulation_days
from dfio.simulation.kpis import csl_bridge, cycle_frame, dormant_spells, in_kpi_window, kpi_tables, spell_summary
from dfio.simulation.targets import SimulationInputs

R = L = 7


def make(demand, target, entry=None, dormant=None, price=2.0, closed=(), levels=(0.95,), warmup=1, sens=1):
    """Ledger + inputs + cycles from weekly structure; one policy per level."""
    demand, target = np.asarray(demand), np.asarray(target)
    k, n, v = target.shape
    entry = np.zeros(n, int) if entry is None else np.asarray(entry)
    d = simulation_days(v, R, L)
    led = simulate(demand, target, entry, R, L)
    is_closed = np.zeros(d, bool)
    is_closed[list(closed)] = True
    cum = np.concatenate([np.zeros((n, 1), int), led.demand.cumsum(axis=1)], axis=1)
    st = np.arange(v) * R
    inputs = SimulationInputs(
        items=np.array([f"FOODS_1_{i:03d}" for i in range(n)]),
        review_dates=pd.date_range("2015-04-26", periods=v, freq="7D"),
        dates=pd.date_range("2015-04-27", periods=d),
        levels=levels,
        targets={"x": target},
        entry=entry,
        dormant=np.zeros((n, v), bool) if dormant is None else np.asarray(dormant, bool),
        window_demand=cum[:, st + R + L] - cum[:, st],
        demand=demand,
        price=np.broadcast_to(np.asarray(price, float), (n, d)).copy(),
        closed=is_closed,
        excluded_units=0,
        n_never_entered=0,
    )
    return led, inputs, cycle_frame(led, inputs, warmup, sens)


def weekly(*units, day=2):
    out = np.zeros(7 * len(units), int)
    out[day::7] = units
    return out


SEG = pd.DataFrame({"item_id": ["FOODS_1_000", "FOODS_1_001"], "abc_class": ["A", "C"]})


@pytest.fixture()
def two_items():
    """Item 0 (fast): S = 20, demand 12, 11, 10, 4 -> loses 3 in the first governed cycle.
    Item 1 (slow): S = 10, 10, 4; demand 3, 0, 1, 2 -> loses nothing."""
    demand = np.stack([weekly(12, 11, 10, 4), weekly(3, 0, 1, 2)])
    return make(demand, [[[20, 20, 20], [10, 10, 4]]])


def test_kpis_by_hand(two_items):
    _, _, cycles = two_items
    t = kpi_tables(cycles, SEG, ("abc_class",), R)
    k = t["kpis"].set_index("slice_value").loc["all"]
    # governed cycles = weeks 1-3: demand 25 + 3, served 22 + 3
    assert k["fill_rate"] == pytest.approx(25 / 28)
    assert k["fill_rate_item_mean"] == pytest.approx((22 / 25 + 1) / 2)
    assert k["csl"] == pytest.approx(5 / 6)  # 6 item-cycles, one with lost units
    assert k["csl_demand"] == pytest.approx(4 / 5)  # item 1 has no demand in week 1
    assert k["coverage"] == pytest.approx(4 / 6)  # windows 23, 21 > 20; 14 ok; 3, 1, 3 ok
    assert k["stockout_day_share"] == pytest.approx(1 / 42)
    assert k["lost_units"] == 3 and k["n_cycles"] == 6 and k["n_cycles_demand"] == 5
    # end-of-day stock, weeks 1-3: item 0 = 8*2 + 0*5 | 12*2 + 2*5 | 10*2 + 6*5; item 1 = 49 | 10*2+9*5 | 9*2+7*5
    on_hand_days = (16 + 34 + 50) + (49 + 65 + 53)
    assert k["avg_on_hand"] == pytest.approx(on_hand_days / 21)
    assert k["avg_value"] == pytest.approx(2 * on_hand_days / 21)
    assert k["turnover_units"] == pytest.approx(365 * 25 / on_hand_days)
    assert k["turnover_units"] == pytest.approx(k["turnover_value"])  # one price for everything
    assert k["n_orders"] == 3 and k["ordered_units"] == 23  # 12, 8 and 3
    a = t["kpis"].set_index("slice_value")
    assert a.loc["A", "lost_units"] == 3 and a.loc["C", "csl"] == 1.0
    assert a.loc["A", "avg_on_hand"] + a.loc["C", "avg_on_hand"] == pytest.approx(k["avg_on_hand"])
    item = t["item_kpis"].set_index("item_id")
    assert item.loc["FOODS_1_000", "fill_rate"] == pytest.approx(22 / 25)


def test_bridge_adds_up(two_items):
    b = csl_bridge(two_items[2]).iloc[0]
    assert b["csl"] == pytest.approx(b["coverage"] + b["saved_ip_above_target"] + b["saved_lost_units_earlier"])
    assert b["saved_lost_units_earlier"] == pytest.approx(1 / 6)  # window 21 > S = 20, but 3 were lost before


def test_warmup_is_counted_per_item_and_excluded():
    v = 12
    d = simulation_days(v, R, L)
    demand = np.ones((2, d), int)
    demand[:, :56] = 9  # heavy losses, all inside the 8-week warm-up of item 0
    target = np.full((1, 2, v), 14)
    led, _, cycles = make(demand, target, entry=[0, 3], warmup=8, sens=4)
    w = in_kpi_window(led, 8)
    assert w[0].tolist() == [False] * 7 + [True] * 5  # first cycle starts exactly 56 days after entry
    assert w[1].tolist() == [False] * 10 + [True] * 2  # the same, 3 weeks later
    assert in_kpi_window(led, 4)[0].sum() == 9
    main = cycles[cycles["in_kpi"]]
    assert led.lost.sum() > 0 and main["lost"].sum() == 0
    assert (main["review"] >= pd.Timestamp("2015-04-26") + pd.Timedelta(days=49)).all()


def test_closure_day_holds_stock_but_is_not_an_open_day():
    demand = np.ones((1, 21), int)
    demand[0, [9, 14]] = 0  # a Wednesday, and a Monday on which an order arrives
    led, _, cycles = make(demand, [[[14, 14]]], closed=[9, 14])
    assert cycles["open_days"].tolist() == [6, 6]
    assert led.receipts[0, 0, 14] == 7  # booked on schedule although the store is closed
    assert cycles["on_hand_days"].tolist() == [led.on_hand[0, 0, 7:14].sum(), led.on_hand[0, 0, 14:21].sum()]


def test_dormant_cycles_are_labelled_by_the_governing_review():
    """The item restarts in week 2: the review at its start is 'awake' again only one week later."""
    demand = weekly(0, 0, 5, 5, 5)[None]
    dormant = [[True, True, True, False]]
    _, _, cycles = make(demand, [[[1, 1, 1, 8]]], dormant=dormant, warmup=0, sens=0)
    t = kpi_tables(cycles, SEG, (), R)["dormant"].set_index("group")
    # governing reviews 0..3 -> weeks 1..4; windows (weeks r, r+1): 0, 5, 10, 10
    assert t.loc["dormant_no_sale", "n_cycles"] == 1 and t.loc["dormant_restart", "n_cycles"] == 2
    # week 2: 1 of 5 served; review 2 sees IP = 1 = S and orders nothing, so week 3 loses all 5
    assert t.loc["dormant_all", "lost_units"] == 4 + 5 and t.loc["not_dormant", "lost_units"] == 0
    assert t.loc["dormant_all", "demand_units"] + t.loc["not_dormant", "demand_units"] == 15


def test_stranded_stock_is_followed_first_in_first_out():
    """Stock 10 at the start; sells 4 when it restarts, then 6 of the next 9 come from the old stock."""
    v = 7
    demand = weekly(2, 0, 0, 0, 4, 9, 0, 0)[None]
    dormant = [[False, False, True, True, True, False, False]]
    led, inputs, _ = make(demand, np.full((1, 1, v), 12), dormant=dormant)
    s = dormant_spells(led, inputs, warmup_weeks=1).iloc[0]
    # order of 2 at review 1 arrives at the start of week 2: 10 on hand + 2 on order on that evening
    assert (s["stock_start"], s["position_start"], s["ordered_in_spell"]) == (10, 12, 0)
    assert (s["sold_in_spell"], s["sold_later"], s["still_on_hand"]) == (4, 6, 0)
    assert not s["open_at_end"] and not s["left_truncated"] and s["n_reviews"] == 3


def test_spells_open_at_the_end_truncated_and_repeated():
    v = 9
    demand = np.zeros((2, simulation_days(v, R, L)), int)
    demand[1, 5 * 7 + 1] = 3  # item 1 sells once between two spells
    dormant = np.zeros((2, v), bool)
    dormant[0] = True  # dormant from the first review on
    dormant[1, 2:6] = True
    dormant[1, 7:] = True
    led, inputs, _ = make(demand, np.full((1, 2, v), 5), dormant=dormant)
    s = dormant_spells(led, inputs, warmup_weeks=2)
    a = s[s["item_id"] == "FOODS_1_000"].iloc[0]
    assert a["left_truncated"] and a["open_at_end"] and a["n_reviews"] == 7
    assert (a["stock_start"], a["ordered_in_spell"], a["still_on_hand"]) == (5, 0, 5)
    b = s[s["item_id"] == "FOODS_1_001"]
    assert b["sold_in_spell"].tolist() == [3, 0] and b["still_on_hand"].tolist() == [2, 2]
    assert b["position_start"].tolist() == [5, 5]  # the 3 replacement units are still on order
    total = spell_summary(s).set_index("spells")
    assert total.loc["all", "n_spells"] == 3 and total.loc["already_running", "n_spells"] == 1
    assert total.loc["all", "stock_start_value"] == 2.0 * total.loc["all", "stock_start"]
