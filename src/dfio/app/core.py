"""What the app computes live: target levels, the budget split, the order list and re-costing (D219-D224, D234, D235).

Nothing here simulates. Service levels and total costs of a policy come only from stored simulations.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dfio.forecasting.base import WindowDist
from dfio.inventory.allocation import Allocation, Steps, allocate, build_steps, common_price_order
from dfio.inventory.costs import CostParams, critical_ratio
from dfio.inventory.mixture import mixture_target
from dfio.inventory.window_dist import dist_quantile

REVIEW_DAYS = 7
MAX_TAU = 0.995  # upper clip of D128; there is no lower clip, so a high write-off can empty a category
DIST = ("mean", "d", "p_zero", "hurdle")

# one main reason per item, first match wins (D221)
NEW_ITEM, BUDGET_FULL, BUDGET_ZERO, BUDGET_CUT, TOP_UP, OVERSTOCK, ENOUGH = REASONS = (
    "NEW_ITEM", "BUDGET_FULL", "BUDGET_ZERO", "BUDGET_CUT", "TOP_UP", "OVERSTOCK", "ENOUGH",
)  # fmt: skip
LABELS = ("DORMANT", "LATE", "TARGET_UP", "TARGET_DOWN", "ZERO_STOCK")
CHECKS = ("ZERO_STOCK", "SHORT", "DORMANT_ORDER", "LARGE_CHANGE")  # why a line needs a look (D222, D234)
NOTABLE_CHANGE = 0.20  # label TARGET_UP / TARGET_DOWN
LARGE_CHANGE, LARGE_UNITS = 0.50, 3  # a target change that needs a look (D222)


@dataclass(frozen=True)
class Inputs:
    """What the planner can change."""

    margin: float
    holding_rate: float
    goodwill: float
    order_line: float
    write_off: Mapping[str, float] = field(default_factory=dict)  # category -> share of cost lost on old stock
    write_off_days: int = 91

    @property
    def costs(self) -> CostParams:
        return CostParams(self.margin, self.holding_rate, self.goodwill, self.order_line)

    def overage(self, category: str) -> float:
        return self.costs.overage(REVIEW_DAYS, self.write_off.get(category, 0.0), self.write_off_days)

    def best_tau(self, category: str) -> float:
        """tau* of the category without a budget."""
        return critical_ratio(self.costs, REVIEW_DAYS, (0.0, MAX_TAU), self.write_off.get(category, 0.0), self.write_off_days)


@dataclass(frozen=True)
class OrderPlan:
    lines: pd.DataFrame  # one row per item in the assortment
    allocation: Allocation
    price: float  # lambda: USD saved per week by one more dollar of budget, by the old loss; 0 if the budget does not bind
    tau: dict[str, float]  # category -> service level after the budget
    held: float  # USD on hand and on order before ordering


def distribution(week: pd.DataFrame, window: int) -> WindowDist:
    return WindowDist(*(week[f"{f}_{window}"].to_numpy() for f in DIST))


def _by_item(week: pd.DataFrame, value) -> np.ndarray:
    cats = week["cat_id"].astype("category")
    return np.array([value(c) for c in cats.cat.categories])[cats.cat.codes.to_numpy()]


def unconstrained(week: pd.DataFrame, inputs: Inputs, long: tuple[int, ...], short: tuple[int, ...], probs: tuple[float, ...]) -> Steps:
    """Unit steps up to the target S of every item without a budget."""
    return build_steps([distribution(week, w) for w in long], [distribution(week, w) for w in short], probs, _by_item(week, inputs.best_tau), week["entered"].to_numpy())


def target_levels(week: pd.DataFrame, inputs: Inputs, long: tuple[int, ...], probs: tuple[float, ...]) -> np.ndarray:
    return np.where(week["entered"], mixture_target([distribution(week, w) for w in long], probs, _by_item(week, inputs.best_tau)), 0)


def plan_orders(week: pd.DataFrame, state: str, inputs: Inputs, budget: float, steps: Steps, last_target: np.ndarray | None = None) -> OrderPlan:
    """The order list of one review (D220): one capital price for all items, the smallest that fits the budget."""
    on_hand, on_order = week[f"on_hand_{state}"].to_numpy(np.int64), week[f"on_order_{state}"].to_numpy(np.int64)
    position = on_hand + on_order
    unit_cost = np.where(week["entered"], week["price"].to_numpy(np.float64), 0.0) * inputs.costs.unit_cost
    cu = inputs.costs.underage
    total = _by_item(week, lambda c: cu + inputs.overage(c))
    base = float(total.min())
    a = allocate(common_price_order(steps, total / base), steps, position, unit_cost, budget)
    # the key of the first unit left out is 1 - (h_cat + k) / (h_min + k) x P(D <= s), in money per dollar of unit cost:
    price = 0.0 if a.over or a.price == 0 else (cu - base * (1.0 - a.price)) / inputs.costs.unit_cost
    price = np.nan if a.over else max(price, 0.0)
    share = {c: (np.nan if a.over else min((cu - price * inputs.costs.unit_cost) / (cu + inputs.overage(c)), inputs.best_tau(c))) for c in sorted(set(week["cat_id"].astype(str)))}

    top = steps.top
    wanted, quantity = np.maximum(top - position, 0), a.level - position
    new = week["new_item"].to_numpy(bool)
    code = np.select(
        [new, (wanted > 0) & a.over, (wanted > 0) & (quantity == 0), quantity < wanted, quantity > 0, position > top],
        [NEW_ITEM, BUDGET_FULL, BUDGET_ZERO, BUDGET_CUT, TOP_UP, OVERSTOCK], ENOUGH,
    )  # fmt: skip
    if last_target is None:
        last_target = top
    change = np.where(new, 0, top - last_target)
    notable = np.abs(change) >= NOTABLE_CHANGE * np.maximum(last_target, 1)
    dormant = week["dormant"].to_numpy(bool)
    d14 = distribution(week, 14)
    typical = dist_quantile(d14, 0.5).astype(np.int64)
    cut = wanted - quantity  # units that only the budget took away
    lost = cut_loss(steps, a.level, position)
    lines = pd.DataFrame({
        "item_id": week["item_id"].astype(str), "cat_id": week["cat_id"].astype(str), "dept_id": week["dept_id"].astype(str),
        "quantity": quantity, "value": quantity * unit_cost, "on_hand": on_hand, "on_order": on_order,
        "typical_14d": typical, "high_14d": dist_quantile(d14, 0.9).astype(np.int64),
        "target": np.minimum(top, a.level), "target_no_budget": top, "wanted": wanted, "target_last_week": last_target,
        "reason": code, "DORMANT": dormant, "LATE": on_order > 0, "TARGET_UP": notable & (change > 0), "TARGET_DOWN": notable & (change < 0),
        "ZERO_STOCK": (on_hand == 0) & (top > 0) & ~new, "SHORT": (cut > 0) & (a.level < typical) & ~new,
        "cut": cut, "cut_value": cut * unit_cost, "lost_units": lost, "lost_cost": lost * np.where(week["entered"], week["price"].to_numpy(np.float64), 0.0) * cu,
    })  # fmt: skip
    # needs a look (D222, D234); a budget cut counts only if it leaves less than the typical demand of 14 days
    large = (np.abs(change) >= LARGE_CHANGE * np.maximum(last_target, 1)) & (np.abs(change) >= LARGE_UNITS)
    lines["DORMANT_ORDER"], lines["LARGE_CHANGE"] = dormant & (quantity > 0) & ~new, large & ~new
    lines["review"] = lines[list(CHECKS)].any(axis=1)
    keep = week["entered"].to_numpy(bool)
    return OrderPlan(lines[keep].reset_index(drop=True), a, price, share, float(position @ unit_cost))


def cut_loss(steps: Steps, level: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Extra units expected to be lost per item because the budget stops at ``level`` instead of the target (D235).

    F(level) - F(S), F = lost units of the one week between the arrival of this order and of the next one (D194).
    A model estimate from the forecast, not a simulation.
    """
    item = steps.item
    left_out = steps.unit >= np.maximum(level, position)[item]
    return np.bincount(item[left_out], steps.loss[left_out], steps.n_items)


# ---------------------------------------------------------------------- re-costing


def recost(quantities: pd.DataFrame, inputs: Inputs) -> pd.DataFrame:
    """Cost of stored simulations under other unit costs (D223); one row per row of ``quantities`` (needs ``cat_id``).

    The physical result (stock, lost units, order lines, old units) does not change: the policy is not simulated again.
    """
    c = inputs.costs
    lost = quantities["cat_id"].astype(str).map(lambda x: inputs.write_off.get(x, 0.0)).astype(float)
    out = pd.DataFrame({
        "holding": quantities["on_hand_value_days"] * c.holding_per_day,
        "stockout": quantities["lost_value"] * c.underage,
        "ordering": quantities["order_lines"] * c.order_line,
        "write_off": quantities["aged_value"] * (lost * c.unit_cost),
    })  # fmt: skip
    out["total"] = out.sum(axis=1)
    out["stock_on_hand"] = quantities["on_hand_value_days"] * c.unit_cost / quantities["n_days"]
    out["stock_in_transit"] = quantities["transit_value_days"] * c.unit_cost / quantities["n_days"]
    return out
