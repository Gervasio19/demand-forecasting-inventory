"""Splitting a stock budget over many items at one review (D194-D199).

Everything here is per dollar of unit cost, because unit cost cancels: a *unit step* s -> s + 1 of an
item costs c dollars of budget and gains ``gain[s]`` per dollar and week. A method is an order in which
unit steps are bought; an item's steps are always bought from its current position upwards.

A review holds the steps 0 .. S_NV - 1 of all items in one flat array. No method ever goes beyond
S_NV, the cost-based target of Phase 6: with the per-cycle loss a unit is worth at most as much as with
the old loss.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from dfio.forecasting.base import WindowDist
from dfio.inventory.mixture import mixture_target
from dfio.inventory.window_dist import dist_cdf, dist_mean

UNI, PROP, ABC, CYC, CYC_MIN, GREEDY = "UNI", "PROP", "ABC", "CYC", "CYC-MIN", "CYC-greedy"
METHODS = (UNI, PROP, ABC, CYC, CYC_MIN, GREEDY)
BUDGET_TOLERANCE = 1e-6  # dollars; absorbs float sums, far below one unit


@dataclass(frozen=True)
class Order:
    """The order in which one method buys unit steps. ``rank`` 0 is bought first; steps from ``n_useful`` on are not wanted."""

    rank: np.ndarray  # (N,) int32
    key: np.ndarray  # (N,) by rank: the value that defines the order, not increasing
    n_useful: int


@dataclass(frozen=True)
class Steps:
    """Unit steps of every item at one review."""

    offset: np.ndarray  # (n + 1,) steps of item i are offset[i] .. offset[i + 1] - 1
    cdf: np.ndarray  # (N,) P(D_long <= s): demand until the order after next arrives
    loss: np.ndarray  # (N,) fall of the per-cycle loss F from s to s + 1, never negative
    loss_at_zero: np.ndarray  # (n,) F(0), one week of expected demand
    n_clipped: int  # steps whose loss would have risen (windows are fitted separately, D194)

    @property
    def n_items(self) -> int:
        return len(self.offset) - 1

    @cached_property
    def top(self) -> np.ndarray:
        return np.diff(self.offset)

    @cached_property
    def item(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_items), self.top)

    @cached_property
    def unit(self) -> np.ndarray:
        return np.arange(self.offset[-1]) - self.offset[self.item]


def build_steps(long: Sequence[WindowDist], short: Sequence[WindowDist], weights: Sequence[float], tau: float, entered: np.ndarray) -> Steps:
    """Steps up to S = the tau-quantile of the mixture; ``long`` / ``short``: windows R + L and L for each lead time."""
    top = np.where(entered, mixture_target(long, weights, tau), 0)
    offset = np.concatenate([[0], np.cumsum(top)])
    item = np.repeat(np.arange(len(top)), top)
    unit = np.arange(offset[-1]) - offset[item]

    def pick(d: WindowDist) -> WindowDist:
        return WindowDist(d.mean[item], d.d[item], d.p_zero[item], d.hurdle[item])

    def mixed(dists):
        return sum(w * dist_cdf(pick(d), unit) for w, d in zip(weights, dists))

    cdf = mixed(long)
    fall = mixed(short) - cdf  # P(D_long > s) - P(D_short > s)
    at_zero = sum(w * (dist_mean(a) - dist_mean(b)) for w, a, b in zip(weights, long, short))
    return Steps(offset, cdf, np.maximum(fall, 0.0), np.where(entered, np.maximum(at_zero, 0.0), 0.0), int((fall < 0).sum()))


def net_gain(steps: Steps, underage: float, overage: float, old_loss: bool = False) -> np.ndarray:
    """Weekly saving of each unit step per dollar: k x fall of the loss - h x P(D_long <= s) (D194).

    ``old_loss`` uses E[(D_long - S)+] instead of F: then the gain is positive exactly while
    P(D_long <= s) < Cu / (Cu + Co), so the unconstrained optimum is the newsvendor quantile.
    """
    if old_loss:
        return underage - (underage + overage) * steps.cdf
    return underage * steps.loss - overage * steps.cdf


def best_average(gain: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """max over t > s of the average gain of the steps s .. t - 1, per item.

    This is the slope of the lower convex hull of the cost curve seen from s. Where the gain only falls it
    is the gain itself; the search runs over the other items only.
    """
    out = gain.copy()
    if not len(gain):
        return out
    rises = np.flatnonzero(gain[1:] > gain[:-1]) + 1
    rises = rises[~np.isin(rises, offset)]  # a new item is not a rise
    owner = np.searchsorted(offset, rises, side="right") - 1
    last = dict(zip(owner.tolist(), rises.tolist()))  # the last rise of each item; the tail after it is concave
    for i, r in last.items():
        a, e = int(offset[i]), int(offset[i + 1])
        g = gain[a:e].tolist()
        # blocks (sum, length) of a stack from the right; a block is merged while the next one is better
        sums, sizes = [], []
        start = r - a
        for s in range(len(g) - 1, start - 1, -1):
            sums.append(g[s])
            sizes.append(1)
        for s in range(start - 1, -1, -1):
            total, size = g[s], 1
            while sums and sums[-1] * size > total * sizes[-1]:
                total += sums.pop()
                size += sizes.pop()
            sums.append(total)
            sizes.append(size)
            out[a + s] = total / size
    return out


def _order(key: np.ndarray, useful: np.ndarray) -> Order:
    """Sort by falling key; ties keep the item order."""
    o = np.argsort(-key, kind="stable")
    rank = np.empty(len(o), np.int32)
    rank[o] = np.arange(len(o), dtype=np.int32)
    return Order(rank, key[o], int(useful.sum()))


def buying_order(method: str, steps: Steps, underage: float, overage: float, abc: np.ndarray | None = None, old_loss: bool = False) -> Order:
    everything = np.ones(len(steps.cdf), bool)
    if method == UNI:  # raise the common tau
        return _order(1.0 - steps.cdf, everything)
    if method == PROP:  # raise the common factor alpha: step s is included once floor(alpha S) > s
        return _order(-(steps.unit + 1.0) / steps.top[steps.item], everything)
    if method == ABC:
        if abc is None:
            raise ValueError("ABC-first needs a class per item")
        return _order(1.0 - steps.cdf - 2.0 * np.asarray(abc)[steps.item], everything)
    gain = net_gain(steps, underage, overage, old_loss)
    if method in (CYC, CYC_MIN):
        gain = best_average(gain, steps.offset)
    elif method != GREEDY:
        raise ValueError(f"unknown method {method!r}")
    return _order(gain, gain > 0)


def common_price_order(steps: Steps, weight: np.ndarray) -> Order:
    """UNI for items with different holding or write-off costs: one capital price instead of one tau (D220).

    With the old loss a step is worth k - (h_i + k) P(D <= s) per dollar and week. At a capital price lambda an item is
    bought up to tau_i = 1 - (h_i + lambda) / (h_i + k). ``weight`` is (h_i + k) / (min h + k), so that equal
    costs give exactly the keys, and therefore the orders, of ``UNI``.
    """
    return _order(1.0 - np.asarray(weight)[steps.item] * steps.cdf, np.ones(len(steps.cdf), bool))


@dataclass(frozen=True)
class Allocation:
    level: np.ndarray  # (n,) position after ordering
    used: float  # dollars after ordering
    price: float  # key of the first step that did not fit (0: nothing useful was left out); dollars only for the cost-based orders
    over: bool  # the position already exceeded the budget
    floor: float = np.nan  # CYC-MIN: the floor that was applied


def chain_rank(order: Order, steps: Steps, position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(indices of the steps above the position, rank at which each is bought).

    A step cannot be bought before the ones below it, so its rank is the largest rank from the position up.
    """
    item = steps.item
    above = np.flatnonzero(steps.unit >= position[item])
    base = item[above].astype(np.int64) * (len(order.rank) + 1)
    return above, np.maximum.accumulate(order.rank[above] + base) - base


def _bought(steps: Steps, above: np.ndarray, take: np.ndarray, position: np.ndarray) -> np.ndarray:
    return position + np.bincount(steps.item[above[take]], minlength=steps.n_items)


def allocate(order: Order, steps: Steps, position: np.ndarray, unit_cost: np.ndarray, budget: float) -> Allocation:
    """Buy steps in order until the next one does not fit."""
    held = float(position @ unit_cost)
    if held > budget:
        return Allocation(position.copy(), held, np.nan, True)
    above, rank = chain_rank(order, steps, position)
    spent = np.cumsum(np.bincount(rank, unit_cost[steps.item[above]], len(order.rank)))
    cut = min(int(np.searchsorted(spent, budget - held + BUDGET_TOLERANCE, side="right")), order.n_useful)
    level = _bought(steps, above, rank < cut, position)
    return Allocation(level, float(level @ unit_cost), float(order.key[cut]) if cut < order.n_useful else 0.0, False)


def allocate_with_floors(
    order: Order, steps: Steps, position: np.ndarray, unit_cost: np.ndarray, budget: float, group: np.ndarray, floor: float
) -> Allocation:
    """CYC with a minimum expected fill rate by value in every group (D198).

    Expected fill of a group = 1 - sum c F(S) / sum c F(0). Each group first buys as far down the common order as
    its floor needs; the rest of the budget follows the order. If the floors do not fit, one lower floor
    applies to all groups: the highest that fits.
    """
    held = float(position @ unit_cost)
    if held > budget:
        return Allocation(position.copy(), held, np.nan, True)
    n, groups = len(order.rank), int(group.max()) + 1
    left = budget - held + BUDGET_TOLERANCE
    item = steps.item
    above, rank = chain_rank(order, steps, position)
    owner, cost = group[item[above]], unit_cost[item[above]]
    slot = owner * n + rank
    spent = np.cumsum(np.bincount(slot, cost, groups * n).reshape(groups, n), axis=1)
    saved = np.cumsum(np.bincount(slot, cost * steps.loss[above], groups * n).reshape(groups, n), axis=1)
    demand = np.bincount(group, unit_cost * steps.loss_at_zero, groups)
    below = np.ones(n, bool)
    below[above] = False
    lost = demand - np.bincount(group[item[below]], (unit_cost[item] * steps.loss)[below], groups)

    def cuts(f: float) -> np.ndarray:
        """Per group: how many ranks must be bought for an expected fill rate f (all of them if it is out of reach)."""
        need = lost - (1.0 - f) * demand
        return np.array([0 if x <= 1e-12 * d else min(int(np.searchsorted(s, x, side="left")) + 1, n) for x, s, d in zip(need, saved, demand)])

    def price_of(cut: np.ndarray) -> np.ndarray:
        return np.where(cut > 0, spent[np.arange(groups), np.maximum(cut, 1) - 1] if n else 0.0, 0.0)

    applied = floor
    first = cuts(floor)
    fits = price_of(first).sum() <= left
    if not fits:
        lo, hi = 0.0, floor  # the position itself always meets a floor of 0
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if price_of(cuts(mid)).sum() <= left else (lo, mid)
        applied, first = lo, cuts(lo)
    total = np.maximum(spent, price_of(first)[:, None]).sum(axis=0)
    cut = min(int(np.searchsorted(total, left, side="right")), order.n_useful)
    level = _bought(steps, above, rank < np.maximum(first, cut)[owner], position)
    price = float(order.key[cut]) if cut < order.n_useful else 0.0
    return Allocation(level, float(level @ unit_cost), price, False, applied)


def expected_fill(steps: Steps, level: np.ndarray, unit_cost: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Expected fill rate by value of each group, by the formula."""
    item = steps.item
    bought = steps.unit < level[item]
    demand = np.bincount(group, unit_cost * steps.loss_at_zero)
    saved = np.bincount(group[item[bought]], (unit_cost[item] * steps.loss)[bought], len(demand))
    return saved / np.where(demand > 0, demand, np.nan)
