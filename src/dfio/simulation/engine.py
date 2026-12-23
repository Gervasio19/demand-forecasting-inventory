"""Daily lost-sales inventory simulator, vectorised over policies x items (D77, D79).

Event order of a day (convention B):

    1. receipts     the order placed exactly L days ago arrives
    2. review/order on review days: order = max(0, S - (on hand + on order)); with a reorder point s
                    only if (on hand + on order) <= s
    3. demand       served = min(on hand, demand); the rest is lost, never backordered

Review r happens on the morning of day ``r * R`` (0-based simulation day) with a target S computed
from data up to the evening before. An item enters at review ``entry[i]`` with on hand = S and an
empty pipeline; before that its state is zero and its demand is ignored.

Because an order placed at review r arrives on day r*R + L and the next one R days later, the
target S_r must cover the R + L days starting on day r*R. The R days that start on the arrival day
are the cycle *governed* by review r (D81).

Units are integers, so every invariant is checked exactly. ``check_ledger`` runs on every
simulation, not only in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dfio.inventory.policy import inventory_position, order_quantity


class SimulationInvariantError(RuntimeError):
    """The simulated ledger violates an inventory identity."""


@dataclass(frozen=True)
class Ledger:
    """Daily ledger. K = policies (e.g. tau levels), n = items, D = days, V = reviews."""

    review_period: int
    lead_time: int
    entry: np.ndarray  # (n,) review index at which the item enters
    demand: np.ndarray  # (n, D) simulated demand (0 before entry)
    initial: np.ndarray  # (K, n, D) stock granted at entry
    receipts: np.ndarray  # (K, n, D)
    orders: np.ndarray  # (K, n, D)
    served: np.ndarray  # (K, n, D)
    lost: np.ndarray  # (K, n, D)
    on_hand: np.ndarray  # (K, n, D) end of day
    target: np.ndarray  # (K, n, V)
    position_before: np.ndarray  # (K, n, V) inventory position just before the review
    reorder: np.ndarray | None = None  # (K, n, V) reorder point s of (R, s, S); None = (R, S)

    @property
    def n_days(self) -> int:
        return self.demand.shape[1]

    @property
    def n_reviews(self) -> int:
        return self.target.shape[2]


def simulation_days(n_reviews: int, review_period: int, lead_time: int) -> int:
    """Days needed so that the cycle governed by the last review is complete."""
    return (n_reviews - 1) * review_period + review_period + lead_time


def simulate(
    demand: np.ndarray, target: np.ndarray, entry: np.ndarray, review_period: int, lead_time: int, reorder: np.ndarray | None = None
) -> Ledger:
    """Run the simulation. ``demand`` (n, D) and ``target`` (K, n, V) hold non-negative integers.

    ``reorder`` (K, n, V), if given, holds integer reorder points s < S or -1 (never order).
    """
    demand = np.asarray(demand)
    target = np.asarray(target)
    entry = np.asarray(entry, np.int64)
    if not (np.issubdtype(demand.dtype, np.integer) and np.issubdtype(target.dtype, np.integer)):
        raise TypeError("demand and target must be integer arrays")
    k, n, v = target.shape
    d = simulation_days(v, review_period, lead_time)
    if demand.shape != (n, d):
        raise ValueError(f"demand has shape {demand.shape}, expected {(n, d)}")
    if entry.shape != (n,) or (entry < 0).any() or (entry >= v).any():
        raise ValueError("entry must hold one valid review index per item")
    if (demand < 0).any() or (target < 0).any():
        raise ValueError("demand and target must be non-negative")
    if reorder is not None:
        reorder = np.asarray(reorder)
        if not np.issubdtype(reorder.dtype, np.integer) or reorder.shape != target.shape:
            raise ValueError("reorder must be an integer array of the shape of target")
        if (reorder < -1).any() or (reorder >= np.maximum(target, 1)).any():
            raise ValueError("a reorder point must be in [-1, S)")

    demand = np.where(np.arange(d)[None, :] >= entry[:, None] * review_period, demand, 0).astype(np.int32)
    initial, receipts, orders, served, lost, on_hand = (np.zeros((k, n, d), np.int32) for _ in range(6))
    position_before = np.zeros((k, n, v), np.int32)
    oh = np.zeros((k, n), np.int64)
    oo = np.zeros((k, n), np.int64)
    for day in range(d):
        r, is_review = day // review_period, day % review_period == 0 and day // review_period < v
        if is_review:
            start = np.where(entry[None, :] == r, target[:, :, r], 0)
            initial[:, :, day] = start
            oh += start
        if day >= lead_time:
            arriving = orders[:, :, day - lead_time]
            receipts[:, :, day] = arriving
            oh += arriving
            oo -= arriving
        if is_review:
            ip = inventory_position(oh, oo)
            position_before[:, :, r] = ip
            q = np.where(entry[None, :] <= r, order_quantity(target[:, :, r], ip, None if reorder is None else reorder[:, :, r]), 0)
            orders[:, :, day] = q
            oo += q
        s = np.minimum(oh, demand[None, :, day])
        served[:, :, day] = s
        lost[:, :, day] = demand[None, :, day] - s
        oh -= s
        on_hand[:, :, day] = oh
    return Ledger(
        review_period, lead_time, entry, demand, initial, receipts, orders, served, lost, on_hand, target, position_before, reorder
    )


def check_ledger(led: Ledger) -> None:
    """Raise ``SimulationInvariantError`` unless every identity holds for every policy-item-day."""

    def require(ok, message: str) -> None:
        if not np.all(ok):
            raise SimulationInvariantError(f"{message} ({int(np.size(ok) - np.count_nonzero(ok))} cells)")

    d, lt, rp = led.n_days, led.lead_time, led.review_period
    require(led.on_hand >= 0, "on hand is negative")
    require(led.lost >= 0, "lost units are negative")
    require(led.served >= 0, "served units are negative")
    require(led.served <= led.demand[None], "served exceeds demand")
    require(led.lost == led.demand[None] - led.served, "lost != demand - served")
    start = np.concatenate([np.zeros_like(led.on_hand[:, :, :1]), led.on_hand[:, :, :-1]], axis=2)
    available = start + led.initial + led.receipts
    require(available - led.served == led.on_hand, "inventory balance does not close")
    require((led.lost == 0) | (led.on_hand == 0), "demand was lost while stock was left")
    require(led.orders >= 0, "an order is negative")
    days = np.arange(d)
    is_review = (days % rp == 0) & (days // rp < led.n_reviews)
    require(led.orders[:, :, ~is_review] == 0, "an order was placed outside a review day")
    require(led.receipts[:, :, :lt] == 0, "a receipt arrived before any order could")
    require(led.receipts[:, :, lt:] == led.orders[:, :, : d - lt], "an order did not arrive exactly L days later")
    entry_day = led.entry * rp
    require(led.initial[:, days[None, :] != entry_day[:, None]] == 0, "initial stock outside the entry day")
    before = days[None, :] < entry_day[:, None]
    for name in ("orders", "on_hand", "served"):
        require(getattr(led, name)[:, before] == 0, f"{name} before the item entered")
    reviews = np.arange(led.n_reviews)
    q = led.orders[:, :, reviews * rp]
    entered = (reviews[None, :] >= led.entry[:, None])[None]
    expected = np.where(entered, np.maximum(0, led.target - led.position_before), 0)
    if led.reorder is not None:
        require((q == 0) | (led.position_before <= led.reorder), "an order was placed above the reorder point")
        expected = np.where(led.position_before <= led.reorder, expected, 0)
    require(q == expected, "an order differs from max(0, S - inventory position)")
    # what is sold never exceeds what came in, and the pipeline is what was ordered and not received
    on_order = np.cumsum(led.orders, axis=2) - np.cumsum(led.receipts, axis=2)
    require(on_order >= 0, "on order is negative")
    ip_end = led.on_hand + on_order
    ip_prev = np.concatenate([np.zeros_like(ip_end[:, :, :1]), ip_end[:, :, :-1]], axis=2)
    ip_review = (ip_prev + led.initial)[:, :, reviews * rp]
    require(ip_review == led.position_before, "recorded inventory position != on hand + on order")
