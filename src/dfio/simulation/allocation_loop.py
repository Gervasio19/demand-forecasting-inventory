"""Weekly budget allocation inside the simulated store (D195-D199).

What a method orders depends on its own stock, so the plan is made while the store is simulated. The
resulting levels are then replayed by the engine of Phases 4-7, which checks every identity and is the
only source of costs. The budget is checked again on that ledger.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dfio.config import CostConfig
from dfio.inventory.allocation import BUDGET_TOLERANCE, CYC, CYC_MIN, GREEDY, UNI, Allocation, Order, Steps, allocate, allocate_with_floors
from dfio.simulation.engine import Ledger, SimulationInvariantError, simulate
from dfio.simulation.stress import Job, SeedResult, account
from dfio.simulation.targets import SimulationInputs

TRACE = ("held", "used", "shadow_price", "implied_tau", "over", "floor", "n_zero", "n_watched", "stuck_value")


class BudgetError(RuntimeError):
    """A new order took the stock above the budget."""


@dataclass(frozen=True)
class Store:
    """Everything the workers need except the buying orders, which they read from disk."""

    inputs: SimulationInputs
    unit_cost: np.ndarray  # (n, V) last known price x (1 - margin); 0 before an item enters
    watched: np.ndarray  # (n, V) entered, not dormant, expected demand at or above the reporting limit
    category: np.ndarray  # (n,) codes
    min_fill: float
    costs: CostConfig
    review_period: int
    lead_time: int
    warmup_weeks: int
    share: float  # largest write-off share, for the cost check
    orders: Path


@dataclass(frozen=True)
class Task:
    method: str
    budgets: tuple[tuple[str, float], ...]  # (label, dollars)
    seeds: tuple[int, ...]
    leads: np.ndarray  # (len(seeds), V)


@dataclass(frozen=True)
class TaskResult:
    method: str
    labels: tuple[str, ...]
    seeds: list[SeedResult]
    trace: np.ndarray  # (len(seeds), K, V, len(TRACE))


class OrderBook:
    """Steps and buying orders of every review, stored flat so that processes can share them."""

    def __init__(self, folder: Path, methods: tuple[str, ...], mapped: bool = True):
        load = lambda name: np.load(Path(folder) / f"{name}.npy", mmap_mode="r" if mapped else None)  # noqa: E731
        self.offsets, self.loss, self.at_zero = load("offsets"), load("loss"), load("loss_at_zero")
        self.start = np.concatenate([[0], np.cumsum(self.offsets[:, -1])])
        self.rank, self.key, self.useful = ({m: load(f"{what}_{m}") for m in methods} for what in ("rank", "key", "useful"))
        self.steps = [
            Steps(np.asarray(o), np.empty(0), np.asarray(self.loss[a:b]), np.asarray(self.at_zero[r]), 0)
            for r, (o, a, b) in enumerate(zip(self.offsets, self.start, self.start[1:]))
        ]

    def order(self, method: str, review: int) -> Order:
        part = slice(self.start[review], self.start[review + 1])
        return Order(np.asarray(self.rank[method][part]), np.asarray(self.key[method][part]), int(self.useful[method][review]))

    @staticmethod
    def write(folder: Path, steps: list[Steps], orders: dict[str, list[Order]]) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "offsets.npy", np.stack([s.offset for s in steps]))
        np.save(folder / "loss.npy", np.concatenate([s.loss for s in steps]))
        np.save(folder / "loss_at_zero.npy", np.stack([s.loss_at_zero for s in steps]))
        for m, per_review in orders.items():
            np.save(folder / f"rank_{m}.npy", np.concatenate([o.rank for o in per_review]))
            np.save(folder / f"key_{m}.npy", np.concatenate([o.key for o in per_review]))
            np.save(folder / f"useful_{m}.npy", np.array([o.n_useful for o in per_review]))


def plan(store: Store, book: OrderBook, method: str, budget: float, lead: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """((n, V) level after every review, (V, TRACE) budget trace) of one simulated store."""
    x = store.inputs
    n, v = x.dormant.shape
    level = np.zeros((n, v), np.int64)
    trace = np.full((v, len(TRACE)), np.nan)
    on_hand, on_order = np.zeros(n, np.int64), np.zeros(n, np.int64)
    arriving = np.zeros((n, x.demand.shape[1] + int(lead.max()) + 1), np.int64)
    for r in range(v):
        day, steps, c = r * store.review_period, book.steps[r], store.unit_cost[:, r]
        on_hand += arriving[:, day]
        on_order -= arriving[:, day]
        position = on_hand + on_order
        order = book.order(method, r)
        if method == CYC_MIN:
            a: Allocation = allocate_with_floors(order, steps, position, c, budget, store.category, store.min_fill)
        else:
            a = allocate(order, steps, position, c, budget)
        q = a.level - position
        opening = x.entry == r
        on_hand += np.where(opening, q, 0)
        q = np.where(opening, 0, q)
        on_order += q
        arriving[:, day + int(lead[r])] += q
        level[:, r] = a.level
        watched = store.watched[:, r]
        dollars = a.price if method in (CYC, CYC_MIN, GREEDY) else np.nan  # the other keys are not money
        common_tau = 1.0 - a.price if method == UNI and a.price > 0 else np.nan
        trace[r] = (float(position @ c), a.used, dollars, common_tau, a.over, a.floor, int((watched & (a.level == 0)).sum()), int(watched.sum()),
                    float(np.maximum(position - steps.top, 0) @ c))  # fmt: skip
        for d in range(day, day + store.review_period):
            if d > day:
                on_hand += arriving[:, d]
                on_order -= arriving[:, d]
            on_hand -= np.minimum(on_hand, x.demand[:, d])
    return level, trace


def check_budget(led: Ledger, store: Store, budgets: tuple[float, ...]) -> None:
    """No order and no opening stock may take the position at cost above the budget, at any review."""
    days = np.arange(led.n_reviews) * led.review_period
    bought = led.orders[:, :, days] + led.initial[:, :, days]
    after = led.position_before + led.orders[:, :, days]  # the recorded position includes opening stock
    value = (after * store.unit_cost[None]).sum(axis=1)
    bad = (value > np.asarray(budgets)[:, None] + 10 * BUDGET_TOLERANCE) & (bought.sum(axis=1) > 0)
    if bad.any():
        k, r = np.argwhere(bad)[0]
        raise BudgetError(f"review {r}: ${value[k, r]:,.2f} after ordering, budget ${budgets[k]:,.2f} ({int(bad.sum())} reviews)")


def run_task(store: Store, book: OrderBook, task: Task) -> TaskResult:
    results, traces = [], []
    names, amounts = zip(*task.budgets)
    for seed, lead in zip(task.seeds, task.leads):
        planned = [plan(store, book, task.method, b, lead) for b in amounts]
        level = np.stack([p[0] for p in planned])
        led = simulate(store.inputs.demand, level, store.inputs.entry, store.review_period, store.lead_time, None, lead)
        if (led.position_before + led.orders[:, :, np.arange(led.n_reviews) * store.review_period] != level).any():
            raise SimulationInvariantError(f"{task.method}: the engine does not reproduce the planned positions")
        check_budget(led, store, amounts)
        job = Job(store.inputs, level, None, (seed,), lead[None], store.review_period, store.lead_time, store.warmup_weeks, store.costs, store.share,
                  f"{task.method} {'/'.join(names)}")  # fmt: skip
        results.append(account(led, job, seed))
        traces.append(np.stack([p[1] for p in planned]))
    return TaskResult(task.method, names, results, np.stack(traces))


_WORKER: tuple[Store, OrderBook] | None = None


def start_worker(store: Store, methods: tuple[str, ...]) -> None:
    global _WORKER
    _WORKER = store, OrderBook(store.orders, methods)


def work(task: Task) -> TaskResult:
    return run_task(*_WORKER, task)
