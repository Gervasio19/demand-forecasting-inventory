"""Accounting, KPIs and the two-way bootstrap of the stress test (D160, D166, D167, D172)."""

from __future__ import annotations

import dataclasses

import numpy as np

from dfio.config import CostConfig
from dfio.inventory.costs import CostParams
from dfio.simulation.costing import aged_units, cost_components, daily_costs, reconcile
from dfio.simulation.engine import Ledger, SimulationInvariantError, in_transit
from dfio.simulation.targets import SimulationInputs

QUANTITIES = (
    "demand", "served", "lost", "weeks", "ok_weeks", "order_lines", "on_hand_value_days", "transit_value_days", "served_value", "lost_value", "aged_value",
)  # fmt: skip
Q = {name: i for i, name in enumerate(QUANTITIES)}


def weekly_quantities(led: Ledger, inputs: SimulationInputs, age_days: int) -> np.ndarray:
    """(K, n, V, quantities) per fixed week; week r is Monday to Sunday, R days after review r (D160)."""
    k, n, v = led.target.shape
    days = np.arange(v)[:, None] * led.review_period + led.lead_time + np.arange(led.review_period)[None, :]
    price = np.nan_to_num(inputs.price).astype(np.float64)[None]

    def week(x):
        return np.broadcast_to(x, (k, n, led.n_days))[:, :, days].sum(axis=3)

    out = np.zeros((k, n, v, len(QUANTITIES)))
    out[..., Q["demand"]] = week(led.demand[None])
    out[..., Q["served"]] = week(led.served)
    out[..., Q["lost"]] = week(led.lost)
    out[..., Q["weeks"]] = 1
    out[..., Q["ok_weeks"]] = out[..., Q["lost"]] == 0
    out[..., Q["order_lines"]] = led.orders[:, :, np.arange(v) * led.review_period] > 0
    out[..., Q["on_hand_value_days"]] = week(led.on_hand * price)
    out[..., Q["transit_value_days"]] = week(in_transit(led) * price)
    out[..., Q["served_value"]] = week(led.served * price)
    out[..., Q["lost_value"]] = week(led.lost * price)
    out[..., Q["aged_value"]] = week(aged_units(led, age_days) * price)
    return out


def check_transit(led: Ledger) -> None:
    """Unit-days in transit must equal the ordered units times the days each order really travelled."""
    v = led.n_reviews
    lead = np.broadcast_to(led.lead_time if led.lead is None else led.lead, (led.demand.shape[0], v))
    placed = np.arange(v) * led.review_period
    travelled = np.minimum(lead, led.n_days - placed[None, :])
    if (in_transit(led).sum(axis=2) != (led.orders[:, :, placed].astype(np.int64) * travelled[None]).sum(axis=2)).any():
        raise SimulationInvariantError("unit-days in transit differ from orders x lead time")


def reconcile_costs(led: Ledger, inputs: SimulationInputs, item: np.ndarray, in_kpi: np.ndarray, costs: CostConfig, share: float, name: str) -> None:
    """Cost of every policy from the daily ledger against the weekly quantities."""
    for k in range(len(item)):
        one = dataclasses.replace(led, **{f: getattr(led, f)[k : k + 1] for f in ("initial", "receipts", "orders", "served", "lost", "on_hand", "target")})
        total = dict(zip(QUANTITIES, item[k].sum(axis=0)))
        for w in (0.0, share):
            reconcile(daily_costs(one, inputs, costs.base, costs.write_off_days, w, in_kpi), cost_components(total, costs.base, w), f"{name}, policy {k}")


def item_costs(item: np.ndarray, costs: CostParams, share: float) -> np.ndarray:
    """Total cost from an array whose last axis holds the quantities."""
    return sum(cost_components({q: item[..., i] for q, i in Q.items()}, costs, share).values())


def kpis(total: np.ndarray, n_days: int, n_runs: int, costs: CostParams, shares: tuple[float, ...]) -> dict[str, float]:
    """KPIs of quantities summed over items and over ``n_runs`` simulations; amounts are per simulation."""
    t = {q: float(total[i]) for q, i in Q.items()}
    parts = cost_components(t, costs, 1.0)

    def ratio(a, b):
        return a / b if b > 0 else np.nan

    out = {
        "fill_rate": ratio(t["served"], t["demand"]),
        "csl": ratio(t["ok_weeks"], t["weeks"]),
        "on_hand_cost": t["on_hand_value_days"] * costs.unit_cost / n_days / n_runs,
        "transit_cost": t["transit_value_days"] * costs.unit_cost / n_days / n_runs,
        "turnover": 365 * ratio(t["served_value"], t["on_hand_value_days"]),
        "demand_units": t["demand"] / n_runs,
        "lost_units": t["lost"] / n_runs,
        "order_lines": t["order_lines"] / n_runs,
    }
    out |= {c: parts[c] / n_runs for c in ("holding", "stockout", "ordering")}
    operating = parts["holding"] + parts["stockout"] + parts["ordering"]
    for w in shares:
        out[f"write_off_{w * 100:.0f}"] = w * parts["write_off"] / n_runs
        out[f"total_{w * 100:.0f}"] = (operating + w * parts["write_off"]) / n_runs
    return out


class TwoWayBootstrap:
    """Percentile intervals of sum-over-items, mean-over-seeds of an (items, seeds) matrix (D166).

    With one seed this is the item bootstrap of Phase 6 (D86), resample for resample.
    """

    def __init__(self, n_items: int, n_seeds: int, resamples: int, seed: int, confidence: float):
        rng = np.random.default_rng(seed)
        self.items = rng.multinomial(n_items, np.full(n_items, 1.0 / n_items), size=resamples).astype(np.float64)
        self.seeds = rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=resamples) / n_seeds
        self.q = [(1 - confidence) / 2, (1 + confidence) / 2]

    def interval(self, x: np.ndarray) -> tuple[float, float, float]:
        """(point estimate, low, high)."""
        lo, hi = np.quantile(((self.items @ x) * self.seeds).sum(axis=1), self.q)
        return float(x.sum(axis=0).mean()), float(lo), float(hi)


def worst_seeds(seed_cost: np.ndarray, n_worst: int) -> np.ndarray:
    """Indices of the most expensive seeds, highest first; ties go to the lower seed."""
    return np.argsort(-np.asarray(seed_cost), kind="stable")[:n_worst]
