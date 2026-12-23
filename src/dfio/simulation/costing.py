"""Cost accounting on the simulated ledger (D127, D133).

The ledger gives four quantities that do not depend on any cost parameter: stock value-days, value
of lost units, order lines and value of units that reach the write-off age. Every cost scenario is a
linear combination of them, so one simulation can be priced under any scenario (D142).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dfio.inventory.costs import CostParams
from dfio.simulation.engine import Ledger
from dfio.simulation.targets import SimulationInputs

QUANTITIES = ("on_hand_value_days", "lost_value", "order_lines", "aged_value")
COMPONENTS = ("holding", "stockout", "ordering", "write_off")


class CostReconciliationError(RuntimeError):
    """Costs from the daily ledger and from the cycle table disagree."""


def aged_units(led: Ledger, age_days: int) -> np.ndarray:
    """(K, n, D) units whose age reaches ``age_days`` on each day and that are still on hand at its end.

    First in, first out: what was received up to day t - A and is not covered by all sales up to t.
    A unit is counted once, on the day exactly ``age_days`` after its receipt.
    """
    received = (led.initial + led.receipts).astype(np.int64)
    out = np.zeros(received.shape, np.int64)
    if age_days >= led.n_days:
        return out
    old = np.cumsum(received, axis=2)[:, :, : led.n_days - age_days]
    sold = np.cumsum(led.served, axis=2, dtype=np.int64)[:, :, age_days:]
    out[:, :, age_days:] = np.minimum(received[:, :, : led.n_days - age_days], np.maximum(0, old - sold))
    return out


def cost_quantities(led: Ledger, inputs: SimulationInputs, age_days: int) -> pd.DataFrame:
    """The four quantities per governed cycle, row for row like ``kpis.cycle_frame``."""
    k, n, v = led.target.shape
    days = np.arange(v)[:, None] * led.review_period + led.lead_time + np.arange(led.review_period)[None, :]
    price = np.nan_to_num(inputs.price).astype(np.float64)[None]

    def per_cycle(x: np.ndarray) -> np.ndarray:
        return (x * price)[:, :, days].sum(axis=3).ravel()

    entered = np.broadcast_to(np.arange(v)[None, :] >= led.entry[:, None], (k, n, v)).ravel()
    return pd.DataFrame(
        {
            "on_hand_value_days": per_cycle(led.on_hand),
            "lost_value": per_cycle(led.lost),
            "order_lines": (led.orders[:, :, np.arange(v) * led.review_period] > 0).ravel().astype(np.int64),
            "aged_value": per_cycle(aged_units(led, age_days)),
        }
    )[entered].reset_index(drop=True)


def cost_components(q, costs: CostParams, write_off_share: float = 0.0) -> dict:
    """Cost components from the quantities ``q`` (any mapping of numbers, arrays or Series)."""
    return {
        "holding": q["on_hand_value_days"] * costs.holding_per_day,
        "stockout": q["lost_value"] * costs.underage,
        "ordering": q["order_lines"] * costs.order_line,
        "write_off": q["aged_value"] * (write_off_share * costs.unit_cost),
    }


def total_cost(q, costs: CostParams, write_off_share: float = 0.0):
    return sum(cost_components(q, costs, write_off_share).values())


def daily_costs(led: Ledger, inputs: SimulationInputs, costs: CostParams, age_days: int, write_off_share: float, in_kpi: np.ndarray) -> dict:
    """The same components summed day by day over the KPI window, without the cycle table.

    ``in_kpi`` (n, V): counted cycles. An order line is booked on the day its goods arrive.
    """
    d = np.arange(led.n_days)
    review = (d - led.lead_time) // led.review_period  # the cycle a day belongs to
    ok = (d >= led.lead_time) & (review < led.n_reviews)
    counted = np.where(ok[None, :], in_kpi[:, np.clip(review, 0, led.n_reviews - 1)], False)
    price = np.where(counted, np.nan_to_num(inputs.price).astype(np.float64), 0.0)
    unit = price * costs.unit_cost
    arrivals = np.zeros(led.on_hand.shape, bool)
    arrivals[:, :, led.lead_time :] = led.orders[:, :, : led.n_days - led.lead_time] > 0
    return {
        "holding": float((led.on_hand * unit).sum() * costs.holding_rate / 365),
        "stockout": float((led.lost * price).sum() * (costs.margin + costs.goodwill)),
        "ordering": float((arrivals & counted[None]).sum() * costs.order_line),
        "write_off": float((aged_units(led, age_days) * unit).sum() * write_off_share),
    }


def reconcile(daily: dict, cycles: dict, name: str, rtol: float = 1e-9) -> None:
    for c in COMPONENTS:
        if not np.isclose(daily[c], cycles[c], rtol=rtol, atol=1e-6):
            raise CostReconciliationError(f"{name}: {c} is {daily[c]:.6f} from the ledger but {cycles[c]:.6f} from the cycles")
