"""The Phase 6 policies: one (S, s) pair per item and review for each (D128-D141)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dfio.config import CostConfig, PolicyConfig
from dfio.forecasting.base import WindowDist
from dfio.inventory.costs import critical_ratio
from dfio.inventory.newsvendor import fill_rate_target, quantile_target
from dfio.inventory.reorder import reorder_point
from dfio.inventory.smoothing import smooth_targets

UNIFORM, COST, REORDER, FILL, DORMANT_ZERO, SMOOTH = "U95", "NV", "RSS", "FR98", "DZ", "SM"


@dataclass(frozen=True)
class Policy:
    name: str
    tau: float  # target of non-dormant items (NaN where a rule other than a quantile applies)
    tau_dormant: float
    target: np.ndarray  # (n, V) S, 0 before entry
    reorder: np.ndarray | None = None  # (n, V) s; None = order whenever below S


def scenario_policy(name: str) -> str:
    return f"{COST}[{name}]"


def reorder_policy(order_line: float, base: float) -> str:
    return REORDER if order_line == base else f"{REORDER}[K={order_line:.2f}]"


def write_off_policy(share: float) -> str:
    return f"WO{share:.0%}".rstrip("%")


def build_policies(
    dist: WindowDist, entered: np.ndarray, dormant: np.ndarray, fill_items: np.ndarray, price: np.ndarray,
    costs: CostConfig, cfg: PolicyConfig, review_period: int, protection: int, full: bool,
) -> list[Policy]:  # fmt: skip
    """``dist`` holds (n, V) arrays; ``full`` False builds only the uniform and cost-based targets."""

    def tau_of(c, share=0.0):
        return critical_ratio(c, review_period, cfg.tau_clip, share, costs.write_off_days)

    def quantile(tau):
        return np.where(entered, quantile_target(dist, tau), 0)

    base = tau_of(costs.base)
    nv = quantile(base)
    out = [Policy(UNIFORM, cfg.uniform_tau, cfg.uniform_tau, quantile(cfg.uniform_tau)), Policy(COST, base, base, nv)]
    if not full:
        return out
    for name, c in costs.scenarios.items():
        t = tau_of(c)
        out.append(Policy(scenario_policy(name), t, t, quantile(t)))
    for k in sorted({costs.base.order_line, *costs.order_lines}):
        c = costs.base.scaled("order_line", k / costs.base.order_line)
        s = np.where(entered, reorder_point(dist, nv, price, c, review_period), -1)
        out.append(Policy(reorder_policy(k, costs.base.order_line), base, base, nv, s))
    fr = np.where(entered & fill_items[:, None] & ~dormant, fill_rate_target(dist, cfg.fill_target, review_period, protection), nv)
    out.append(Policy(FILL, base, base, fr))
    out.append(Policy(DORMANT_ZERO, base, 0.0, np.where(dormant, 0, nv)))
    for w in costs.write_off_shares:
        t = tau_of(costs.base, w)
        out.append(Policy(write_off_policy(w), base, t, quantile(np.where(dormant, t, base))))
    entry = entered.argmax(axis=1)
    out.append(Policy(SMOOTH, base, base, smooth_targets(nv, dormant, entry, cfg.max_change, cfg.min_units)))
    return out
