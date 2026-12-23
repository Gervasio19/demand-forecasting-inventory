"""Hypothetical cost model [H] and the newsvendor target it implies (D127, D128, D133).

Every cost except the order line is proportional to the shelf price P, so each is written here as a
share of P: that is why the critical ratio is the same for all items (D129).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class CostParams:
    margin: float  # unit cost = P * (1 - margin)
    holding_rate: float  # per year of unit cost
    goodwill: float  # share of P per lost unit
    order_line: float  # USD per order line

    def __post_init__(self) -> None:
        if not 0 <= self.margin < 1:
            raise ValueError(f"margin must be in [0, 1): {self.margin}")
        if min(self.holding_rate, self.goodwill, self.order_line) < 0:
            raise ValueError("costs must be non-negative")

    @property
    def unit_cost(self) -> float:
        return 1.0 - self.margin

    @property
    def holding_per_day(self) -> float:
        return self.unit_cost * self.holding_rate / DAYS_PER_YEAR

    @property
    def underage(self) -> float:
        """Cu: lost margin + goodwill of one unit that is not on the shelf."""
        return self.margin + self.goodwill

    def overage(self, review_period: int, write_off_share: float = 0.0, write_off_days: int = 1) -> float:
        """Co: one extra unit of S held for one review cycle, plus the write-off spread per cycle (D133)."""
        return self.holding_per_day * review_period + write_off_share * self.unit_cost * review_period / write_off_days

    def scaled(self, name: str, factor: float) -> CostParams:
        """One-at-a-time sensitivity: the named parameter multiplied by ``factor``."""
        return replace(self, **{name: getattr(self, name) * factor})


def critical_ratio(
    costs: CostParams, review_period: int, clip: tuple[float, float], write_off_share: float = 0.0, write_off_days: int = 1
) -> float:
    """tau* = Cu / (Cu + Co), clipped (D128)."""
    cu, co = costs.underage, costs.overage(review_period, write_off_share, write_off_days)
    if cu + co <= 0:
        raise ValueError("the critical ratio needs a positive cost")
    return min(max(cu / (cu + co), clip[0]), clip[1])
