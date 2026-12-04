"""Rolling-origin schedule (D45).

Days are 1-based M5 day numbers (``d_1`` = 1). An origin ``o`` is the **last day the forecaster
sees**; it forecasts days ``o + 1 … o + horizon``. Consecutive origins are ``step_days`` apart, so
with ``step_days == horizon`` every evaluated day is scored exactly once per model. No horizon may
reach the holdout, which is reserved for a single final evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from dfio.config import BacktestConfig


@dataclass(frozen=True)
class OriginSchedule:
    origins: tuple[int, ...]
    horizon: int
    holdout_start: int

    def __post_init__(self) -> None:
        if not self.origins:
            raise ValueError("schedule has no origins")
        if list(self.origins) != sorted(set(self.origins)):
            raise ValueError(f"origins must be strictly increasing: {self.origins}")
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        if self.origins[0] < 2:
            raise ValueError("the first origin needs at least two days of history")
        last_day = self.origins[-1] + self.horizon
        if last_day >= self.holdout_start:
            raise ValueError(
                f"last horizon day d_{last_day} reaches the holdout starting at d_{self.holdout_start}"
            )

    @classmethod
    def from_config(cls, cfg: BacktestConfig) -> OriginSchedule:
        if cfg.window != "expanding":
            raise ValueError(f"only the expanding window is implemented, got {cfg.window!r}")
        if cfg.step_days < 1 or cfg.last_origin < cfg.first_origin:
            raise ValueError("invalid origin range")
        if (cfg.last_origin - cfg.first_origin) % cfg.step_days:
            raise ValueError("last_origin - first_origin must be a multiple of step_days")
        origins = tuple(range(cfg.first_origin, cfg.last_origin + 1, cfg.step_days))
        return cls(origins, cfg.horizon, cfg.holdout_start)

    def horizon_days(self, origin: int) -> range:
        return range(origin + 1, origin + self.horizon + 1)

    def to_dates(self, first_date: pd.Timestamp) -> list[pd.Timestamp]:
        return [day_to_date(o, first_date) for o in self.origins]


def day_to_date(day: int, first_date: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(first_date) + pd.Timedelta(days=day - 1)
