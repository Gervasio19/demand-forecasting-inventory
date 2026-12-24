"""Reads the app artifacts of one mode and refuses anything that could hold holdout sales (D218, D225)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from dfio.app.core import Inputs

SCHEMA = 1
REAL, SYNTHETIC = "M5", "SYNTHETIC"
NO_BUDGET = "none"
TABLES = ("items", "scenarios", "stored_costs", "comparisons", "models", "calibration")


class ArtifactError(RuntimeError):
    """The artifacts are missing, incomplete or not allowed."""


@dataclass(frozen=True)
class AppData:
    folder: Path
    manifest: dict

    @property
    def synthetic(self) -> bool:
        return self.manifest["source"] == SYNTHETIC

    @property
    def reviews(self) -> list[str]:
        return self.manifest["reviews"]

    @property
    def states(self) -> dict[str, float | None]:
        """Label of a budget level -> dollars (None: no budget)."""
        return self.manifest["budgets"]

    @property
    def windows(self) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
        m = self.manifest
        return tuple(m["long_windows"]), tuple(m["short_windows"]), tuple(m["lead_probs"])

    @property
    def base_inputs(self) -> Inputs:
        return Inputs(**self.manifest["base_costs"], write_off_days=self.manifest["write_off_days"])

    @cached_property
    def dates(self) -> pd.DatetimeIndex:
        return pd.date_range(self.manifest["first_day"], self.manifest["last_sales_day"])

    def table(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.folder / f"{name}.parquet")

    def week(self, review: str) -> pd.DataFrame:
        """Forecast distributions, prices and stock of every item at one review, with the item labels."""
        w = pd.read_parquet(self.folder / "weeks" / f"{review}.parquet")
        return pd.concat([self.table("items")[["item_id", "dept_id", "cat_id"]], w], axis=1)

    def sales(self) -> np.ndarray:
        """(items, days) observed sales, memory-mapped."""
        s = np.load(self.folder / "sales.npy", mmap_mode="r")
        if s.shape[1] != len(self.dates):
            raise ArtifactError("sales.npy does not match the days in manifest.json")
        return s

    def dormant(self) -> np.ndarray:
        """(items, days) dormant days, judged on the last sales day; pages use ``dormant_at``."""
        bits = np.load(self.folder / "dormant.npy")
        return np.unpackbits(bits, axis=1, count=len(self.dates)).astype(bool)

    def dormant_at(self, review: str, days: np.ndarray, known: np.ndarray) -> np.ndarray:
        """Dormant days up to ``review`` as they were known then.

        A period that ended earlier is judged with its own past. One still open on the review day counts only if
        ``known``, the flag of that week, says so: later sales may have been needed to recognise it.
        """
        out = days[:, : self.dates.get_loc(pd.Timestamp(review)) + 1].copy()
        for i in np.flatnonzero(out[:, -1] & ~known):
            awake = np.flatnonzero(~out[i])
            out[i, awake[-1] + 1 if len(awake) else 0 :] = False
        return out


def open_store(folder: Path) -> AppData:
    folder = Path(folder)
    path = folder / "manifest.json"
    if not path.is_file():
        raise ArtifactError(f"no app data in {folder}")
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("schema") != SCHEMA:
        raise ArtifactError(f"{folder} was written by another version of the app; build it again")
    if m["source"] not in (REAL, SYNTHETIC):
        raise ArtifactError(f"unknown source {m['source']!r}")
    if pd.Timestamp(m["last_sales_day"]) >= pd.Timestamp(m["holdout_start"]):
        raise ArtifactError("the sales reach into the holdout")
    missing = [f for f in m["files"] if not (folder / f).is_file()]
    if missing:
        raise ArtifactError(f"{len(missing)} files are missing in {folder}, first: {missing[0]}")
    return AppData(folder, m)
