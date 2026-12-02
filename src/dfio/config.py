"""Project configuration: load ``configs/data.yaml`` and resolve paths.

All paths in the YAML file are relative to the repository root. They are resolved
to absolute paths here so the rest of the code never depends on the current
working directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_DATA_CONFIG: Path = REPO_ROOT / "configs" / "data.yaml"


@dataclass(frozen=True)
class DataConfig:
    """Resolved data configuration for Phase 1."""

    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    calendar_path: Path
    sell_prices_path: Path
    sales_path: Path
    store_id: str
    categories: tuple[str, ...]
    n_series: int
    n_days: int
    first_date: pd.Timestamp
    last_date: pd.Timestamp
    sales_long_path: Path
    validation_report_path: Path

    @property
    def raw_files(self) -> dict[str, Path]:
        """Raw input files by logical name."""
        return {
            "calendar": self.calendar_path,
            "sell_prices": self.sell_prices_path,
            "sales": self.sales_path,
        }


def load_data_config(path: Path | str | None = None, root: Path | str | None = None) -> DataConfig:
    """Load the data config and resolve its relative paths against ``root``.

    Args:
        path: YAML file to read. Defaults to ``configs/data.yaml`` in the repo.
        root: Directory that relative paths are resolved against. Defaults to the
            repository root (tests point this at a temporary directory).
    """
    path = Path(path) if path is not None else DEFAULT_DATA_CONFIG
    root = Path(root).resolve() if root is not None else REPO_ROOT
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    paths = raw["paths"]
    files = raw["raw_files"]
    raw_dir = root / paths["raw_dir"]
    interim_dir = root / paths["interim_dir"]
    expected = raw["expected"]

    return DataConfig(
        raw_dir=raw_dir,
        interim_dir=interim_dir,
        processed_dir=root / paths["processed_dir"],
        calendar_path=raw_dir / files["calendar"],
        sell_prices_path=raw_dir / files["sell_prices"],
        sales_path=raw_dir / files["sales"],
        store_id=str(raw["subset"]["store_id"]),
        categories=tuple(raw["subset"]["categories"]),
        n_series=int(expected["n_series"]),
        n_days=int(expected["n_days"]),
        first_date=pd.Timestamp(expected["first_date"]),
        last_date=pd.Timestamp(expected["last_date"]),
        sales_long_path=interim_dir / raw["outputs"]["sales_long"],
        validation_report_path=root / raw["outputs"]["validation_report"],
    )
