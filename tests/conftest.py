"""Pytest fixtures. Synthetic data builders live in ``tests/helpers.py``."""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import make_calendar, make_sales_wide, make_sell_prices, write_config

from dfio.config import DataConfig, load_data_config


@pytest.fixture
def synth_cfg(tmp_path: Path) -> DataConfig:
    """Config pointing at freshly written synthetic raw CSVs under ``tmp_path``."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    make_calendar().to_csv(raw / "calendar.csv", index=False)
    make_sell_prices().to_csv(raw / "sell_prices.csv", index=False)
    make_sales_wide().to_csv(raw / "sales_train_evaluation.csv", index=False)
    return load_data_config(write_config(tmp_path), root=tmp_path)
