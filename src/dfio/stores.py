"""All settings of one run in one bundle: CA_1 as configured, or another store with its own folders (D249).

A store file changes only the store, the sales file, the number of days, the label day and the folders.
Every model, policy, cost and test setting is read from the shared configuration files.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import yaml

from dfio import config as c

STORE_DIR = c.REPO_ROOT / "configs" / "stores"
KEYS = {"store_id", "sales", "n_days", "last_date", "known_until", "labels_until", "folders"}
FOLDERS = {"interim", "processed", "figures"}


class StoreConfigError(ValueError):
    """A store file changes more than it may, or its folders overlap those of CA_1."""


@dataclass(frozen=True)
class StoreSettings:
    data: c.DataConfig
    seg: c.SegmentConfig
    bt: c.BacktestConfig  # output_dir = where the backtest behind the simulation is saved
    sim: c.SimulationConfig
    costs: c.CostConfig
    policy: c.PolicyConfig
    stress: c.StressConfig
    allocation: c.AllocationConfig
    lgbm: c.LgbmConfig

    def outputs(self) -> dict[str, Path]:
        """Every file or folder that a run with these settings writes."""
        return {
            "sales table": self.data.sales_long_path, "validation report": self.data.validation_report_path,
            "segments": self.seg.item_segments_path, "stockout runs": self.seg.stockout_runs_path, "closure days": self.seg.closure_days_path,
            "figures": self.seg.figures_dir, "backtest": self.bt.output_dir, "simulation": self.sim.output_dir, "policy": self.policy.policy_dir,
            "policy simulation": self.policy.simulation_dir, "stress": self.stress.output_dir, "allocation": self.allocation.output_dir,
            "model cache": self.lgbm.cache_dir, "tuning report": self.lgbm.tuning_report,
        } | ({} if self.data.known_ahead_path is None else {"known ahead": self.data.known_ahead_path})  # fmt: skip


def base_settings() -> StoreSettings:
    """CA_1. The backtest and simulation behind Phases 6-8 are those of Phase 5."""
    phase5 = c.REPO_ROOT / "data" / "processed" / "phase5"
    return StoreSettings(
        c.load_data_config(), c.load_segment_config(), replace(c.load_backtest_config(), output_dir=phase5 / "backtest"),
        replace(c.load_simulation_config(), output_dir=phase5 / "simulation"), c.load_cost_config(), c.load_policy_config(), c.load_stress_config(),
        c.load_allocation_config(), c.load_lgbm_config(),
    )  # fmt: skip


def with_models(bt: c.BacktestConfig, lgbm: c.LgbmConfig, seg: c.SegmentConfig) -> c.BacktestConfig:
    """The forecaster gets its settings with the backtest config, so worker processes never fall back to the CA_1 defaults."""
    params = {
        name: {**(p or {}), "config": lgbm, "segment_config": seg} if (p or {}).get("model", name) == "lgbm" else p for name, p in bt.model_params.items()
    }
    return replace(bt, model_params=params)


def in_folder(base: StoreSettings, processed: Path) -> StoreSettings:
    """The same settings with every result of Phases 5-8 and the model cache under ``processed``."""
    lgbm = replace(base.lgbm, cache_dir=processed / "lgbm_cache", tuning_report=processed / "tuning.json")
    sim_dir, stress_dir = processed / "simulation", processed / "stress"
    return replace(
        base,
        bt=with_models(replace(base.bt, output_dir=processed / "backtest"), lgbm, base.seg),
        sim=replace(base.sim, output_dir=sim_dir),
        policy=replace(base.policy, policy_dir=processed / "policy", simulation_dir=processed / "policy_simulation", regression_dir=sim_dir),
        stress=replace(base.stress, output_dir=stress_dir),
        allocation=replace(base.allocation, output_dir=processed / "allocation", regression_dir=stress_dir),
        lgbm=lgbm,
    )


def _inside(path: Path, folder: Path) -> bool:
    path, folder = Path(path).resolve(), Path(folder).resolve()
    return path == folder or folder in path.parents


def check_separate(store: StoreSettings, other: StoreSettings, folders: list[Path]) -> None:
    """Every output lies in the store's own folders, and none of them touches an output of ``other``."""
    for name, path in store.outputs().items():
        if not any(_inside(path, f) for f in folders):
            raise StoreConfigError(f"{name} would be written to {path}, outside the folders of the store")
    for name, path in store.outputs().items():
        for theirs, there in other.outputs().items():
            nested = _inside(there, path) or (_inside(path, there) and there != other.seg.figures_dir)  # figures/TX_1 is a subfolder by design
            if nested:
                raise StoreConfigError(f"{name} ({path}) overlaps {theirs} of {other.data.store_id} ({there})")


def load_store(path: Path | str, root: Path | str | None = None) -> StoreSettings:
    """Settings of another store from ``configs/stores/<store>.yaml``; raises if the file changes anything else."""
    path = Path(path)
    path = path if path.suffix else STORE_DIR / f"{path}.yaml"
    root = Path(root).resolve() if root is not None else c.REPO_ROOT
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if set(raw) != KEYS or set(raw["folders"]) != FOLDERS:
        raise StoreConfigError(f"{path.name}: a store file has exactly the keys {sorted(KEYS)} and the folders {sorted(FOLDERS)}")
    base = base_settings()
    if raw["store_id"] == base.data.store_id:
        raise StoreConfigError(f"{raw['store_id']} is the store of configs/data.yaml")
    interim, processed, figures = (root / raw["folders"][k] for k in ("interim", "processed", "figures"))
    data = replace(
        base.data, interim_dir=interim, processed_dir=processed, store_id=str(raw["store_id"]), sales_path=base.data.raw_dir / raw["sales"],
        n_days=int(raw["n_days"]), last_date=pd.Timestamp(raw["last_date"]), sales_long_path=interim / "sales_long.parquet",
        validation_report_path=processed / "data_validation.md", known_ahead_path=interim / "known_ahead.parquet",
        known_days=c.parse_day(raw["known_until"]), labels_until=c.parse_day(raw["labels_until"]),
    )  # fmt: skip
    if (data.last_date - data.first_date).days + 1 != data.n_days:
        raise StoreConfigError("n_days and last_date do not agree")
    if data.n_days >= base.bt.holdout_start or data.known_days < base.stress.known_until or data.labels_until != base.allocation.abc_until:
        raise StoreConfigError("sales must end before the holdout, prices must cover the last review, and labels must stop where they do for CA_1")
    seg = replace(
        base.seg, item_segments_path=processed / "item_segments.parquet", stockout_runs_path=processed / "stockout_runs.parquet",
        closure_days_path=processed / "closure_days.parquet", figures_dir=figures,
    )  # fmt: skip
    out = in_folder(replace(base, data=data, seg=seg), processed)
    check_separate(out, base, [interim, processed, figures])
    return out


def differences(a, b, prefix: str = "") -> list[str]:
    """Names of the fields in which two settings objects differ (used to prove that only folders changed)."""
    out = []
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if dataclasses.is_dataclass(x) and dataclasses.is_dataclass(y):
            out += differences(x, y, f"{prefix}{f.name}.")
        elif x != y:
            out.append(prefix + f.name)
    return out
