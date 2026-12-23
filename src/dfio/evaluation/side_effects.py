"""Side effects of the dormant-item head: backtest and simulation, reported and never gated (D120)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dfio.evaluation.backtest import qcol, read_model


def dormant_side_effects(backtest_dir: Path, simulation_dir: Path, models: list[str], levels, tau: float, fit_mask: str = "base") -> pd.DataFrame:
    """Long table (model, source, measure, value) for the items dormant at the origin / at the review."""
    rows = []
    top = qcol(max(levels))
    for m in models:
        w = read_model(backtest_dir, "forecasts_window", m)
        w = w[(w["fit_mask"].astype(str) == fit_mask) & (w["block"] == 1) & w["dormant_at_origin"]]
        by = {name: w[w["window"].astype(str) == name].set_index(["origin", "item_id"]).sort_index() for name in ("7d", "14d")}
        for name, g in by.items():
            off = g[g["actual"] == 0]
            q95 = off[qcol(0.95)]
            rows += [
                (m, "backtest", f"{name}: item-origins that stay off", len(off)),
                (m, "backtest", f"{name}: share with q0.95 > 0, stay off", (q95 > 0).mean()),
                (m, "backtest", f"{name}: sum of q0.95, stay off", q95.sum()),
                (m, "backtest", f"{name}: largest q0.99", g[top].max()),
            ]
        cols = [qcol(lv) for lv in levels]
        if not by["7d"].index.equals(by["14d"].index):
            raise ValueError(f"{m}: 7d and 14d windows cover different item-origins")
        crossed = by["7d"][cols].to_numpy() > by["14d"][cols].to_numpy()
        rows.append((m, "backtest", "7d quantile above the 14d one (cells)", crossed.sum()))
        rows.append((m, "backtest", "7d quantile above the 14d one (share)", crossed.mean()))
    spells = pd.read_parquet(simulation_dir / "spell_summary.parquet")
    spells = spells[np.isclose(spells["tau"], tau) & (spells["spells"].astype(str) == "all")]
    spells = spells.set_index(spells["driver"].astype(str))
    groups = pd.read_parquet(simulation_dir / "dormant.parquet")
    groups = groups[np.isclose(groups["tau"], tau)]
    groups = groups.set_index([groups["driver"].astype(str), groups["group"].astype(str)])
    for m in models:
        if m not in spells.index:
            continue
        for col in ("n_spells", "stock_start_value", "still_on_hand_value", "stock_start", "still_on_hand", "ordered_in_spell"):
            rows.append((m, "simulation", f"spells: {col}", spells.loc[m, col]))
        for col in ("avg_on_hand", "avg_value", "ordered_units"):
            rows.append((m, "simulation", f"dormant cycles: {col}", groups.loc[(m, "dormant_all"), col]))
        for col in ("fill_rate", "lost_units", "csl", "coverage"):
            if (m, "dormant_restart") in groups.index:
                rows.append((m, "simulation", f"restarts: {col}", groups.loc[(m, "dormant_restart"), col]))
    return pd.DataFrame(rows, columns=["model", "source", "measure", "value"]).astype({"value": float})
