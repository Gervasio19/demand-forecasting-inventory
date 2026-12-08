"""Scoreboard: metrics per scenario x resolution x segment slice x model (D46, D50, D53).

Cells scored per scenario:
- daily: the scenario's fit mask, open days only (closure days are forecast 0 by rule and
  excluded, D51), minus the scenario's extra exclusions (``dormant_at_origin`` = whole
  item-origin, ``dormant_retro`` / ``stockout_retro`` = individual days);
- windows: block 1 of each window family (the protection interval starting at origin + 1),
  with the same exclusions applied to any day of the block.

Pre-launch rows never appear: an item enters an origin only once it has sold (D52), and after
its first sale it is always active in CA_1.

Point metrics: WAPE, bias. Quantile metrics: wQL per level (mean over levels reported), coverage
bounds (P(y < q), P(y ≤ q)). Scaled metrics (daily only): RMSSE / MASE per (origin, item) with the
item's naive scale over its base-mask history, summarised as mean / median / p90 and a
revenue-weighted mean (WRMSSE, weights = revenue of the 28 days before the origin).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dfio.config import BacktestConfig
from dfio.evaluation.backtest import qcol, read_model

ALL = "all"


def _scenario_cells(df: pd.DataFrame, scen, daily: bool) -> pd.Series:
    keep = df["fit_mask"].astype(str) == scen.fit_mask
    keep &= ~df["is_closed"] if daily else df["n_open_days"] > 0
    for flag in scen.exclude:
        keep &= ~df[flag]
    return keep


def _cell_stats(df: pd.DataFrame, levels) -> pd.DataFrame:
    y = df["actual"].to_numpy(np.float64)
    f = df["mean"].to_numpy(np.float64)
    out = {"n": np.ones(len(df)), "y": y, "abs_e": np.abs(y - f), "e": f - y}
    for lv in levels:
        q = df[qcol(lv)].to_numpy(np.float64)
        diff = y - q
        out[f"pin_{qcol(lv)}"] = np.where(diff >= 0, lv * diff, (lv - 1.0) * diff)
        out[f"lt_{qcol(lv)}"] = (y < q).astype(np.float64)
        out[f"le_{qcol(lv)}"] = (y <= q).astype(np.float64)
    return pd.DataFrame(out, index=df.index)


def _summaries(sums: pd.DataFrame, levels) -> pd.DataFrame:
    """Turn per-group sums into WAPE, bias, wQL and coverage columns."""
    y = sums["y"].where(sums["y"] > 0)
    res = pd.DataFrame(index=sums.index)
    res["n_obs"] = sums["n"]
    res["wape"] = sums["abs_e"] / y
    res["bias"] = sums["e"] / y
    wqls = []
    for lv in levels:
        c = qcol(lv)
        res[f"wql_{c}"] = 2 * sums[f"pin_{c}"] / y
        wqls.append(res[f"wql_{c}"])
        res[f"cov_lo_{c}"] = sums[f"lt_{c}"] / sums["n"]
        res[f"cov_hi_{c}"] = sums[f"le_{c}"] / sums["n"]
    res["wql_mean"] = pd.concat(wqls, axis=1).mean(axis=1, skipna=False)
    return res


def _grouped(stats: pd.DataFrame, keys: pd.DataFrame, slices) -> dict[tuple[str, str], pd.Series]:
    """Sum cell stats per slice value; returns {(slice_dim, slice_value): sums}."""
    out = {}
    total = stats.sum()
    out[(ALL, ALL)] = total
    for dim in slices:
        for val, grp in stats.groupby(keys[dim].to_numpy(), sort=True):
            out[(dim, str(val))] = grp.sum()
    return out


def _scaled(cells: pd.DataFrame, item_origin: pd.DataFrame) -> pd.DataFrame:
    """Per (origin, item) RMSSE and MASE over the given daily cells."""
    e = cells["actual"].to_numpy(np.float64) - cells["mean"].to_numpy(np.float64)
    tmp = pd.DataFrame({"origin": cells["origin"], "item_id": cells["item_id"].astype(str), "se": e**2, "ae": np.abs(e)})
    agg = tmp.groupby(["origin", "item_id"], sort=True).agg(mse=("se", "mean"), mae=("ae", "mean")).reset_index()
    agg = agg.merge(item_origin, on=["origin", "item_id"], how="left", validate="one_to_one")
    agg["rmsse"] = np.sqrt(agg["mse"] / agg["scale_sq"])
    agg["mase"] = agg["mae"] / agg["scale_abs"]
    return agg


def _scaled_summary(agg: pd.DataFrame) -> dict:
    r = agg["rmsse"]
    ok = r.notna()
    w = agg.loc[ok, "weight"]
    return {
        "rmsse_mean": r.mean(),
        "rmsse_median": r.median(),
        "rmsse_p90": r.quantile(0.9),
        "wrmsse": float((r[ok] * w).sum() / w.sum()) if w.sum() > 0 else np.nan,
        "mase_mean": agg["mase"].mean(),
        "n_item_origins": float(len(agg)),
        "n_unscaled": float((~ok).sum()),
    }


def score_model(
    name: str,
    daily: pd.DataFrame,
    window: pd.DataFrame,
    item_origin: pd.DataFrame,
    segments: pd.DataFrame,
    cfg: BacktestConfig,
) -> dict[str, list[dict]]:
    """All scoreboard rows for one model."""
    levels = cfg.quantiles
    seg = segments.set_index("item_id")[list(cfg.slices)].astype(str)
    rows = {"scoreboard": [], "calibration": [], "per_origin": [], "by_block": []}
    io = item_origin.assign(item_id=item_origin["item_id"].astype(str))

    def emit(scen, resolution, dim, val, metrics: dict):
        for metric, value in metrics.items():
            rows["scoreboard"].append(
                dict(scenario=scen, resolution=resolution, slice_dim=dim, slice_value=val, model=name, metric=metric, value=float(value))
            )

    def emit_cal(scen, resolution, dim, val, summ: pd.Series):
        for lv in levels:
            c = qcol(lv)
            rows["calibration"].append(
                dict(scenario=scen, resolution=resolution, slice_dim=dim, slice_value=val, model=name, level=lv,
                     cov_lower=float(summ[f"cov_lo_{c}"]), cov_upper=float(summ[f"cov_hi_{c}"]), n_obs=float(summ["n_obs"]))
            )

    for scen in cfg.scenarios:
        # ---- daily
        cells = daily[_scenario_cells(daily, scen, daily=True)]
        if cells.empty:
            continue  # model not run with this fit mask (ETS in B/C)
        keys = seg.reindex(cells["item_id"].astype(str)).set_axis(cells.index)
        stats = _cell_stats(cells, levels)
        groups = _grouped(stats, keys, cfg.slices)
        scaled = _scaled(cells, io)
        scaled_keys = seg.reindex(scaled["item_id"])
        for (dim, val), sums in groups.items():
            summ = _summaries(sums.to_frame().T, levels).iloc[0]
            metrics = summ.to_dict()
            sub = scaled if dim == ALL else scaled[(scaled_keys[dim] == val).to_numpy()]
            metrics.update(_scaled_summary(sub))
            emit(scen.name, "daily", dim, val, metrics)
            emit_cal(scen.name, "daily", dim, val, summ)
        per_o = stats.groupby(cells["origin"].to_numpy()).sum()
        po = _summaries(per_o, levels)
        po_scaled = scaled.groupby("origin")["rmsse"].mean()
        for origin, r in po.iterrows():
            for metric in ("wape", "bias", "wql_mean"):
                rows["per_origin"].append(dict(scenario=scen.name, resolution="daily", origin=origin, model=name, metric=metric, value=float(r[metric])))
            rows["per_origin"].append(dict(scenario=scen.name, resolution="daily", origin=origin, model=name, metric="rmsse_mean", value=float(po_scaled.get(origin, np.nan))))

        # ---- windows
        wcells_all = window[_scenario_cells(window, scen, daily=False)]
        for wname in pd.unique(wcells_all["window"].astype(str)):
            wfam = wcells_all[wcells_all["window"].astype(str) == wname]
            # horizon decay: every block, slice all
            for block, grp in wfam.groupby("block", sort=True):
                summ = _summaries(_cell_stats(grp, levels).sum().to_frame().T, levels).iloc[0]
                for metric in ["wape", "bias", "wql_mean"] + [f"cov_{b}_{qcol(lv)}" for lv in cfg.headline_levels for b in ("lo", "hi")]:
                    rows["by_block"].append(dict(scenario=scen.name, window=wname, block=int(block), model=name, metric=metric, value=float(summ[metric])))
            w1 = wfam[wfam["block"] == 1]
            resolution = wname
            keys = seg.reindex(w1["item_id"].astype(str)).set_axis(w1.index)
            stats = _cell_stats(w1, levels)
            for (dim, val), sums in _grouped(stats, keys, cfg.slices).items():
                summ = _summaries(sums.to_frame().T, levels).iloc[0]
                emit(scen.name, resolution, dim, val, summ.to_dict())
                emit_cal(scen.name, resolution, dim, val, summ)
            per_o = _summaries(stats.groupby(w1["origin"].to_numpy()).sum(), levels)
            for origin, r in per_o.iterrows():
                for metric in ["wape", "bias", "wql_mean"] + [f"cov_{b}_{qcol(lv)}" for lv in cfg.headline_levels for b in ("lo", "hi")]:
                    rows["per_origin"].append(dict(scenario=scen.name, resolution=resolution, origin=origin, model=name, metric=metric, value=float(r[metric])))
    return rows


CALIBRATION_TOLERANCE = 0.02  # D61 / D66: 2 pp


def calibration_check(
    cal: pd.DataFrame,
    scenario: str,
    resolutions=("7d", "14d"),
    levels=(0.9, 0.95),
    slice_dims=(ALL, "abc_class"),
    tol: float = CALIBRATION_TOLERANCE,
) -> pd.DataFrame:
    """Two-sided calibration check on the block-1 window coverage bands (D61, D66).

    ``under`` (the gate): the upper bound P(y ≤ q_τ) is more than ``tol`` below τ.
    ``over`` (reported, not a gate): the lower bound P(y < q_τ) is more than ``tol`` above τ,
    i.e. the quantile is too wide (excess safety stock).
    """
    sel = cal[
        (cal["scenario"].astype(str) == scenario)
        & cal["resolution"].astype(str).isin(resolutions)
        & cal["slice_dim"].astype(str).isin(slice_dims)
        & cal["level"].round(6).isin([round(x, 6) for x in levels])
    ].copy()
    for c in ("scenario", "resolution", "slice_dim", "slice_value", "model"):
        sel[c] = sel[c].astype(str)
    sel["under"] = sel["cov_upper"] < sel["level"] - tol - 1e-12
    sel["over"] = sel["cov_lower"] > sel["level"] + tol + 1e-12
    cols = ["model", "resolution", "level", "slice_dim", "slice_value", "cov_lower", "cov_upper", "n_obs", "under", "over"]
    return sel[cols].sort_values(cols[:5]).reset_index(drop=True)


def calibration_verdict(check: pd.DataFrame) -> pd.DataFrame:
    """Per model: pass = no ``under`` cell; counts of under / over cells and the worst shortfall."""
    g = check.assign(shortfall=check["level"] - check["cov_upper"]).groupby("model", sort=True)
    out = pd.DataFrame(
        {
            "cells": g.size(),
            "under": g["under"].sum().astype(int),
            "over": g["over"].sum().astype(int),
            "max_shortfall_pp": 100 * g["shortfall"].max(),
        }
    )
    out["pass"] = out["under"] == 0
    return out.reset_index()


def exclusion_summary(daily: pd.DataFrame, item_origin: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """Per scenario: how many open item-days and how much actual demand its exclusions remove.

    Computed on one fit mask's cells (actuals do not depend on the model or the fit mask).
    """
    base = daily[(daily["fit_mask"].astype(str) == daily["fit_mask"].astype(str).iloc[0]) & ~daily["is_closed"]]
    total_cells, total_y = len(base), float(base["actual"].sum())
    out = []
    for scen in cfg.scenarios:
        excl = np.zeros(len(base), bool)
        for flag in scen.exclude:
            excl |= base[flag].to_numpy()
        out.append(
            dict(
                scenario=scen.name,
                fit_mask=scen.fit_mask,
                excluded=",".join(scen.exclude) or "-",
                open_item_days=total_cells,
                excluded_item_days=int(excl.sum()),
                excluded_day_share=float(excl.mean()) if total_cells else np.nan,
                actual_units=total_y,
                excluded_units=float(base.loc[excl, "actual"].sum()),
                excluded_unit_share=float(base.loc[excl, "actual"].sum() / total_y) if total_y else np.nan,
                excluded_item_origins=int(item_origin["dormant_at_origin"].sum()) if "dormant_at_origin" in scen.exclude else 0,
                item_origins=len(item_origin),
            )
        )
    return pd.DataFrame(out)


def build_scoreboard(out_dir: Path, models: list[str], segments: pd.DataFrame, cfg: BacktestConfig) -> dict[str, pd.DataFrame]:
    """Score every model from the written forecasts (one model in memory at a time)."""
    item_origin = pd.read_parquet(out_dir / "item_origin.parquet")
    acc: dict[str, list[dict]] = {"scoreboard": [], "calibration": [], "per_origin": [], "by_block": []}
    exclusions = None
    for name in models:
        daily = read_model(out_dir, "forecasts_daily", name)
        window = read_model(out_dir, "forecasts_window", name)
        for k, v in score_model(name, daily, window, item_origin, segments, cfg).items():
            acc[k].extend(v)
        if exclusions is None:
            exclusions = exclusion_summary(daily, item_origin, cfg)
    tables = {k: pd.DataFrame(v) for k, v in acc.items()}
    for t in tables.values():
        for col in ("scenario", "resolution", "slice_dim", "slice_value", "model", "metric", "window"):
            if col in t:
                t[col] = t[col].astype("category")
    tables["exclusions"] = exclusions
    return tables
