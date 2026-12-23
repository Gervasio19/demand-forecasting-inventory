"""Service and inventory KPIs, the dormant group and stranded stock (D80–D82, D87).

The unit of account is the **item-cycle**: the R days that start when the order of review r
arrives. ``cycle_frame`` reduces the daily ledger to one row per (tau, item, review r); every KPI is a
ratio of sums over those rows, so slices and totals are consistent by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dfio.simulation.engine import Ledger
from dfio.simulation.targets import SimulationInputs

KPI_COLUMNS = [
    "fill_rate", "fill_rate_item_mean", "n_items", "n_items_no_demand", "csl", "csl_demand", "coverage",
    "stockout_day_share", "demand_units", "lost_units", "avg_on_hand", "avg_value", "turnover_units",
    "turnover_value", "n_orders", "ordered_units", "n_cycles", "n_cycles_demand",
]  # fmt: skip


def in_kpi_window(led: Ledger, warmup_weeks: int) -> np.ndarray:
    """(n, V) True where the governed cycle starts at least ``warmup_weeks`` after the item's entry."""
    r = np.arange(led.n_reviews)[None, :]
    days_since_entry = (r - led.entry[:, None]) * led.review_period + led.lead_time
    return (r >= led.entry[:, None]) & (days_since_entry >= 7 * warmup_weeks)


def cycle_frame(led: Ledger, inputs: SimulationInputs, warmup_weeks: int, sensitivity_weeks: int) -> pd.DataFrame:
    """One row per (tau, item, governing review) from the item's first governed cycle on."""
    k, n, v = led.target.shape
    rp, lt = led.review_period, led.lead_time
    idx = np.arange(v)[:, None] * rp + lt + np.arange(rp)[None, :]  # (V, R) days of each governed cycle

    def per_cycle(x: np.ndarray, dtype=np.int32) -> np.ndarray:
        """Sum a daily array over each governed cycle -> (K, n, V)."""
        x = np.broadcast_to(x, (k, n, led.n_days))
        return x[:, :, idx].sum(axis=3).astype(dtype)

    price = np.nan_to_num(inputs.price).astype(np.float64)
    open_day = ~inputs.closed[None, None, :]
    orders = led.orders[:, :, np.arange(v) * rp]
    entered = np.broadcast_to(np.arange(v)[None, :] >= led.entry[:, None], (k, n, v)).ravel()

    def rep(a: np.ndarray) -> np.ndarray:  # (n, V) -> flat (K, n, V)
        return np.broadcast_to(a, (k, n, v)).ravel()

    df = pd.DataFrame(
        {
            "tau": np.repeat(np.asarray(inputs.levels), n * v),
            "item_id": pd.Categorical.from_codes(
                np.tile(np.repeat(np.arange(n), v), k), categories=pd.Index(inputs.items)
            ),
            "review": np.tile(inputs.review_dates.to_numpy(), k * n),
            "target": led.target.ravel(),
            "position_before": led.position_before.ravel(),
            "ordered": orders.ravel(),
            "window_demand": rep(inputs.window_demand).astype(np.int32),
            "demand": per_cycle(led.demand[None]).ravel(),
            "served": per_cycle(led.served).ravel(),
            "lost": per_cycle(led.lost).ravel(),
            "stockout_days": per_cycle((led.lost > 0) & open_day, np.int8).ravel(),
            "open_days": per_cycle(open_day, np.int8).ravel(),
            "on_hand_days": per_cycle(led.on_hand).ravel(),
            "on_hand_value_days": per_cycle(led.on_hand * price[None], np.float64).ravel(),
            "served_value": per_cycle(led.served * price[None], np.float64).ravel(),
            "dormant": rep(inputs.dormant),
            "in_kpi": rep(in_kpi_window(led, warmup_weeks)),
            "in_kpi_sensitivity": rep(in_kpi_window(led, sensitivity_weeks)),
        }
    )
    return df[entered].reset_index(drop=True)


SUMS = ["demand", "served", "lost", "stockout_days", "open_days", "on_hand_days", "on_hand_value_days",
        "served_value", "ordered", "ok", "has_demand", "ok_demand", "covered", "is_order"]  # fmt: skip


def aggregate(cycles: pd.DataFrame, keys: list[str], n_days: int) -> pd.DataFrame:
    """KPIs per group of ``keys``. ``n_days`` = calendar days of the KPI window (for average stock)."""
    c = cycles.assign(
        ok=cycles["lost"] == 0,
        has_demand=cycles["demand"] > 0,
        covered=cycles["window_demand"] <= cycles["target"],
        is_order=cycles["ordered"] > 0,
    )
    c["ok_demand"] = c["ok"] & c["has_demand"]
    item = c.groupby([*keys, "item_id"], observed=True)[SUMS].sum()
    item["n_cycles"] = c.groupby([*keys, "item_id"], observed=True).size()
    item["item_fill"] = item["served"] / item["demand"].where(item["demand"] > 0)
    grouped = item.groupby(keys, observed=True)
    s = grouped[[*SUMS, "n_cycles"]].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame(
            {
                "fill_rate": s["served"] / s["demand"].where(s["demand"] > 0),
                "fill_rate_item_mean": grouped["item_fill"].mean(),
                "n_items": grouped.size(),
                "n_items_no_demand": grouped["item_fill"].agg(lambda x: x.isna().sum()),
                "csl": s["ok"] / s["n_cycles"],
                "csl_demand": s["ok_demand"] / s["has_demand"].where(s["has_demand"] > 0),
                "coverage": s["covered"] / s["n_cycles"],
                "stockout_day_share": s["stockout_days"] / s["open_days"],
                "demand_units": s["demand"],
                "lost_units": s["lost"],
                "avg_on_hand": s["on_hand_days"] / n_days,
                "avg_value": s["on_hand_value_days"] / n_days,
                "turnover_units": 365 * s["served"] / s["on_hand_days"].where(s["on_hand_days"] > 0),
                "turnover_value": 365 * s["served_value"] / s["on_hand_value_days"].where(s["on_hand_value_days"] > 0),
                "n_orders": s["is_order"],
                "ordered_units": s["ordered"],
                "n_cycles": s["n_cycles"],
                "n_cycles_demand": s["has_demand"],
            }
        )
    return out[KPI_COLUMNS].reset_index()


def kpi_window_days(cycles: pd.DataFrame, flag: str, review_period: int) -> int:
    """Calendar days covered by the KPI window (reviews with at least one counted cycle x R)."""
    return int(cycles.loc[cycles[flag], "review"].nunique()) * review_period


def kpi_tables(
    cycles: pd.DataFrame, segments: pd.DataFrame, slices: tuple[str, ...], review_period: int
) -> dict[str, pd.DataFrame]:
    """``kpis`` (overall + slices), ``kpis_sensitivity``, ``item_kpis`` and ``dormant`` for one driver."""
    days = kpi_window_days(cycles, "in_kpi", review_period)
    main = cycles[cycles["in_kpi"]]
    seg = segments.assign(item_id=segments["item_id"].astype(str)).set_index("item_id")
    parts = [aggregate(main, ["tau"], days).assign(slice_dim="all", slice_value="all")]
    ids = main["item_id"].cat.categories
    for dim in slices:
        labels = seg[dim].astype(str).reindex(ids).to_numpy()[main["item_id"].cat.codes]
        t = aggregate(main.assign(slice_value=labels), ["tau", "slice_value"], days)
        parts.append(t.assign(slice_dim=dim))
    group = np.where(~main["dormant"], "not_dormant", np.where(main["window_demand"] > 0, "dormant_restart", "dormant_no_sale"))
    dormant = pd.concat(
        [
            aggregate(main.assign(group=group), ["tau", "group"], days),
            aggregate(main[main["dormant"]].assign(group="dormant_all"), ["tau", "group"], days),
        ],
        ignore_index=True,
    )
    sens_days = kpi_window_days(cycles, "in_kpi_sensitivity", review_period)
    item = aggregate(main, ["tau", "item_id"], days).drop(columns=["n_items", "n_items_no_demand", "fill_rate_item_mean"])
    return {
        "kpis": pd.concat(parts, ignore_index=True)[["slice_dim", "slice_value", "tau", *KPI_COLUMNS]],
        "kpis_sensitivity": aggregate(cycles[cycles["in_kpi_sensitivity"]], ["tau"], sens_days),
        "item_kpis": item,
        "dormant": dormant,
    }


def csl_bridge(cycles: pd.DataFrame) -> pd.DataFrame:
    """Why CSL exceeds the forecast coverage P(D14 <= S): uncovered cycles that still lost nothing (D81)."""
    c = cycles[cycles["in_kpi"]]
    ok, covered = c["lost"] == 0, c["window_demand"] <= c["target"]
    saved = ok & ~covered
    excess = c["position_before"] > c["target"]
    g = pd.DataFrame({"tau": c["tau"], "coverage": covered, "saved_ip_above_target": saved & excess,
                      "saved_lost_units_earlier": saved & ~excess, "csl": ok})  # fmt: skip
    return g.groupby("tau").mean().reset_index()


def dormant_spells(led: Ledger, inputs: SimulationInputs, warmup_weeks: int) -> pd.DataFrame:
    """One row per (tau, dormant spell): stock at its start, orders during it and the fate of the stock.

    A spell is a maximal run of consecutive reviews at which the item is dormant. It is measured from
    the close of the day of its first review (the evening before that week's order), or from the start
    of the item's KPI window if it was already running (``left_truncated``). Stock is followed
    first-in-first-out until the next spell of the item or the end of the simulation (D87).
    """
    k, n, v = led.target.shape
    rp = led.review_period
    cum = np.concatenate([np.zeros((k, n, 1), np.int64), np.cumsum(led.served, axis=2)], axis=2)
    warm = -(-7 * warmup_weeks // rp)
    flags = inputs.dormant & (np.arange(v)[None, :] >= led.entry[:, None])
    rows = []
    for i in np.flatnonzero(flags.any(axis=1)):
        padded = np.concatenate([[False], flags[i], [False]])
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        runs = []
        for a, b in zip(edges[::2], edges[1::2]):  # reviews a .. b-1
            start = max(a, int(led.entry[i]) + warm)
            if start < b:
                runs.append((start, b, start > a))
        for j, (a, b, truncated) in enumerate(runs):
            horizon = runs[j + 1][0] * rp if j + 1 < len(runs) else led.n_days
            open_end = b == v
            end = led.n_days if open_end else b * rp
            day = a * rp  # morning of the first order day; stock is the close of the day before
            stock = led.on_hand[:, i, day - 1].astype(np.int64)
            sold_in = np.minimum(stock, cum[:, i, end] - cum[:, i, day])
            sold_total = np.minimum(stock, cum[:, i, horizon] - cum[:, i, day])
            for t in range(k):
                rows.append(
                    (inputs.levels[t], inputs.items[i], inputs.review_dates[a], b - a, truncated, open_end,
                     float(inputs.price[i, day - 1]), int(stock[t]), int(led.position_before[t, i, a]),
                     int(led.orders[t, i, np.arange(a, b) * rp].sum()), int(sold_in[t]), int(sold_total[t] - sold_in[t]),
                     int(stock[t] - sold_total[t]))  # fmt: skip
                )
    cols = ["tau", "item_id", "start_review", "n_reviews", "left_truncated", "open_at_end", "price", "stock_start",
            "position_start", "ordered_in_spell", "sold_in_spell", "sold_later", "still_on_hand"]  # fmt: skip
    return pd.DataFrame(rows, columns=cols)


def spell_summary(spells: pd.DataFrame) -> pd.DataFrame:
    """Totals per tau and spell origin (all / started in the KPI window / already running)."""
    unit_cols = ["stock_start", "position_start", "ordered_in_spell", "sold_in_spell", "sold_later", "still_on_hand"]
    out = []
    for name, sel in {
        "all": spells,
        "started_in_window": spells[~spells["left_truncated"].astype(bool)],
        "already_running": spells[spells["left_truncated"].astype(bool)],
    }.items():
        value = sel[unit_cols].mul(sel["price"], axis=0).add_suffix("_value")
        g = pd.concat([sel[["tau", *unit_cols]], value], axis=1).groupby("tau").sum()
        base = sel.groupby("tau")
        g.insert(0, "n_spells", base.size())
        g.insert(1, "n_items", base["item_id"].nunique())
        g.insert(2, "n_spells_with_stock", sel[sel["stock_start"] > 0].groupby("tau").size().reindex(g.index, fill_value=0))
        g.insert(3, "n_open_at_end", base["open_at_end"].sum())
        out.append(g.reset_index().assign(spells=name))
    return pd.concat(out, ignore_index=True)
