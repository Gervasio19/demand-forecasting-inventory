"""Phase 3 report figures from the backtest tables (matplotlib, D29; same style as Phase 2).

Colour: at most four highlighted models in fixed hue order (the validated Phase 2 categorical
palette); every other model is neutral grey. Each figure has a legend or a single-series title,
and the report repeats the numbers in tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from dfio.analysis.plots import CLASS_COLORS, GRID, TEXT, TEXT_2, _fig, save_figure, styled

FOCUS = {  # fixed model -> hue (Phase 2 palette order)
    "ses": CLASS_COLORS["smooth"],
    "tsb": CLASS_COLORS["erratic"],
    "ma28_dow": CLASS_COLORS["intermittent"],
    "croston": CLASS_COLORS["lumpy"],
}
OTHER = "#9c9c9c"


def _figs(*args, **kw):
    fig, axes = _fig(*args, **kw)
    return fig, axes.ravel()


def _legend(ax, **kw) -> None:
    """Legend only when something is labelled (a model may be missing from a run)."""
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**kw)


def _sel(sb: pd.DataFrame, **kw) -> pd.DataFrame:
    m = np.ones(len(sb), bool)
    for k, v in kw.items():
        m &= (sb[k].isin(v) if isinstance(v, list) else sb[k] == v).to_numpy()
    return sb[m]


@styled
def plot_scoreboard(sb: pd.DataFrame, scenario: str = "A") -> Figure:
    """wQL per model at daily and 14-day resolution (lower is better)."""
    fig, axes = _figs(1, 2, size=(9, 3.8))
    for ax, res, title in zip(axes, ["daily", "14d"], ["Daily", "14-day block 1 (R + L, L = 7)"]):
        s = _sel(sb, scenario=scenario, resolution=res, slice_dim="all", metric="wql_mean")
        s = s.set_index(s["model"].astype(str))["value"].sort_values(ascending=False)
        colors = [FOCUS.get(m, OTHER) for m in s.index]
        ax.barh(s.index, s.values, color=colors, height=0.6)
        for y, v in enumerate(s.values):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=7, color=TEXT)
        ax.set_title(title)
        ax.set_xlabel("mean wQL over 5 quantile levels (lower is better)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, s.max() * 1.18)
    fig.suptitle(f"Scenario {scenario}: probabilistic accuracy by model", fontsize=11, fontweight="bold", color=TEXT)
    return fig


@styled
def plot_calibration(cal: pd.DataFrame, models: list[str], scenario: str = "A") -> Figure:
    """Coverage bounds [P(y<q), P(y<=q)] vs nominal level, per resolution."""
    resolutions = ["daily", "7d", "14d", "28d"]
    fig, axes = _figs(1, 4, size=(11, 3.6), sharey=True)
    for ax, res in zip(axes, resolutions):
        s = _sel(cal, scenario=scenario, resolution=res, slice_dim="all", model=models)
        ax.plot([0.45, 1.0], [0.45, 1.0], color=TEXT_2, lw=0.8, ls="--")
        for i, m in enumerate(models):
            d = s[s["model"] == m].sort_values("level")
            x = d["level"].to_numpy() + (i - (len(models) - 1) / 2) * 0.008
            ax.vlines(x, d["cov_lower"], d["cov_upper"], color=FOCUS.get(m, OTHER), lw=2.2, label=m)
            ax.scatter(x, d["cov_upper"], color=FOCUS.get(m, OTHER), s=9, zorder=3)
        ax.set_title(res)
        ax.set_xlabel("nominal level τ")
        ax.set_xlim(0.45, 1.01)
        ax.set_ylim(0.0, 1.0)
    axes[0].set_ylabel("coverage bounds")
    _legend(axes[0], loc="lower right")
    fig.suptitle(
        f"Scenario {scenario}: calibrated if the bar crosses the dashed line (τ within [P(y<q), P(y≤q)])",
        fontsize=10, fontweight="bold", color=TEXT,
    )
    return fig


@styled
def plot_window_calibration_segments(cal: pd.DataFrame, model: str, levels=(0.9, 0.95), scenario: str = "A") -> Figure:
    """Coverage bounds of one model for 7d and 14d windows, by segment."""
    dims = [("all", "all"), ("cat_id", "category"), ("abc_class", "ABC"), ("demand_class_weekly", "weekly SBC")]
    fig, axes = _figs(1, 2, size=(10, 4.2), sharey=True)
    for ax, res in zip(axes, ["7d", "14d"]):
        rows = []
        for dim, label in dims:
            s = _sel(cal, scenario=scenario, resolution=res, slice_dim=dim, model=model)
            for v in sorted(s["slice_value"].astype(str).unique()):
                rows.append((f"{label}: {v}" if dim != "all" else "all items", s[s["slice_value"] == v]))
        ys = np.arange(len(rows))[::-1]
        for (name, d), y in zip(rows, ys):
            for j, lv in enumerate(levels):
                r = d[np.isclose(d["level"], lv)]
                color = FOCUS.get(model, OTHER) if j == 0 else TEXT_2
                off = 0.18 if j == 0 else -0.18
                ax.hlines(y + off, r["cov_lower"], r["cov_upper"], color=color, lw=3, label=f"τ = {lv}" if y == ys[0] else None)
        for j, lv in enumerate(levels):
            ax.axvline(lv, color=FOCUS.get(model, OTHER) if j == 0 else TEXT_2, lw=0.9, ls="--")
        ax.set_yticks(ys, [r[0] for r in rows])
        ax.set_title(f"{res} block 1")
        ax.set_xlabel("coverage bounds")
        ax.grid(axis="y", visible=False)
    _legend(axes[0], loc="lower left")
    fig.suptitle(f"{model}: window coverage by segment (dashed = nominal τ)", fontsize=11, fontweight="bold", color=TEXT)
    return fig


HEAD_PAIRS = (("ses", "ses_indep"), ("ma28_dow", "ma28_dow_indep"), ("tsb", "tsb_indep"))


@styled
def plot_window_head_comparison(
    cal: pd.DataFrame, pairs=HEAD_PAIRS, levels=(0.9, 0.95), scenario: str = "A", tol: float = 0.02
) -> Figure:
    """Phase 3b: window coverage bands, independence head (grey) vs ``nb1_window`` (model colour)."""
    rows = [(res, v) for res in ("7d", "14d", "28d") for v in ("all", "A", "B", "C")]
    fig, axes = _fig(len(levels), len(pairs), size=(11, 7.2), sharey=True, sharex="row")
    ys = np.arange(len(rows))[::-1]
    for i, lv in enumerate(levels):
        for j, (new, old) in enumerate(pairs):
            ax = axes[i, j]
            ax.axvspan(lv - tol, lv + tol, color=TEXT_2, alpha=0.10, lw=0)
            ax.axvline(lv, color=TEXT_2, lw=0.9, ls="--")
            for (res, val), y in zip(rows, ys):
                dim = "all" if val == "all" else "abc_class"
                for model, color, off, label in ((old, OTHER, 0.17, "independent days (Phase 3)"), (new, FOCUS.get(new, OTHER), -0.17, "nb1_window (3b)")):
                    r = _sel(cal, scenario=scenario, resolution=res, slice_dim=dim, slice_value=val, model=model)
                    r = r[np.isclose(r["level"], lv)]
                    if r.empty:
                        continue
                    ax.hlines(y + off, r["cov_lower"], r["cov_upper"], color=color, lw=3.2, label=label if y == ys[0] else None)
            ax.set_yticks(ys, [f"{res}  {'all items' if v == 'all' else 'ABC ' + v}" for res, v in rows])
            for k in (3.5, 7.5):
                ax.axhline(len(rows) - 1 - k, color=GRID, lw=0.8)
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{new}, τ = {lv}")
            if i == len(levels) - 1:
                ax.set_xlabel("coverage bounds [P(y<q), P(y≤q)]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(
        f"Scenario {scenario}, block 1: window quantile head before / after (shaded = τ ± {tol * 100:.0f} pp)",
        fontsize=11, fontweight="bold", color=TEXT,
    )
    return fig


@styled
def plot_stability(po: pd.DataFrame, scenario: str = "A") -> Figure:
    """Per-origin daily RMSSE and 14-day wQL, focus models in colour."""
    fig, axes = _figs(1, 2, size=(10, 3.8))
    for ax, (res, metric, title) in zip(
        axes, [("daily", "rmsse_mean", "Daily mean RMSSE"), ("14d", "wql_mean", "14-day wQL")]
    ):
        p = _sel(po, scenario=scenario, resolution=res, metric=metric).pivot_table(
            index="origin", columns="model", values="value", observed=True
        )
        p = p.drop(columns=[c for c in ("naive",) if c in p])
        for m in p.columns:
            if m not in FOCUS:
                ax.plot(p.index, p[m], color=OTHER, lw=0.9, alpha=0.7)
        for m in FOCUS:
            if m in p:
                ax.plot(p.index, p[m], color=FOCUS[m], lw=2, marker="o", ms=3.5, label=m)
        ax.set_title(title + " per origin (lower is better)")
        ax.tick_params(axis="x", rotation=45)
    _legend(axes[0], loc="upper right", ncol=2)
    axes[1].text(0.01, 0.97, "grey: other baselines (naive omitted)", transform=axes[1].transAxes, fontsize=7, color=TEXT_2, va="top")
    return fig


@styled
def plot_horizon_decay(bb: pd.DataFrame, scenario: str = "A") -> Figure:
    """7-day blocks 1..4: upper coverage bound at 0.9 and WAPE."""
    fig, axes = _figs(1, 2, size=(9, 3.6))
    for ax, (metric, title) in zip(axes, [("cov_hi_q90", "P(y ≤ q₀.₉) by 7-day block"), ("wape", "WAPE by 7-day block")]):
        s = _sel(bb, scenario=scenario, window="7d", metric=metric)
        for m in FOCUS:
            d = s[s["model"] == m].sort_values("block")
            ax.plot(d["block"], d["value"], color=FOCUS[m], marker="o", ms=4, label=m)
        if metric == "cov_hi_q90":
            ax.axhline(0.9, color=TEXT_2, ls="--", lw=0.9)
        ax.set_xticks([1, 2, 3, 4], ["days 1–7", "8–14", "15–21", "22–28"])
        ax.set_title(title)
    _legend(axes[0], loc="lower left")
    return fig


@styled
def plot_scenarios(sb: pd.DataFrame, models: list[str], resolution: str = "14d") -> Figure:
    """wQL per scenario for intermittent-demand models (C = retrospective mask, optimistic)."""
    fig, axes = _figs(1, 1, size=(8, 3.8))
    ax = axes[0]
    s = _sel(sb, resolution=resolution, slice_dim="all", metric="wql_mean", model=models)
    scen = ["A", "B", "C", "S"]
    width = 0.8 / len(models)
    for i, m in enumerate(models):
        d = s[s["model"] == m].set_index("scenario")["value"].reindex(scen)
        x = np.arange(len(scen)) + (i - (len(models) - 1) / 2) * width
        ax.bar(x, d.values, width=width * 0.9, color=FOCUS.get(m, OTHER), label=m)
        for xi, v in zip(x, d.values):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    ax.set_xticks(range(4), ["A primary", "B causal", "C retrospective\n(optimistic bound)", "S excl. stockouts"])
    ax.set_ylabel(f"{resolution} wQL (lower is better)")
    ax.set_ylim(0, s["value"].max() * 1.15)
    ax.set_title("Masking scenarios: retrospective masking flatters Croston-type models")
    _legend(ax, loc="upper center", ncol=len(models))
    ax.grid(axis="x", visible=False)
    return fig


def write_figures(out_dir: Path, fig_dir: Path, scenario: str = "A", models: list[str] | None = None) -> list[Path]:
    """Regenerate ``reports/figures/phase3_*.png`` from the saved backtest tables.

    ``models`` restricts the figures (e.g. to the default models, leaving out sensitivity variants).
    """
    tables = {}
    for name in ("scoreboard", "calibration", "per_origin", "by_block"):
        t = pd.read_parquet(out_dir / f"{name}.parquet")
        t["model"] = t["model"].astype(str)
        tables[name] = t[t["model"].isin(models)] if models else t
    sb, cal, po, bb = (tables[n] for n in ("scoreboard", "calibration", "per_origin", "by_block"))
    focus = list(FOCUS)
    figs = {
        "phase3_01_scoreboard.png": plot_scoreboard(sb, scenario),
        "phase3_02_calibration.png": plot_calibration(cal, focus, scenario),
        "phase3_03_window_calibration_segments.png": plot_window_calibration_segments(cal, "ses", scenario=scenario),
        "phase3_04_stability.png": plot_stability(po, scenario),
        "phase3_05_horizon_decay.png": plot_horizon_decay(bb, scenario),
        "phase3_06_scenarios.png": plot_scenarios(sb, ["croston", "sba", "tsb", "ses"]),
    }
    full_cal = pd.read_parquet(out_dir / "calibration.parquet")
    full_cal["model"] = full_cal["model"].astype(str)
    if full_cal["model"].isin([old for _, old in HEAD_PAIRS]).any():  # run with --comparison
        figs["phase3_07_window_head.png"] = plot_window_head_comparison(full_cal)
    return [save_figure(fig, fig_dir / name) for name, fig in figs.items()]
