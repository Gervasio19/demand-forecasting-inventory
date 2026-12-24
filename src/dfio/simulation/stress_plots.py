"""Phase 7 report figures (D29 style). Policies keep one colour and one marker everywhere."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from dfio.analysis.plots import TEXT, TEXT_2, _fig, save_figure, styled

COLORS = {"U95": "#257de0", "NV": "#f47230", "RSS": "#00b894", "RSS+WO50": "#f2a600"}
MARKERS = {"U95": "o", "NV": "s", "RSS": "^", "RSS+WO50": "D"}
SCENARIOS = {"base": "Base demand", "up": "Demand +30 % for 4 weeks", "down": "Demand −30 % for 4 weeks"}


def _legend(fig: Figure, handles: list) -> None:
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))


@styled
def plot_criteria(comparisons: pd.DataFrame, criteria: pd.DataFrame) -> Figure:
    c = comparisons[(comparisons["design"] == "random") & (comparisons["planner"] == "unaware")]
    names = list(criteria["criterion"].unique())
    fig, axes = _fig(1, len(names), size=(10.5, 3.6), sharey=True)
    y = np.arange(len(SCENARIOS))[::-1]
    for ax, name in zip(axes[0], names):
        a, b = criteria.loc[criteria["criterion"] == name, ["policy_a", "policy_b"]].iloc[0]
        for w, dy, color, marker in ((0.0, 0.13, "#257de0", "o"), (0.5, -0.13, "#f47230", "D")):
            r = c[(c["policy_a"] == a) & (c["policy_b"] == b) & np.isclose(c["write_off_share"], w)].set_index("scenario").loc[list(SCENARIOS)]
            d, lo, hi = (r[k].to_numpy() / 1e3 for k in ("difference", "ci_low", "ci_high"))
            ax.errorbar(d, y + dy, xerr=[d - lo, hi - d], fmt=marker, ms=6, color=color, lw=1.6, capsize=2.5)
            for x, yy in zip(d, y + dy):
                ax.annotate(f"{x:+.1f}", (x, yy), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        ax.axvline(0, color=TEXT_2, lw=0.9, ls=":")
        ax.set_yticks(y, list(SCENARIOS.values()))
        ax.set_ylim(-0.5, len(y) - 0.4)
        ax.set_xlabel(f"{a} minus {b}, thousand USD [H] (left of 0: {a} is cheaper)")
        ax.set_title(f"{name}: {a} against {b}")
    _legend(fig, [Line2D([], [], color="#257de0", marker="o", label="write-off 0 % (registered)"), Line2D([], [], color="#f47230", marker="D", label="write-off 50 % (report-only)")])
    return fig


@styled
def plot_frontier(summary: pd.DataFrame) -> Figure:
    s = summary[(summary["slice_dim"] == "all") & (summary["design"] == "random")].set_index(["scenario", "planner", "policy"])
    rows = (("fill_rate", 100, "fill rate (%)"), ("total_0", 1e-3, "cost, write-off 0 %\n(thousand USD) [H]"), ("total_50", 1e-3, "cost, write-off 50 %\n(thousand USD) [H]"))
    fig, axes = _fig(len(rows), len(SCENARIOS), size=(10.5, 8.4), sharex=True, sharey="row")
    for i, (col, scale, label) in enumerate(rows):
        for j, (scenario, title) in enumerate(SCENARIOS.items()):
            ax = axes[i, j]
            for p, color in COLORS.items():
                pts = [s.loc[(scenario, planner, p)] for planner in ("unaware", "aware")]
                x, y = [r["on_hand_cost"] / 1e3 for r in pts], [r[col] * scale for r in pts]
                ax.plot(x, y, color=color, lw=1.2, zorder=2)
                ax.scatter(x[:1], y[:1], s=48, marker=MARKERS[p], color=color, zorder=3)
                ax.scatter(x[1:], y[1:], s=48, marker=MARKERS[p], facecolor="white", edgecolor=color, linewidth=1.6, zorder=3)
            if i == 0:
                ax.set_title(title)
            if i == len(rows) - 1:
                ax.set_xlabel("average stock on hand at cost (thousand USD)")
            if j == 0:
                ax.set_ylabel(label)
            ax.margins(0.1)
    handles = [Line2D([], [], color=c, marker=MARKERS[p], label=p) for p, c in COLORS.items()]
    handles += [Line2D([], [], color=TEXT_2, marker="o", ls="", label="unaware"), Line2D([], [], color=TEXT_2, marker="o", ls="", mfc="white", label="aware")]
    _legend(fig, handles)
    return fig


@styled
def plot_seeds(runs: pd.DataFrame, worst: pd.DataFrame) -> Figure:
    r = runs[(runs["design"] == "random") & (runs["planner"] == "unaware")]
    w = worst[(worst["design"] == "random") & (worst["planner"] == "unaware") & (worst["write_off_share"] == 0) & (worst["ranking"] == "common")]
    fig, axes = _fig(1, len(SCENARIOS), size=(10.5, 4.0), sharey=True)
    for ax, (scenario, title) in zip(axes[0], SCENARIOS.items()):
        common = {int(x) for x in w.loc[w["scenario"] == scenario, "seeds"].iloc[0].split(",")}
        for k, (p, color) in enumerate(COLORS.items()):
            g = r[(r["scenario"] == scenario) & (r["policy"] == p)].sort_values("seed")
            x, cost = k + (g["seed"].to_numpy() % 10 - 4.5) * 0.05, g["total_0"].to_numpy() / 1e3
            bad = g["seed"].isin(common).to_numpy()
            ax.scatter(x[~bad], cost[~bad], s=16, color=color, alpha=0.75, linewidth=0)
            ax.scatter(x[bad], cost[bad], s=34, marker="X", color=color, edgecolor=TEXT, linewidth=0.7, zorder=3)
            ax.hlines(cost.mean(), k - 0.32, k + 0.32, color=TEXT, lw=1.4)
            ax.annotate(f"{cost.mean():.1f}", (k + 0.33, cost.mean()), xytext=(1, 0), textcoords="offset points", va="center", fontsize=7.5, color=TEXT)
        ax.set_xticks(range(len(COLORS)), list(COLORS))
        ax.set_xlim(-0.5, len(COLORS) - 0.3)
        ax.set_title(title)
    axes[0, 0].set_ylabel("cost per seed, write-off 0 %\n(thousand USD) [H]")
    _legend(fig, [Line2D([], [], color=TEXT_2, marker="o", ls="", ms=4, label="one lead-time seed"),
                  Line2D([], [], color=TEXT_2, marker="X", ls="", mec=TEXT, label="common worst 3 seeds"), Line2D([], [], color=TEXT, label="mean of 30 seeds")])  # fmt: skip
    return fig


@styled
def plot_shock_path(weekly: pd.DataFrame, policy: str = "NV") -> Figure:
    w = weekly[(weekly["planner"] == "unaware") & (weekly["policy"] == policy) & (weekly["design"] == "random")]
    colors = {"base": "#9c9c9c", "up": "#f47230", "down": "#257de0"}
    fig, axes = _fig(3, 1, size=(9.5, 7.2), sharex=True)
    series = (("demand", 1e-3, "demand per week\n(thousand units)"), ("lost_share", 100, "units lost (%)"), ("on_hand_cost", 1e-3, "stock on hand at cost\n(thousand USD) [H]"))
    w = w.assign(lost_share=w["lost"] / w["demand"])
    for ax, (col, scale, label) in zip(axes[:, 0], series):
        ax.axvspan(pd.Timestamp("2015-09-14"), pd.Timestamp("2015-10-12"), color="#f2f2f2", lw=0, zorder=0)
        for scenario, color in colors.items():
            g = w[w["scenario"] == scenario].sort_values("week")
            ax.plot(g["week"], g[col] * scale, color=color, lw=2, label=SCENARIOS[scenario])
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    axes[-1, 0].xaxis.set_major_locator(MonthLocator())
    axes[-1, 0].xaxis.set_major_formatter(DateFormatter("%b %Y"))
    axes[0, 0].set_title(f"{policy}, unaware planner, mean of the lead-time seeds (grey band: shock weeks)")
    _legend(fig, axes[0, 0].get_legend_handles_labels()[0])
    return fig


def write_stress_figures(result_dir: Path, figure_dir: Path) -> list[Path]:
    t = {n: pd.read_parquet(Path(result_dir) / f"{n}.parquet") for n in ("comparisons", "criteria", "summary", "runs", "worst", "weekly")}
    figs = {
        "phase7_01_criteria": plot_criteria(t["comparisons"], t["criteria"]),
        "phase7_02_frontier": plot_frontier(t["summary"]),
        "phase7_03_seeds": plot_seeds(t["runs"], t["worst"]),
        "phase7_04_shock_path": plot_shock_path(t["weekly"]),
    }
    return [save_figure(f, Path(figure_dir) / f"{n}.png") for n, f in figs.items()]
