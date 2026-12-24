"""Phase 8 report figures (D29 style). CYC-greedy is a teaching example and never appears here (D199)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from dfio.analysis.plots import TEXT, TEXT_2, _fig, save_figure, styled

COLORS = {"UNI": "#257de0", "CYC": "#f47230", "CYC-MIN": "#f2a600", "PROP": "#00b894", "ABC": "#9c9c9c"}
MARKERS = {"UNI": "o", "CYC": "s", "CYC-MIN": "D", "PROP": "^", "ABC": "v"}


def _legend(fig: Figure, handles: list) -> None:
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))


def _handles(names) -> list:
    return [Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=m) for m in names]


def _budgets(t: pd.DataFrame) -> list[str]:
    return sorted((b for b in t["budget"].unique() if b != "none"), key=int)


@styled
def plot_cost(summary: pd.DataFrame) -> Figure:
    s = summary[summary["slice_dim"] == "all"].set_index(["policy", "budget"])
    levels = _budgets(summary)
    fig, axes = _fig(1, 2, size=(10.5, 4.2))
    for ax, (col, title) in zip(axes[0], (("total_0", "write-off 0 %"), ("total_50", "write-off 50 %"))):
        for m, color in COLORS.items():
            ax.plot([int(b) for b in levels], [s.loc[(m, b), col] / 1e3 for b in levels], color=color, marker=MARKERS[m], ms=6, lw=2)
        full = s.loc[("UNI", "none"), col] / 1e3
        ax.axhline(full, color=TEXT_2, lw=1, ls=":")
        ax.annotate("UNI without a budget", (int(levels[-1]), full), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color=TEXT)
        ax.set_xticks([int(b) for b in levels])
        ax.set_xlabel("budget (% of unconstrained stock)")
        ax.set_ylabel("total cost (thousand USD) [H]")
        ax.set_title(title)
    _legend(fig, _handles(COLORS))
    return fig


@styled
def plot_criterion(comparisons: pd.DataFrame, threshold: float = 0.01) -> Figure:
    c = comparisons[(comparisons["policy_a"] == "CYC") & (comparisons["policy_b"] == "UNI")]
    levels = [*_budgets(comparisons), "none"]
    fig, axes = _fig(1, 1, size=(8.5, 3.8))
    ax, x = axes[0, 0], np.arange(len(levels))
    for w, dx, color, marker in ((0.0, -0.1, "#257de0", "o"), (0.5, 0.1, "#f47230", "D")):
        r = c[np.isclose(c["write_off_share"], w)].set_index("budget").loc[levels]
        d, lo, hi = (100 * r[k].to_numpy() for k in ("relative", "relative_low", "relative_high"))
        ax.errorbar(x + dx, d, yerr=[d - lo, hi - d], fmt=marker, ms=6, color=color, lw=1.6, capsize=2.5)
        for xx, y in zip(x + dx, d):
            ax.annotate(f"{y:+.1f}", (xx, y), xytext=(-7 if dx < 0 else 7, 0), textcoords="offset points", ha="right" if dx < 0 else "left", va="center", fontsize=8, color=TEXT)
    ax.axhline(0, color=TEXT_2, lw=0.9)
    ax.axhline(-100 * threshold, color=TEXT, lw=1, ls="--")
    ax.set_xlim(-0.6, len(levels) - 0.4)
    ax.set_xticks(x, [f"{b} %" if b != "none" else "no budget" for b in levels])
    ax.set_xlabel("budget (% of unconstrained stock)")
    ax.set_ylabel("cost of CYC against UNI (%)")
    _legend(fig, [Line2D([], [], color="#257de0", marker="o", label="write-off 0 % (A1)"), Line2D([], [], color="#f47230", marker="D", label="write-off 50 %"),
                  Line2D([], [], color=TEXT, ls="--", label=f"practical limit (−{100 * threshold:g} %)")])  # fmt: skip
    return fig


@styled
def plot_service(summary: pd.DataFrame) -> Figure:
    s = summary[summary["slice_dim"] == "cat_id"].set_index(["slice_value", "policy", "budget"])
    cats, levels = sorted(summary.loc[summary["slice_dim"] == "cat_id", "slice_value"].unique()), _budgets(summary)
    fig, axes = _fig(1, len(cats), size=(10.5, 3.9), sharey=True)
    for ax, cat in zip(axes[0], cats):
        for m, color in COLORS.items():
            ax.plot([int(b) for b in levels], [100 * s.loc[(cat, m, b), "fill_rate"] for b in levels], color=color, marker=MARKERS[m], ms=5.5, lw=1.8)
        ax.set_title(cat)
        ax.set_xticks([int(b) for b in levels])
        ax.set_xlabel("budget (%)")
    axes[0, 0].set_ylabel("units served (%)")
    _legend(fig, _handles(COLORS))
    return fig


@styled
def plot_shift(summary: pd.DataFrame, budget: pd.DataFrame) -> Figure:
    """Shadow price by budget, and stock kept per weekly demand class against no budget."""
    levels = _budgets(summary)
    fig, axes = _fig(1, 3, size=(11, 3.9))
    b = budget[budget["policy"] == "CYC"].set_index("budget").loc[levels]
    ax = axes[0, 0]
    price = 100 * b["shadow_price"].to_numpy()
    ax.plot([int(x) for x in levels], price, color=COLORS["CYC"], marker=MARKERS["CYC"], lw=2)
    for x, y in zip(levels, price):
        ax.annotate(f"{y:.1f}", (int(x), y), xytext=(4, 5), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_ylim(0, None)
    ax.margins(x=0.12)
    ax.set_title("Shadow price, CYC")
    ax.set_ylabel("cents saved per week by one\nmore dollar of budget [H]")
    s = summary[summary["slice_dim"] == "demand_class_weekly"].copy()
    s["stock"] = s["on_hand_cost"] + s["transit_cost"]
    s = s.set_index(["policy", "slice_value", "budget"])["stock"]
    hues = {"smooth": "#257de0", "erratic": "#00b894", "intermittent": "#f2a600", "lumpy": "#f47230"}
    for ax, m in zip(axes[0, 1:], ("UNI", "CYC")):
        for k, color in hues.items():
            if ("UNI", k, "none") in s.index:
                ax.plot([int(x) for x in levels], [100 * s[(m, k, x)] / s[("UNI", k, "none")] for x in levels], color=color, marker="o", ms=5, lw=1.8, label=k)
        ax.set_title(f"Stock kept, {m}")
        ax.set_ylabel("% of UNI without a budget")
    lo, hi = (f(a.get_ylim()[i] for a in axes[0, 1:]) for f, i in ((min, 0), (max, 1)))
    for a in axes[0, 1:]:
        a.set_ylim(lo, hi)
    for a in axes[0]:
        a.set_xticks([int(x) for x in levels])
        a.set_xlabel("budget (%)")
    _legend(fig, axes[0, 1].get_legend_handles_labels()[0])
    return fig


def write_allocation_figures(result_dir: Path, figure_dir: Path) -> list[Path]:
    t = {n: pd.read_parquet(Path(result_dir) / f"{n}.parquet") for n in ("comparisons", "summary", "budget")}
    figs = {
        "phase8_01_cost": plot_cost(t["summary"]),
        "phase8_02_cyc_uni": plot_criterion(t["comparisons"]),
        "phase8_03_service": plot_service(t["summary"]),
        "phase8_04_shift": plot_shift(t["summary"], t["budget"]),
    }
    return [save_figure(f, Path(figure_dir) / f"{n}.png") for n, f in figs.items()]
