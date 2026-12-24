"""Phase 8 report figures (D29 style). CYC-greedy is a teaching example and never appears here (D199)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from dfio.analysis.plots import TEXT, TEXT_2, _fig, save_figure, styled

COLORS = {"UNI": "#257de0", "CYC": "#f47230", "PROP": "#00b894", "ABC": "#9c9c9c"}
MARKERS = {"UNI": "o", "CYC": "s", "PROP": "^", "ABC": "v"}
SIZES = {"UNI": 10, "CYC": 5, "PROP": 6, "ABC": 6}  # CYC lies on top of UNI; CYC-MIN would hide both


def _legend(fig: Figure, handles: list) -> None:
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))


def _handles(names) -> list:
    return [Line2D([], [], color=COLORS[m], marker=MARKERS[m], ms=min(SIZES[m], 8), label=m) for m in names]


def _budgets(t: pd.DataFrame) -> list[str]:
    return sorted((b for b in t["budget"].unique() if b != "none"), key=int)


@styled
def plot_cost(summary: pd.DataFrame) -> Figure:
    """UNI, CYC and PROP; ABC is several times dearer and would flatten the rest (it is in the report table)."""
    s = summary[summary["slice_dim"] == "all"].set_index(["policy", "budget"])
    levels = _budgets(summary)
    x = [*(int(b) for b in levels), 100]
    fig, axes = _fig(1, 2, size=(10.5, 4.2), sharey=True)
    shown = ("PROP", "UNI", "CYC")
    for ax, (col, title) in zip(axes[0], (("total_0", "Write-off 0 %"), ("total_50", "Write-off 50 %"))):
        for m in shown:
            last = ("UNI" if m == "PROP" else m, "none")  # PROP without a budget is UNI by construction
            y = [*(s.loc[(m, b), col] / 1e3 for b in levels), s.loc[last, col] / 1e3]
            ax.plot(x, y, color=COLORS[m], marker=MARKERS[m], ms=SIZES[m], lw=2)
        for xx, b in zip(x, (*levels, "none")):
            y = s.loc[("CYC", b), col] / 1e3
            ax.annotate(f"{y:.0f}", (xx, y), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        ax.set_xticks(x, [*(f"{b} %" for b in levels), "none"])
        ax.set_xlabel("budget (% of unconstrained stock)")
        ax.set_title(title)
    axes[0, 0].set_ylim(0, None)  # shared, so only after both panels are drawn
    axes[0, 0].set_ylabel("total cost (thousand USD) [H]")
    _legend(fig, _handles(shown))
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
            ax.plot([int(b) for b in levels], [100 * s.loc[(cat, m, b), "fill_rate"] for b in levels], color=color, marker=MARKERS[m], ms=SIZES[m], lw=1.8)
        ax.set_title(cat)
        ax.set_xticks([int(b) for b in levels])
        ax.set_xlabel("budget (%)")
    axes[0, 0].set_ylabel("units served (%)")
    _legend(fig, _handles(COLORS))
    return fig


@styled
def plot_shift(summary: pd.DataFrame, budget: pd.DataFrame, weeks: int) -> Figure:
    """Shadow price by budget next to what more budget really saved (post-hoc), and stock kept per weekly demand class against no budget."""
    levels = _budgets(summary)
    fig, axes = _fig(1, 3, size=(11, 3.9))
    b = budget[budget["policy"] == "CYC"].set_index("budget").loc[levels]
    ax = axes[0, 0]
    price = 100 * b["shadow_price"].to_numpy()
    ax.plot([int(x) for x in levels], price, color=COLORS["CYC"], marker=MARKERS["CYC"], lw=2, label="promised by the formula")
    cost = summary[(summary["slice_dim"] == "all") & (summary["policy"] == "CYC")].set_index("budget")["total_0"].loc[[*levels, "none"]].to_numpy()
    used = budget[budget["policy"] == "CYC"].set_index("budget")["used_mean"].loc[[*levels, "none"]].to_numpy()
    real = np.round(-100 * np.diff(cost) / np.diff(used) / weeks, 1) + 0.0  # no minus zero
    ends = [*(int(x) for x in levels), 100]
    for i, y in enumerate(real):
        ax.plot(ends[i : i + 2], [y, y], color=TEXT, lw=2, label="saved in the simulation" if i == 0 else None)
        ax.annotate(f"{y:.1f}", (sum(ends[i : i + 2]) / 2, y), xytext=(0, -11), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.legend(loc="upper right", fontsize=8)
    for x, y in zip(levels, price):
        ax.annotate(f"{y:.1f}", (int(x), y), xytext=(4, 5), textcoords="offset points", fontsize=8, color=TEXT)
    ax.axhline(0, color=TEXT_2, lw=0.9)
    ax.set_ylim(-0.9, None)
    ax.set_title("Value of more budget, CYC")
    ax.set_ylabel("cents saved per week and\ndollar of budget [H]")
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
    axes[0, 0].set_xticks(ends, [*levels, "none"])
    for a in axes[0]:
        if a is not axes[0, 0]:
            a.set_xticks([int(x) for x in levels])
        a.set_xlabel("budget (%)")
    _legend(fig, axes[0, 1].get_legend_handles_labels()[0])
    return fig


def write_allocation_figures(result_dir: Path, figure_dir: Path) -> list[Path]:
    t = {n: pd.read_parquet(Path(result_dir) / f"{n}.parquet") for n in ("comparisons", "summary", "budget")}
    weeks = int(pd.read_parquet(Path(result_dir) / "items" / "budget=none.parquet", columns=["weeks"])["weeks"].max())
    figs = {
        "phase8_01_cost": plot_cost(t["summary"]),
        "phase8_02_cyc_uni": plot_criterion(t["comparisons"]),
        "phase8_03_service": plot_service(t["summary"]),
        "phase8_04_shift": plot_shift(t["summary"], t["budget"], weeks),
    }
    return [save_figure(f, Path(figure_dir) / f"{n}.png") for n, f in figs.items()]
