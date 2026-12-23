"""Phase 4 report figures from the simulation tables (matplotlib, D29; same style as Phases 2-3).

Colour follows the driver in a fixed order (the validated Phase 2 palette); every line also has its
own marker and a direct label, and the report repeats the numbers in tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from dfio.analysis.plots import CLASS_COLORS, TEXT, TEXT_2, _fig, save_figure, styled

DRIVER_STYLE = {  # driver -> (hue, marker), fixed
    "ses": (CLASS_COLORS["smooth"], "o"),
    "ses_indep": (CLASS_COLORS["erratic"], "s"),
    "snaive7": (CLASS_COLORS["intermittent"], "^"),
    "naive": (CLASS_COLORS["lumpy"], "D"),
}


def _style(driver: str) -> tuple[str, str]:
    return DRIVER_STYLE.get(driver, (TEXT_2, "o"))


def _drivers(df: pd.DataFrame, col: str = "driver") -> list[str]:
    present = list(dict.fromkeys(df[col].astype(str)))
    return [d for d in DRIVER_STYLE if d in present] + [d for d in present if d not in DRIVER_STYLE]


@styled
def plot_tradeoff(kpis: pd.DataFrame, headline: float) -> Figure:
    """Average stock vs pooled fill rate / CSL, one line per driver, points = tau."""
    k = kpis[kpis["slice_dim"] == "all"]
    fig, axes = _fig(1, 3, size=(12, 4.4))
    panels = [
        ("fill_rate", "avg_on_hand", "Fill rate vs stock (units)", "pooled fill rate", "average on hand (thousand units)"),
        ("fill_rate", "avg_value", "Fill rate vs stock (retail value [H])", "pooled fill rate", "average on hand (thousand USD)"),
        ("csl", "avg_on_hand", "Cycle service level vs stock", "cycle service level, all cycles", "average on hand (thousand units)"),
    ]
    for ax, (x, y, title, xl, yl) in zip(axes[0], panels):
        for d in _drivers(k):
            s = k[k["driver"] == d].sort_values("tau")
            color, marker = _style(d)
            ax.plot(s[x], s[y] / 1e3, color=color, marker=marker, ms=5, label=d)
            h = s[np.isclose(s["tau"], headline)]
            ax.scatter(h[x], h[y] / 1e3, s=90, facecolors="none", edgecolors=TEXT, linewidths=1.1, zorder=4)
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        others = k.loc[k["driver"] != "naive", y]
        top = 1.7 * others.max() / 1e3 if len(others) else None  # naive would flatten every other curve
        ax.set_ylim(0, top)
        if top and (k[y].max() / 1e3) > top:
            ax.text(0.02, 0.97, f"naive continues to {k[y].max() / 1e3:,.0f}", transform=ax.transAxes, ha="left", va="top", fontsize=8, color=TEXT_2)
    axes[0, 0].legend(loc="center left", bbox_to_anchor=(0.0, 0.62), title=f"ringed point: τ = {headline}", title_fontsize=8)
    fig.suptitle("Service vs stock per forecast driver (lower right is better)", fontsize=11, fontweight="bold", color=TEXT)
    return fig


@styled
def plot_achieved_csl(kpis: pd.DataFrame, levels: tuple[float, ...]) -> Figure:
    """Achieved CSL (all cycles / cycles with demand) and forecast coverage vs the target tau."""
    k = kpis[(kpis["slice_dim"] == "all") & kpis["tau"].isin(levels)]
    fig, axes = _fig(1, 3, size=(12, 4.0), sharey=True)
    for ax, (col, title) in zip(
        axes[0], [("coverage", "Forecast coverage P(D₁₄ ≤ S)"), ("csl", "Simulated CSL, all cycles"), ("csl_demand", "Simulated CSL, cycles with demand")]
    ):
        ax.plot([0.78, 1], [0.78, 1], color=TEXT_2, lw=0.9, ls="--", label="target")
        for d in _drivers(k):
            s = k[k["driver"] == d].sort_values("tau")
            color, marker = _style(d)
            ax.plot(s["tau"], s[col], color=color, marker=marker, ms=5, label=d)
        ax.set_title(title)
        ax.set_xlabel("target τ")
        ax.set_xlim(0.78, 1.0)
    axes[0, 0].set_ylabel("share of item-cycles")
    axes[0, 1].legend(loc="lower right")
    return fig


@styled
def plot_savings(tradeoff: pd.DataFrame, reference: str) -> Figure:
    """Stock saved by the reference at the comparator's fill rate, with bootstrap CI."""
    comps = _drivers(tradeoff, "comparator")
    fig, axes = _fig(1, len(comps), size=(4 * len(comps), 3.8), sharey=True)
    taus = sorted(tradeoff["tau"].unique())
    for ax, d in zip(axes[0], comps):
        for off, basis, color, marker in [(-0.12, "units", TEXT, "o"), (0.12, "value", CLASS_COLORS["smooth"], "s")]:
            s = tradeoff[(tradeoff["comparator"] == d) & (tradeoff["basis"] == basis)].set_index("tau").reindex(taus)
            ok = s["saving"].notna().to_numpy()
            x = np.arange(len(taus))[ok] + off
            s = s[ok]
            ax.vlines(x, 100 * s["ci_low"], 100 * s["ci_high"], color=color, lw=1.6)
            ax.scatter(x, 100 * s["saving"], color=color, marker=marker, s=28, zorder=3, label=basis)
        n = tradeoff[(tradeoff["comparator"] == d) & (tradeoff["basis"] == "units")].set_index("tau").reindex(taus)
        for i, t in enumerate(taus):
            if not np.isfinite(n.loc[t, "saving"]):
                ax.text(i, 0, "n/c", ha="center", va="bottom", color=TEXT_2, fontsize=8)
        ax.axhline(0, color=TEXT_2, lw=0.9)
        ax.set_xticks(range(len(taus)), [f"{t:g}" for t in taus])
        ax.set_xlim(-0.5, len(taus) - 0.5)
        ax.set_xlabel(f"τ of {d}")
        ax.set_title(f"vs {d}")
    axes[0, 0].set_ylabel(f"stock saved by {reference} at equal fill rate (%)")
    axes[0, 0].legend(loc="best")
    fig.suptitle(
        "Stock saved at equal fill rate, 95 % item-bootstrap CI (n/c = outside the reference curve)",
        fontsize=10, fontweight="bold", color=TEXT,
    )
    return fig


@styled
def plot_stranded(summary: pd.DataFrame, headline: float) -> Figure:
    """Retail value of stock at the start of dormant spells, split by its fate."""
    s = summary[(summary["spells"] == "all") & np.isclose(summary["tau"], headline)]
    drivers = _drivers(s)
    s = s.set_index("driver").loc[drivers]
    fig, axes = _fig(1, 1, size=(8.5, 0.6 * len(drivers) + 1.9))
    ax = axes[0, 0]
    left = np.zeros(len(drivers))
    y = np.arange(len(drivers))[::-1]
    parts = [("sold_in_spell_value", "sold at the restart", CLASS_COLORS["smooth"]),
             ("sold_later_value", "sold later", "#9cc4f2"),
             ("still_on_hand_value", "still on hand", "#8a8a8a")]  # fmt: skip
    for col, label, color in parts:
        v = s[col].to_numpy(float) / 1e3
        ax.barh(y, v, left=left, height=0.55, color=color, label=label, edgecolor="white", linewidth=1.5)
        left += v
    for yi, total in zip(y, left):
        ax.text(total, yi, f"  {total:,.1f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, drivers)
    ax.set_xlim(0, left.max() * 1.12 if left.max() > 0 else 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("retail value [H] of on-hand stock at the start of dormant spells (thousand USD)")
    ax.set_title(f"Stranded stock and what became of it (τ = {headline})")
    ax.set_ylim(-0.5, len(drivers) - 0.1)
    fig.legend(loc="outside lower center", ncols=3)
    return fig


def write_figures(out_dir: Path, fig_dir: Path, headline: float, levels: tuple[float, ...], reference: str) -> list[Path]:
    """Regenerate ``reports/figures/phase4_*.png`` from the saved simulation tables."""
    t = {n: pd.read_parquet(out_dir / f"{n}.parquet") for n in ("kpis", "tradeoff", "spell_summary")}
    figs = {
        "phase4_01_tradeoff.png": plot_tradeoff(t["kpis"], headline),
        "phase4_02_achieved_csl.png": plot_achieved_csl(t["kpis"], levels),
        "phase4_04_stranded_stock.png": plot_stranded(t["spell_summary"], headline),
    }
    if len(t["tradeoff"]):
        figs["phase4_03_savings.png"] = plot_savings(t["tradeoff"], reference)
    return [save_figure(fig, fig_dir / name) for name, fig in sorted(figs.items())]
