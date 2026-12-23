"""Phase 6 report figures: cost breakdown, service vs cost, sensitivity tornado (D29 style)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from dfio.analysis.plots import CLASS_COLORS, TEXT, TEXT_2, _fig, save_figure, styled

COST_COLORS = {"holding": CLASS_COLORS["smooth"], "stockout": CLASS_COLORS["erratic"], "ordering": CLASS_COLORS["intermittent"]}
MAIN = ("U95", "NV", "RSS", "FR98", "DZ", "WO50", "WO100", "SM")


def _main_rows(kpis: pd.DataFrame, primary: str, reference: str) -> pd.DataFrame:
    k = kpis[kpis["slice_dim"] == "all"].set_index(["driver", "policy"])
    order = [(primary, p) for p in MAIN] + [(reference, p) for p in ("U95", "NV")]
    return k.loc[[o for o in order if o in k.index]]


@styled
def plot_costs(kpis: pd.DataFrame, primary: str, reference: str) -> Figure:
    k = _main_rows(kpis, primary, reference)
    fig, axes = _fig(1, 1, size=(9, 4.6))
    ax, left, y = axes[0, 0], np.zeros(len(k)), np.arange(len(k))[::-1]
    for name, color in COST_COLORS.items():
        v = k[name].to_numpy() / 1e3
        ax.barh(y, v, left=left, color=color, height=0.62, label=name, edgecolor="white", linewidth=1.2)
        left = left + v
    for yy, t in zip(y, left):
        ax.text(t + left.max() * 0.01, yy, f"{t:.1f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [f"{d} · {p}" for d, p in k.index])
    ax.set_xlabel("cost over the KPI window, thousand USD [H]")
    ax.set_xlim(0, left.max() * 1.1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    ax.set_title("Hypothetical cost per policy")
    return fig


@styled
def plot_service(kpis: pd.DataFrame, primary: str, reference: str) -> Figure:
    k = _main_rows(kpis, primary, reference)
    fig, axes = _fig(1, 2, size=(10.5, 4.4), sharey=True)
    for ax, (col, title) in zip(axes[0], [("fill_rate", "pooled fill rate (%)"), ("csl", "cycle service level (%)")]):
        for (d, p), row in k.iterrows():
            ax.scatter(100 * row[col], row["total"] / 1e3, s=36, color="#ec4647" if d == primary else CLASS_COLORS["smooth"], marker="s" if d == primary else "o")
            left = p in ("FR98", "WO100")  # neighbours of NV and WO50
            ax.annotate(p, (100 * row[col], row["total"] / 1e3), xytext=(-6 if left else 6, 3 if p != "WO50" else -8), textcoords="offset points",
                        ha="right" if left else "left", fontsize=8, color=TEXT)  # fmt: skip
        ax.set_xlabel(title)
        ax.margins(x=0.12)
    axes[0, 0].set_ylabel("total cost, thousand USD [H]")
    for name, color, marker in ((primary, "#ec4647", "s"), (reference, CLASS_COLORS["smooth"], "o")):
        axes[0, 0].scatter([], [], color=color, marker=marker, label=name)
    axes[0, 0].legend(loc="best")
    fig.suptitle("Service vs cost (lower right is better)", fontsize=11, fontweight="bold", color=TEXT)
    return fig


@styled
def plot_tornado(comparisons: pd.DataFrame) -> Figure:
    c = comparisons
    base = c[c["kind"] == "P1"].iloc[0]
    p2 = c[c["kind"] == "P2"].set_index("scenario")
    miss = c[c["kind"] == "misspecified"].set_index("scenario")
    names = ["base", *p2.index]
    fig, axes = _fig(1, 1, size=(9, 4.4))
    ax, y = axes[0, 0], np.arange(len(names))[::-1]
    for rows, dy, color, marker, label in (
        ([base, *(p2.loc[s] for s in p2.index)], 0.13, CLASS_COLORS["smooth"], "o", "τ* recomputed (P1, P2)"),
        ([base, *(miss.loc[s] for s in p2.index)], -0.13, CLASS_COLORS["erratic"], "D", "τ* kept at the base value"),
    ):
        d, lo, hi = (np.array([r[k] for r in rows]) / 1e3 for k in ("difference", "ci_low", "ci_high"))
        ax.errorbar(d, y + dy, xerr=[d - lo, hi - d], fmt=marker, ms=5, color=color, lw=1.4, capsize=2.5, label=label)
    ax.axvline(0, color=TEXT_2, lw=0.9, ls=":")
    ax.set_yticks(y, [n.replace("holding_rate", "holding rate").replace("-50%", " −50 %").replace("+50%", " +50 %") for n in names])
    ax.set_xlabel("cost of NV minus cost of uniform τ = 0.95, thousand USD [H] (left of 0: NV is cheaper)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("Sensitivity of the cost difference, 95 % item-bootstrap intervals")
    return fig


def write_policy_figures(simulation_dir: Path, figure_dir: Path, primary: str, reference: str) -> list[Path]:
    k, c = (pd.read_parquet(Path(simulation_dir) / f"{n}.parquet") for n in ("policy_kpis", "comparisons"))
    figs = {
        "phase6_01_costs": plot_costs(k, primary, reference),
        "phase6_02_service_cost": plot_service(k, primary, reference),
        "phase6_03_tornado": plot_tornado(c),
    }
    return [save_figure(f, Path(figure_dir) / f"{n}.png") for n, f in figs.items()]
