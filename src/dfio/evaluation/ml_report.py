"""Phase 5 evaluation: saved backtest + simulation -> criteria, diagnostics, importance and figures.

``python -m dfio evaluate-ml`` only reads the two output directories (and the cached models for the
importance tables); it never changes a forecast.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from dfio.analysis.plots import CLASS_COLORS, TEXT, TEXT_2, _fig, save_figure, styled
from dfio.config import BacktestConfig
from dfio.data.prepare import write_parquet
from dfio.evaluation.criteria import criteria_summary, criteria_table, dormant_calibration, target_stability
from dfio.evaluation.side_effects import dormant_side_effects

CANDIDATES = ("lgbm", "lgbm_noprice")  # primary candidate first (D105)
DIAGNOSTICS = ("lgbm_diag_base", "lgbm_diag_hurdle")  # the head D119 did not select: never enters the criteria (D120)
TABLES = ("criteria", "criteria_summary", "dormant_calibration", "stability")
# model -> (hue, marker, line); the ablation is a dashed variant of the candidate's hue
MODEL_STYLE = {
    "ses": (CLASS_COLORS["smooth"], "o", "-"),
    "snaive7": (CLASS_COLORS["intermittent"], "^", "-"),
    "lgbm": ("#ec4647", "s", "-"),
    "lgbm_noprice": ("#ec4647", "D", "--"),
}


def evaluate(backtest_dir: Path, simulation_dir: Path, segments: pd.DataFrame, bt: BacktestConfig, tau: float = 0.95) -> dict[str, pd.DataFrame]:
    """Criteria tables for every candidate present, dormant calibration and target stability."""
    t = {n: pd.read_parquet(backtest_dir / f"{n}.parquet") for n in ("scoreboard", "per_origin", "calibration_check")}
    savings = pd.read_parquet(simulation_dir / "tradeoff_secondary.parquet")
    drivers = sorted(p.stem.removeprefix("driver=") for p in (simulation_dir / "cycles").glob("driver=*.parquet"))
    models = [m for m in ("ses", *CANDIDATES, *DIAGNOSTICS) if (backtest_dir / "forecasts_window" / f"model={m}").is_dir()]
    dormant = dormant_calibration(backtest_dir, models, segments, bt.quantiles)
    criteria = pd.concat(
        [
            criteria_table(m, bt.primary_scenario, t["scoreboard"], t["per_origin"], t["calibration_check"], dormant, savings, bt.headline_levels)
            for m in CANDIDATES
            if m in models
        ],
        ignore_index=True,
    )
    return {
        "criteria": criteria,
        "criteria_summary": criteria_summary(criteria),
        "dormant_calibration": dormant,
        "stability": target_stability(simulation_dir, drivers),
        "side_effects": dormant_side_effects(backtest_dir, simulation_dir, models, bt.quantiles, tau),
    }


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    for name, df in tables.items():
        write_parquet(df, Path(out_dir) / f"{name}.parquet")


# ---------------------------------------------------------------------- figures


@styled
def plot_tradeoff(kpis: pd.DataFrame, headline: float) -> Figure:
    """Pooled fill rate vs average stock in units and retail value."""
    k = kpis[kpis["slice_dim"].astype(str) == "all"]
    fig, axes = _fig(1, 2, size=(10, 4.4))
    for ax, (col, title) in zip(axes[0], [("avg_on_hand", "units (thousand)"), ("avg_value", "retail value [H] (thousand USD)")]):
        for d, (color, marker, line) in MODEL_STYLE.items():
            s = k[k["driver"].astype(str) == d].sort_values("tau")
            ax.plot(s["fill_rate"], s[col] / 1e3, color=color, marker=marker, ls=line, ms=5, label=d)
            h = s[np.isclose(s["tau"], headline)]
            ax.scatter(h["fill_rate"], h[col] / 1e3, s=90, facecolors="none", edgecolors=TEXT, linewidths=1.1, zorder=4)
        ax.set_title(f"Average stock on hand, {title}")
        ax.set_xlabel("pooled fill rate")
        ax.set_ylim(0, None)
    axes[0, 0].legend(loc="upper left", title=f"ringed point: τ = {headline}", title_fontsize=8)
    fig.suptitle("Service vs stock (lower right is better)", fontsize=11, fontweight="bold", color=TEXT)
    return fig


@styled
def plot_dormant_calibration(cal: pd.DataFrame, levels, tolerance: float = 0.02) -> Figure:
    """P(y ≤ q) − τ of the 7- and 14-day quantiles, by dormant state; the gate is the dashed line."""
    c = cal[(cal["abc_class"] == "all") & cal["level"].isin(levels)]
    models = [m for m in MODEL_STYLE if m in set(c["model"])]
    cells = [(w, lv) for w in ("7d", "14d") for lv in levels]
    fig, axes = _fig(1, 2, size=(10, 4.0), sharey=True)
    for ax, (state, title) in zip(axes[0], [("not_dormant", "Not dormant at the origin"), ("dormant", "Dormant at the origin")]):
        for j, m in enumerate(models):
            color, marker, line = MODEL_STYLE[m]
            s = c[(c["model"] == m) & (c["state"] == state)].set_index(["resolution", "level"]).loc[cells]
            x = np.arange(len(cells)) + 0.18 * (j - (len(models) - 1) / 2)
            y = 100 * (s["cov_upper"].to_numpy() - s.index.get_level_values("level").to_numpy())
            ax.vlines(x, 0, y, color=color, lw=1.2, ls=line)
            ax.scatter(x, y, color=color, marker=marker, s=34, label=m, zorder=3, facecolors="white" if line == "--" else color)
        ax.axhline(0, color=TEXT_2, lw=0.9)
        ax.axhline(-100 * tolerance, color=TEXT, lw=1.0, ls="--")
        ax.set_xticks(range(len(cells)), [f"{w}, τ {lv:g}" for w, lv in cells])
        ax.set_title(title)
    axes[0, 0].set_ylabel("P(y ≤ q) − τ (percentage points)")
    axes[0, 0].legend(loc="best")
    axes[0, 1].text(
        0.01, -100 * tolerance, "gate: −2 pp", transform=axes[0, 1].get_yaxis_transform(), ha="left", va="top", fontsize=8, color=TEXT
    )  # fmt: skip
    return fig


@styled
def plot_savings(savings: pd.DataFrame, reference: str = "lgbm", comparators=("ses", "snaive7")) -> Figure:
    """Stock saved by ``reference`` at the comparator's fill rate, with the bootstrap CI."""
    t = savings[(savings["reference"] == reference) & (savings["service"] == "fill_rate")]
    comps = [c for c in comparators if c in set(t["comparator"].astype(str))]
    fig, axes = _fig(1, len(comps), size=(4.8 * len(comps), 3.8), sharey=True)
    taus = sorted(t["tau"].unique())
    for ax, d in zip(axes[0], comps):
        for off, basis, color, marker in [(-0.12, "units", TEXT, "o"), (0.12, "value", CLASS_COLORS["smooth"], "s")]:
            s = t[(t["comparator"] == d) & (t["basis"] == basis)].set_index("tau").reindex(taus)
            x = np.arange(len(taus)) + off
            ok = s["saving"].notna().to_numpy()
            ax.vlines(x[ok], 100 * s["ci_low"][ok], 100 * s["ci_high"][ok], color=color, lw=1.6)
            ax.scatter(x[ok], 100 * s["saving"][ok], color=color, marker=marker, s=28, zorder=3, label=basis)
            for xi in x[~ok]:
                ax.text(xi, 0, "n/c", ha="center", va="bottom", color=TEXT_2, fontsize=7)
        ax.axhline(0, color=TEXT_2, lw=0.9)
        ax.set_xticks(range(len(taus)), [f"{x:g}" for x in taus])
        ax.set_xlabel(f"τ of {d}")
        ax.set_title(f"vs {d}")
    axes[0, 0].set_ylabel(f"stock saved by {reference} (%)")
    axes[0, 0].legend(loc="best")
    fig.suptitle("Stock saved at equal pooled fill rate, 95 % item-bootstrap CI (n/c = not comparable)", fontsize=10, fontweight="bold", color=TEXT)
    return fig


@styled
def plot_origins(per_origin: pd.DataFrame, scenario: str) -> Figure:
    """14-day wQL and daily RMSSE per origin against the baseline each is judged by."""
    p = per_origin[per_origin["scenario"].astype(str) == scenario]
    fig, axes = _fig(1, 2, size=(11, 3.8))
    for ax, (res, metric, base, title) in zip(
        axes[0], [("14d", "wql_mean", "ses", "14-day wQL"), ("daily", "rmsse_mean", "ma28_dow", "Daily RMSSE (item mean)")]
    ):
        for m, style in [(base, (CLASS_COLORS["smooth"], "o", "-")), *((c, MODEL_STYLE[c]) for c in CANDIDATES)]:
            s = p[(p["resolution"].astype(str) == res) & (p["metric"].astype(str) == metric) & (p["model"].astype(str) == m)].sort_values("origin")
            ax.plot(s["origin"], s["value"], color=style[0], marker=style[1], ls=style[2], ms=4, label=m)
        ax.set_title(title)
        ax.legend(loc="best")
        ax.tick_params(axis="x", rotation=30)
    return fig


@styled
def plot_importance(imp: pd.DataFrame, bucket: str = "1-14", top: int = 15) -> Figure:
    """SHAP share per feature group (all rows vs dormant rows) and the strongest single features."""
    s = imp[imp["bucket"] == bucket]
    fig, axes = _fig(1, 2, size=(11.5, 4.8))
    ax = axes[0, 0]
    g = s.groupby("group")[["mean_abs_shap", "dormant_shap"]].sum()
    g = (g / g.sum()).sort_values("mean_abs_shap")
    y = np.arange(len(g))
    ax.barh(y + 0.2, 100 * g["mean_abs_shap"], height=0.36, color=CLASS_COLORS["smooth"], label="all items")
    ax.barh(y - 0.2, 100 * g["dormant_shap"], height=0.36, color=CLASS_COLORS["erratic"], label="dormant items")
    ax.set_yticks(y, g.index)
    ax.set_xlabel("share of mean |SHAP| (%)")
    ax.set_title("Feature groups")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    ax = axes[0, 1]
    t = s.nlargest(top, "mean_abs_shap").iloc[::-1]
    ax.barh(range(len(t)), t["mean_abs_shap"], height=0.6, color=CLASS_COLORS["smooth"])
    ax.set_yticks(range(len(t)), t["feature"])
    ax.set_xlabel("mean |SHAP| (log scale of the forecast)")
    ax.set_title(f"Top {len(t)} features, days {bucket}")
    ax.grid(axis="y", visible=False)
    return fig


def write_figures(backtest_dir: Path, simulation_dir: Path, out_dir: Path, fig_dir: Path, bt: BacktestConfig, headline: float) -> list[Path]:
    """Regenerate ``reports/figures/phase5_*.png`` from saved tables."""
    figs = {
        "phase5_01_tradeoff.png": plot_tradeoff(pd.read_parquet(simulation_dir / "kpis.parquet"), headline),
        "phase5_02_dormant_calibration.png": plot_dormant_calibration(pd.read_parquet(out_dir / "dormant_calibration.parquet"), bt.headline_levels),
        "phase5_03_savings.png": plot_savings(pd.read_parquet(simulation_dir / "tradeoff_secondary.parquet")),
        "phase5_04_origins.png": plot_origins(pd.read_parquet(backtest_dir / "per_origin.parquet"), bt.primary_scenario),
    }
    if (out_dir / "importance.parquet").is_file():
        figs["phase5_05_importance.png"] = plot_importance(pd.read_parquet(out_dir / "importance.parquet"))
    return [save_figure(fig, fig_dir / name) for name, fig in figs.items()]
