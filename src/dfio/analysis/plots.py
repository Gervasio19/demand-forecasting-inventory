"""Static report figures (matplotlib, D29). One function per figure, each returning a Figure.

Style: categorical hues in a fixed order (validated: the 3 category colours pass the
all-pairs CVD and normal-vision checks; the 4 SBC class colours pass on adjacent
pairs). Orange/aqua/yellow sit below 3:1 contrast on white, so every chart carries a
legend plus direct labels, and the report repeats the numbers in tables.
Figures are deterministic: Agg backend, fixed DPI, no timestamp metadata.
"""

from __future__ import annotations

import functools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from dfio.analysis.intermittency import SBC_CLASSES  # noqa: E402
from dfio.analysis.panel import Panel  # noqa: E402
from dfio.analysis.stockouts import flag_runs, zero_runs  # noqa: E402
from dfio.config import SegmentConfig  # noqa: E402

CATEGORY_COLORS = {"FOODS": "#257de0", "HOBBIES": "#f47230", "HOUSEHOLD": "#00b894"}
CLASS_COLORS = {"smooth": "#257de0", "erratic": "#f47230", "intermittent": "#00b894", "lumpy": "#f2a600"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
HIGHLIGHT = {"stockout": "#ec4647", "dormant": "#9c9c9c"}
DPI = 150

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "font.size": 9,
}


def styled(func):
    """Run a plotting function inside the report style (titles/labels included)."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            return func(*args, **kwargs)

    return wrapper


def _fig(nrows=1, ncols=1, size=(8, 4), **kw) -> tuple[Figure, np.ndarray]:
    return plt.subplots(nrows, ncols, figsize=size, squeeze=False, layout="constrained", **kw)


def save_figure(fig: Figure, path: Path) -> Path:
    """Write a PNG without timestamp/software metadata so reruns are byte-identical."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, metadata={"Software": None}, facecolor="white")
    plt.close(fig)
    return path


def _label_line_end(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.plot([x], [y], marker="o", markersize=4, color=color)


# --------------------------------------------------------------------------- 1-3 trend & seasonality


@styled
def plot_weekly_trend(weekly: pd.DataFrame) -> Figure:
    fig, ax = _fig(size=(9, 4))
    ax = ax[0, 0]
    for cat, color in CATEGORY_COLORS.items():
        g = weekly[weekly["cat_id"] == cat]
        ax.plot(g["week_start"], g["sales"], color=color, label=cat)
        _label_line_end(ax, g["week_start"].iloc[-1], g["sales"].iloc[-1], cat, color)
    ax.set_title("Weekly units by category, CA_1 (full Walmart weeks)", loc="left")
    ax.set_ylabel("units per week")
    ax.set_ylim(bottom=0)
    for year in range(weekly["week_start"].dt.year.min(), weekly["week_start"].dt.year.max()):
        ax.axvline(pd.Timestamp(f"{year}-12-25"), color=TEXT_2, linewidth=0.7, linestyle=":")
    ax.text(pd.Timestamp("2011-12-25"), ax.get_ylim()[1], " Dec 25 (store closed)", fontsize=7,
            color=TEXT_2, va="top")  # fmt: skip
    ax.legend(loc="upper left", bbox_to_anchor=(0.12, 1.0))
    return fig


@styled
def plot_dow_profile(dow: pd.DataFrame) -> Figure:
    fig, ax = _fig(size=(7, 3.6))
    ax = ax[0, 0]
    x = np.arange(len(dow))
    for cat, color in CATEGORY_COLORS.items():
        ax.plot(x, dow[cat], color=color, marker="o", markersize=4, label=cat)
        _label_line_end(ax, x[-1], dow[cat].iloc[-1], cat, color)
    ax.axhline(1, color=TEXT_2, linewidth=0.8, linestyle=":")
    ax.set_xticks(x, dow.index.astype(str))
    ax.set_title("Day-of-week profile (mean units / weekly mean, open days)", loc="left")
    ax.set_ylabel("index (1 = average day)")
    ax.legend(loc="upper left")
    return fig


@styled
def plot_yearly_profile(yearly: pd.DataFrame) -> Figure:
    fig, ax = _fig(size=(9, 3.6))
    ax = ax[0, 0]
    for cat, color in CATEGORY_COLORS.items():
        ax.plot(yearly.index, yearly[cat], color=color, label=cat)
    ax.axhline(1, color=TEXT_2, linewidth=0.8, linestyle=":")
    ax.set_title("Yearly seasonality: detrended index by ISO week (sales / centred 364-day mean)", loc="left")
    ax.set_xlabel("ISO week")
    ax.set_ylabel("index")
    ax.legend(loc="upper left")
    return fig


# --------------------------------------------------------------------------- 4 uplift


@styled
def plot_uplift(uplift: pd.DataFrame, hac_maxlags: int) -> Figure:
    terms = list(dict.fromkeys(uplift["term"]))
    fig, axes = _fig(1, 3, size=(10, 3.6), sharex=True, sharey=True)
    for ax, (cat, color) in zip(axes[0], CATEGORY_COLORS.items()):
        g = uplift[uplift["cat_id"] == cat].set_index("term").reindex(terms)
        y = np.arange(len(terms))[::-1]
        ax.hlines(y, g["ci_low"] * 100, g["ci_high"] * 100, color=color, linewidth=2)
        ax.plot(g["uplift"] * 100, y, "o", color=color, markersize=6)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        ax.set_yticks(y, terms)
        ax.set_title(cat, loc="left", color=TEXT)
        for yi, v in zip(y, g["uplift"]):
            ax.annotate(f"{v:+.1%}", (v * 100, yi), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7, color=TEXT)  # fmt: skip
        ax.set_xlabel("uplift % (95% CI)")
    fig.suptitle(
        f"Event & SNAP association with daily units (OLS on log units, weekday + month FE, HAC lags={hac_maxlags})",
        x=0.01, ha="left", fontsize=10, fontweight="bold",
    )  # fmt: skip
    return fig


# --------------------------------------------------------------------------- 5-8 heterogeneity & SBC


@styled
def plot_pareto(pareto: pd.DataFrame, cuts: tuple[float, float]) -> Figure:
    fig, ax = _fig(size=(6.5, 4))
    ax = ax[0, 0]
    ax.plot(pareto["item_share"] * 100, pareto["revenue_share"] * 100, color=CATEGORY_COLORS["FOODS"])
    for cut, cls in zip(cuts, "AB"):
        x = pareto.loc[pareto["abc_class"] == cls, "item_share"].max() * 100
        ax.axhline(cut * 100, color=TEXT_2, linewidth=0.7, linestyle=":")
        ax.axvline(x, color=TEXT_2, linewidth=0.7, linestyle=":")
        ax.annotate(f"{cls}: top {x:.0f}% of items = {cut:.0%} of revenue", (x, cut * 100),
                    xytext=(-6, 6), textcoords="offset points", fontsize=8, color=TEXT, ha="right")  # fmt: skip
    ax.set(xlim=(0, 100), ylim=(0, 101), xlabel="% of items (ranked by revenue)", ylabel="cumulative % of revenue")
    ax.set_title("Revenue concentration (last 52 full weeks), ABC cut-offs", loc="left")
    return fig


@styled
def plot_sbc_scatter(segments: pd.DataFrame, adi_cut: float, cv2_cut: float) -> Figure:
    fig, axes = _fig(1, 2, size=(10, 4.2), sharey=False)
    for ax, (adi_col, cv2_col, label) in zip(
        axes[0], [("adi", "cv2", "daily"), ("adi_weekly", "cv2_weekly", "weekly (Walmart weeks)")]
    ):
        for cat, color in CATEGORY_COLORS.items():
            g = segments[segments["cat_id"] == cat]
            ax.scatter(g[adi_col], g[cv2_col], s=6, alpha=0.45, color=color, label=cat, linewidths=0)
        ax.axvline(adi_cut, color=TEXT, linewidth=0.8)
        ax.axhline(cv2_cut, color=TEXT, linewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlabel="ADI (log)", ylabel="CV² of non-zero demand (log)")
        ax.set_title(f"SBC map — {label}", loc="left")
        for txt, xy in [("smooth", (0.02, 0.04)), ("erratic", (0.02, 0.92)),
                        ("intermittent", (0.72, 0.04)), ("lumpy", (0.8, 0.92))]:  # fmt: skip
            ax.text(*xy, txt, transform=ax.transAxes, fontsize=8, color=TEXT_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, markerscale=2.5)
    return fig


@styled
def plot_class_shares(segments: pd.DataFrame) -> Figure:
    classes = [c for c in SBC_CLASSES if c != "insufficient"]
    rows = []
    for res, col in [("daily", "demand_class"), ("weekly", "demand_class_weekly")]:
        for cat in CATEGORY_COLORS:
            s = segments.loc[segments["cat_id"] == cat, col].astype(str).value_counts(normalize=True)
            rows.append({"label": f"{cat} · {res}", **{c: s.get(c, 0.0) for c in classes}})
    df = pd.DataFrame(rows).set_index("label")
    fig, ax = _fig(size=(9, 3.8))
    ax = ax[0, 0]
    y = np.arange(len(df))[::-1]
    left = np.zeros(len(df))
    for c in classes:
        ax.barh(y, df[c] * 100, left=left, color=CLASS_COLORS[c], label=c, edgecolor="white", linewidth=2, height=0.7)
        for yi, l, v in zip(y, left, df[c] * 100):
            if v >= 6:
                ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=7, color=TEXT)
        left += df[c].to_numpy() * 100
    ax.set_yticks(y, df.index)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of items")
    ax.set_title("Demand classes by category: daily vs weekly resolution", loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncols=4)
    ax.grid(axis="y", visible=False)
    return fig


@styled
def plot_aggregation_effect(agg: pd.DataFrame) -> Figure:
    fig, axes = _fig(1, 2, size=(9, 3.4))
    color = CATEGORY_COLORS["FOODS"]
    for ax, col, title, fmt in [
        (axes[0, 0], "median_cv", "Median CV of daily units", "{:.2f}"),
        (axes[0, 1], "median_zero_share", "Median share of zero-sales days", "{:.0%}"),
    ]:
        x = np.arange(len(agg))
        ax.bar(x, agg[col], color=color, width=0.6)
        for xi, v in zip(x, agg[col]):
            ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(x, [f"{lvl}\n(n={n:,})" for lvl, n in zip(agg["level"], agg["n_series"])])
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Aggregation effect, last 364 open days (items active throughout)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")  # fmt: skip
    return fig


# --------------------------------------------------------------------------- 9 stockouts


def synthetic_examples(cfg: SegmentConfig, seed: int = 20261224) -> tuple[Panel, pd.DataFrame, list[tuple[str, str]]]:
    """(panel, flagged runs, examples) of three invented series, run through the real detector.

    Published figures must not show the sales of a real M5 item (D215), so the zero runs are planted here.
    """
    n = 420
    rng = np.random.default_rng(seed)
    week = 1 + 0.35 * np.sin(2 * np.pi * np.arange(n) / 7)
    sales = np.stack([rng.poisson(rate * week) for rate in (40, 15, 1.6)]).astype(np.int32)
    sales[0, 150:185] = sales[0, 226:246] = 0  # dormant for 5 weeks, then a stockout of 20 days
    sales[1, 170:177] = sales[1, 205:275] = 0  # stockout of a week, then dormant for 10 weeks
    sales[2, 200:217] = 0  # stockout in an intermittent series
    items = pd.Index(["Synthetic fast item", "Synthetic medium item", "Synthetic slow item"], name="item_id")
    dates = pd.date_range("2030-01-05", periods=n)
    shape = sales.shape
    panel = Panel(items, dates, np.arange(n) // 7, sales, np.ones(shape, bool), np.ones(shape, np.float32))
    runs = flag_runs(zero_runs(panel, np.zeros(n, bool), cfg), cfg.stockout_alpha, cfg.max_stockout_days)
    return panel, runs, [(items[0], "stockout"), (items[1], "dormant"), (items[2], "stockout")]


@styled
def plot_stockout_examples(panel: Panel, runs: pd.DataFrame, examples: list[tuple[str, str]], days: int = 182) -> Figure:
    fig, axes = _fig(len(examples), 1, size=(9, 2.3 * len(examples)))
    for ax, (item, anchor_type) in zip(axes[:, 0], examples):
        r = runs[runs["item_id"].astype(str) == item]
        candidates = r[r["run_type"] == anchor_type]
        if anchor_type == "dormant":
            candidates = candidates[candidates["length_days"] <= 91]
        anchor = candidates.sort_values(["length_days", "start_date"], ascending=[False, True]).iloc[0]
        centre = panel.dates.searchsorted(anchor["start_date"])
        lo = max(0, min(centre - days // 2, panel.shape[1] - days))
        hi = lo + days
        row = panel.items.get_loc(item)
        dates = panel.dates[lo:hi]
        ax.plot(dates, panel.sales[row, lo:hi], color=CATEGORY_COLORS["FOODS"], linewidth=1.1, drawstyle="steps-mid")
        for _, run in r.iterrows():
            start = max(run["start_date"], dates[0])
            end = min(run["end_date"], dates[-1])
            if start <= end:
                ax.axvspan(start - pd.Timedelta(hours=12), end + pd.Timedelta(hours=12),
                           color=HIGHLIGHT[run["run_type"]], alpha=0.25, linewidth=0)  # fmt: skip
        ax.set_xlim(dates[0], dates[-1])
        ax.set_title(item, loc="left", fontsize=9)
        ax.set_ylabel("units/day")
        ax.set_ylim(bottom=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.35) for c in HIGHLIGHT.values()]
    fig.legend(handles, [f"flagged {k} run" for k in HIGHLIGHT], loc="outside lower center", ncols=2)
    fig.suptitle("Synthetic examples: suspected stockout (≤ 28 d) and dormant (> 28 d) zero runs, 26-week windows",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")  # fmt: skip
    return fig


# --------------------------------------------------------------------------- 10 prices


@styled
def plot_price_response(resp: pd.DataFrame) -> Figure:
    fig, ax = _fig(size=(8, 3.8))
    ax = ax[0, 0]
    buckets = list(resp["bucket"].cat.categories)
    x = np.arange(len(buckets))
    offsets = {"FOODS": -0.18, "HOBBIES": 0.0, "HOUSEHOLD": 0.18}
    for cat, color in CATEGORY_COLORS.items():
        g = resp[resp["cat_id"] == cat].set_index("bucket").reindex(buckets)
        ax.plot(x + offsets[cat], g["excess_vs_unchanged"] * 100, "o", color=color, markersize=7, label=cat)
        for xi, v, n in zip(x + offsets[cat], g["excess_vs_unchanged"] * 100, g["n"]):
            if pd.notna(v) and n < 100_000:
                ax.annotate(f"n={n:,}", (xi, v), xytext=(0, -11), textcoords="offset points",
                            ha="center", fontsize=6, color=TEXT_2)  # fmt: skip
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xticks(x, buckets)
    ax.set_ylabel("Δ log units vs 4-week baseline,\nminus no-change weeks (×100)")
    ax.set_title("Weekly units around price changes (association, not causal)", loc="left")
    ax.legend(loc="upper right")
    return fig
