"""``python -m dfio.evaluation.audit_figure``: the main result on one page, drawn from ``app/study_results.json``."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dfio.config import REPO_ROOT  # noqa: E402

COLOR, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"


def main_figure(study: dict) -> plt.Figure:
    errors = study["audit"]["forecast_error"]
    left = [(name, -100 * errors[k]["relative"], -100 * errors[k]["relative_high"], -100 * errors[k]["relative_low"])
            for k, name in (("C1", "Store CA_1, backtest\n(development)"), ("H1", "Store CA_1, last 28 days\n(opened once)"), ("T1", "Store TX_1\n(second store)"))]  # fmt: skip
    right = [(name, *(100 * s[k] for k in ("saving", "ci_low", "ci_high")))
             for name, s in (("Store CA_1, backtest\n(development)", study["stock_saving"]), ("Store TX_1\n(second store)", study["audit"]["stock_saving"]))]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    titles = ("Forecast error: lower in every check", "Stock saving: it did not repeat")
    for ax, rows, title, label in zip(axes, (left, right), titles, ("14-day error (wQL) below exponential smoothing, %", "Stock saved against exponential smoothing, %")):
        for y, (_, x, low, high) in enumerate(rows):
            ax.plot([low, high], [y, y], color=COLOR, lw=2, solid_capstyle="round")
            ax.plot(x, y, "o", color=COLOR, ms=9, mec="white", mew=1.5)
            ax.annotate(f"{x:.1f} %", (x, y), (0, 9), textcoords="offset points", ha="center", color=INK, fontsize=10)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
        ax.set_ylim(len(rows) - 0.5, -0.6)
        ax.set_xlim(-6, 19)
        ax.axvline(0, color=MUTED, lw=1)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=INK)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK)
        ax.set_xlabel(label, color=MUTED, fontsize=9.5)
    fig.supxlabel("LightGBM against exponential smoothing. Dots: estimate, lines: 95 % interval over items. Stock at the fill rate of a 95 % target, simulated.", fontsize=8.5, color=MUTED)
    return fig


if __name__ == "__main__":
    out = REPO_ROOT / "reports" / "figures" / "phase10_01_main_result.png"
    main_figure(json.loads((REPO_ROOT / "app" / "study_results.json").read_text(encoding="utf-8"))).savefig(out, dpi=150)
    print(f"wrote {out}")
