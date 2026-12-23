"""Pre-registered success criteria of Phase 5 (D106) and the reported-only diagnostics (D108).

Everything is read from saved backtest and simulation tables. ``criteria_table`` returns one row per
check, so each criterion shows exactly which cells decide it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dfio.evaluation.backtest import qcol, read_model
from dfio.evaluation.scoreboard import CALIBRATION_TOLERANCE

BASELINE = "ses"  # quantile and stock comparisons (C1, C3, C4)
DAILY_BASELINE = "ma28_dow"  # daily RMSSE comparison (C4, from D62)
MIN_ORIGINS = 7  # of 13
CI_LEVEL = 0.95  # tau whose bootstrap CI must exclude 0 (C3)


def dormant_calibration(
    backtest_dir: Path, models: list[str], segments: pd.DataFrame, levels, fit_mask: str = "base", resolutions=("7d", "14d"),
    tol: float = CALIBRATION_TOLERANCE,
) -> pd.DataFrame:  # fmt: skip
    """Block-1 window coverage split by the dormant-at-origin state, overall and per ABC class.

    ``under`` / ``over`` use the D66 thresholds. The ``slice_value == 'all'`` rows are the C2b cells.
    """
    abc = segments.assign(item_id=segments["item_id"].astype(str)).set_index("item_id")["abc_class"].astype(str)
    rows = []
    for model in models:
        w = read_model(backtest_dir, "forecasts_window", model)
        w = w[(w["fit_mask"].astype(str) == fit_mask) & (w["block"] == 1) & (w["n_open_days"] > 0)]
        w = w[w["window"].astype(str).isin(resolutions)]
        w = w.assign(
            window=w["window"].astype(str),
            state=np.where(w["dormant_at_origin"], "dormant", "not_dormant"),
            abc_class=abc.reindex(w["item_id"].astype(str)).to_numpy(),
        )
        for (window, state), g in w.groupby(["window", "state"]):
            for value, s in [("all", g), *g.groupby("abc_class")]:
                y = s["actual"].to_numpy()
                for lv in levels:
                    q = s[qcol(lv)].to_numpy()
                    lo, hi = float((y < q).mean()), float((y <= q).mean())
                    rows.append((model, window, lv, state, value, len(s), lo, hi, hi < lv - tol - 1e-12, lo > lv + tol + 1e-12))
    cols = ["model", "resolution", "level", "state", "abc_class", "n_obs", "cov_lower", "cov_upper", "under", "over"]
    return pd.DataFrame(rows, columns=cols)


def _value(sb: pd.DataFrame, resolution: str, dim: str, value: str, model: str, metric: str) -> float:
    s = sb[
        (sb["resolution"] == resolution) & (sb["slice_dim"] == dim) & (sb["slice_value"] == value)
        & (sb["model"] == model) & (sb["metric"] == metric)
    ]["value"]  # fmt: skip
    if len(s) != 1:
        raise ValueError(f"expected one value for {model}/{resolution}/{dim}={value}/{metric}, found {len(s)}")
    return float(s.iloc[0])


def criteria_table(
    model: str,
    scenario: str,
    scoreboard: pd.DataFrame,
    per_origin: pd.DataFrame,
    calibration_check: pd.DataFrame,
    dormant: pd.DataFrame,
    savings: pd.DataFrame,
    levels=(0.9, 0.95),
) -> pd.DataFrame:
    """One row per check of C1, C2a, C2b, C3 and C4 for ``model``: criterion, check, value, threshold, passed.

    ``savings`` holds trade-off tables with ``model`` as the (interpolated) reference.
    """
    rows: list[tuple] = []

    def add(criterion, check, value, threshold, passed):
        rows.append((model, criterion, check, float(value), float(threshold), bool(passed)))

    sb = scoreboard[scoreboard["scenario"].astype(str) == scenario]
    sb = sb.astype({c: str for c in ("resolution", "slice_dim", "slice_value", "model", "metric")})
    po = per_origin[per_origin["scenario"].astype(str) == scenario]
    po = po.astype({c: str for c in ("resolution", "model", "metric")})

    # C1: 14-day wQL
    a, b = (_value(sb, "14d", "all", "all", m, "wql_mean") for m in (model, BASELINE))
    add("C1", f"14d wQL < {BASELINE}", a, b, a < b)

    # C2a: the D66 gate; C2b: the same threshold per dormant state
    cells = calibration_check[(calibration_check["model"] == model) & calibration_check["level"].isin(levels)]
    for r in cells.itertuples():
        add("C2a", f"{r.resolution} q{r.level:g} {r.slice_dim}={r.slice_value}: P(y<=q)", r.cov_upper, r.level - CALIBRATION_TOLERANCE, not r.under)
    split = dormant[(dormant["model"] == model) & (dormant["abc_class"] == "all") & dormant["level"].isin(levels)]
    for r in split.itertuples():
        add("C2b", f"{r.resolution} q{r.level:g} {r.state}: P(y<=q)", r.cov_upper, r.level - CALIBRATION_TOLERANCE, not r.under)
    if len(cells) != 16 or len(split) != 8:
        raise ValueError(f"expected 16 + 8 calibration cells for {model}, found {len(cells)} + {len(split)}")

    # C3: stock at the baseline's fill rate
    s = savings[(savings["reference"] == model) & (savings["comparator"] == BASELINE) & (savings["service"] == "fill_rate")]
    comparable = s[s["saving"].notna()]
    for r in comparable.itertuples():
        add("C3", f"stock saved vs {BASELINE} at tau {r.tau:g}, {r.basis}", r.saving, 0, r.saving > 0)
    ci = s[(s["basis"] == "units") & np.isclose(s["tau"], CI_LEVEL)]["ci_low"]
    low = float(ci.iloc[0]) if len(ci) else np.nan
    add("C3", f"CI lower bound at tau {CI_LEVEL:g}, units", low, 0, low > 0)  # NaN = not comparable = fail

    # C4 (D62): beats both baselines overall, at most origins and in every ABC class
    for resolution, metric, base in (("7d", "wql_mean", BASELINE), ("14d", "wql_mean", BASELINE), ("daily", "rmsse_mean", DAILY_BASELINE)):
        name = f"{resolution} {'wQL' if metric == 'wql_mean' else 'RMSSE'}"
        for dim, value in [("all", "all"), ("abc_class", "A"), ("abc_class", "B"), ("abc_class", "C")]:
            a, b = (_value(sb, resolution, dim, value, m, metric) for m in (model, base))
            add("C4", f"{name} < {base}, {value}", a, b, a < b)
        p = po[(po["resolution"] == resolution) & (po["metric"] == metric)].pivot(index="origin", columns="model", values="value")
        add("C4", f"{name} < {base}: origins won of {len(p)}", (p[model] < p[base]).sum(), MIN_ORIGINS, (p[model] < p[base]).sum() >= MIN_ORIGINS)
    return pd.DataFrame(rows, columns=["model", "criterion", "check", "value", "threshold", "passed"])


def criteria_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Pass / fail per model and criterion: a criterion passes only if all its checks pass."""
    g = table.groupby(["model", "criterion"], sort=False)["passed"]
    out = pd.DataFrame({"checks": g.size(), "passed_checks": g.sum().astype(int), "passed": g.all()})
    return out.reset_index()


def target_stability(simulation_dir: Path, drivers: list[str]) -> pd.DataFrame:
    """Per driver and tau over the KPI reviews: Σ|S_t − S_{t−1}| / ΣS and share of reviews with position > S."""
    rows = []
    for d in drivers:
        c = pd.read_parquet(
            simulation_dir / "cycles" / f"driver={d}.parquet",
            columns=["tau", "item_id", "review", "target", "position_before", "in_kpi"],
        )
        c = c[c["in_kpi"]].sort_values(["tau", "item_id", "review"])
        change = c.groupby(["tau", "item_id"], observed=True)["target"].diff().abs()
        g = c.assign(change=change, above=c["position_before"] > c["target"]).groupby("tau")
        t = pd.DataFrame({"volatility": g["change"].sum() / g["target"].sum(), "share_position_above_target": g["above"].mean()})
        rows.append(t.reset_index().assign(driver=d))
    return pd.concat(rows, ignore_index=True)[["driver", "tau", "volatility", "share_position_above_target"]]
