"""One-shot choice between the base and the hurdle head for dormant items (D118, D119).

Repeats the D104 rehearsal with both heads on the same means. It is a sanity check, not evidence:
these origins were already examined when the hurdle was proposed (D115).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from dfio.config import BacktestConfig, FrozenParams, LgbmConfig, SegmentConfig
from dfio.evaluation.data import BacktestData, data_until, future_at, history_at
from dfio.evaluation.metrics import wql
from dfio.forecasting.base import ForecastSpec, validate_forecast
from dfio.forecasting.hurdle import Cases, HurdleInputs, HurdleParams, block_cases, fit_hurdle, ztnb_quantile
from dfio.forecasting.lgbm import LightGBMForecaster
from dfio.forecasting.tune import STATES, calibration_cells

HEADS = ("base", "hurdle")
SIZE_LEVELS = (0.5, 0.8, 0.9, 0.95)
WALK_FORWARD_SUNDAYS = 26


def select_head(tables: dict[str, pd.DataFrame], dormant_wql: dict[str, float]) -> dict:
    """The D119 rule. ``tables``: calibration cells per head, whose ``broken`` flag is the D104 threshold."""
    shortfall, others = {}, {}
    for head, t in tables.items():
        is_dormant = (t["slice_dim"] == "state") & (t["slice_value"] == "dormant")
        d = t[is_dormant]
        if len(d) != 4 or len(t) != 24:
            raise ValueError(f"expected 24 cells with 4 dormant ones, found {len(t)} and {len(d)}")
        shortfall[head] = float(np.maximum(0.0, d["level"] - d["cov_upper"]).mean())
        others[head] = int(t.loc[~is_dormant, "broken"].sum())
    conditions = {
        "1_dormant_shortfall_lower": shortfall["hurdle"] < shortfall["base"],
        "2_no_other_cell_broken": others["hurdle"] == 0,
        "3_dormant_14d_wql_not_worse": dormant_wql["hurdle"] <= dormant_wql["base"],
    }
    chosen = "hurdle" if all(conditions.values()) else "base"
    return {
        "selected": chosen,
        "conditions": conditions,
        "mean_dormant_shortfall": shortfall,
        "dormant_wql_14d": dormant_wql,
        "other_cells_broken": others,
        "stop_rule_again": bool(tables[chosen]["broken"].any()),
    }


def classifier_checks(p: np.ndarray, restarted: np.ndarray, cats: np.ndarray, base_rate: np.ndarray) -> list[dict]:
    """The D118 checks of P(restart), one row each with its flag."""
    p, z = np.asarray(p, float), np.asarray(restarted, float)
    rows = []

    def add(check, group, n, value, reference, flag):
        rows.append({"check": check, "group": group, "n": int(n), "value": float(value), "reference": float(reference), "flag": bool(flag)})

    for name, k in [("all", np.ones(len(p), bool)), *((c, cats == c) for c in np.unique(cats))]:
        add("mean", name, k.sum(), p[k].mean(), z[k].mean(), abs(p[k].mean() - z[k].mean()) > 0.05)
    order = np.argsort(p, kind="stable")
    for i, k in enumerate(np.array_split(order, 5), 1):
        add("reliability", f"fifth {i}", len(k), p[k].mean(), z[k].mean(), abs(p[k].mean() - z[k].mean()) > 0.10)
    x = logit(np.clip(p, 1e-9, 1 - 1e-9))

    def nll(b):
        eta = b[0] + b[1] * x
        r = expit(eta) - z
        return np.logaddexp(0, eta).sum() - (z * eta).sum(), np.array([r.sum(), (r * x).sum()])

    slope = minimize(nll, [0.0, 1.0], jac=True, method="L-BFGS-B").x[1]
    add("calibration slope", "all", len(p), slope, 1.0, not 0.7 <= slope <= 1.3)
    brier, reference = ((p - z) ** 2).mean(), ((np.asarray(base_rate) - z) ** 2).mean()
    add("Brier score", "all", len(p), brier, reference, brier >= reference)
    return rows


def _predict(train: Cases, test: Cases, params: HurdleParams) -> pd.DataFrame:
    fit = fit_hurdle(train, params)
    if fit is None or not len(test):
        return pd.DataFrame()
    known, p, mean, d = fit.predict(test.cat, test.x)
    base = np.array([fit.base_rate.get(c, np.nan) for c in test.cat])
    return pd.DataFrame({"y": test.y, "cat": test.cat, "p": p, "mean": mean, "d": d, "base_rate": base})[known]


def _report(frames: list[pd.DataFrame], sample: str, window: str) -> list[dict]:
    f = pd.concat(frames, ignore_index=True)
    rows = classifier_checks(f["p"].to_numpy(), f["y"].to_numpy() > 0, f["cat"].to_numpy(), f["base_rate"].to_numpy())
    s = f[f["y"] > 0]
    for lv in SIZE_LEVELS:
        inside = s["y"].to_numpy() <= ztnb_quantile(s["mean"].to_numpy(), s["d"].to_numpy(), lv)
        cov = float(inside.mean()) if len(s) else float("nan")
        rows.append({"check": "size P(y <= q)", "group": f"q{lv:g}", "n": len(s), "value": cov, "reference": lv, "flag": False})
    return [{"sample": sample, "window": window, **r} for r in rows]


def rehearse_heads(
    data: BacktestData, segments: pd.DataFrame, cfg: LgbmConfig, bt: BacktestConfig, seg_cfg: SegmentConfig,
    log: Callable[[str], None] = print, frozen: FrozenParams | None = None, params: HurdleParams | None = None,
) -> dict:  # fmt: skip
    """Both heads at the rehearsal origins: calibration cells, classifier checks and the selection."""
    data = data_until(data, cfg.anchor)
    params = params or HurdleParams()
    spec = ForecastSpec.build(bt.horizon, bt.quantiles, bt.windows)
    models = {
        h: LightGBMForecaster(
            dispersion_clip=bt.dispersion_clip, window_params=bt.window_params, config=cfg, segment_config=seg_cfg, frozen=frozen,
            dormant_head=h, hurdle_params=params,
        )
        for h in HEADS
    }  # fmt: skip
    abc = segments.set_index(segments["item_id"].astype(str))["abc_class"].astype(str)
    blocks = [(i, b) for i, b in enumerate(spec.blocks) if b.block == 1 and b.name in ("7d", "14d")]
    i14 = next(i for i, b in blocks if b.name == "14d")
    cells, dormant_q, checks = {h: [] for h in HEADS}, {h: [] for h in HEADS}, {b.name: [] for _, b in blocks}
    walk = {}
    for origin in cfg.rehearsal_origins:
        sl = history_at(data, origin, "base", seg_cfg)
        h, dormant = sl.history, sl.dormant_at_origin
        future = future_at(data, origin, spec.horizon, sl.rows)
        actual = data.sales[sl.rows, origin : origin + spec.horizon].astype(np.float64) @ spec.block_matrix().T
        fcs = {}
        for name, model in models.items():
            fc = fcs[name] = model.fit_predict(h, future, spec)
            validate_forecast(fc, len(sl.rows), future, spec, f"rehearsal {name} d_{origin}")
            dormant_q[name].append((actual[dormant, i14], fc.window_q[dormant, i14]))
            for i, b in blocks:
                for j, level in enumerate(spec.levels):
                    if level in bt.headline_levels:
                        frame = {
                            "window": b.name, "level": level, "y": actual[:, i], "q": fc.window_q[:, i, j],
                            "abc_class": abc.reindex(h.item_ids.astype(str)).to_numpy(), "state": np.where(dormant, STATES[1], STATES[0]),
                        }  # fmt: skip
                        cells[name].append(pd.DataFrame(frame))
        if not np.array_equal(fcs["base"].window_q[~dormant], fcs["hurdle"].window_q[~dormant]):
            raise RuntimeError("the hurdle head changed a non-dormant item (D116)")
        rows, cats = np.flatnonzero(dormant), h.cat_ids.astype(str)
        inputs = HurdleInputs(h.sales, params)
        for i, b in blocks:
            past = block_cases(models["hurdle"].last_oof, h.sales, h.fit_mask, cats, origin, b.start, b.end, inputs)
            now = Cases(np.full(len(rows), origin), cats[rows], inputs.at(origin, rows, fcs["base"].window_mean[rows, i].astype(float)), actual[rows, i])
            checks[b.name].append(_predict(past, now, params))
            walk[b.name] = [  # the last origin's residual year is the one that counts
                _predict(past.take(past.day + b.end <= s), past.take(past.day == s), params) for s in np.unique(past.day)[-WALK_FORWARD_SUNDAYS:]
            ]
        log(f"  origin d_{origin}: {len(sl.rows)} items, {len(rows)} dormant")
    tables = {n: calibration_cells(pd.concat(c, ignore_index=True), ["abc_class", "state"], cfg.rehearsal_max_shortfall) for n, c in cells.items()}
    scores = {}
    for name, parts in dormant_q.items():
        y, q = np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])
        scores[name] = float(np.mean([wql(y, q[:, j], lv) for j, lv in enumerate(spec.levels)]))
    diag = []
    for sample, source in (("rehearsal origins", checks), ("walk-forward", walk)):
        for window, frames in source.items():
            if any(len(f) for f in frames):
                diag += _report([f for f in frames if len(f)], sample, window)
    return {"origins": list(cfg.rehearsal_origins), "selection": select_head(tables, scores), "calibration": tables, "classifier": pd.DataFrame(diag)}
