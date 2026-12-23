"""What the LightGBM forecaster uses: gain importance and SHAP values (D108).

- **Gain** is the share of loss reduction credited to a feature in training, averaged over the
  models of the backtest origins.
- **SHAP** uses LightGBM's exact tree values (``pred_contrib``) on a fixed sample of *forecast* rows
  (what the model did at the origins, not what it learned from). Values are on the log scale of the
  Tweedie link: +0.1 multiplies the forecast by about 1.1.

Both describe the model, not the causes of demand: correlated features (the level windows) share
credit arbitrarily, so the report reads feature groups first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dfio.config import BacktestConfig, SegmentConfig
from dfio.evaluation.data import BacktestData, future_at, history_at
from dfio.features.builder import BUCKETS, CATEGORICAL, FEATURES, FeatureSource, Lookahead
from dfio.forecasting.lgbm import LightGBMForecaster, history_digests

GROUPS = {
    "sales level": ("mean_", "ewma_", "std_", "max_", "size_91", "dept_trend"),
    "last 7 days": ("last_",),
    "zeros and restart": ("zero_share_", "days_since_sale", "zero_run_open", "gap_ratio", "age", "sale_days_364"),
    "season and weekday": ("yearago_", "weekday_mean_8w", "h", "weekday", "day", "month"),
    "events and SNAP": ("snap", "snap_cat", "event_name", "event_type", "days_to_event", "days_since_event", "days_to_closure", "days_since_closure"),
    "price known at the origin": ("price_now", "price_rel_", "days_since_price_change"),
    "future price [H]": ("price_target_",),
    "item, dept, category": ("item", "dept", "cat"),
}  # fmt: skip


def feature_group(name: str) -> str:
    """Group of a feature: exact names first, then prefixes ending in ``_``."""
    for group, keys in GROUPS.items():
        if name in keys:
            return group
    for group, keys in GROUPS.items():
        if any(k.endswith("_") and name.startswith(k) for k in keys):
            return group
    raise KeyError(f"feature {name!r} has no group")


def explain(
    model: LightGBMForecaster, data: BacktestData, origins: tuple[int, ...], seg_cfg: SegmentConfig, bt: BacktestConfig,
    sample_rows: int = 20_000, seed: int = 20261223,
) -> pd.DataFrame:  # fmt: skip
    """One row per (bucket, feature): gain share, mean |SHAP|, its share and the direction of the effect.

    ``direction`` is the Spearman correlation between feature value and SHAP value (NaN for
    categoricals). ``dormant_shap`` is mean |SHAP| over the sampled rows of dormant items only.
    """
    rng = np.random.default_rng(seed)
    per_origin = sample_rows // len(origins)
    gain = {b: [] for b in range(len(BUCKETS))}
    parts = {b: [] for b in gain}
    for t in origins:
        sl = history_at(data, t, "base", seg_cfg)
        future = future_at(data, t, bt.horizon, sl.rows)
        digests = history_digests(sl.history, [t])
        model.ensure_models(sl.history, [t], list(gain), digests)
        src = FeatureSource(sl.history)
        cols = [FEATURES.index(f) for f in model.features]
        for b, (lo, hi) in enumerate(BUCKETS):
            m = model.load_model(digests[t], b)
            g = m.booster.feature_importance("gain")
            gain[b].append(g / g.sum())
            x = src.rows(t, range(lo, hi + 1), Lookahead.from_future(future, hi), m.vocab)
            n, steps, k = x.shape
            pick = np.sort(rng.choice(n * steps, min(per_origin, n * steps), replace=False))
            x = x.reshape(-1, k)[pick][:, cols]
            contrib = m.booster.predict(x, pred_contrib=True, num_threads=m.num_threads)[:, :-1]
            parts[b].append((x, contrib, sl.dormant_at_origin[pick // steps]))
    rows = []
    for b in gain:
        x, c, dormant = (np.concatenate([p[i] for p in parts[b]]) for i in range(3))
        size = np.abs(c).mean(axis=0)
        asleep = np.abs(c[dormant]).mean(axis=0) if dormant.any() else np.full(c.shape[1], np.nan)
        share = np.mean(gain[b], axis=0)
        for i, f in enumerate(model.features):
            ok = np.isfinite(x[:, i])
            varies = f not in CATEGORICAL and ok.any() and np.ptp(x[ok, i]) > 0 and np.ptp(c[ok, i]) > 0
            rows.append(
                {
                    "bucket": f"{BUCKETS[b][0]}-{BUCKETS[b][1]}", "feature": f, "group": feature_group(f), "gain_share": float(share[i]),
                    "mean_abs_shap": float(size[i]), "shap_share": float(size[i] / size.sum()),
                    "direction": float(spearmanr(x[ok, i], c[ok, i]).statistic) if varies else np.nan,
                    "dormant_shap": float(asleep[i]), "n_rows": len(x), "n_dormant_rows": int(dormant.sum()),
                }
            )  # fmt: skip
    return pd.DataFrame(rows)
