"""Service-vs-inventory trade-off: stock saved at equal service, verdict and item bootstrap (D83, D86).

The primary service axis is the pooled fill rate (the only one the D83 rule uses); the all-cycle
CSL is the secondary axis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASES = {"units": "on_hand_days", "value": "on_hand_value_days"}
SERVICES = {"fill_rate": ("served", "demand"), "csl": ("ok", "cycles")}


def saving_at_equal_service(ref_fill, ref_stock, fill, stock) -> np.ndarray:
    """1 - I_ref(f) / I_x(f) at each point (f, I_x) of comparator x (f = service level).

    I_ref is interpolated linearly between the points of the reference curve; points outside its
    range give NaN (never extrapolated).
    """
    ref_fill, ref_stock = np.asarray(ref_fill, float), np.asarray(ref_stock, float)
    order = np.argsort(ref_fill, kind="stable")
    ref = np.interp(np.asarray(fill, float), ref_fill[order], ref_stock[order], left=np.nan, right=np.nan)
    stock = np.asarray(stock, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(stock > 0, 1.0 - ref / stock, np.nan)


def item_totals(cycles: pd.DataFrame, items: np.ndarray, levels: tuple[float, ...]) -> dict[str, np.ndarray]:
    """(n, K) KPI-window totals per item: demand, served, cycles (all / without loss), stock-days."""
    c = cycles[cycles["in_kpi"]]
    c = c.assign(ok=c["lost"] == 0, cycles=1)
    code = pd.Index(items).get_indexer(c["item_id"].astype(str))
    lv = np.searchsorted(np.asarray(levels), c["tau"].to_numpy())
    out = {}
    for col in ("demand", "served", "ok", "cycles", *BASES.values()):
        m = np.zeros((len(items), len(levels)))
        np.add.at(m, (code, lv), c[col].to_numpy(np.float64))
        out[col] = m
    return out


def _curves(totals: dict[str, np.ndarray], weights: np.ndarray, service: str) -> dict[str, np.ndarray]:
    """Pooled service level and stock per resample: (B, K) arrays. ``weights`` (B, n) = item multiplicities."""
    s = {col: weights @ m for col, m in totals.items()}
    num, den = SERVICES[service]
    return {"service": s[num] / s[den], **{b: s[col] for b, col in BASES.items()}}


def tradeoff_table(
    totals: dict[str, dict[str, np.ndarray]],
    levels: tuple[float, ...],
    reference: str,
    n_days: int,
    resamples: int,
    seed: int,
    confidence: float,
    service: str = "fill_rate",
) -> pd.DataFrame:
    """One row per (comparator, tau, basis): saving of the reference at the comparator's service level + CI.

    Items are resampled with replacement and every driver uses the same resamples (paired), so the CI
    reflects how much the saving depends on which items are in the store, not year-to-year variation.
    """
    n = len(next(iter(totals.values()))["demand"])
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=resamples).astype(np.float64)
    ones = np.ones((1, n))
    point = {d: _curves(t, ones, service) for d, t in totals.items()}
    boot = {d: _curves(t, weights, service) for d, t in totals.items()}
    q = [(1 - confidence) / 2, (1 + confidence) / 2]
    rows = []
    for d in totals:
        if d == reference:
            continue
        for basis in BASES:
            p = saving_at_equal_service(point[reference]["service"][0], point[reference][basis][0], point[d]["service"][0], point[d][basis][0])
            b = np.stack(
                [
                    saving_at_equal_service(boot[reference]["service"][j], boot[reference][basis][j], boot[d]["service"][j], boot[d][basis][j])
                    for j in range(resamples)
                ]
            )
            for k, tau in enumerate(levels):
                valid = b[np.isfinite(b[:, k]), k]
                lo, hi = np.quantile(valid, q) if np.isfinite(p[k]) and len(valid) else (np.nan, np.nan)
                stock = point[d][basis][0, k] / n_days
                rows.append(
                    {
                        "reference": reference,
                        "comparator": d,
                        "service": service,
                        "tau": tau,
                        "basis": basis,
                        "service_level": point[d]["service"][0, k],
                        "stock_comparator": stock,
                        "stock_reference": stock * (1 - p[k]),
                        "saving": p[k],
                        "ci_low": lo,
                        "ci_high": hi,
                        "share_not_comparable": 1 - len(valid) / resamples,
                    }
                )
    return pd.DataFrame(rows)


def verdict(tradeoff: pd.DataFrame, comparator: str) -> str:
    """Pre-registered rule (D83): 'better', 'mixed' or 'not comparable' from the point estimates."""
    s = tradeoff[(tradeoff["comparator"] == comparator) & tradeoff["saving"].notna()]
    if s.empty:
        return "not comparable"
    return "better" if (s["saving"] > 0).all() else "mixed"
