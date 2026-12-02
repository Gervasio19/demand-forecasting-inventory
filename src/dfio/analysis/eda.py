"""EDA aggregations and estimates for Phase 2.

SQL-shaped work (group-bys over the 5.9M-row Parquet, LAG over weekly prices) runs
in DuckDB directly on the file; per-item matrix work uses the Panel. Store closure
days are excluded wherever they would distort an average.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from dfio.analysis.panel import Panel

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
EVENT_TYPES = ["Cultural", "National", "Religious", "Sporting"]
PRICE_BUCKETS = ["cut > 10%", "cut ≤ 10%", "unchanged", "rise ≤ 10%", "rise > 10%"]


def _con(long_path: Path, closed_dates: list) -> duckdb.DuckDBPyConnection:
    """In-memory connection with views ``sales`` (the Parquet) and ``closed`` (dates)."""
    con = duckdb.connect()
    con.execute(f"CREATE VIEW sales AS SELECT * FROM read_parquet('{Path(long_path).as_posix()}')")
    closed = pd.DataFrame({"date": pd.to_datetime(pd.Series(closed_dates, dtype="datetime64[ns]"))})
    con.register("closed_df", closed)
    con.execute("CREATE VIEW closed AS SELECT CAST(date AS TIMESTAMP) AS date FROM closed_df")
    return con


# --------------------------------------------------------------------------- trend & seasonality


def daily_category_totals(long_path: Path, closed_dates: list) -> pd.DataFrame:
    """Units per (date, cat_id) with calendar fields; ``is_closed`` marks closure days."""
    con = _con(long_path, closed_dates)
    return con.sql(
        """
        SELECT date, cat_id::VARCHAR AS cat_id, wm_yr_wk,
               SUM(sales)::BIGINT AS sales,
               ANY_VALUE(snap) AS snap,
               ANY_VALUE(event_name_1::VARCHAR) AS event_name_1,
               ANY_VALUE(event_type_1::VARCHAR) AS event_type_1,
               ANY_VALUE(event_type_2::VARCHAR) AS event_type_2,
               date IN (SELECT date FROM closed) AS is_closed
        FROM sales GROUP BY ALL ORDER BY date, cat_id
        """
    ).df()


def weekly_category_totals(long_path: Path) -> pd.DataFrame:
    """Units per (Walmart week, cat_id), full 7-day weeks only."""
    con = _con(long_path, [])
    return con.sql(
        """
        WITH w AS (
            SELECT wm_yr_wk, MIN(date) AS week_start, COUNT(DISTINCT date) AS n_days
            FROM sales GROUP BY wm_yr_wk
        )
        SELECT s.wm_yr_wk, w.week_start, s.cat_id::VARCHAR AS cat_id, SUM(s.sales)::BIGINT AS sales
        FROM sales s JOIN w USING (wm_yr_wk)
        WHERE w.n_days = 7
        GROUP BY ALL ORDER BY week_start, cat_id
        """
    ).df()


def dow_profile(daily: pd.DataFrame) -> pd.DataFrame:
    """Mean units per weekday / overall mean, per category (open days only)."""
    d = daily[~daily["is_closed"]].copy()
    d["weekday"] = pd.Categorical(d["date"].dt.day_name().str[:3], categories=WEEKDAYS, ordered=True)
    means = d.groupby(["cat_id", "weekday"], observed=True)["sales"].mean().unstack("cat_id")
    return means / means.mean()


def yearly_profile(daily: pd.DataFrame, window: int = 364) -> pd.DataFrame:
    """Detrended week-of-year index per category: daily sales / centred 364-day mean,
    averaged by ISO week (open days only; weeks 1..52)."""
    out = {}
    for cat, g in daily[~daily["is_closed"]].groupby("cat_id"):
        s = g.set_index("date")["sales"].astype(float)
        trend = s.rolling(window, center=True, min_periods=window - 7).mean()
        ratio = (s / trend).dropna()
        week = ratio.index.isocalendar().week.clip(upper=52)
        out[cat] = ratio.groupby(week.to_numpy()).mean()
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- event & SNAP uplift


def _event_design(daily_cat: pd.DataFrame, pre_event_days: int) -> pd.DataFrame:
    d = daily_cat.sort_values("date").reset_index(drop=True).copy()
    for et in EVENT_TYPES:
        d[f"ev_{et}"] = ((d["event_type_1"] == et) | (d["event_type_2"] == et)).astype(int)
    any_event = d[[f"ev_{et}" for et in EVENT_TYPES]].max(axis=1).to_numpy()
    pre = np.zeros(len(d), int)
    for k in range(1, pre_event_days + 1):
        pre[:-k] |= any_event[k:]
    d["pre_event"] = pre * (1 - any_event)  # pre-event days that are not events themselves
    d["dow"] = d["date"].dt.dayofweek
    d["ym"] = d["date"].dt.strftime("%Y-%m")
    d["log_sales"] = np.log(d["sales"])
    d["snap"] = d["snap"].astype(int)
    return d


def estimate_uplift(daily: pd.DataFrame, hac_maxlags: int, pre_event_days: int) -> pd.DataFrame:
    """Per category OLS: log(units) ~ weekday + year-month FE + SNAP + event types + pre-event.

    Newey–West (HAC) standard errors with ``hac_maxlags``. Closure days excluded.
    Returns uplift % = exp(beta) - 1 with a 95% CI. Associations, not causal effects.
    """
    terms = ["snap", *[f"ev_{et}" for et in EVENT_TYPES], "pre_event"]
    rows = []
    for cat, g in daily[~daily["is_closed"]].groupby("cat_id"):
        d = _event_design(g, pre_event_days)
        fit = smf.ols("log_sales ~ C(dow) + C(ym) + " + " + ".join(terms), data=d).fit(
            cov_type="HAC", cov_kwds={"maxlags": hac_maxlags}
        )
        ci = fit.conf_int()
        for t in terms:
            rows.append(
                {
                    "cat_id": cat,
                    "term": t.removeprefix("ev_"),
                    "n_days": int(d[t].sum()),
                    "uplift": np.expm1(fit.params[t]),
                    "ci_low": np.expm1(ci.loc[t, 0]),
                    "ci_high": np.expm1(ci.loc[t, 1]),
                    "p_value": fit.pvalues[t],
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- heterogeneity


def pareto_curve(segments: pd.DataFrame) -> pd.DataFrame:
    """Cumulative revenue share vs share of items (items ranked by 52-week revenue)."""
    s = segments.sort_values(["revenue_52w", "item_id"], ascending=[False, True])
    return pd.DataFrame(
        {
            "item_share": np.arange(1, len(s) + 1) / len(s),
            "revenue_share": s["revenue_share"].cumsum().to_numpy(),
            "abc_class": s["abc_class"].astype(str).to_numpy(),
        }
    )


def aggregation_effect(panel: Panel, closed: np.ndarray, groups: pd.DataFrame, last_days: int = 364) -> pd.DataFrame:
    """Noise and zero share of daily series at item, dept, category and store level.

    Uses the last ``last_days`` days (open days only) and items active for the whole
    window, so launches do not inflate zeros. Reports the median across series.
    """
    cols = np.flatnonzero(~np.asarray(closed))[-last_days:]
    keep = panel.active[:, cols].all(axis=1)
    sales = panel.sales[keep][:, cols].astype(float)
    meta = groups.set_index(groups["item_id"].astype(str)).reindex(panel.items[keep])
    levels = {
        "item": sales,
        "dept": pd.DataFrame(sales).groupby(meta["dept_id"].astype(str).to_numpy()).sum().to_numpy(),
        "category": pd.DataFrame(sales).groupby(meta["cat_id"].astype(str).to_numpy()).sum().to_numpy(),
        "store": sales.sum(axis=0, keepdims=True),
    }
    rows = []
    for level, m in levels.items():
        mean = m.mean(axis=1)
        cv = np.divide(m.std(axis=1), mean, out=np.full(len(mean), np.nan), where=mean > 0)
        rows.append(
            {
                "level": level,
                "n_series": len(m),
                "median_cv": float(np.nanmedian(cv)),
                "median_zero_share": float(np.median((m == 0).mean(axis=1))),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- prices


def weekly_item_prices(long_path: Path) -> pd.DataFrame:
    """One price per (item, week) with the previous week's price (DuckDB LAG)."""
    con = _con(long_path, [])
    return con.sql(
        """
        WITH p AS (
            SELECT item_id::VARCHAR AS item_id, cat_id::VARCHAR AS cat_id, wm_yr_wk,
                   ANY_VALUE(sell_price) AS price, SUM(sales)::BIGINT AS units,
                   COUNT(*) AS n_days
            FROM sales WHERE sell_price IS NOT NULL
            GROUP BY ALL
        )
        SELECT *, LAG(price) OVER (PARTITION BY item_id ORDER BY wm_yr_wk) AS prev_price,
                  LAG(units) OVER (PARTITION BY item_id ORDER BY wm_yr_wk) AS prev_units,
                  LAG(n_days) OVER (PARTITION BY item_id ORDER BY wm_yr_wk) AS prev_n_days,
                  AVG(units) OVER (PARTITION BY item_id ORDER BY wm_yr_wk
                                   ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING) AS base4_units,
                  COUNT(units) OVER (PARTITION BY item_id ORDER BY wm_yr_wk
                                     ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING) AS base4_weeks
        FROM p ORDER BY item_id, wm_yr_wk
        """
    ).df()


def price_change_summary(prices: pd.DataFrame, tol: float = 0.005) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Price changes between consecutive weeks (|Δ| > ``tol`` USD, float32 noise ignored).

    Returns (per-category summary, the change rows). A change is "temporary" when the
    price returns to within ``tol`` of the pre-change price within 4 weeks.
    """
    p = prices.dropna(subset=["prev_price"]).copy()
    p["changed"] = (p["price"] - p["prev_price"]).abs() > tol
    p["pct_change"] = p["price"] / p["prev_price"] - 1
    changes = p[p["changed"]].copy()

    # temporary: price within tol of the pre-change level again within the next 4 weeks
    by_item = {i: g.set_index("wm_yr_wk")["price"] for i, g in prices.groupby("item_id")}
    temp = []
    for item, wk, prev in changes[["item_id", "wm_yr_wk", "prev_price"]].itertuples(index=False):
        s = by_item[item]
        after = s[(s.index > wk)].iloc[:4]
        temp.append(bool(((after - prev).abs() <= tol).any()))
    changes["temporary"] = temp

    weeks_per_item = p.groupby("item_id").size()
    n_changes = changes.groupby("item_id").size().reindex(weeks_per_item.index, fill_value=0)
    per_item = pd.DataFrame(
        {
            "cat_id": p.groupby("item_id")["cat_id"].first(),
            "changes_per_year": n_changes / weeks_per_item * 52,
            "any_change": n_changes > 0,
        }
    )
    summary = per_item.groupby("cat_id").agg(
        items=("any_change", "size"),
        share_items_with_change=("any_change", "mean"),
        median_changes_per_year=("changes_per_year", "median"),
    )
    mag = changes.groupby("cat_id").agg(
        n_changes=("pct_change", "size"),
        median_abs_pct_change=("pct_change", lambda x: x.abs().median()),
        share_decreases=("pct_change", lambda x: (x < 0).mean()),
        share_temporary=("temporary", "mean"),
    )
    return summary.join(mag), changes


def price_response(prices: pd.DataFrame, closed_weeks: set[int], tol: float = 0.005) -> pd.DataFrame:
    """Sales response around week-over-week price changes (correlational, no causal claim).

    Response = log(1 + units) - log(1 + mean units of the 4 previous weeks). A single
    previous week is a poor baseline: price changes often follow a zero-sales week
    (item back on shelf), so week-over-week growth is inflated by regression to the
    mean. Requires a positive 4-week baseline, full weeks, and no closure week.
    ``excess_vs_unchanged`` subtracts the category's no-change mean, removing the
    shared bias of comparing against a mean.
    """
    p = prices.dropna(subset=["prev_price"])
    p = p[(p["n_days"] == 7) & (p["base4_weeks"] == 4) & (p["base4_units"] > 0) & ~p["wm_yr_wk"].isin(closed_weeks)]
    ratio = p["price"] / p["prev_price"]
    unchanged = (p["price"] - p["prev_price"]).abs() <= tol
    p = p.assign(
        response=np.log1p(p["units"]) - np.log1p(p["base4_units"]),
        bucket=pd.Categorical(
            np.select(
                [unchanged, ratio < 0.9, ratio < 1, ratio <= 1.1],
                ["unchanged", "cut > 10%", "cut ≤ 10%", "rise ≤ 10%"],
                default="rise > 10%",
            ),
            categories=PRICE_BUCKETS,
            ordered=True,
        ),
    )
    out = (
        p.groupby(["cat_id", "bucket"], observed=True)["response"]
        .agg(n="size", mean_response="mean", median_response="median")
        .reset_index()
    )
    base = out[out["bucket"] == "unchanged"].set_index("cat_id")["mean_response"]
    out["excess_vs_unchanged"] = out["mean_response"] - out["cat_id"].map(base)
    return out


# --------------------------------------------------------------------------- anomalies


def extreme_spikes(panel: Panel, closed: np.ndarray, groups: pd.DataFrame, ratio: float = 10.0, min_units: int = 20):
    """Days with sales >= ``ratio`` x the item's mean active daily sales and >= ``min_units``."""
    open_active = panel.active & ~np.asarray(closed)[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(open_active, panel.sales, 0).sum(axis=1) / open_active.sum(axis=1)
    hit = (panel.sales >= ratio * mean[:, None]) & (panel.sales >= min_units)
    rows, cols = np.nonzero(hit)
    cat = groups.set_index(groups["item_id"].astype(str))["cat_id"].astype(str).reindex(panel.items).to_numpy()
    return pd.DataFrame(
        {
            "item_id": panel.items.to_numpy()[rows],
            "cat_id": cat[rows],
            "date": panel.dates[cols],
            "sales": panel.sales[rows, cols],
            "item_mean": mean[rows],
            "ratio": panel.sales[rows, cols] / mean[rows],
        }
    ).sort_values("ratio", ascending=False, ignore_index=True)
