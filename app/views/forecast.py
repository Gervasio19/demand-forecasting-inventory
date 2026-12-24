"""Quantiles of total demand per window, model comparison and calibration (D226)."""

import numpy as np
import pandas as pd
import streamlit as st
import ui
from ui import num, pct, t

from dfio.app.core import distribution
from dfio.inventory.window_dist import dist_quantile

LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)
WINDOWS = (7, 10, 14, 17, 21)

ctx = ui.header("page.forecast", "forecast.lead")
c = st.columns([3, 2], vertical_alignment="bottom")
with c[0]:
    i = ui.pick_item(ctx, f"forecast_item_{ctx.mode}")
reveal = c[1].toggle(t("forecast.reveal"), help=t("forecast.reveal_help"))
row = ctx.week().iloc[[i]]
st.subheader(t("forecast.title", item=row["item_id"].iloc[0], day=ui.day(ctx.review)))

if not row["entered"].iloc[0]:
    st.info(t("forecast.not_entered"))
else:
    q = np.array([[int(dist_quantile(distribution(row, w), a)[0]) for w in WINDOWS] for a in LEVELS])
    st.markdown(t("forecast.sentence", often=ui.out_of(0.9), high=num(q[2, 2]), typical=num(q[0, 2])))
    end = ctx.app.dates.get_loc(pd.Timestamp(ctx.review)) + 1
    actual = [int(np.asarray(ctx.app.sales()[i, end : end + w]).sum()) if end + w <= len(ctx.app.dates) else None for w in WINDOWS] if reveal else None

    fig = ui.figure(420, hovermode="x")
    for k, w in enumerate(WINDOWS):
        fig.add_scatter(x=[w, w], y=[q[:, k].min(), q[:, k].max()], mode="lines", line={"color": "#9c9c9c", "width": 1}, showlegend=False, hoverinfo="skip")
    for level, color, values in zip(LEVELS, ui.RAMP, q):
        fig.add_scatter(x=WINDOWS, y=values, mode="markers", marker={"size": 12, "color": color, "line": {"width": 1, "color": ui.INK}}, name=ui.out_of(level), hovertemplate="%{y:,}")
    if actual:
        known = [(w, a) for w, a in zip(WINDOWS, actual) if a is not None]
        fig.add_scatter(x=[w for w, _ in known], y=[a for _, a in known], mode="markers", name=t("forecast.actual"), hovertemplate="%{y:,}",
                        marker={"size": 15, "symbol": "diamond-open", "color": ui.SERIES[1], "line": {"width": 3}})  # fmt: skip
    fig.update_xaxes(title=t("forecast.axis_x"), tickvals=WINDOWS, range=[5, 23])
    fig.update_yaxes(title=t("forecast.axis_y"), rangemode="tozero")
    ui.show(fig, "fan")
    st.caption(t("forecast.fan_note"))
    if actual and None in actual:
        st.caption(t("forecast.not_observed", windows=", ".join(str(w) for w, a in zip(WINDOWS, actual) if a is None), day=ui.day(ctx.app.dates[-1])))
    crossings = [f"{ui.out_of(LEVELS[a])}: {WINDOWS[k]} → {WINDOWS[k + 1]}" for a in range(len(LEVELS)) for k in range(len(WINDOWS) - 1) if q[a, k + 1] < q[a, k]]
    if crossings:
        st.warning(t("forecast.crossing", where="; ".join(crossings)), icon=":material/swap_vert:")
    with st.expander(t("common.table")):
        table = pd.DataFrame(q, index=[ui.out_of(a) for a in LEVELS], columns=[t("forecast.days", n=w) for w in WINDOWS])
        if actual:
            table.loc[t("forecast.actual")] = [np.nan if a is None else a for a in actual]
        st.dataframe(table)

st.header(t("forecast.quality"))
st.caption(t("forecast.quality_demo" if ctx.app.synthetic else "forecast.quality_full"))
left, right = st.columns(2)
window = left.segmented_control(t("forecast.window"), ["7d", "14d"], default="14d", required=True, format_func={w: t("forecast.days", n=w[:-1]) for w in ("7d", "14d")}.get)
group = right.selectbox(t("common.category"), ["all", *ctx.categories], format_func={"all": t("common.all"), **{x: x for x in ctx.categories}}.get)
with left:
    st.subheader(t("forecast.models"))
    m = ctx.table("models")
    m = m[(m["window"] == window) & (m["metric"] == "wql_mean")].sort_values("value", ascending=False)
    fig = ui.figure(330, showlegend=False)
    fig.add_bar(y=[t(f"model.{x}") for x in m["model"]], x=m["value"], orientation="h", marker_cornerradius=4, text=[num(v, 3) for v in m["value"]], textposition="outside", cliponaxis=False,
                marker_color=[ui.SERIES[0] if x == "lgbm" else "#9c9c9c" for x in m["model"]], hovertemplate="%{y}: %{x:.3f}<extra></extra>")  # fmt: skip
    fig.update_xaxes(title=t("forecast.wql"), range=[0, m["value"].max() * 1.18])
    ui.show(fig, "models")
    st.caption(t("forecast.models_note"))
with right:
    st.subheader(t("forecast.calibration"))
    k = ctx.table("calibration")
    k = k[(k["model"] == "lgbm") & (k["resolution"] == window) & (k["slice_value"] == group)].sort_values("level")
    fig = ui.figure(330)
    names = [pct(x) for x in k["level"]]
    fig.add_bar(x=names, y=k["cov_upper"] - k["cov_lower"], base=k["cov_lower"], width=0.35, marker_color=ui.SERIES[0], name=t("forecast.observed"),
                customdata=np.stack([k["cov_lower"], k["cov_upper"]], axis=1), hovertemplate="%{customdata[0]:.1%} – %{customdata[1]:.1%}<extra></extra>")  # fmt: skip
    fig.add_scatter(x=names, y=k["level"], mode="markers", marker={"symbol": "line-ew-open", "size": 34, "color": ui.SERIES[1], "line": {"width": 3}}, name=t("forecast.nominal"), hovertemplate="%{y:.0%}<extra></extra>")
    fig.update_yaxes(tickformat=".0%", range=[min(0.35, k["cov_lower"].min() - 0.03), 1.01])
    fig.update_xaxes(title=t("forecast.level"), type="category")
    ui.show(fig, "calibration")
    st.caption(t("forecast.calibration_note"))
