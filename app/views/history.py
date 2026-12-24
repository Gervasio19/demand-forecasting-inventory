"""Observed sales up to the review day; dormant periods and closed days are marked."""

import numpy as np
import pandas as pd
import streamlit as st
import ui
from ui import num, pct, t

LEVELS = ["item", "department", "category", "store"]
ctx = ui.header("page.history", "history.lead")
items, sales, dormant = ctx.items, ctx.app.sales(), ctx.dormant()
end = ctx.app.dates.get_loc(pd.Timestamp(ctx.review)) + 1  # nothing after the review day is shown

c = st.columns([2, 3, 2, 2], vertical_alignment="bottom")
level = c[0].selectbox(t("history.level"), LEVELS, format_func=ui.names("common.", LEVELS))
with c[1]:
    if level == "item":
        rows = np.array([ui.pick_item(ctx, f"history_item_{ctx.mode}")])
        name = items["item_id"][rows[0]]
    elif level == "store":
        rows, name = np.arange(len(items)), t("common.store")
    else:
        column = {"department": "dept_id", "category": "cat_id"}[level]
        name = st.selectbox(t(f"common.{level}"), sorted(items[column].unique()), key=f"history_{level}_{ctx.mode}")
        rows = np.flatnonzero(items[column] == name)
grain = c[2].segmented_control(t("history.grain"), ["week", "day"], default="week", required=True, format_func=ui.names("history.", ["week", "day"]))
spans = {"half": 26, "year": 52, "two": 104, "all": end // 7}
span = c[3].selectbox(t("history.span"), [k for k, w in spans.items() if k == "all" or 7 * w <= end], index=1, format_func=ui.names("history.span_", spans))

length = 7 if grain == "week" else 1
start = end - 7 * spans[span]
dates = ctx.app.dates[start:end]
total = np.asarray(sales[rows, start:end]).sum(axis=0) if level != "item" else np.asarray(sales[rows[0], start:end])
y = total.reshape(-1, length).sum(axis=1)
x = dates[length - 1 :: length]

m = st.columns(3)
m[0].metric(t("history.average"), num(total.mean() * 7, 1))
m[1].metric(t("history.zero_days"), pct((total == 0).mean()))
asleep = dormant[rows, start:end]
m[2].metric(t("history.dormant_days") if level == "item" else t("history.dormant_items"), num(asleep.sum()) if level == "item" else num(dormant[rows, end - 1].sum()), help=t("history.dormant_help"))

fig = ui.figure(420, showlegend=False, hovermode="x unified")
if level == "item":
    edges = np.flatnonzero(np.diff(np.concatenate([[0], asleep[0].astype(int), [0]])))
    for a, b in edges.reshape(-1, 2):
        fig.add_vrect(x0=dates[a], x1=dates[b - 1] + pd.Timedelta(days=1), fillcolor="#9c9c9c", opacity=0.25, line_width=0, annotation_text=t("label.DORMANT"), annotation_position="top left")
for d in pd.DatetimeIndex(ctx.app.manifest["closed_days"]):
    if dates[0] <= d <= dates[-1]:
        fig.add_vline(x=d, line_dash="dot", line_color="#9c9c9c", line_width=1)
fig.add_scatter(x=x, y=y, mode="lines", line={"color": ui.SERIES[0], "width": 2}, name=name, hovertemplate="%{y:,}<extra></extra>")
fig.update_yaxes(title=t("history.axis_week" if grain == "week" else "history.axis_day"), rangemode="tozero")
st.subheader(name)
ui.month_axis(fig)
ui.show(fig, "history")
st.caption(t("history.note", day=ui.day(ctx.review)))
with st.expander(t("common.table")):
    st.dataframe(pd.DataFrame({t("history.period_end"): x.date, t("history.units"): y})[::-1], hide_index=True)
