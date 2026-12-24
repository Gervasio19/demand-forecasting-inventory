"""This week's orders: what to order, why, and what the budget removed (D221, D234, D235)."""

import numpy as np
import pandas as pd
import streamlit as st
import ui
from ui import num, pct, t, usd

from dfio.app.core import CHECKS, LABELS, REASONS

ctx = ui.header("page.orders", "orders.lead")
plan = ctx.plan()
lines = plan.lines
ordered = lines["quantity"] > 0
limited = np.isfinite(ctx.budget)

if ctx.costs_changed:
    st.info(t("common.costs_changed"), icon=":material/calculate:")
if any(ctx.inputs.write_off.values()):
    st.info(t("orders.write_off_note"), icon=":material/calculate:")
if plan.allocation.over:
    st.error(t("orders.over", held=usd(plan.held), budget=usd(ctx.budget)), icon=":material/block:")

st.subheader(t("orders.headline", day=ui.day(ctx.review), lines=num(ordered.sum()), value=usd(lines["value"].sum())))
cols = st.columns(4)
cols[0].metric(t("orders.m_lines"), num(ordered.sum()), help=t("orders.m_lines_help", n=num(len(lines))))
cols[1].metric(t("orders.m_value"), usd(lines["value"].sum()), help=t("orders.m_value_help"))
cols[2].metric(t("orders.m_budget"), usd(plan.allocation.used), t("orders.m_budget_of", budget=usd(ctx.budget)) if limited else t("orders.m_budget_none"),
               delta_color="off", delta_arrow="off", help=t("orders.m_budget_help"))  # fmt: skip
cols[3].metric(t("orders.m_review"), num(lines["review"].sum()), help=t("orders.m_review_help"))

flagged = lines[lines["review"]]
if len(flagged):
    st.caption(t("orders.flags") + " " + " · ".join(f"{t(f'orders.flag_{k}')}: {num(flagged[k].sum())}" for k in CHECKS if flagged[k].any()))
if not limited:
    c = {s: ctx.costs(s).set_index(["family", "planner", "budget", "policy"])["total"] for s in (0.0, 0.5)}
    gap = {s: x["policy", "aware", "none", "NV"] - x["policy", "aware", "none", "U95"] for s, x in c.items()}
    if gap[0.0] < 0 < gap[0.5]:
        st.caption(":material/warning: " + t("orders.reversal", saving=usd(-gap[0.0]), extra=usd(gap[0.5])))

cut = lines[lines["cut"] > 0]
binds = len(cut) > 0
if binds:
    total = cut["lost_cost"].sum()
    full_value = lines["value"].sum() + cut["cut_value"].sum()
    with st.container(border=True, key="budget_summary"):
        c = st.columns(3)
        c[0].markdown(t("orders.cut_value", value=usd(cut["cut_value"].sum()), share=pct(cut["cut_value"].sum() / full_value), wanted=usd(full_value)), help=t("orders.cut_value_help"))
        c[1].markdown(t("orders.cut_lines", n=num(len(cut)), wanted=num((lines["wanted"] > 0).sum()), zero=num((cut["quantity"] == 0).sum())))
        c[2].markdown(t("orders.cut_cost", value=usd(total)), help=t("orders.cut_cost_help"))


def why(r) -> str:
    return t(f"reason.{r.reason}", need=num(r.wanted), got=num(r.quantity), target=num(r.target_no_budget), extra=num(r.on_hand + r.on_order - r.target_no_budget))


def check(r) -> str:
    return ", ".join(t(f"check.{x}", before=num(r.target_last_week)) for x in CHECKS if getattr(r, x))


table = lines.assign(why=[why(r) for r in lines.itertuples()], check=[check(r) for r in lines.itertuples()], level=lines["on_hand"] + lines["on_order"] + lines["quantity"])
f = st.columns([2, 2, 3, 2], vertical_alignment="bottom")
cats = f[0].multiselect(t("common.category"), ctx.categories, placeholder=t("common.all"))
depts = sorted(table.loc[table["cat_id"].isin(cats) if cats else slice(None), "dept_id"].unique())
chosen = f[1].multiselect(t("common.department"), depts, placeholder=t("common.all"))
reasons = f[2].multiselect(t("orders.reason"), [r for r in REASONS if (table["reason"] == r).any()], format_func=ui.names("reason_short.", REASONS), placeholder=t("common.all"))
search = f[3].text_input(t("orders.search"), placeholder="DEMO_01" if ctx.app.synthetic else "HOBBIES_1")
g = st.columns([3, 3, 2], vertical_alignment="center")
only_review = g[0].toggle(t("orders.only_review"), help=t("orders.m_review_help"))
only_action = g[1].toggle(t("orders.only_action"), value=True, disabled=only_review, help=t("orders.only_action_help"))

keep = pd.Series(True, index=table.index)
for column, values in (("cat_id", cats), ("dept_id", chosen), ("reason", reasons)):
    if values:
        keep &= table[column].isin(values)
if search:
    keep &= table["item_id"].str.contains(search.strip(), case=False, regex=False)
if only_review:
    keep &= table["review"]
elif only_action and not reasons:
    keep &= ordered | table["review"] | (table["cut"] > 0)
view = table[keep].sort_values(["review", "value", "item_id"], ascending=[False, False, True]).reset_index(drop=True)

order = ["item_id", "check", "quantity", "value", "why", "on_hand", "on_order", "target_no_budget", *(["level"] if binds else []), "typical_14d", "high_14d"]
export = view[["item_id", "cat_id", "dept_id", "quantity", "value", "on_hand", "on_order", "target_no_budget", "level", "typical_14d", "high_14d", "reason", "why", *LABELS, "review", "check"]]
export = export.assign(value=export["value"].round(2)).rename(columns={"target_no_budget": "target_before_budget", "level": "level_after_ordering", "value": "value_usd_hypothetical", "review": "needs_review", "check": "review_reason"})
g[2].download_button(t("orders.download"), export.to_csv(index=False).encode("utf-8-sig"), f"orders_{'DEMO_' if ctx.app.synthetic else ''}{ctx.review}.csv", "text/csv",
                     icon=":material/download:", width="stretch", on_click="ignore")  # fmt: skip

C = st.column_config
units = {"format": "localized"}
wide = {"en": (206, 134, 139, 130), "vi": (196, 144, 162, 108)}[ui.lang()]  # reasons and headers fit; the columns up to the level fill 1440 px
event = st.dataframe(
    view, column_order=order, hide_index=True, height=460, width="stretch", key=f"table_{ctx.mode}", on_select="rerun", selection_mode="single-row",
    column_config={
        "item_id": C.TextColumn(t("common.item"), pinned=True, width=135),
        "check": C.TextColumn(t("orders.c_review"), width=wide[0], help=t("orders.m_review_help")),
        "quantity": C.NumberColumn(t("orders.c_quantity"), width=56, **units), "value": C.NumberColumn(t("orders.c_value"), format="dollar", width=74, help=t("orders.m_value_help")),
        "why": C.TextColumn(t("orders.c_why"), width=wide[1], help=t("orders.c_why_help")),
        "on_hand": C.NumberColumn(t("orders.c_on_hand"), width=68, **units), "on_order": C.NumberColumn(t("orders.c_on_order"), width=70, help=t("orders.c_on_order_help"), **units),
        "target_no_budget": C.NumberColumn(t("orders.c_target"), width=wide[2], help=t("orders.c_target_help"), **units), "level": C.NumberColumn(t("orders.c_level"), width=wide[3], help=t("orders.c_level_help"), **units),
        "typical_14d": C.NumberColumn(t("orders.c_typical"), width=115, help=t("orders.c_typical_help"), **units), "high_14d": C.NumberColumn(t("orders.c_high"), width=95, help=t("orders.c_high_help"), **units),
    },
)  # fmt: skip
st.caption(t("orders.shown", n=num(len(view)), all=num(len(table))))

rows = event.selection.rows
if rows and rows[0] < len(view):
    r = view.loc[rows[0]]
    st.session_state[f"item_{ctx.mode}"] = r["item_id"]
    st.session_state.pop(f"forecast_item_{ctx.mode}", None)
    st.session_state.pop(f"history_item_{ctx.mode}", None)
    left, right = st.columns([2, 3])
    with left:
        st.subheader(r["item_id"])
        if labels := [t(f"label.{x}") for x in LABELS if r[x]]:
            st.caption(t("orders.labels", labels=", ".join(labels)))
        st.markdown(t("orders.math", target=num(r["target_no_budget"]), on_hand=num(r["on_hand"]), on_order=num(r["on_order"]), need=num(r["wanted"])))
        if r["reason"] != "NEW_ITEM" and r["quantity"] < r["wanted"]:
            st.markdown(t("orders.math_budget", got=num(r["quantity"]), level=num(r["level"])))
        tau = ctx.inputs.best_tau(r["cat_id"])
        st.markdown(t("orders.level", often=ui.out_of(tau)))
        if limited and not plan.allocation.over and plan.tau[r["cat_id"]] < tau:
            st.markdown(t("orders.level_budget", often=ui.out_of(max(plan.tau[r["cat_id"]], 0))))
        st.markdown(t("orders.demand", typical=num(r["typical_14d"]), often=ui.out_of(0.9), high=num(r["high_14d"])))
        st.page_link("views/forecast.py", label=t("orders.to_forecast"), icon=":material/query_stats:")
    with right:
        i = ctx.items.index[ctx.items["item_id"] == r["item_id"]][0]
        end = ctx.app.dates.get_loc(pd.Timestamp(ctx.review)) + 1
        weekly = np.asarray(ctx.app.sales()[i, end - 26 * 7 : end]).reshape(-1, 7).sum(axis=1)
        fig = ui.figure(260, showlegend=False)
        fig.add_bar(x=ctx.app.dates[end - 26 * 7 + 6 : end : 7], y=weekly, marker_color=ui.SERIES[0], marker_cornerradius=3, hovertemplate="%{x|%d/%m/%Y}: %{y}<extra></extra>")
        fig.update_layout(title={"text": t("orders.mini"), "font": {"size": 14}})
        ui.month_axis(fig)
        ui.show(fig, "mini")
else:
    st.caption(t("orders.select_hint"))
if binds:
    worst = cut.sort_values(["lost_cost", "item_id"], ascending=[False, True]).head(10)
    with st.expander(t("orders.cut_top", n=num(len(worst)), share=pct(worst["lost_cost"].sum() / total if total else 0))):
        st.dataframe(
            worst[["item_id", "wanted", "quantity", "cut_value", "lost_units", "lost_cost"]], hide_index=True, width="stretch", height="content",
            column_config={
                "item_id": C.TextColumn(t("common.item")), "wanted": C.NumberColumn(t("orders.wanted"), format="localized"), "quantity": C.NumberColumn(t("orders.c_quantity"), format="localized"),
                "cut_value": C.NumberColumn(t("orders.cut_c_value"), format="dollar"), "lost_units": C.NumberColumn(t("orders.cut_c_units"), format="%.1f"),
                "lost_cost": C.NumberColumn(t("orders.cut_c_cost"), format="dollar"),
            },
        )  # fmt: skip
        st.caption(t("orders.cut_note"))
if limited and not plan.allocation.over:
    with st.expander(t("orders.split_title")):
        st.markdown(t("orders.split_text", price=num(100 * plan.price, 1)))
        by = lines.groupby("cat_id").agg(quantity=("quantity", "sum"), value=("value", "sum"), wanted=("wanted", "sum")).reset_index()
        st.dataframe(pd.DataFrame({t("common.category"): by["cat_id"], t("orders.c_quantity"): by["quantity"].map(num), t("orders.wanted"): by["wanted"].map(num),
                                   t("orders.c_value"): by["value"].map(lambda x: "$" + num(x)), t("orders.split_tau"): by["cat_id"].map(lambda c: pct(plan.tau[c], 1))}), hide_index=True)  # fmt: skip
