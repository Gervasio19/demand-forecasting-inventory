"""Simulated policies and budgets as points; costs can be re-calculated, service levels cannot (D218, D223)."""

import numpy as np
import pandas as pd
import streamlit as st
import ui
from ui import num, pct, t, usd

ctx = ui.header("page.tradeoffs", "tradeoffs.lead")
if ctx.costs_changed:
    st.info(t("common.costs_changed"), icon=":material/calculate:")
costs = {0.0: ctx.costs(0.0), 0.5: ctx.costs(0.5)}
own = ctx.costs()

at = {s: c.set_index(["family", "planner", "budget", "policy"])["total"] for s, c in costs.items()}
gap = {s: a["policy", "aware", "none", "NV"] - a["policy", "aware", "none", "U95"] for s, a in at.items()}
word = lambda x: t("tradeoffs.cheaper" if x < 0 else "tradeoffs.dearer", amount=usd(abs(x)))  # noqa: E731
text = t("tradeoffs.nv_u95", at0=word(gap[0.0]), at50=word(gap[0.5]))
if gap[0.0] * gap[0.5] < 0:
    st.warning(text + " " + t("tradeoffs.reverses"), icon=":material/swap_horiz:")
else:
    st.info(text + " " + t("tradeoffs.no_reversal"), icon=":material/info:")

VIEWS = ["budget", "policy", "on_time"]
view = st.segmented_control(t("tradeoffs.view"), VIEWS, default="budget", required=True, format_func=ui.names("tradeoffs.view_", VIEWS))
st.markdown(t(f"tradeoffs.text_{view}"))
methods = {"budget": ["UNI", "PROP", "CYC", "ABC", "CYC-MIN"], "policy": ["U95", "NV", "RSS", "RSS+WO50"], "on_time": ["U95", "NV", "RSS", "WO50"]}[view]
chosen = st.multiselect(t("tradeoffs.methods"), methods, default=methods[:3], max_selections=3, format_func=ui.names("policy.", methods), key=f"methods_{view}", help=t("tradeoffs.methods_help"))
aware = True
if view == "policy":
    aware = st.toggle(t("tradeoffs.aware"), value=True, help=t("tradeoffs.aware_help"))


def pick(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame[frame["family"] == view]
    return f[f["planner"] == ("aware" if aware else "unaware")] if view == "policy" else f


def label(budget: str) -> str:
    return t("tradeoffs.no_limit") if budget == "none" else f"{budget}%"


order = {m: i for i, m in enumerate(methods)}
symbols = ["circle", "square", "diamond", "x", "diamond-open"]  # with the colour, one look per method, whatever is chosen
colours = [0, 1, 2, 3, 2]


def points(frame: pd.DataFrame, column: str, title: str, tick: str, key: str, limits=None) -> None:
    st.markdown(f"**{title}**")
    fig = ui.figure(340)
    fig.update_layout(margin_r=45)  # room for the last label
    for m in chosen:
        g = frame[frame["policy"] == m]
        text = [label(b) for b in g["budget"]] if view == "budget" else [m] * len(g)
        slot = chosen.index(m)
        fig.add_scatter(x=g["stock_on_hand"], y=g[column], mode="markers+text", text=text if slot == 0 or view != "budget" else None, textposition="bottom center" if column == "total" else "top center", name=m, cliponaxis=False,
                        marker={"size": 13 - 2 * slot, "symbol": symbols[order[m]], "color": ui.SERIES[colours[order[m]]], "line": {"width": 1, "color": ui.INK}},
                        customdata=text, hovertemplate=f"{m} · %{{customdata}}<br>%{{x:$,.0f}} · %{{y:{tick}}}<extra></extra>")  # fmt: skip
    fig.update_xaxes(title=t("tradeoffs.axis_stock"), tickprefix="$", tickformat=",.0f")
    fig.update_yaxes(tickformat=tick, range=limits)
    ui.show(fig, key)


if chosen:
    shown = {s: pick(c) for s, c in costs.items()}
    shown = {s: c[c["policy"].isin(chosen)] for s, c in shown.items()}
    top = max(c["total"].max() for c in shown.values()) * 1.12
    cols = st.columns(3)
    for col, (s, c) in zip(cols, shown.items()):
        with col:
            points(c, "total", t("tradeoffs.cost_at", share=pct(s)), "$,.0f", f"cost{s}", [0, top])
    with cols[2]:
        low = shown[0.0]["fill_rate"].min()
        points(shown[0.0], "fill_rate", t("tradeoffs.fill"), ".1%", "fill", [low - (1 - low) * 0.15, 1 + (1 - low) * 0.15])
    st.caption(t("tradeoffs.points_note"))

a, b, o = pick(costs[0.0]), pick(costs[0.5]), pick(own)
rank = a["policy"].map(order) * 1000 - a["budget"].replace({"none": "100"}).astype(int)
money = lambda x: "–" if not np.isfinite(x) else "$" + num(x)  # noqa: E731
table = pd.DataFrame({
    t("tradeoffs.c_method"): a["policy"].map(lambda m: t(f"policy.{m}")), t("tradeoffs.c_budget"): a["budget"].map(label), t("tradeoffs.c_stock"): a["stock_on_hand"].map(money),
    t("tradeoffs.c_transit"): a["stock_in_transit"].map(money), t("tradeoffs.c_fill"): a["fill_rate"].map(lambda x: pct(x, 1)), t("tradeoffs.c_csl"): a["csl"].map(lambda x: pct(x, 1)),
    t("tradeoffs.cost_at", share="0%"): a["total"].map(money), t("tradeoffs.cost_at", share="50%"): b["total"].map(money),
})  # fmt: skip
if any(ctx.inputs.write_off.values()):
    table[t("tradeoffs.c_own")] = o["total"].map(money)
st.dataframe(table.loc[rank.sort_values().index], hide_index=True, width="stretch", column_config={t("tradeoffs.c_budget"): st.column_config.TextColumn(width=110)})
st.caption(t("tradeoffs.period", days=num(ctx.app.manifest["kpi_days"]), seeds=num(ctx.app.manifest["n_seeds"])))

if view != "on_time":
    st.subheader(t("tradeoffs.differences"))
    d = ctx.table("comparisons")
    d = d[(d["family"] == view) & (d["planner"] == ("aware" if aware else "unaware"))]
    st.caption(t("tradeoffs.differences_note"))
    st.dataframe(pd.DataFrame({
        t("tradeoffs.c_compare"): [f"{r.policy_a} − {r.policy_b}" for r in d.itertuples()], t("tradeoffs.c_budget"): d["budget"].map(label), t("tradeoffs.c_write_off"): d["write_off_share"].map(pct),
        t("tradeoffs.c_difference"): d["difference"].map(lambda x: ("−" if x < 0 else "+") + "$" + num(abs(x))),
        t("tradeoffs.c_interval"): [f"{num(lo)} … {num(hi)}" for lo, hi in zip(d["ci_low"], d["ci_high"])], t("tradeoffs.c_relative"): d["relative"].map(lambda x: pct(x, 1)),
    }), hide_index=True, width="stretch")  # fmt: skip
with st.expander(t("overview.why_uni")):
    a1 = next(c for c in ui.STUDY["criteria"] if c["id"] == "A1")
    saving = ui.STUDY["differences"]["cyc_uni_60"]["relative"]
    st.markdown(t("overview.why_uni_text", passed=num(a1["passed_checks"]), checks=num(a1["checks"]), useful=num(ui.STUDY["a1_worth_it_in_practice"]), saving=pct(-saving, 1)))
