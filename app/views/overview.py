"""What the system does and what the study found, passes and fails alike (D230)."""

import pandas as pd
import streamlit as st
import ui
from ui import num, pct, t, usd

ctx = ui.header("page.overview", "overview.lead", "overview.demo_banner")
steps = st.columns(4)
for i, col in enumerate(steps, 1):
    with col.container(border=True, height="stretch"):
        st.markdown(f"**{i}. {t(f'overview.step{i}_title')}**")
        st.markdown(t(f"overview.step{i}"))

st.header(t("overview.findings"))
st.info(t("overview.source_demo" if ctx.app.synthetic else "overview.source"), icon=":material/menu_book:")
main = ui.STUDY["stock_saving"]
with st.container(border=True, key="main_result"):
    st.subheader(t("overview.main_title", saving=pct(main["saving"], 1)))
    st.markdown(t("overview.main_text", saving=pct(main["saving"], 1), low=num(100 * main["ci_low"], 1), high=pct(main["ci_high"], 1), fill=pct(main["fill_rate"], 1), no_price=pct(main["saving_without_future_prices"], 1)))
    st.caption(t("overview.main_note"))
d = ui.STUDY["differences"]
principle, optimiser = d["prop_uni_60"], d["cyc_uni_60"]
st.markdown(t("overview.principle", saving=pct(1 - principle["cost_b"] / principle["cost_a"], 1), optimiser=pct(-optimiser["relative"], 1)))
aware = d["nv_u95_aware_0"], d["nv_u95_aware_50"]
st.markdown(t("overview.reversal", saving=usd(-aware[0]["difference"]), extra=usd(aware[1]["difference"])))

st.subheader(t("overview.criteria"))
st.markdown(t("overview.criteria_text"))
rows = [
    {t("overview.c_result"): ("✅ " + t("common.pass")) if c["passed"] else ("❌ " + t("common.fail")), t("overview.c_checks"): f"{c['passed_checks']}/{c['checks']}", "ID": c["id"],
     t("overview.c_question"): t(f"criterion.{c['id']}"), t("overview.c_phase"): c["phase"]}
    for c in ui.STUDY["criteria"]
]  # fmt: skip
st.table(pd.DataFrame(rows).set_index("ID"))
fails = [c for c in ui.STUDY["criteria"] if not c["passed"]]
for c in fails:
    st.markdown(f"**{c['id']}:** " + t(f"criterion_fail.{c['id']}"))

st.subheader(t("overview.why_uni"))
a1 = next(c for c in ui.STUDY["criteria"] if c["id"] == "A1")
st.markdown(t("overview.why_uni_text", passed=num(a1["passed_checks"]), checks=num(a1["checks"]), useful=num(ui.STUDY["a1_worth_it_in_practice"]), saving=pct(-optimiser["relative"], 1)))
