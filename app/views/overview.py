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
audit, dev = ui.STUDY["audit"], ui.STUDY["stock_saving"]
better = {f"{k.lower()}{end}": f(-100 * e[col], 1) for k, e in audit["forecast_error"].items()
          for end, col, f in (("", "relative", lambda x, n: num(x, n) + "%"), ("_low", "relative_high", num), ("_high", "relative_low", lambda x, n: num(x, n) + "%"))}  # fmt: skip
with st.container(border=True, key="main_result"):
    st.subheader(t("overview.main_title", error=pct(-audit["forecast_error"]["T1"]["relative"])))
    st.markdown(t("overview.main_text", **better))
    st.caption(t("overview.main_note"))
every = {c["id"]: c for c in ui.STUDY["criteria"] + audit["tests"]}


def mark(test: str) -> str:
    """Main claims pass or fail; the secondary tests of the final check are confirmed or not."""
    yes, no = ("common.pass", "common.fail") if every[test].get("primary", True) else ("overview.confirmed", "overview.not_confirmed")
    return "✅ " + t(yes) if every[test]["passed"] else "❌ " + t(no)


st.subheader(t("overview.stock_title"))
second = audit["stock_saving"]
for col, name, test, r in zip(st.columns(2), ("ca", "tx"), ("C3", "T2"), (dev, second)):
    with col.container(border=True, height="stretch"):
        st.markdown(f"**{t(f'overview.stock_{name}')}**")
        st.markdown(f"#### {t('overview.stock_less', saving=pct(r['saving'], 1))}")
        extra = {} if name == "ca" else {"value": ui.signed(second["saving_in_value"], 1)}
        st.markdown(t(f"overview.stock_{name}_text", low=ui.signed(r["ci_low"], 1), high=ui.signed(r["ci_high"], 1), result=mark(test), **extra))
st.caption(t("overview.stock_note"))
d = ui.STUDY["differences"]
principle, optimiser = d["prop_uni_60"], d["cyc_uni_60"]
st.markdown(t("overview.principle", saving=pct(1 - principle["cost_b"] / principle["cost_a"], 1), optimiser=pct(-optimiser["relative"], 1)))
aware = d["nv_u95_aware_0"], d["nv_u95_aware_50"]
st.markdown(t("overview.reversal", saving=usd(-aware[0]["difference"]), extra=usd(aware[1]["difference"])))

st.subheader(t("overview.criteria"))
st.markdown(t("overview.criteria_text"))
tests = [c for c in audit["tests"] if c["primary"]] + ui.STUDY["criteria"] + [c for c in audit["tests"] if not c["primary"]]
place = {"CA_1 holdout": "holdout", "TX_1": "tx"}
rows = [
    {t("overview.c_result"): mark(c["id"]), t("overview.c_checks"): f"{c['passed_checks']}/{c['checks']}", "ID": c["id"], t("overview.c_question"): t(f"criterion.{c['id']}"),
     t("overview.c_data"): t(f"overview.data_{place.get(c.get('data'), 'backtest')}"), t("overview.c_phase"): c["phase"]}
    for c in tests
]  # fmt: skip
st.table(pd.DataFrame(rows).set_index("ID"))
s6 = audit["s6"]
numbers = {
    "T2": {"saving": pct(second["saving"], 1), "low": ui.signed(second["ci_low"], 1), "high": ui.signed(second["ci_high"], 1)},
    "S6": {"cheaper": pct(-s6["relative"], 1), "low": ui.signed(s6["relative_low"], 2), "high": ui.signed(s6["relative_high"], 2)},
}
for c in tests:
    if not c["passed"]:
        st.markdown(f"**{c['id']}:** " + t(f"criterion_fail.{c['id']}", **numbers.get(c["id"], {})))

st.subheader(t("overview.why_uni"))
a1 = next(c for c in ui.STUDY["criteria"] if c["id"] == "A1")
st.markdown(t("overview.why_uni_text", passed=num(a1["passed_checks"]), checks=num(a1["checks"]), useful=num(ui.STUDY["a1_worth_it_in_practice"]), saving=pct(-optimiser["relative"], 1)))
