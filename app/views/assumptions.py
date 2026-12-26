"""Every assumption, limit and definition behind the numbers."""

import pandas as pd
import streamlit as st
import ui
from ui import num, pct, t

from dfio.app.core import LABELS, REASONS

ctx = ui.header("page.assumptions", "assumptions.lead")
m, base, now = ctx.app.manifest, ctx.app.base_inputs, ctx.inputs
st.subheader(t("assumptions.values"))
rows = [
    (t("side.margin"), pct(base.margin), pct(now.margin), t("side.margin_help")),
    (t("side.holding"), pct(base.holding_rate), pct(now.holding_rate), t("side.holding_help")),
    (t("side.goodwill"), pct(base.goodwill), pct(now.goodwill), t("side.goodwill_help")),
    (t("assumptions.order_line"), "$" + num(base.order_line, 2), "$" + num(now.order_line, 2), t("assumptions.order_line_help")),
    *((t("assumptions.write_off", category=c), "0%", pct(x), t("side.write_off", days=m["write_off_days"])) for c, x in now.write_off.items()),
    (t("assumptions.lead_time"), *[" / ".join(f"{d}: {pct(p)}" for d, p in zip(m["lead_days"], m["lead_probs"]))] * 2, t("assumptions.lead_time_help")),
]
st.table(pd.DataFrame(rows, columns=["[H]", t("assumptions.base"), t("assumptions.now"), t("assumptions.meaning")]).set_index("[H]"))

left, right = st.columns(2)
with left:
    st.subheader(t("assumptions.live"))
    st.markdown(t("assumptions.live_text"))
    st.subheader(t("assumptions.limits"))
    st.markdown("\n".join(f"- {t(f'assumptions.limit{i}')}" for i in range(1, 9)))
with right:
    st.subheader(t("assumptions.review"))
    st.markdown(t("assumptions.review_text"))
    st.subheader(t("assumptions.reasons"))
    st.markdown("\n".join(f"- **{t(f'reason_short.{r}')}** (`{r}`): {t(f'reason_help.{r}')}" for r in REASONS))
    st.markdown(t("assumptions.labels") + "\n\n" + "\n".join(f"- **{t(f'label.{x}')}** (`{x}`): {t(f'label_help.{x}')}" for x in LABELS))

st.subheader(t("assumptions.data"))
st.markdown(t("assumptions.holdout", last=ui.day(m["last_sales_day"]), start=ui.day(m["holdout_start"])))
st.markdown(t("assumptions.source_demo" if ctx.app.synthetic else "assumptions.source_full"))
st.markdown(t("assumptions.status", mode=t(f"side.mode_{ctx.mode}"), items=num(m["n_items"]), weeks=num(len(m["reviews"])), first=ui.day(m["reviews"][0]), last=ui.day(m["reviews"][-1]), seed=m["state_seed"]))
