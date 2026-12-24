"""Entry point: ``streamlit run app/streamlit_app.py`` from the repository root (D217)."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui  # noqa: E402

PAGES = {"orders": ":material/shopping_cart:", "overview": ":material/info:", "history": ":material/show_chart:", "forecast": ":material/query_stats:",
         "tradeoffs": ":material/balance:", "assumptions": ":material/rule:"}  # fmt: skip

st.set_page_config(page_title="Weekly order planner", page_icon=":material/inventory_2:", layout="wide")
st.html("<style>[data-testid=stMainBlockContainer] {padding: 3.5rem 2.5rem 3rem}</style>")  # room for the order table
ui.language_control()
pages = [st.Page(f"views/{name}.py", title=ui.t(f"page.{name}"), icon=icon, url_path=name, default=name == "orders") for name, icon in PAGES.items()]
page = st.navigation(pages)

ready, problems = ui.available_modes()
if not ready:
    st.error(ui.t("common.no_data"))
    st.code("python -m dfio build-app-data\npython -m dfio build-demo", language="bash")
    for mode, problem in problems.items():
        st.caption(f"{ui.t(f'side.mode_{mode}')}: {problem}")
    st.stop()
if ui.FULL in problems and (ui.folder(ui.FULL) / "manifest.json").exists():
    remote = problems[ui.FULL] == ui.t("common.full_remote")
    st.warning(problems[ui.FULL] if remote else ui.t("common.full_broken", problem=problems[ui.FULL]))
st.session_state["context"] = ui.controls(ready)
page.run()
