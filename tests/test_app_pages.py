"""Every page in both modes and languages, texts, controls and messages (D217-D229)."""

import json
import re
import shutil
import string
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit", reason="pip install -r app/requirements.txt")
from streamlit.testing.v1 import AppTest  # noqa: E402

from dfio.app.store import open_store  # noqa: E402
from dfio.config import REPO_ROOT  # noqa: E402

APP = REPO_ROOT / "app"
MAIN, DEMO = str(APP / "streamlit_app.py"), APP / "demo_data"
PAGES = ["orders", "overview", "history", "forecast", "tradeoffs", "assumptions"]
TEXTS = {x: json.loads((APP / "i18n" / f"{x}.json").read_text(encoding="utf-8")) for x in ("en", "vi")}
pytestmark = pytest.mark.filterwarnings("default")  # third-party warnings of the web server are not ours


def serve_on(address: str | None) -> None:
    from streamlit import config

    config.set_option("server.address", address, "test")


@pytest.fixture
def both_modes(tmp_path, monkeypatch):
    """The demo stands in for the M5 data, so that both modes run on every machine."""
    serve_on("localhost")
    full = tmp_path / "full"
    shutil.copytree(DEMO, full)
    m = json.loads((full / "manifest.json").read_text(encoding="utf-8"))
    (full / "manifest.json").write_text(json.dumps(m | {"source": "M5"}), encoding="utf-8")
    monkeypatch.setenv("DFIO_APP_FULL_DIR", str(full))
    yield
    serve_on(None)


@pytest.fixture
def demo_only(tmp_path, monkeypatch):
    monkeypatch.setenv("DFIO_APP_FULL_DIR", str(tmp_path / "none"))


def start(page="orders", **state) -> AppTest:
    at = AppTest.from_file(MAIN, default_timeout=60)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    if page != "orders":
        at.switch_page(f"views/{page}.py").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def words(at: AppTest) -> str:
    kinds = ("title", "header", "subheader", "markdown", "caption", "info", "warning", "error", "success")
    return "\n".join(str(e.value) for k in kinds for e in getattr(at, k)) + "\n".join(f"{m.label} {m.value} {m.delta}" for m in at.metric)


@pytest.mark.parametrize("lang", ["en", "vi"])
@pytest.mark.parametrize("mode", ["full", "demo"])
@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens(both_modes, page, mode, lang):
    at = start(page, lang=lang, mode=mode)
    text = words(at)
    assert at.title[0].value == TEXTS[lang][f"page.{page}"]
    banner, other = ("overview", "common") if page == "overview" else ("common", "overview")
    assert (TEXTS[lang][f"{banner}.demo_banner"] in text) == (mode == "demo") and TEXTS[lang][f"{other}.demo_banner"] not in text
    assert not re.search(r"\{\w+\}|\bnan\b|\binf\b", text), text


def test_texts_have_the_same_keys_and_placeholders():
    en, vi = TEXTS["en"], TEXTS["vi"]
    fields = lambda s: sorted(f for _, f, _, _ in string.Formatter().parse(s) if f)  # noqa: E731
    assert en.keys() == vi.keys()
    for k in en:
        assert en[k].strip() and vi[k].strip() and fields(en[k]) == fields(vi[k]), k


def test_every_text_is_used_and_exists():
    code = "\n".join(p.read_text(encoding="utf-8") for p in [APP / "ui.py", MAIN and APP / "streamlit_app.py", *(APP / "views").glob("*.py")])
    used = set(re.findall(r'"([a-z_]+\.[A-Za-z0-9_]+)"', code)) & {k for k in TEXTS["en"]} | set(re.findall(r'\bt\("([^"{]+)"', code))
    dynamic = set(re.findall(r'f[\'"]([a-z_]+\.[a-z0-9_]*)\{', code)) | set(re.findall(r'names\("([^"]+)"', code))
    assert used <= TEXTS["en"].keys(), used - TEXTS["en"].keys()
    unused = [k for k in TEXTS["en"] if k not in used and not any(k.startswith(p) for p in dynamic)]
    assert not unused


def orders_table(at) -> pd.DataFrame:
    return next(d.value for d in at.dataframe if "review" in d.value.columns)


@pytest.mark.parametrize("lang", ["en", "vi"])
@pytest.mark.parametrize("mode", ["full", "demo"])
def test_the_budget_summary_shows_what_was_removed(both_modes, mode, lang):
    app, texts = open_store(DEMO), TEXTS[lang]
    review = app.reviews[10]

    def page(budget=None):
        limit = {} if budget is None else {f"limit_{mode}": True, f"budget_{mode}": budget}
        return start(lang=lang, mode=mode, **{f"review_{mode}": review, f"state_{mode}": "80"}, **limit)

    def number(key, at):
        """The first number of a summary text, whatever the language."""
        pattern = re.escape(texts[key]).replace(re.escape("{value}"), "(?P<x>.+?)").replace(re.escape("{n}"), "(?P<x>.+?)")
        pattern = re.sub(r"\\\{\w+\\\}", ".+?", pattern)
        (found,) = [m for e in at.markdown if (m := re.fullmatch(pattern, e.value))]
        return float(re.sub(r"[^\d]", "", found["x"]))

    def summary(at):  # the order list carries the same columns, hidden
        return [d.value for d in at.dataframe if "lost_cost" in d.value.columns and "review" not in d.value.columns]

    free = page()
    all_orders = orders_table(free)
    for at in (free, page(10_000_000)):  # no limit, and a limit that does not bind
        assert texts["orders.cut_note"] not in words(at) and not summary(at) and "level" not in shown_columns(at)
    for budget in (round(app.states["80"]), 1):  # a tight budget, and one that is already used up
        at = page(budget)
        table = orders_table(at)
        assert texts["orders.cut_note"] in words(at) and "level" in shown_columns(at)
        assert all("[H]" in texts[k] for k in ("orders.cut_value", "orders.cut_cost", "orders.cut_note", "orders.cut_c_cost"))
        assert number("orders.cut_value", at) == pytest.approx(all_orders["value"].sum() - table["value"].sum(), abs=1)
        (worst,) = summary(at)
        assert not any(e.proto.expanded for e in at.expander)  # the ten items do not push the order list down
        with_cut = all_orders.set_index("item_id")["quantity"].sub(table.set_index("item_id")["quantity"], fill_value=0) > 0
        assert number("orders.cut_lines", at) == with_cut.sum()
        assert len(worst) == 10 and worst["lost_cost"].is_monotonic_decreasing and set(worst["item_id"]) <= set(with_cut[with_cut].index)
        assert set(with_cut[with_cut].index) <= set(table["item_id"])  # an item cut to zero stays in the list
        assert 0 < worst["lost_cost"].sum() <= number("orders.cut_cost", at) + 1
        assert (table["level"] == table["on_hand"] + table["on_order"] + table["quantity"]).all()
        assert (table["level"] < table["target_no_budget"]).eq(table["cut"] > 0).all()


def shown_columns(at) -> list[str]:
    return list(next(d for d in at.dataframe if "review" in d.value.columns).proto.column_order)


@pytest.mark.parametrize("lang", ["en", "vi"])
def test_every_flagged_line_says_why_and_no_sentence_is_long(demo_only, lang):
    """The widths of the two text columns fit these lengths at 1440 px (checked in a browser)."""
    app, flagged = open_store(DEMO), 0
    for i, state in ((1, "60"), (10, "60"), (18, "none"), (26, "80")):
        kw = {} if state == "none" else {"limit_demo": True, "budget_demo": round(app.states[state])}
        table = orders_table(start(lang=lang, review_demo=app.reviews[i], state_demo=state, **kw))
        assert ((table["check"] != "") == table["review"]).all()
        assert table["why"].str.len().max() <= 21 and table["check"].str.len().max() <= 33
        flagged += table["review"].sum()
    assert flagged


@pytest.mark.parametrize("lang", ["en", "vi"])
@pytest.mark.parametrize("mode", ["full", "demo"])
def test_the_main_result_comes_first_and_from_the_saved_study(both_modes, mode, lang):
    at = start("overview", lang=lang, mode=mode)
    study = json.loads((APP / "study_results.json").read_text(encoding="utf-8"))
    show = lambda x: f"{100 * x:.1f}".replace(".", "," if lang == "vi" else ".")  # noqa: E731
    order = [e.value for e in at.markdown]
    main = next(x for x in order if "LightGBM" in x)
    errors = study["audit"]["forecast_error"]
    assert all(show(-errors[k][c]) in main for k in ("H1", "T1") for c in ("relative", "relative_low", "relative_high"))
    assert any(TEXTS[lang]["overview.main_title"].format(error="12%") == e.value for e in at.subheader)
    # the stock saving comes later and never without the second store next to it
    first, second = (next(i for i, x in enumerate(order) if show(s["saving"]) in x) for s in (study["stock_saving"], study["audit"]["stock_saving"]))
    assert order.index(main) < first < second < next(i for i, x in enumerate(order) if x.startswith("- **") and "[H]" in x)
    result = {"en": "FAIL", "vi": "KHÔNG ĐẠT"}[lang]
    t2 = order[second + 1]
    assert result in t2 and all(show(abs(study["audit"]["stock_saving"][k])) in t2 for k in ("ci_low", "ci_high", "saving_in_value")) and "−" + show(0.0361) in t2
    assert show(study["stock_saving"]["saving"]) not in main and all(TEXTS[lang][f"overview.{k}_note"] in words(at) for k in ("main", "stock"))


@pytest.mark.parametrize("state", ["none", "90", "80", "70", "60"])
def test_the_page_shows_the_orders_of_the_engine(demo_only, state):
    app = open_store(DEMO)
    review = app.reviews[10]
    dollars = app.states[state]
    kw = {"lang": "en", "review_demo": review, "state_demo": state}
    if dollars is not None:
        kw |= {"limit_demo": True, "budget_demo": round(dollars)}
    at = start(**kw)
    shown = orders_table(at).set_index("item_id")["quantity"]
    w = app.week(review).set_index("item_id")[f"engine_{state}"]
    assert (shown == w.loc[shown.index]).all() and shown.sum() == w.sum()  # every ordered item is listed


def test_choosing_a_stock_situation_sets_its_budget_and_reset_returns_to_base(demo_only):
    at = start()
    at.selectbox(key="state_demo").set_value("70").run()
    assert at.toggle(key="limit_demo").value and at.number_input(key="budget_demo").value == round(open_store(DEMO).states["70"])
    at.slider(key="margin_demo").set_value(45).run()
    assert not at.exception and TEXTS["en"]["common.costs_changed"] in words(at)
    next(b for b in at.button if b.label == TEXTS["en"]["side.reset"]).click().run()
    assert at.slider(key="margin_demo").value == 30 and at.selectbox(key="state_demo").value == "none" and not at.toggle(key="limit_demo").value
    assert TEXTS["en"]["common.costs_changed"] not in words(at)


def test_budget_is_never_exceeded_with_other_inputs(demo_only):
    app = open_store(DEMO)
    for budget in (9_000, 20_000, 31_234, 60_000):
        at = start(lang="en", state_demo="60", limit_demo=True, budget_demo=budget, margin_demo=20, **{"write_off Pantry_demo": 40})
        used = float(next(m for m in at.metric if m.label == TEXTS["en"]["orders.m_budget"]).value.replace("\\$", "").replace(",", ""))
        if any("above the budget" in e.value for e in at.error):
            assert orders_table(at)["quantity"].sum() == 0
        else:
            assert used <= budget + 0.5
    assert app.synthetic


def test_write_off_and_extreme_costs_work_on_every_page(demo_only):
    for page in PAGES:
        at = start(page, lang="vi", margin_demo=5, goodwill_demo=0, holding_demo=60, state_demo="80", limit_demo=True, budget_demo=1, **{f"write_off {c}_demo": 100 for c in ("Pantry", "Leisure", "Home care")})
        assert "nan" not in words(at)


def test_actual_sales_are_hidden_until_asked_for(demo_only):
    at = start("forecast", lang="en")
    fan = lambda: json.dumps(json.loads(at.get("plotly_chart")[0].proto.spec))  # noqa: E731
    assert "Actual sales" not in fan()
    next(x for x in at.toggle if x.label == TEXTS["en"]["forecast.reveal"]).set_value(True).run()
    assert not at.exception and "Actual sales" in fan()
    assert any("last day whose sales" in c.value for c in at.caption)  # the last review: 17 and 21 days are not observed


def test_history_ends_at_the_review_day(demo_only):
    review = open_store(DEMO).reviews[3]
    at = start("history", lang="en", review_demo=review)
    dates = pd.to_datetime(at.dataframe[0].value.iloc[:, 0])
    assert dates.max() == pd.Timestamp(review)


def test_the_findings_show_every_test_and_the_fails(demo_only):
    at = start("overview", lang="en")
    t = at.table[0].value
    assert set(t.index[t["Result"].str.contains("FAIL")]) == {"T2", "C4", "P2"} and set(t.index[t["Result"].str.contains("Not confirmed")]) == {"S6"}
    assert list(t.index[:3]) == ["H1", "T1", "T2"] and len(t) == 22 and t.loc["C2a", "Checks"] == "16/16" and t.loc["T2", "Checks"] == "9/11"
    assert t.loc["H1", "Data"] == "CA_1, holdout" and set(t["Data"][t.index.str.match("[TS]")]) == {"TX_1"}
    assert all(any(e.value.startswith(f"**{x}:**") for e in at.markdown) for x in ("T2", "S6", "C4", "P2"))


def test_missing_data_gives_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.setenv("DFIO_APP_FULL_DIR", str(tmp_path / "a"))
    monkeypatch.setenv("DFIO_APP_DEMO_DIR", str(tmp_path / "b"))
    at = AppTest.from_file(MAIN, default_timeout=60).run()
    assert not at.exception and at.error[0].value == TEXTS["en"]["common.no_data"] and "build-demo" in at.code[0].value


def test_broken_full_data_falls_back_to_the_demo(both_modes, tmp_path):
    (tmp_path / "full" / "sales.npy").unlink()
    at = start(lang="en")
    assert "sales.npy" in at.warning[0].value and at.session_state["mode"] == "demo"


def test_m5_data_are_not_served_to_the_network(both_modes):
    serve_on(None)  # the default of Streamlit: every network interface
    at = start(lang="en", mode="full")
    assert at.session_state["mode"] == "demo" and at.radio(key="mode").options == [TEXTS["en"]["side.mode_demo"]]
    assert at.warning[0].value == TEXTS["en"]["common.full_remote"]


def test_the_running_app_loads_no_pipeline_library():
    code = f"""
import sys
from streamlit.testing.v1 import AppTest
at = AppTest.from_file({MAIN!r}, default_timeout=60).run()
for p in {PAGES[1:]}:
    at.switch_page(f"views/{{p}}.py").run()
assert not at.exception
print([m for m in ("lightgbm", "dfio.simulation", "dfio.forecasting.lgbm", "dfio.app.build", "pandera", "duckdb", "statsmodels", "matplotlib") if m in sys.modules])
"""
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, encoding="utf-8").stdout.strip().splitlines()[-1] == "[]"


def test_numbers_follow_the_language():
    sys.path.insert(0, str(APP))
    import streamlit as st
    import ui

    st.session_state["lang"] = "vi"
    assert ui.num(12345.678, 1) == "12.345,7" and ui.usd(-1200) == "−\\$1.200" and ui.out_of(0.9) == "ít nhất 9 trên 10 lần"
    st.session_state["lang"] = "en"
    assert ui.num(12345.678, 1) == "12,345.7" and ui.out_of(0.99) == "at least 99 times out of 100" and ui.out_of(0.99168) == "at least 99 times out of 100" and ui.num(np.nan) == "–"
