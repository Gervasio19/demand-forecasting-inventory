"""Parts shared by all pages: texts, number formats, data access, sidebar controls and chart style."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
if str(ROOT / "src") not in sys.path:  # the app runs without installing the project
    sys.path.insert(0, str(ROOT / "src"))

from dfio.app.core import Inputs, OrderPlan, plan_orders, recost, target_levels, unconstrained  # noqa: E402
from dfio.app.store import NO_BUDGET, AppData, ArtifactError, open_store  # noqa: E402

FULL, DEMO = "full", "demo"
LANGUAGES = {"en": "English", "vi": "Tiếng Việt"}
TEXTS = {lang: json.loads((APP_DIR / "i18n" / f"{lang}.json").read_text(encoding="utf-8")) for lang in LANGUAGES}
STUDY = json.loads((APP_DIR / "study_results.json").read_text(encoding="utf-8"))


def folder(mode: str) -> Path:
    default = ROOT / "artifacts" / "app" if mode == FULL else APP_DIR / "demo_data"
    return Path(os.environ.get(f"DFIO_APP_{mode.upper()}_DIR", default))


# ---------------------------------------------------------------------- texts and numbers


def lang() -> str:
    return st.session_state.get("lang", "en")


def t(key: str, **values) -> str:
    return TEXTS[lang()][key].format(**values)


def names(prefix: str, values) -> Callable[[str], str]:
    """Labels of the options of a widget, fixed in the language of this run."""
    return {v: t(prefix + str(v)) for v in values}.get


def num(x: float, digits: int = 0) -> str:
    if not np.isfinite(x):
        return "–"
    text = f"{x:,.{digits}f}".replace("-", "−")
    return text.translate(str.maketrans(",.", ".,")) if lang() == "vi" else text


def usd(x: float, digits: int = 0) -> str:
    """Dollar amount for Markdown (a bare $ would start a formula)."""
    return f"{'−' if x < 0 else ''}\\${num(abs(x), digits)}"


def pct(share: float, digits: int = 0) -> str:
    return f"{num(100 * share, digits)}%"


def signed(share: float, digits: int = 0) -> str:
    """Percentage that always shows its sign."""
    return ("+" if share > 0 else "") + pct(share, digits)


def day(d) -> str:
    d = pd.Timestamp(d)
    return d.strftime("%d/%m/%Y") if lang() == "vi" else d.strftime("%d %b %Y")


def out_of(level: float) -> str:
    """'9 times out of 10': demand is a whole number, so a quantile holds at least this often."""
    base = 10 if round(level * 100) % 10 == 0 else 100
    return t("common.out_of", n=int(np.floor(level * base + 1e-9)), base=base)


# ---------------------------------------------------------------------- data


@st.cache_resource(max_entries=2)
def _open(path: str, stamp: int) -> AppData:
    return open_store(Path(path))


def open_mode(mode: str) -> AppData:
    path = folder(mode)
    manifest = path / "manifest.json"
    return _open(str(path), manifest.stat().st_mtime_ns if manifest.is_file() else 0)


def _key(app: AppData) -> str:
    return app.manifest["sha256"]["items.parquet"] + str(app.folder)


@st.cache_data(max_entries=16)
def _table(key: str, name: str, _app: AppData) -> pd.DataFrame:
    return _app.table(name)


@st.cache_data(max_entries=8)
def _week(key: str, review: str, _app: AppData) -> pd.DataFrame:
    return _app.week(review)


@st.cache_resource(max_entries=6)
def _steps(key: str, review: str, inputs: tuple, _week_data: pd.DataFrame, _inputs: Inputs, _windows: tuple):
    return unconstrained(_week_data, _inputs, *_windows)


@st.cache_data(max_entries=6)
def _targets(key: str, review: str, inputs: tuple, _week_data: pd.DataFrame, _inputs: Inputs, _windows: tuple) -> np.ndarray:
    return target_levels(_week_data, _inputs, _windows[0], _windows[2])


@st.cache_resource(max_entries=2)
def _dormant(key: str, _app: AppData) -> np.ndarray:
    return _app.dormant()


@dataclass(frozen=True)
class Context:
    """The choices of the sidebar; every page reads the same ones."""

    app: AppData
    mode: str
    review: str
    state: str
    inputs: Inputs
    budget: float  # inf: no limit

    @property
    def categories(self) -> list[str]:
        return sorted(self.items["cat_id"].unique())

    @property
    def items(self) -> pd.DataFrame:
        return self.table("items")

    @property
    def state_budget(self) -> float:
        dollars = self.app.states[self.state]
        return np.inf if dollars is None else dollars

    @property
    def costs_changed(self) -> bool:
        b, i = self.app.base_inputs, self.inputs
        return any(getattr(b, f) != getattr(i, f) for f in ("margin", "holding_rate", "goodwill")) or any(i.write_off.values())

    @property
    def previous_review(self) -> str | None:
        i = self.app.reviews.index(self.review)
        return self.app.reviews[i - 1] if i else None

    def table(self, name: str) -> pd.DataFrame:
        return _table(_key(self.app), name, self.app)

    def week(self, review: str | None = None) -> pd.DataFrame:
        return _week(_key(self.app), review or self.review, self.app)

    def dormant(self) -> np.ndarray:
        """(items, days up to the review), without knowledge from later days."""
        return self.app.dormant_at(self.review, _dormant(_key(self.app), self.app), self.week()["dormant"].to_numpy())

    def plan(self) -> OrderPlan:
        key, i, windows = _key(self.app), self.inputs, self.app.windows
        frozen = (i.margin, i.holding_rate, i.goodwill, tuple(sorted(i.write_off.items())))
        steps = _steps(key, self.review, frozen, self.week(), i, windows)
        before = self.previous_review
        last = None if before is None else _targets(key, before, frozen, self.week(before), i, windows)
        return plan_orders(self.week(), self.state, i, self.budget, steps, last)

    def costs(self, share: float | None = None) -> pd.DataFrame:
        """Stored simulations under the chosen unit costs, one row per configuration.

        ``share`` replaces the write-off rates of the sidebar by one rate for all categories.
        """
        q = self.table("scenarios")
        inputs = self.inputs if share is None else dataclasses.replace(self.inputs, write_off=dict.fromkeys(self.categories, share))
        keys, cols = ["family", "planner", "budget", "policy"], ["demand", "served", "weeks", "ok_weeks"]
        g = pd.concat([q[keys + cols], recost(q, inputs)], axis=1).groupby(keys, sort=False).sum(min_count=1).reset_index()
        return g.assign(fill_rate=g["served"] / g["demand"], csl=g["ok_weeks"] / g["weeks"])


def context() -> Context:
    return st.session_state["context"]


# ---------------------------------------------------------------------- sidebar


def available_modes() -> tuple[dict[str, AppData], dict[str, str]]:
    """The full mode needs a server that only this computer can reach: M5 data must not be served to others (D231).

    Without an address Streamlit listens on every network interface."""
    ready, problems = {}, {}
    local = st.get_option("server.address") in ("localhost", "127.0.0.1")
    for mode in (FULL, DEMO):
        if mode == FULL and not local:
            problems[mode] = t("common.full_remote")
            continue
        try:
            ready[mode] = open_mode(mode)
        except (ArtifactError, OSError, ValueError, KeyError) as err:
            problems[mode] = str(err)
    return ready, problems


def language_control() -> None:
    if "lang" not in st.session_state:
        asked = st.query_params.get("lang", "en")
        st.session_state["lang"] = asked if asked in LANGUAGES else "en"
    st.sidebar.segmented_control("Language / Ngôn ngữ", list(LANGUAGES), key="lang", format_func=LANGUAGES.get, required=True)


def _percent(label: str, key: str, base: float, top: int, low: int = 0, help_text: str | None = None) -> float:
    st.session_state.setdefault(key, round(100 * base))
    return st.sidebar.slider(label, low, top, key=key, format="%d%%", help=help_text) / 100


def controls(ready: dict[str, AppData]) -> Context:
    s = st.sidebar
    if st.session_state.get("mode") not in ready:
        asked = st.query_params.get("mode")
        st.session_state["mode"] = asked if asked in ready else next(iter(ready))
    mode = s.radio(t("side.mode"), list(ready), key="mode", format_func=names("side.mode_", ready), horizontal=True, disabled=len(ready) == 1, help=t("side.mode_help"))
    app = ready[mode]
    states, base, k = app.states, app.base_inputs, lambda name: f"{name}_{mode}"  # noqa: E731

    def follow_state() -> None:
        dollars = states[st.session_state[k("state")]]
        st.session_state[k("limit")] = dollars is not None
        st.session_state[k("budget")] = int(round(dollars if dollars is not None else app.manifest["full_budget"]))

    def reset() -> None:
        for name in [x for x in st.session_state if isinstance(x, str) and x.endswith(f"_{mode}")]:
            del st.session_state[name]

    s.subheader(t("side.week"))
    st.session_state.setdefault(k("review"), app.reviews[-1])
    review = s.selectbox(t("side.review"), app.reviews[::-1], key=k("review"), format_func={r: day(r) for r in app.reviews}.get, help=t("side.review_help"))
    st.session_state.setdefault(k("state"), NO_BUDGET)
    state = s.selectbox(
        t("side.state"), list(states), key=k("state"), on_change=follow_state, help=t("side.state_help"),
        format_func={x: t("side.state_none") if x == NO_BUDGET else t("side.state_level", level=x) for x in states}.get,
    )  # fmt: skip
    st.session_state.setdefault(k("limit"), False)
    limited = s.toggle(t("side.limit"), key=k("limit"))
    st.session_state.setdefault(k("budget"), int(round(app.manifest["full_budget"])))
    amount = s.number_input(t("side.budget"), min_value=0, step=100 if app.synthetic else 1000, key=k("budget"), disabled=not limited, help=t("side.budget_help"))

    s.subheader(t("side.costs"))
    margin = _percent(t("side.margin"), k("margin"), base.margin, 60, 5, t("side.margin_help"))
    holding = _percent(t("side.holding"), k("holding"), base.holding_rate, 60, 5, t("side.holding_help"))
    goodwill = _percent(t("side.goodwill"), k("goodwill"), base.goodwill, 40, 0, t("side.goodwill_help"))
    s.caption(t("side.write_off", days=app.manifest["write_off_days"]))
    cats = sorted(_table(_key(app), "items", app)["cat_id"].unique())
    write_off = {c: _percent(c, k(f"write_off {c}"), 0.0, 100) for c in cats}
    s.button(t("side.reset"), on_click=reset, width="stretch")

    inputs = dataclasses.replace(base, margin=margin, holding_rate=holding, goodwill=goodwill, write_off=write_off)
    # the stored budget is exact to the cent; the field shows whole dollars
    stored = states[state]
    budget = np.inf if not limited else stored if stored is not None and amount == int(round(stored)) else float(amount)
    return Context(app, mode, review, state, inputs, budget)


# ---------------------------------------------------------------------- page parts


def header(title: str, lead: str, banner: str = "common.demo_banner") -> Context:
    ctx = context()
    st.title(t(title))
    if ctx.app.synthetic:
        st.warning(t(banner), icon=":material/science:")
    st.markdown(t(lead))
    return ctx


def pick_item(ctx: Context, key: str) -> int:
    """Item selector shared by the pages; returns the row in items.parquet."""
    names = ctx.items["item_id"].tolist()
    kept = st.session_state.get(f"item_{ctx.mode}")
    if key not in st.session_state or st.session_state[key] not in names:
        st.session_state[key] = kept if kept in names else names[0]
    name = st.selectbox(t("common.item"), names, key=key, help=t("common.item_help"))
    st.session_state[f"item_{ctx.mode}"] = name
    return names.index(name)


# ---------------------------------------------------------------------- charts


# checked for colour-blind readers on a light page; the theme is fixed in .streamlit/config.toml
SERIES = ["#257de0", "#f47230", "#00b894", "#666666"]
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]  # one hue for ordered levels, the darkest is the highest
INK, GRID, AXIS = "#191919", "#e7e7e7", "#c2c2c2"


def figure(height: int = 380, **layout) -> go.Figure:
    fig = go.Figure()
    style = {"gridcolor": GRID, "linecolor": AXIS, "zeroline": False}
    fig.update_xaxes(showgrid=False, showline=True, **style)
    fig.update_yaxes(**style)
    separators = ",." if lang() == "vi" else ".,"
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 30, "b": 10}, legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0}, separators=separators, **layout)
    return fig


def month_axis(fig: go.Figure) -> None:
    fig.update_xaxes(tickformat="%m/%Y" if lang() == "vi" else "%b %Y")


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})
