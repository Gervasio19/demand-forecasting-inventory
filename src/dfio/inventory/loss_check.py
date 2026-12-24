"""Synthetic check of the per-cycle loss formula against lost-sales simulations (D191-D193).

``python -m dfio check-loss``. No real data: item types, budgets and limits were fixed in D191 before the
first run. The demand distributions are exact, so only the formula can be wrong.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import nbinom

R = 7
LEADS, PROBS = (7, 10, 14), (0.80, 0.15, 0.05)
LONG, SHORT = tuple(R + x for x in LEADS), LEADS
BUDGETS = (0.6, 0.7, 0.8, 0.9)
M1_LIMIT, M2_LIMIT = 0.20, 0.01
UNDERAGE, OVERAGE = 0.40 / 0.70, 0.25 * R / 365  # per dollar of unit cost, per unit and per week
SEED_REPLICATES, WARM_UP_WEEKS = 4, 30
STAY_ON, SWITCH_ON = 0.75, 0.10  # weekly state of the hurdle-like type


@dataclass(frozen=True)
class ItemType:
    weekly_mean: float  # when on
    dispersion: float  # daily NB1
    count: int
    top: int  # largest S simulated
    step: int = 1
    weeks: int = 700
    switches: bool = False

    @property
    def average(self) -> float:
        return self.weekly_mean * (SWITCH_ON / (SWITCH_ON + 1 - STAY_ON) if self.switches else 1.0)


TYPES = {
    "very fast": ItemType(70, 3, 40, 340, 4, 300),
    "fast": ItemType(10, 2, 300, 70),
    "medium": ItemType(2, 2, 900, 25),
    "slow": ItemType(0.5, 1.5, 1000, 10),
    "very slow": ItemType(0.1, 1.3, 300, 5),
    "lumpy": ItemType(2, 8, 250, 60),
    "hurdle-like": ItemType(2, 2, 250, 25, switches=True),
}


def draw_demand(t: ItemType, rng: np.random.Generator, n: int) -> np.ndarray:
    """(n, days) daily NB1 demand, switched off in the off weeks of the hurdle-like type."""
    x = rng.negative_binomial(t.weekly_mean / 7 / (t.dispersion - 1), 1 / t.dispersion, (n, 7 * t.weeks))
    if t.switches:
        state = np.zeros((n, t.weeks), bool)
        on = rng.random(n) < SWITCH_ON / (SWITCH_ON + 1 - STAY_ON)
        for w in range(t.weeks):
            state[:, w] = on
            u = rng.random(n)
            on = np.where(on, u < STAY_ON, u < SWITCH_ON)
        x = x * np.repeat(state, 7, axis=1)
    return x.astype(np.int64)


def long_run(demand: np.ndarray, lead: np.ndarray, grid: np.ndarray, warm_up: int = WARM_UP_WEEKS) -> tuple[np.ndarray, np.ndarray]:
    """(lost units per week, average stock on hand), both (S, n), for constant S and the event order of the engine (D77)."""
    n, days = demand.shape
    level, items = np.asarray(grid)[:, None], np.arange(n)
    on_hand = np.broadcast_to(level, (len(grid), n)).astype(np.int64).copy()
    on_order, lost, held = np.zeros_like(on_hand), np.zeros(on_hand.shape), np.zeros(on_hand.shape)
    ring = max(LEADS) + 8
    arriving = np.zeros((ring, *on_hand.shape), np.int64)
    last = days // 7 * 7 - 14
    for day in range(last):
        on_hand += arriving[day % ring]
        on_order -= arriving[day % ring]
        arriving[day % ring] = 0
        if day % 7 == 0:
            q = np.maximum(0, level - on_hand - on_order)
            on_order += q
            for x in LEADS:
                mine = items[lead[:, day // 7] == x]
                arriving[(day + x) % ring][:, mine] += q[:, mine]
        served = np.minimum(on_hand, demand[:, day])
        on_hand -= served
        if day >= warm_up * 7:
            lost += demand[:, day] - served
            held += on_hand
    kept = last - warm_up * 7
    return lost / (kept / 7), held / kept


def _shortfall(t: ItemType, demand: np.ndarray) -> dict[int, np.ndarray]:
    """Window length -> E[(D - y)+] for y = 0, 1, ...; from the drawn process for the hurdle-like type."""
    out = {}
    for w in sorted({*LONG, *SHORT}):
        if t.switches:
            cum = np.concatenate([np.zeros((len(demand), 1), np.int64), demand.cumsum(axis=1)], axis=1)
            start = np.arange(0, demand.shape[1] - max(LONG), 7)
            total = (cum[:, start + w] - cum[:, start]).ravel()
            sf = 1 - np.cumsum(np.bincount(total, minlength=t.top + 400) / total.size)
        else:
            sf = nbinom(t.weekly_mean / 7 * w / (t.dispersion - 1), 1 / t.dispersion).sf(np.arange(t.top + 1500))
        out[w] = sf[::-1].cumsum()[::-1]
    return out


def per_cycle_loss(short: dict[int, np.ndarray], s: np.ndarray) -> np.ndarray:
    """The approved formula F(S) (D194)."""
    return sum(p * (short[a][s] - short[b][s]) for p, a, b in zip(PROBS, LONG, SHORT))


def corrected_loss(short: dict[int, np.ndarray], s: np.ndarray) -> np.ndarray:
    """The rejected correction of D192: loss = sum p E[(D - S - loss L / R)+], solved by bisection."""
    lo, hi, y = np.zeros(len(s)), np.full(len(s), short[max(LONG)][0]), np.arange(len(short[LONG[0]]))
    for _ in range(60):
        mid = (lo + hi) / 2
        above = sum(p * np.interp(s + mid * x / R, y, short[w]) for p, x, w in zip(PROBS, LEADS, LONG)) > mid
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return (lo + hi) / 2


def _replicate(args: tuple[str, int, int]) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    name, seed, n = args
    t = TYPES[name]
    rng = np.random.default_rng([seed, list(TYPES).index(name)])
    demand = draw_demand(t, rng, n)
    lost, held = long_run(demand, rng.choice(LEADS, (n, t.weeks), p=PROBS), np.arange(0, t.top + 1, t.step))
    return name, lost.mean(axis=1), held.mean(axis=1), demand if t.switches else demand[:1]


def cost_curves(n: int = 250, jobs: int = 4) -> dict[str, dict[str, np.ndarray]]:
    """Per type and S: simulated loss and weekly cost, and what both formulas say."""
    tasks = [(k, s, n) for k in TYPES for s in range(SEED_REPLICATES)]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            done = list(pool.map(_replicate, tasks))
    else:
        done = [_replicate(t) for t in tasks]
    out = {}
    kappa = sum(p * w / R for p, w in zip(PROBS, LONG))
    for name, t in TYPES.items():
        mine = [r for r in done if r[0] == name]
        s, grid = np.arange(t.top + 1), np.arange(0, t.top + 1, t.step)
        lost, held = (np.interp(s, grid, np.mean([r[i] for r in mine], axis=0)) for i in (1, 2))
        g = _shortfall(t, np.concatenate([r[3] for r in mine]))
        both = sum(p * g[w][: t.top + 2] for p, w in zip(PROBS, LONG))
        mean = both[0]
        f, fix = per_cycle_loss(g, s), corrected_loss(g, s)
        out[name] = {
            "simulated": lost, "formula": f, "corrected": fix, "cdf": 1 - (both[:-1] - both[1:]),
            "cost_simulated": OVERAGE * held + UNDERAGE * lost,
            "cost_formula": OVERAGE * (s - mean + both[:-1]) + UNDERAGE * f,
            "cost_corrected": OVERAGE * (s + kappa * fix - mean) + UNDERAGE * fix,
        }  # fmt: skip
    return out


def _hull(y: np.ndarray) -> list[int]:
    h = [0]
    for i in range(1, len(y)):
        while len(h) > 1 and (y[h[-1]] - y[h[-2]]) * (i - h[-2]) >= (y[i] - y[h[-2]]) * (h[-1] - h[-2]):
            h.pop()
        h.append(i)
    return h


def _allocate(curves: dict, method: str, budget: float, top: dict[str, int]) -> dict[str, float]:
    """S per type at one budget; the last step is split over the items of its type."""
    steps = []
    for k, c in curves.items():
        if method == "UNI":
            steps += [(1 - c["cdf"][s], k, s, s + 1) for s in range(top[k])]
        elif method == "formula, greedy":
            y = c["cost_formula"]
            stop = next((s for s in range(len(y) - 1) if y[s + 1] >= y[s]), len(y) - 1)
            gain = np.minimum.accumulate(y[:stop] - y[1 : stop + 1]) if stop else []
            steps += [(g, k, s, s + 1) for s, g in enumerate(gain)]
        else:
            y = c[f"cost_{method}"]
            h = _hull(y)
            steps += [((y[a] - y[b]) / (b - a), k, a, b) for a, b in zip(h, h[1:]) if y[b] < y[a]]
    s, left = dict.fromkeys(curves, 0.0), budget
    for _, k, a, b in sorted(steps, key=lambda r: -r[0]):
        need = TYPES[k].count * (b - a)
        if need > left + 1e-9:
            s[k] = a + (b - a) * left / need
            break
        s[k] = float(b)
        left -= need
    return s


def check_loss(n: int = 250, jobs: int = 4, log: Callable[[str], None] = print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(M1 per item type, M2 per budget) as defined in D191."""
    curves = cost_curves(n, jobs)
    tau = UNDERAGE / (UNDERAGE + OVERAGE)
    top = {k: int(np.argmax(c["cdf"] >= tau)) for k, c in curves.items()}
    if any(c["cdf"][-1] < tau for c in curves.values()):
        raise ValueError("the S grid of an item type ends below tau*")
    full = sum(TYPES[k].count * s for k, s in top.items())
    used = {k: [np.inf, 0] for k in curves}
    m2 = []

    def true_cost(s):
        return sum(TYPES[k].count * np.interp(s[k], np.arange(TYPES[k].top + 1), c["cost_simulated"]) for k, c in curves.items())

    for b in BUDGETS:
        got = {m: _allocate(curves, m, b * full, top) for m in ("simulated", "UNI", "formula", "corrected", "formula, greedy")}
        best = true_cost(got["simulated"])
        m2.append({"budget": b, "best_cost": best, **{m: true_cost(s) / best - 1 for m, s in got.items() if m != "simulated"}})
        for m in ("simulated", "UNI", "formula"):
            for k in curves:
                used[k] = [min(used[k][0], int(np.floor(got[m][k]))), max(used[k][1], int(np.ceil(got[m][k])))]
    m1 = []
    for k, c in curves.items():
        a, b = used[k][0], max(used[k][1], used[k][0] + 1)
        gain = {m: -np.diff(c[m][a : b + 1]) for m in ("simulated", "formula", "corrected")}
        m1.append({"item_type": k, "from_s": a, "to_s": b, "s_at_tau": top[k],
                   **{m: np.abs(gain[m] - gain["simulated"]).sum() / gain["simulated"].sum() for m in ("formula", "corrected")}})  # fmt: skip
    m1, m2 = pd.DataFrame(m1), pd.DataFrame(m2)
    for m in ("formula", "corrected"):
        log(f"{m}: M1 {'over' if (m1[m] > M1_LIMIT).any() else 'within'} the limit (worst {m1[m].max():.1%}), "
            f"M2 {'over' if (m2[m] > M2_LIMIT).any() else 'within'} (worst {m2[m].max():.2%})")  # fmt: skip
    return m1, m2
