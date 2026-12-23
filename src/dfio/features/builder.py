"""Origin-anchored features for the global ML forecaster (D97–D99).

One row = (item, origin s, step h). Everything derived from sales is computed from days ≤ s, so the
leakage rule is *information ≤ origin* and the step h is a feature. The same ``FeatureSource``
builds training rows (s = past pseudo-origins) and forecast rows (s = the real origin).

Known-in-advance information (calendar, SNAP, events, planned prices [H]) reaches the features only
through a ``Lookahead`` that covers **the days of the step bucket and nothing more**: days 1..14 for
bucket 1, 1..28 for bucket 2. Otherwise a 28-day backtest and a 14-day simulation would describe the
same review with different features.

Days are counted 1-based as in M5: ``s`` is the number of history days ≤ s, i.e. column s − 1 is
day s and column s + h − 1 is the target day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dfio.forecasting.base import FutureCalendar, History

BUCKETS = ((1, 14), (15, 28))  # inclusive step ranges (D97)
MAX_STEP = 28

LEVEL_WINDOWS = (7, 14, 28, 56, 91, 182, 364)
EWMA_ALPHAS = (0.02, 0.05, 0.1, 0.2)
CAP_DAYS = 28  # days since an event / closure are capped here

ORIGIN_FEATURES = (
    *(f"mean_{w}" for w in LEVEL_WINDOWS),
    *(f"last_{k}" for k in range(1, 8)),
    *(f"ewma_{round(a * 100):02d}" for a in EWMA_ALPHAS),
    "std_28", "std_91", "max_28", "max_91", "size_91",
    "zero_share_28", "zero_share_91",
    "days_since_sale", "zero_run_open", "gap_ratio", "age", "sale_days_364",
    "dept_trend", "yearago_level_28",
    "price_now", "price_rel_28", "price_rel_91", "price_rel_max_364", "days_since_price_change",
)  # fmt: skip
TARGET_FEATURES = (
    "h", "weekday", "day", "month", "snap", "snap_cat", "event_name", "event_type",
    "days_to_event", "days_since_event", "days_to_closure", "days_since_closure",
    "weekday_mean_8w", "yearago_7",
)  # fmt: skip
FUTURE_PRICE_FEATURES = ("price_target_rel_now", "price_target_rel_91", "price_target_change")
STATIC_CATEGORICALS = ("item", "dept", "cat")
FEATURES = (*ORIGIN_FEATURES, *TARGET_FEATURES, *FUTURE_PRICE_FEATURES, *STATIC_CATEGORICALS)
CATEGORICAL = ("event_name", "event_type", *STATIC_CATEGORICALS)


def feature_names(future_price: bool = True, item_id: bool = True) -> tuple[str, ...]:
    """Feature set of a variant: ``lgbm_noprice`` drops the target-day prices (D105)."""
    drop = (() if future_price else FUTURE_PRICE_FEATURES) + (() if item_id else ("item",))
    return tuple(f for f in FEATURES if f not in drop)


@dataclass(frozen=True)
class Lookahead:
    """Known-in-advance facts for steps 1..H after an origin (H = last step of the bucket)."""

    dates: pd.DatetimeIndex  # (H,)
    is_closed: np.ndarray  # (H,)
    snap: np.ndarray  # (H,)
    event_name: np.ndarray  # (H,)
    event_type: np.ndarray  # (H,)
    price: np.ndarray  # (n, H)

    @classmethod
    def from_future(cls, future: FutureCalendar, last_step: int) -> Lookahead:
        if future.days is None or future.price is None:
            raise ValueError("the ML forecaster needs FutureCalendar.days and .price")
        if len(future.dates) < last_step:
            raise ValueError(f"the future calendar has {len(future.dates)} days, the bucket needs {last_step}")
        d, k = future.days, slice(0, last_step)
        return cls(future.dates[k], np.asarray(future.is_closed)[k], d.snap[k], d.event_name[k], d.event_type[k], future.price[:, k])


@dataclass(frozen=True)
class Vocabulary:
    """Integer codes of the categoricals, fixed when a model is trained (unseen -> missing)."""

    item: tuple[str, ...]
    dept: tuple[str, ...]
    cat: tuple[str, ...]

    @classmethod
    def from_history(cls, h: History) -> Vocabulary:
        return cls(*(tuple(sorted(set(map(str, ids)))) for ids in (h.item_ids, h.dept_ids, h.cat_ids)))

    def codes(self, h: History) -> dict[str, np.ndarray]:
        out = {}
        for name, ids in (("item", h.item_ids), ("dept", h.dept_ids), ("cat", h.cat_ids)):
            c = pd.Index(getattr(self, name)).get_indexer(pd.Index(ids.astype(str))).astype(np.float32)
            out[name] = np.where(c >= 0, c, np.nan).astype(np.float32)
        return out


def _cumsum(x: np.ndarray) -> np.ndarray:
    """(n, T + 1) running sums; entry s only depends on days ≤ s."""
    out = np.zeros((x.shape[0], x.shape[1] + 1))
    np.cumsum(x, axis=1, out=out[:, 1:])
    return out


def _last_index(flag: np.ndarray) -> np.ndarray:
    """(n, T + 1) 1-based day of the latest True ≤ s (0 if none)."""
    n, t = flag.shape
    out = np.zeros((n, t + 1), np.int32)
    np.maximum.accumulate(np.where(flag, np.arange(1, t + 1, dtype=np.int32)[None, :], 0), axis=1, out=out[:, 1:])
    return out


class FeatureSource:
    """Running statistics of one ``History``, readable at any past day s.

    Every array is a running aggregate indexed by s, so the features at s do not depend on how much
    history follows (tested: truncating the history at s gives bit-identical features).
    """

    def __init__(self, history: History):
        if history.price is None or history.days is None or history.dept_ids is None:
            raise ValueError("the ML forecaster needs History.price, .days and .dept_ids")
        self.h = history
        y, m = history.sales, history.fit_mask
        self.y = np.where(m, y, 0.0)
        self.mask = m
        self.cum_y = _cumsum(self.y)
        self.cum_y2 = _cumsum(self.y**2)
        self.cum_open = _cumsum(m)
        self.cum_sold = _cumsum(self.y > 0)
        self.last_sale = _last_index(self.y > 0)
        sold = self.y > 0
        self.first_sale = np.where(sold.any(axis=1), sold.argmax(axis=1) + 1, np.iinfo(np.int32).max)
        p = history.price
        ok = np.isfinite(p)
        self.cum_p = _cumsum(np.where(ok, p, 0.0))
        self.cum_pn = _cumsum(ok)
        change = np.zeros(p.shape, bool)
        change[:, 1:] = ok[:, 1:] & (~ok[:, :-1] | (p[:, 1:] != p[:, :-1]))
        change[:, 0] = ok[:, 0]
        self.last_price_change = _last_index(change)
        self.weekday = history.weekday
        self.dept_code = pd.factorize(history.dept_ids)[0]
        dept_y = np.zeros((self.dept_code.max() + 1, y.shape[1]))
        np.add.at(dept_y, self.dept_code, self.y)
        self.dept_cum = _cumsum(dept_y)
        self.ewma = self._ewma_paths()

    @property
    def n_days(self) -> int:
        return self.y.shape[1]

    def _ewma_paths(self) -> np.ndarray:
        """(A, n, T + 1) exponential level after day s; masked days are skipped, first sale starts it."""
        n, t = self.y.shape
        a = np.asarray(EWMA_ALPHAS)[:, None]
        out = np.full((len(EWMA_ALPHAS), n, t + 1), np.nan, np.float32)
        level = np.full((len(EWMA_ALPHAS), n), np.nan)
        for j in range(t):
            new = np.where(np.isnan(level), self.y[:, j], level + a * (self.y[:, j] - level))
            level = np.where(self.mask[:, j], new, level)
            out[:, :, j + 1] = level
        return out

    def _window(self, cum: np.ndarray, s: int, w: int) -> np.ndarray:
        return cum[:, s] - cum[:, max(0, s - w)]

    def eligible(self, s: int) -> np.ndarray:
        """(n,) items that have sold by day s (causal eligibility, D52)."""
        return self.first_sale <= s

    def origin_features(self, s: int) -> np.ndarray:
        """(n, len(ORIGIN_FEATURES)) features known at the close of day s."""
        if not 1 <= s <= self.n_days:
            raise ValueError(f"day {s} is outside the history (1..{self.n_days})")
        with np.errstate(invalid="ignore", divide="ignore"):
            f = []
            opened = {w: self._window(self.cum_open, s, w) for w in LEVEL_WINDOWS}
            total = {w: self._window(self.cum_y, s, w) for w in LEVEL_WINDOWS}
            f += [total[w] / np.where(opened[w] > 0, opened[w], np.nan) for w in LEVEL_WINDOWS]
            for k in range(1, 8):
                f.append(np.where(self.mask[:, s - k], self.y[:, s - k], np.nan) if s >= k else np.full(len(self.y), np.nan))
            f += list(self.ewma[:, :, s])
            for w in (28, 91):
                mean = total[w] / np.where(opened[w] > 0, opened[w], np.nan)
                f.append(np.sqrt(np.maximum(self._window(self.cum_y2, s, w) / opened[w] - mean**2, 0.0)))
            for w in (28, 91):
                f.append(self.y[:, max(0, s - w) : s].max(axis=1))
            sold_91 = self._window(self.cum_sold, s, 91)
            f.append(total[91] / np.where(sold_91 > 0, sold_91, np.nan))
            for w in (28, 91):
                f.append(1 - self._window(self.cum_sold, s, w) / np.where(opened[w] > 0, opened[w], np.nan))
            f += self._zero_run(s)
            dept = (self._window(self.dept_cum, s, 28) / 28) / (self._window(self.dept_cum, s, 364) / min(s, 364))
            f.append(dept[self.dept_code])
            lo, hi = max(0, s - 364 - 28), max(0, s - 364)
            n_open = self.cum_open[:, hi] - self.cum_open[:, lo]
            f.append((self.cum_y[:, hi] - self.cum_y[:, lo]) / np.where(n_open > 0, n_open, np.nan))
            f += self._price_state(s)
        return np.stack(f, axis=1).astype(np.float32)

    def _zero_run(self, s: int) -> list[np.ndarray]:
        """days_since_sale, zero_run_open, gap_ratio, age, sale_days_364.

        ``days_since_sale`` counts calendar days (0 = sold on day s); ``zero_run_open`` counts only
        open, valid days, so Christmas does not lengthen a run. ``gap_ratio`` divides the run by the
        item's usual gap: open days per selling day in the 364 days up to its last sale.
        """
        rows = np.arange(len(self.y))
        last = self.last_sale[:, s]
        sold = last > 0
        run = self.cum_open[:, s] - self.cum_open[rows, last]
        start = np.maximum(0, last - 364)
        gap = (self.cum_open[rows, last] - self.cum_open[rows, start]) / (self.cum_sold[rows, last] - self.cum_sold[rows, start])
        out = [s - last, run, run / gap, s - self.first_sale]
        return [np.where(sold, x, np.nan) for x in out] + [self._window(self.cum_sold, s, 364)]

    def _price_mean(self, s: int, w: int) -> np.ndarray:
        n = self._window(self.cum_pn, s, w)
        return self._window(self.cum_p, s, w) / np.where(n > 0, n, np.nan)

    def _price_state(self, s: int) -> list[np.ndarray]:
        now = self.h.price[:, s - 1].astype(np.float64)
        recent = self.h.price[:, max(0, s - 364) : s]
        top = np.where(np.isfinite(recent), recent, -np.inf).max(axis=1)
        since = np.where(self.last_price_change[:, s] > 0, s - self.last_price_change[:, s], np.nan)
        ratios = [now / self._price_mean(s, 28), now / self._price_mean(s, 91), now / top]
        return [now, *(np.round(r, 4) for r in ratios), since]

    def training_lookahead(self, s: int, last_step: int) -> Lookahead:
        """The calendar and prices that were ahead of pseudo-origin s, read from the history."""
        if s + last_step > self.n_days:
            raise ValueError(f"pseudo-origin {s} + {last_step} is after the last history day {self.n_days}")
        k = slice(s, s + last_step)
        d = self.h.days
        return Lookahead(self.h.dates[k], d.is_closed[k], d.snap[k], d.event_name[k], d.event_type[k], self.h.price[:, k])

    def target_features(self, s: int, step: int, ahead: Lookahead, cat_code: np.ndarray) -> np.ndarray:
        """(n, len(TARGET_FEATURES) + len(FUTURE_PRICE_FEATURES)) features of the target day s + step."""
        n, j = len(self.y), step - 1
        date = ahead.dates[j]
        past = self.h.days
        lo = max(0, s - CAP_DAYS)
        event = np.concatenate([past.event_name[lo:s] > 0, ahead.event_name > 0])
        closed = np.concatenate([past.is_closed[lo:s], ahead.is_closed])
        at = s - lo + j  # position of the target day in those arrays

        def to_next(flag):
            nxt = np.flatnonzero(flag[at:])
            return float(nxt[0]) if len(nxt) else np.nan

        def since(flag):
            prev = np.flatnonzero(flag[: at + 1])
            return float(min(at - prev[-1], CAP_DAYS)) if len(prev) else float(CAP_DAYS)

        const = [step, date.dayofweek, date.day, date.month, float(ahead.snap[j])]
        cols = [np.full(n, v, np.float64) for v in const]
        cols.append(np.where(ahead.snap[j], cat_code + 1, 0.0))
        cols += [np.full(n, v, np.float64) for v in (ahead.event_name[j], ahead.event_type[j], to_next(event), since(event), to_next(closed), since(closed))]
        with np.errstate(invalid="ignore", divide="ignore"):
            days = np.arange(max(0, s - 56), s)
            days = days[self.weekday[days] == date.dayofweek]
            n_open = self.mask[:, days].sum(axis=1)
            cols.append(self.y[:, days].sum(axis=1) / np.where(n_open > 0, n_open, np.nan))
            a, b = max(0, s + step - 364 - 4), max(0, s + step - 364 + 3)  # 7 days centred one year before the target
            n_open = self.cum_open[:, b] - self.cum_open[:, a]
            cols.append((self.cum_y[:, b] - self.cum_y[:, a]) / np.where(n_open > 0, n_open, np.nan))
            now, target = self.h.price[:, s - 1].astype(np.float64), ahead.price[:, j].astype(np.float64)
            cols += [np.round(target / now, 4), np.round(target / self._price_mean(s, 91), 4)]
            cols.append(np.where(np.isfinite(target) & np.isfinite(now), np.sign(target - now), np.nan))
        return np.stack(cols, axis=1).astype(np.float32)

    def rows(self, s: int, steps, ahead: Lookahead, vocab: Vocabulary) -> np.ndarray:
        """(n, len(steps), len(FEATURES)) feature tensor of origin s."""
        codes = vocab.codes(self.h)
        static = self.origin_features(s)
        cats = np.stack([codes[c] for c in STATIC_CATEGORICALS], axis=1)
        out = np.empty((len(self.y), len(steps), len(FEATURES)), np.float32)
        k = static.shape[1]
        m = k + len(TARGET_FEATURES) + len(FUTURE_PRICE_FEATURES)
        out[:, :, :k] = static[:, None, :]
        out[:, :, m:] = cats[:, None, :]
        for i, step in enumerate(steps):
            out[:, i, k:m] = self.target_features(s, step, ahead, codes["cat"])
        return out


def training_origins(cutoff: int, weeks: int, first: int = 57) -> list[int]:
    """Weekly pseudo-origins s with s + 28 ≤ cutoff, on the cutoff's weekday, oldest first (D97, D98)."""
    out = [cutoff - MAX_STEP - 7 * i for i in range(weeks)]
    return sorted(s for s in out if s >= first)


def sampled_steps(s: int, bucket: tuple[int, int], seed: int) -> list[int]:
    """One of the two steps of every weekday in the bucket; the draw depends only on (seed, s, bucket)."""
    lo, hi = bucket
    if hi - lo + 1 != 14:
        raise ValueError("a step bucket covers two weeks")
    second = np.random.default_rng([seed, s, lo]).integers(0, 2, 7)
    return [lo + j + 7 * int(b) for j, b in enumerate(second)]


@dataclass(frozen=True)
class TrainingTable:
    x: np.ndarray  # (rows, len(FEATURES)) float32
    y: np.ndarray  # (rows,) float32
    origin: np.ndarray  # (rows,) int32 pseudo-origin s
    target: np.ndarray  # (rows,) int32 target day s + h
    vocab: Vocabulary


def training_table(history: History, bucket: tuple[int, int], weeks: int, seed: int, source: FeatureSource | None = None) -> TrainingTable:
    """Training rows from the history alone; its last day is the cutoff.

    A row needs an item that has sold by s and a target day inside the fit mask; every target day is
    ≤ cutoff because s + 28 ≤ cutoff.
    """
    src = source or FeatureSource(history)
    vocab = Vocabulary.from_history(history)
    xs, ys, ss, ts = [], [], [], []
    for s in training_origins(src.n_days, weeks):
        steps = sampled_steps(s, bucket, seed)
        x = src.rows(s, steps, src.training_lookahead(s, bucket[1]), vocab)
        cols = np.array([s + h - 1 for h in steps])
        ok = src.eligible(s)[:, None] & src.mask[:, cols]
        xs.append(x[ok])
        ys.append(src.y[:, cols][ok].astype(np.float32))
        ss.append(np.full(int(ok.sum()), s, np.int32))
        ts.append(np.broadcast_to(cols + 1, ok.shape)[ok].astype(np.int32))
    if not xs:
        raise ValueError(f"no pseudo-origin fits before cutoff {src.n_days}")
    return TrainingTable(np.concatenate(xs), np.concatenate(ys), np.concatenate(ss), np.concatenate(ts), vocab)
