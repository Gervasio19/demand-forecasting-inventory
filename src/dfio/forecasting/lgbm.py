"""Global LightGBM forecaster behind the common interface (D95–D102, D109).

``fit_predict(history, future, spec)`` is a pure function of its arguments:

1. the training cutoff is the latest grid day ≤ the origin (``LgbmConfig.cutoff``), so a backtest
   origin trains its own model and the three weekly reviews after it reuse it;
2. the mean comes from one Tweedie model per step bucket;
3. dispersions come from out-of-fold forecasts of the past 52 Sundays, each made by the model of the
   latest cutoff ≤ that Sunday (``oof.state_dispersions``);
4. the shared NB1 heads turn mean and dispersion into quantiles.

Models, out-of-fold means and dormant states are cached on disk. Keys are hashes of the data up to
the relevant day, the parameters, the library version and the feature code: a changed past changes
the key, a changed future does not. A cold cache only costs time.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import lightgbm as lgb
import numpy as np

from dfio.config import FrozenParams, LgbmConfig, SegmentConfig, load_lgbm_config, load_segment_config
from dfio.evaluation.masks import causal_dormant
from dfio.features import builder
from dfio.features.builder import BUCKETS, CATEGORICAL, FEATURES, FeatureSource, Lookahead, Vocabulary, feature_names, training_table
from dfio.forecasting.base import Forecast, Forecaster, ForecastSpec, FutureCalendar, History
from dfio.forecasting.heads import WindowDispersionParams, distribution_forecast
from dfio.forecasting.hurdle import HurdleParams, hurdle_window_quantiles
from dfio.forecasting.oof import OofForecast, state_dispersions

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

_CODE = hashlib.sha256(Path(builder.__file__).read_bytes()).hexdigest()[:16]


@dataclass(frozen=True)
class TrainSpec:
    """Everything besides the data that determines a trained model."""

    params: dict
    rounds: int
    bucket: tuple[int, int]
    features: tuple[str, ...]
    weeks: int
    seed: int

    def key(self) -> str:
        body = [sorted(self.params.items()), self.rounds, self.bucket, self.features, self.weeks, self.seed]
        return json.dumps([body, lgb.__version__, np.__version__, _CODE], default=list)


@dataclass(frozen=True)
class TrainedModel:
    booster: lgb.Booster
    vocab: Vocabulary
    features: tuple[str, ...]
    num_threads: int

    def predict(self, x: np.ndarray, num_iteration: int | None = None) -> np.ndarray:
        """Mean forecast from rows laid out as ``builder.FEATURES``."""
        cols = [FEATURES.index(f) for f in self.features]
        return self.booster.predict(x[:, cols], num_threads=self.num_threads, num_iteration=num_iteration)

    def dumps(self) -> str:
        v = self.vocab
        return json.dumps(
            {
                "vocab": [v.item, v.dept, v.cat],
                "features": self.features,
                "num_threads": self.num_threads,
                "model": self.booster.model_to_string(),
            }
        )

    @classmethod
    def loads(cls, text: str) -> TrainedModel:
        raw = json.loads(text)
        return cls(
            lgb.Booster(model_str=raw["model"]), Vocabulary(*map(tuple, raw["vocab"])), tuple(raw["features"]), raw["num_threads"]
        )


def train_model(history: History, spec: TrainSpec) -> str:
    """Train one bucket model on a history that ends at the cutoff; returns the serialised model."""
    table = training_table(history, spec.bucket, spec.weeks, spec.seed)
    cols = [FEATURES.index(f) for f in spec.features]
    x = table.x[:, cols]
    y, vocab = table.y, table.vocab
    del table
    data = lgb.Dataset(
        x,
        y,
        feature_name=list(spec.features),
        categorical_feature=[f for f in CATEGORICAL if f in spec.features],
        params={**spec.params, "verbose": -1},
        free_raw_data=True,
    )
    booster = lgb.train({**spec.params, "verbose": -1}, data, num_boost_round=spec.rounds)
    return TrainedModel(booster, vocab, spec.features, int(spec.params["num_threads"])).dumps()


def truncate(history: History, day: int) -> History:
    """The history as it stood at the close of ``day``: earlier columns, items that had sold by then."""
    rows = np.flatnonzero((history.sales[:, :day] > 0).any(axis=1))
    return History.build(
        history.item_ids[rows], history.cat_ids[rows], history.dates[:day], history.sales[rows, :day], history.fit_mask[rows, :day],
        dept_ids=history.dept_ids[rows], price=history.price[rows, :day], days=history.days[:day],
    )  # fmt: skip


def history_digests(history: History, days: list[int]) -> dict[int, bytes]:
    """Hash of everything known at the close of each requested day.

    The hash of day s covers only items that had sold by s, so it is the same whether it is computed
    from the history of day s or from a longer one.
    """
    wanted, out = set(days), {}
    first = np.where((history.sales > 0).any(axis=1), (history.sales > 0).argmax(axis=1), history.sales.shape[1])
    d = history.days
    h = hashlib.sha256()
    price = np.ascontiguousarray(history.price)
    for j in range(max(wanted)):
        for i in np.flatnonzero(first == j):  # an item enters with its full past
            h.update(f"{history.item_ids[i]}|{history.dept_ids[i]}|{history.cat_ids[i]}".encode())
            h.update(price[i, :j].tobytes())
        rows = first <= j
        for a in (history.sales, history.fit_mask, price):
            h.update(a[rows, j].tobytes())
        h.update(f"{history.dates[j].value}|{d.is_closed[j]}|{d.snap[j]}|{d.event_name[j]}|{d.event_type[j]}".encode())
        if j + 1 in wanted:
            out[j + 1] = h.copy().digest()
    return out


def _acquire(fh) -> None:
    """Exclusive lock on an open file; waits as long as another handle holds it."""
    if fcntl is not None:
        fcntl.flock(fh, fcntl.LOCK_EX)
        return
    while True:  # msvcrt's own blocking mode gives up after 10 seconds
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except PermissionError:  # held by another handle
            time.sleep(0.2)


def _release(fh) -> None:
    if fcntl is not None:
        fcntl.flock(fh, fcntl.LOCK_UN)
    else:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


class DiskCache:
    """Content-addressed files with atomic writes and one lock for expensive work."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, kind: str, *parts) -> Path:
        h = hashlib.sha256()
        for p in parts:
            b = p if isinstance(p, bytes) else str(p).encode()
            h.update(len(b).to_bytes(8, "little") + b)
        return self.root / kind / h.hexdigest()[:40]

    @staticmethod
    def write(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def array(self, path: Path, compute) -> np.ndarray:
        if not path.is_file():
            a = np.ascontiguousarray(compute())
            head = json.dumps([a.dtype.str, a.shape]).encode()
            self.write(path, len(head).to_bytes(4, "little") + head + a.tobytes())
        raw = path.read_bytes()
        n = int.from_bytes(raw[:4], "little")
        dtype, shape = json.loads(raw[4 : 4 + n])
        return np.frombuffer(raw, dtype=dtype, offset=4 + n).reshape(shape)

    @contextlib.contextmanager
    def lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "lock").open("w") as fh:
            _acquire(fh)
            try:
                yield
            finally:
                _release(fh)


class LightGBMForecaster(Forecaster):
    name = "lgbm"

    def __init__(
        self,
        future_price: bool = True,
        dispersion_window: int = 364,  # accepted for the registry; the residual span is pseudo_days (D101)
        dispersion_clip=(1.0, 50.0),
        window_head: str = "nb1_window",
        window_params: dict | WindowDispersionParams | None = None,
        config: LgbmConfig | None = None,
        segment_config: SegmentConfig | None = None,
        frozen: FrozenParams | None = None,
        dormant_head: str | None = None,  # None = the version selected in configs/lgbm.yaml (D119)
        hurdle_params: HurdleParams | None = None,
    ):
        self.cfg = config or load_lgbm_config()
        self.seg = segment_config or load_segment_config()
        self.frozen = frozen or self.cfg.frozen
        if self.frozen is None:
            raise ValueError("configs/lgbm.yaml has no frozen hyperparameters yet: run `python -m dfio tune-lgbm` first (D103)")
        if window_head != "nb1_window":
            raise ValueError("lgbm always uses out-of-fold window dispersions (window_head nb1_window)")
        self.features = feature_names(future_price=future_price, item_id=self.frozen.item_id)
        self.clip = tuple(dispersion_clip)
        self.window_params = (
            window_params if isinstance(window_params, WindowDispersionParams) else WindowDispersionParams.from_dict(window_params)
        )
        self.dormant_head = dormant_head or self.cfg.dormant_head
        if self.dormant_head not in ("base", "hurdle"):
            raise ValueError(f"unknown dormant_head {self.dormant_head!r}")
        self.hurdle_params = hurdle_params or HurdleParams()
        self.cache = DiskCache(self.cfg.cache_dir)
        self._models: dict[Path, TrainedModel] = {}

    # ----------------------------------------------------------------- models

    def train_spec(self, bucket_index: int) -> TrainSpec:
        return TrainSpec(
            {**self.cfg.base_params, **self.frozen.params},
            self.frozen.rounds[bucket_index],
            BUCKETS[bucket_index],
            self.features,
            self.cfg.train_weeks,
            self.cfg.train_seed,
        )

    def _model_path(self, digest: bytes, bucket_index: int) -> Path:
        return self.cache.path("models", digest, self.train_spec(bucket_index).key())

    def ensure_models(self, history: History, cutoffs: list[int], buckets: list[int], digests: dict[int, bytes]) -> None:
        """Train every missing (cutoff, bucket) model, ``cfg.processes`` at a time."""

        def missing():
            return [(c, b) for c in cutoffs for b in buckets if not self._model_path(digests[c], b).is_file()]

        if not missing():
            return
        with self.cache.lock():  # another process may have trained them while this one waited
            todo = missing()
            if self.cfg.processes <= 1 or len(todo) <= 1:
                for c, b in todo:
                    self.cache.write(self._model_path(digests[c], b), train_model(truncate(history, c), self.train_spec(b)).encode())
                return
            with ProcessPoolExecutor(self.cfg.processes, mp_context=mp.get_context("spawn")) as pool:
                pending = []
                for c, b in todo:
                    pending.append((c, b, pool.submit(_train_job, self.cfg.cache_dir, truncate(history, c), self.train_spec(b), self._model_path(digests[c], b))))
                    if len(pending) >= 2 * self.cfg.processes:  # bound the histories in flight
                        pending.pop(0)[2].result()
                for _, _, job in pending:
                    job.result()

    def load_model(self, digest: bytes, bucket_index: int) -> TrainedModel:
        path = self._model_path(digest, bucket_index)
        if path not in self._models:
            self._models[path] = TrainedModel.loads(path.read_text())
        return self._models[path]

    # ----------------------------------------------------------------- forecasts

    def fit_predict(self, history: History, future: FutureCalendar, spec: ForecastSpec) -> Forecast:
        t = history.sales.shape[1]
        if spec.horizon not in (14, 28):
            raise ValueError("lgbm forecasts 14 or 28 days (whole step buckets)")
        buckets = [0] if spec.horizon == 14 else [0, 1]
        sundays = [s for s in range(t - self.cfg.pseudo_days, t, 7)]
        plan = [(s, b) for s in sundays for b in buckets if s + BUCKETS[b][1] <= t]
        cutoffs = sorted({self.cfg.cutoff(s) for s, _ in plan} | {self.cfg.cutoff(t)})
        digests = history_digests(history, sorted({t, *cutoffs, *(s for s, _ in plan)}))
        self.ensure_models(history, cutoffs, buckets, digests)
        src = _Lazy(lambda: FeatureSource(history))
        first_sale = np.where((history.sales > 0).any(axis=1), (history.sales > 0).argmax(axis=1) + 1, t + 1)

        def mean_at(s: int, b: int, ahead: Lookahead, rows: np.ndarray) -> np.ndarray:
            path = self.cache.path(
                "means", digests[s], self._model_path(digests[self.cfg.cutoff(s)], b).name,
                ahead.price[rows].tobytes(), *(a.tobytes() for a in (ahead.is_closed, ahead.snap, ahead.event_name, ahead.event_type)),
            )  # fmt: skip

            def compute():
                model = self.load_model(digests[self.cfg.cutoff(s)], b)
                steps = range(BUCKETS[b][0], BUCKETS[b][1] + 1)
                x = src().rows(s, steps, ahead, model.vocab)[rows]
                return model.predict(x.reshape(-1, x.shape[2])).reshape(len(rows), len(steps)).astype(np.float32)

            return self.cache.array(path, compute)

        def dormant_at(s: int, rows: np.ndarray) -> np.ndarray:
            path = self.cache.path("dormant", digests[s], repr(self.seg))
            return self.cache.array(
                path,
                lambda: causal_dormant(
                    _index(history.item_ids[rows]), history.dates[:s], history.sales[rows, :s].astype(np.int32), history.days.is_closed[:s], self.seg
                )[1],
            )

        oof = []
        for s, b in plan:
            rows = np.flatnonzero(first_sale <= s)
            mean = mean_at(s, b, _past_lookahead(history, s, BUCKETS[b][1]), rows)
            oof.append(OofForecast(s, self.cfg.cutoff(s), BUCKETS[b][0], rows, mean, dormant_at(s, rows)))
        everyone = np.arange(len(history.item_ids))
        mean = np.concatenate([mean_at(t, b, Lookahead.from_future(future, BUCKETS[b][1]), everyone) for b in buckets], axis=1)
        dormant = dormant_at(t, everyone)
        d, window_d = state_dispersions(
            oof, history.sales, history.fit_mask, history.cat_ids, dormant, t, spec, self.clip, self.window_params
        )
        self.last_oof = oof  # inspected by tests and the explanation step
        fc = distribution_forecast(mean, d, future, spec, "nb1", window_d)
        if self.dormant_head == "base":
            return fc
        window_q = hurdle_window_quantiles(
            fc.window_q, fc.window_mean, oof, history.sales, history.fit_mask, history.cat_ids, dormant, t, spec, self.hurdle_params, fc.window_dist
        )
        return replace(fc, window_q=window_q)

    def with_config(self, **changes) -> LightGBMForecaster:
        """Same forecaster with another ``LgbmConfig`` field (tests)."""
        out = LightGBMForecaster(
            "price_target_rel_now" in self.features, dispersion_clip=self.clip, window_params=self.window_params,
            config=replace(self.cfg, **changes), segment_config=self.seg, frozen=self.frozen,
            dormant_head=self.dormant_head, hurdle_params=self.hurdle_params,
        )  # fmt: skip
        out.name = self.name
        return out


def _train_job(cache_dir: Path, history: History, spec: TrainSpec, path: Path) -> None:
    DiskCache(cache_dir).write(path, train_model(history, spec).encode())


def _past_lookahead(history: History, s: int, last_step: int) -> Lookahead:
    """Calendar and prices of days s + 1 .. s + last_step, all inside the history."""
    k, d = slice(s, s + last_step), history.days
    return Lookahead(history.dates[k], d.is_closed[k], d.snap[k], d.event_name[k], d.event_type[k], history.price[:, k])


def _index(ids: np.ndarray):
    import pandas as pd

    return pd.Index(ids.astype(str), name="item_id")


class _Lazy:
    """Build the feature source only if some forecast is not cached yet."""

    def __init__(self, build):
        self._build, self._value = build, None

    def __call__(self):
        if self._value is None:
            self._value = self._build()
        return self._value
