"""LightGBM forecaster: contract, leakage, out-of-fold residuals, determinism, caching (D95-D109)."""

import dataclasses
import threading

import numpy as np
import pytest
from lgbm_helpers import ANCHOR, FROZEN, SEG, small_config, small_panel

from dfio.config import load_backtest_config, load_lgbm_config
from dfio.evaluation.data import future_at, history_at
from dfio.evaluation.leakage import perturb_future
from dfio.forecasting.base import ForecastSpec, LeakageError, validate_forecast
from dfio.forecasting.heads import WindowDispersionParams
from dfio.forecasting.lgbm import DiskCache, LightGBMForecaster, TrainSpec, history_digests, truncate
from dfio.forecasting.oof import OofForecast, residual_sums, state_dispersions
from dfio.forecasting.registry import build_model, model_fit_masks

BT = load_backtest_config()
SPEC28 = ForecastSpec.build(28, BT.quantiles, BT.windows)
SPEC14 = ForecastSpec.build(14, BT.quantiles, [w for w in BT.windows if w.length <= 14])
DATA = small_panel()


def make(cache, **kw):
    return LightGBMForecaster(config=small_config(cache), segment_config=SEG, **kw)


def forecast(model, day, spec=SPEC28, data=DATA):
    sl = history_at(data, day, "base", SEG)
    return model.fit_predict(sl.history, future_at(data, day, spec.horizon, sl.rows), spec), sl


def same(a, b):
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("mean", "q", "window_mean", "window_q"))


@pytest.fixture(scope="module")
def warm(tmp_path_factory):
    model = make(tmp_path_factory.mktemp("cache"))
    fc, sl = forecast(model, ANCHOR)
    model.first_oof = model.last_oof  # later tests forecast with the same model and overwrite last_oof
    return model, fc, sl


def test_output_contract(warm):
    model, fc, sl = warm
    validate_forecast(fc, len(sl.rows), future_at(DATA, ANCHOR, 28, sl.rows), SPEC28, "lgbm")
    assert fc.mean.sum() > 0 and (fc.window_q[:, 4, 4] > 0).any()
    assert np.allclose(fc.window_mean[:, 0], fc.mean[:, :7].sum(axis=1), rtol=1e-5)


@pytest.mark.parametrize("day", [ANCHOR, ANCHOR + 14])
def test_shuffling_the_future_changes_nothing(warm, tmp_path, day):
    """Bit-identical forecasts from cold caches when every sale after the origin is replaced."""
    a, _ = forecast(make(tmp_path / "a"), day)
    b, _ = forecast(make(tmp_path / "b"), day, data=perturb_future(DATA, day))
    assert same(a, b)


def test_changed_past_changes_the_forecast(warm):
    model, fc, _ = warm
    sales = DATA.sales.copy()
    sales[0, ANCHOR - 40 : ANCHOR] += 5
    other, _ = forecast(model, ANCHOR, data=DATA.replace_sales(sales))  # same cache directory: the keys must differ
    assert not same(fc, other)


def test_out_of_fold_forecasts_only_use_the_past(warm):
    model, _, sl = warm
    oof = model.first_oof
    cfg = model.cfg
    assert {f.first_step for f in oof} == {1, 15}
    for f in oof:
        assert f.cutoff <= f.origin < ANCHOR and f.cutoff == cfg.cutoff(f.origin)
        assert f.origin - f.cutoff < cfg.step_days  # exactly as stale as a real weekly review
        assert f.origin + f.last_step <= ANCHOR
        assert ((sl.history.sales[f.rows, : f.origin] > 0).any(axis=1)).all()
    assert min(f.origin for f in oof) == ANCHOR - cfg.pseudo_days


def test_out_of_fold_means_equal_real_forecasts_made_on_that_day(warm, tmp_path):
    """The residual forecast of Sunday s is what the forecaster would have issued on s."""
    model, _, sl = warm
    fc, sl_s = forecast(make(tmp_path), 328)
    f = next(f for f in model.first_oof if f.origin == 328 and f.first_step == 1)
    assert list(sl.history.item_ids[f.rows]) == list(sl_s.history.item_ids)
    open_days = ~DATA.closed[328:342]
    assert np.array_equal(f.mean[:, open_days], fc.mean[:, :14][:, open_days])
    assert np.array_equal(f.dormant, sl_s.dormant_at_origin)


def test_residuals_after_the_origin_are_refused():
    ok = OofForecast(10, 8, 1, np.array([0]), np.ones((1, 14)), np.array([False]))
    sales, valid = np.ones((1, 40)), np.ones((1, 40), bool)
    assert residual_sums([ok], sales, valid, 24, 0, 7, True)[0].count[0] == 1
    with pytest.raises(LeakageError, match="after the origin"):
        residual_sums([ok], sales, valid, 23, 0, 7, True)
    with pytest.raises(LeakageError, match="trained after"):
        residual_sums([dataclasses.replace(ok, cutoff=11)], sales, valid, 24, 0, 7, True)


def test_weekly_reviews_reuse_the_model_of_the_last_cutoff(warm, monkeypatch):
    model, _, _ = warm
    cfg = load_lgbm_config()
    assert [cfg.cutoff(d) for d in (1549, 1556, 1570, 1577, 1548 - 6, 1185)] == [1549, 1549, 1549, 1577, 1521, 1185]
    with pytest.raises(ValueError, match="weekday"):
        cfg.cutoff(1550)
    monkeypatch.setattr("dfio.forecasting.lgbm.train_model", lambda *a: pytest.fail("a weekly review must not retrain"))
    forecast(model, ANCHOR + 7, SPEC14)


def test_14_day_and_28_day_forecasts_agree(warm):
    model, fc, _ = warm
    short, _ = forecast(model, ANCHOR, SPEC14)
    assert np.array_equal(short.mean, fc.mean[:, :14]) and np.array_equal(short.q, fc.q[:, :14])
    names28 = [(b.name, b.block) for b in SPEC28.blocks]
    for i, b in enumerate(SPEC14.blocks):
        assert np.array_equal(short.window_q[:, i], fc.window_q[:, names28.index((b.name, b.block))])


def test_one_process_and_two_processes_are_bit_identical(warm, tmp_path):
    model, fc, sl = warm
    par = LightGBMForecaster(config=dataclasses.replace(small_config(tmp_path), processes=2), segment_config=SEG)
    fc2, _ = forecast(par, ANCHOR)
    assert same(fc, fc2)
    files = [sorted((m.cfg.cache_dir / "models").iterdir()) for m in (model, par)]
    names = [{f.name for f in fs} for fs in files]
    assert names[1] <= names[0] and len(names[1]) == 6  # cutoffs 300, 328, 356 x 2 buckets
    for f in files[1]:
        assert f.read_bytes() == (model.cfg.cache_dir / "models" / f.name).read_bytes()


def test_warm_cache_equals_cold_cache(warm):
    model, fc, _ = warm
    again, _ = forecast(LightGBMForecaster(config=model.cfg, segment_config=SEG), ANCHOR)
    assert same(fc, again)


def test_cache_lock_makes_a_second_holder_wait(tmp_path):
    """Same guarantee on macOS / Linux (fcntl) and Windows (msvcrt)."""
    events, held = [], threading.Event()

    def second():
        held.wait(10)
        with DiskCache(tmp_path).lock():
            events.append("second")

    worker = threading.Thread(target=second)
    worker.start()
    with DiskCache(tmp_path).lock():
        held.set()
        worker.join(0.5)
        assert worker.is_alive() and events == []
        events.append("first")
    worker.join(10)
    assert events == ["first", "second"]


def test_cache_key_covers_threads_params_and_features():
    s = TrainSpec({"num_threads": 4, "num_leaves": 31}, 100, (1, 14), ("h",), 104, 1)
    keys = {
        s.key(),
        dataclasses.replace(s, params={"num_threads": 8, "num_leaves": 31}).key(),
        dataclasses.replace(s, params={"num_threads": 4, "num_leaves": 63}).key(),
        dataclasses.replace(s, rounds=200).key(),
        dataclasses.replace(s, features=("h", "snap")).key(),
        dataclasses.replace(s, bucket=(15, 28)).key(),
    }
    assert len(keys) == 6


def test_digest_of_a_day_is_the_same_from_a_longer_history():
    long = history_at(DATA, 400, "base", SEG).history
    short = history_at(DATA, 300, "base", SEG).history
    assert len(long.item_ids) == len(short.item_ids) + 1  # item 7 enters on day 311
    assert history_digests(long, [300, 400])[300] == history_digests(short, [300])[300]
    cut = truncate(long, 300)
    assert np.array_equal(cut.sales, short.sales) and np.array_equal(cut.fit_mask, short.fit_mask)
    assert list(cut.item_ids) == list(short.item_ids) and np.array_equal(cut.price, short.price)


def test_noprice_ignores_future_prices_but_keeps_events(tmp_path):
    changed = dataclasses.replace(DATA, price=DATA.price.copy())
    changed.price[:, ANCHOR:] *= 0.5
    a, _ = forecast(make(tmp_path, future_price=False), ANCHOR)
    b, _ = forecast(make(tmp_path, future_price=False), ANCHOR, data=changed)
    assert same(a, b)
    m = make(tmp_path, future_price=False)
    assert "event_name" in m.features and "snap" in m.features and "price_target_rel_now" not in m.features


# ------------------------------------------------------------------ dispersion


def _oof(mean, dormant, origins=(7, 14, 21)):
    rows = np.arange(len(mean))
    return [OofForecast(s, 7, 1, rows, np.repeat(np.asarray(mean, float)[:, None], 14, axis=1), np.asarray(dormant)) for s in origins]


def test_residual_sums_by_hand():
    sales = np.zeros((2, 35))
    sales[0, 7:14] = 2
    sales[1, 10] = 7
    valid = np.ones((2, 35), bool)
    valid[0, 7] = False  # masked day: zero in both the actual and the forecast
    oof = _oof([1.0, 0.5], [False, True], origins=(7,))
    awake, asleep = residual_sums(oof, sales, valid, 35, 0, 7, windowed=True)
    assert (awake.num[0], awake.den[0], awake.count[0]) == ((12 - 6) ** 2, 6, 1)
    assert (asleep.num[1], asleep.den[1]) == ((7 - 3.5) ** 2, 3.5)
    assert awake.den[1] == 0 and asleep.den[0] == 0
    daily, _ = residual_sums(oof, sales, valid, 35, 0, 7, windowed=False)
    assert (daily.num[0], daily.den[0], daily.count[0]) == (6, 6, 6)


def test_dormant_items_get_the_pooled_dispersion_of_their_state():
    rng = np.random.default_rng(1)
    n = 40
    sales = rng.poisson(2.0, (n, 60)).astype(float)
    dormant = np.arange(n) < 20
    sales[:20] = 0
    sales[:4, 7:35] = 5  # a fifth of the dormant items restart
    mean = np.where(dormant, 1.0, 2.0)
    d, w = state_dispersions(
        _oof(mean, dormant), sales, np.ones(sales.shape, bool), np.full(n, "FOODS"), dormant, 60, SPEC14, (1.0, 50.0), WindowDispersionParams()
    )
    assert len(np.unique(d[:20])) == 1 and len(np.unique(w[:20, 0])) == 1
    block = [(b.name, b.block) for b in SPEC14.blocks].index(("14d", 1))
    expected = (4 * (70 - 14) ** 2 + 16 * 14**2) / (20 * 14)  # three identical Sundays, 4 restarts of 20
    expected3 = sum(((sales[:20, s : s + 14].sum(axis=1) - 14) ** 2).sum() for s in (7, 14, 21)) / (3 * 20 * 14)
    assert w[0, block] == pytest.approx(expected3) and expected3 > 0.5 * expected
    assert w[0, block] > 5 * np.median(w[20:, block])
    assert (w >= d[:, None] - 1e-12).all()


def test_dispersion_falls_back_without_dormant_evidence():
    n = 5
    sales = np.random.default_rng(0).poisson(2.0, (n, 60)).astype(float)
    args = (sales, np.ones(sales.shape, bool), np.full(n, "FOODS"))
    oof = _oof(np.full(n, 2.0), np.zeros(n, bool))
    d0, w0 = state_dispersions(oof, *args, np.zeros(n, bool), 60, SPEC14, (1.0, 50.0), WindowDispersionParams())
    d1, w1 = state_dispersions(oof, *args, np.ones(n, bool), 60, SPEC14, (1.0, 50.0), WindowDispersionParams())
    assert np.array_equal(d0, d1) and np.array_equal(w0, w1) and np.isfinite(w1).all()


def test_in_sample_residuals_are_too_small(warm):
    """Why D101 exists: the model fits its own training targets better than unseen days."""
    from dfio.features.builder import BUCKETS, training_table
    from dfio.forecasting.lgbm import TrainedModel, train_model

    h = history_at(DATA, 356, "base", SEG).history
    params = {**small_config("x").base_params, "num_leaves": 31, "min_data_in_leaf": 5}
    m = TrainedModel.loads(train_model(truncate(h, 300), TrainSpec(params, 150, BUCKETS[0], warm[0].features, 20, 1)))
    seen = training_table(truncate(h, 300), BUCKETS[0], 20, 1)
    later = training_table(h, BUCKETS[0], 4, 1)  # target days 307 .. 342, cutoff 300
    f_in, f_out = m.predict(seen.x), m.predict(later.x)
    assert ((seen.y - f_in) ** 2).sum() / f_in.sum() < 0.7 * ((later.y - f_out) ** 2).sum() / f_out.sum()


# ------------------------------------------------------------------ registry


def test_registry_builds_both_variants(monkeypatch):
    cfg = dataclasses.replace(load_lgbm_config(), frozen=FROZEN)
    monkeypatch.setattr("dfio.forecasting.lgbm.load_lgbm_config", lambda: cfg)
    a, b = build_model("lgbm", BT), build_model("lgbm_noprice", BT)
    assert a.name == "lgbm" and b.name == "lgbm_noprice" and len(a.features) == len(b.features) + 3
    assert model_fit_masks("lgbm_noprice", BT) == ("base",)


def test_unfrozen_config_cannot_forecast(monkeypatch):
    monkeypatch.setattr(
        "dfio.forecasting.lgbm.load_lgbm_config", lambda: dataclasses.replace(load_lgbm_config(), frozen=None)
    )
    with pytest.raises(ValueError, match="tune-lgbm"):
        build_model("lgbm", BT)
