"""Feature families, bucket rules and leakage of the ML feature builder (D97-D99)."""

import dataclasses

import numpy as np
import pytest
from helpers import make_backtest_data, synth_item_ids

from dfio.config import load_segment_config
from dfio.evaluation.data import future_at, history_at
from dfio.evaluation.leakage import perturb_future
from dfio.features.builder import (
    BUCKETS, FEATURES, FUTURE_PRICE_FEATURES, FeatureSource, Lookahead, Vocabulary, feature_names,
    sampled_steps, training_origins, training_table,
)  # fmt: skip

SEG = load_segment_config()
T = 520
CLOSED = 330  # 0-based column, i.e. day 331
F = {name: i for i, name in enumerate(FEATURES)}


def panel(seed=0):
    rng = np.random.default_rng(seed)
    s = rng.poisson(rng.uniform(0.3, 4, (6, 1)), (6, T))
    s[:, 0] = 1
    s[1, 300:] = 0  # last sale on day 300 (forced below), then a long zero run
    s[1, 299] = 2
    s[2, :] = 0
    s[2, 399] = 5  # sells exactly once, on day 400
    s[:, CLOSED] = 0
    price = np.full((6, T), 2.0)
    price[0, 350:] = 1.0  # day 351: price halves
    price[3, 410:] = 4.0  # day 411: price doubles
    return make_backtest_data(s, closed_days=[CLOSED], price=price)


DATA = panel()


def source(day, data=DATA):
    sl = history_at(data, day, "base", SEG)
    return FeatureSource(sl.history), sl


def feat(day, steps=(1,), data=DATA, bucket=BUCKETS[0]):
    src, sl = source(day, data)
    ahead = Lookahead.from_future(future_at(data, day, 28, sl.rows), bucket[1])
    x = src.rows(day, list(steps), ahead, Vocabulary.from_history(sl.history))
    return x, list(sl.history.item_ids)


def value(day, item, name, step=1, **kw):
    x, ids = feat(day, (step,), **kw)
    return x[ids.index(item), 0, F[name]]


ITEMS = synth_item_ids(6)  # ITEMS[r] = matrix row r of panel()
ROW = {i: r for r, i in enumerate(DATA.items)}  # the panel sorts items by name
ZERO, ONCE = ITEMS[1], ITEMS[2]


def test_levels_and_recent_days():
    y = DATA.sales[ROW[ITEMS[0]]].astype(float)
    assert value(300, ITEMS[0], "mean_7") == pytest.approx(y[293:300].mean())
    assert value(300, ITEMS[0], "mean_91") == pytest.approx(y[209:300].mean())
    assert value(300, ITEMS[0], "last_1") == y[299] and value(300, ITEMS[0], "last_7") == y[293]
    assert value(300, ITEMS[0], "std_28") == pytest.approx(y[272:300].std(), rel=1e-5)
    assert value(300, ITEMS[0], "max_28") == y[272:300].max()
    # a closed day is not an open day: day 331 is excluded from the mean
    window = np.r_[y[324:330], y[331:331]]
    assert value(331, ITEMS[0], "mean_7") == pytest.approx(window.sum() / 6)
    assert np.isnan(value(331, ITEMS[0], "last_1"))


def test_ewma_matches_a_hand_loop():
    y, m = DATA.sales[ROW[ITEMS[0]]].astype(float), ~DATA.closed
    level = y[0]
    for t in range(1, 340):
        if m[t]:
            level += 0.1 * (y[t] - level)
    assert value(340, ITEMS[0], "ewma_10") == pytest.approx(level, rel=1e-6)


def test_days_since_sale_and_zero_run_at_the_edges():
    assert value(300, ZERO, "days_since_sale") == 0  # sold on the origin day itself
    assert value(300, ZERO, "zero_run_open") == 0
    assert value(301, ZERO, "days_since_sale") == 1
    assert (value(330, ZERO, "days_since_sale"), value(330, ZERO, "zero_run_open")) == (30, 30)
    # the closed day 331 counts as a calendar day but does not lengthen the open-day run
    assert (value(331, ZERO, "days_since_sale"), value(331, ZERO, "zero_run_open")) == (31, 30)
    assert (value(340, ZERO, "days_since_sale"), value(340, ZERO, "zero_run_open")) == (40, 39)


def test_gap_ratio_compares_the_run_with_the_usual_gap():
    y = DATA.sales[ROW[ZERO]]
    usual = 300 / (y[:300] > 0).sum()
    assert value(330, ZERO, "gap_ratio") == pytest.approx(30 / usual, rel=1e-5)


def test_item_that_sold_once_and_item_before_its_first_sale():
    _, ids = feat(399)
    assert ONCE not in ids  # first sale on day 400
    assert value(400, ONCE, "age") == 0 and value(400, ONCE, "days_since_sale") == 0
    assert value(420, ONCE, "age") == 20 and value(420, ONCE, "sale_days_364") == 1
    assert value(420, ONCE, "gap_ratio") == pytest.approx(20)  # one open day per selling day before the run


def test_calendar_of_the_target_day():
    day = 300
    for step in (1, 9, 14):
        d = DATA.dates[day + step - 1]
        assert value(day, ITEMS[0], "h", step) == step
        assert value(day, ITEMS[0], "weekday", step) == d.dayofweek and value(day, ITEMS[0], "day", step) == d.day
        assert value(day, ITEMS[0], "snap", step) == (d.day <= 10)
        assert value(day, ITEMS[0], "event_name", step) == {15: 1, 28: 2}.get(d.day, 0)
    # snap x category separates the categories on SNAP days only
    snap_step = next(h for h in range(1, 15) if DATA.dates[day + h - 1].day <= 10)
    x, _ = feat(day, (snap_step,))
    assert len(set(x[:, 0, F["snap_cat"]])) == 3 and (x[:, 0, F["snap_cat"]] > 0).all()


def test_event_distances_only_look_inside_the_bucket():
    day = next(s for s in range(300, 340) if DATA.dates[s - 1].day == 28)  # events on the 28th (day s) and the 15th
    ahead = [h for h in range(1, 29) if DATA.dates[day + h - 1].day == 15][0]
    assert ahead > 14
    assert value(day, ITEMS[0], "days_since_event", 3) == 3
    assert np.isnan(value(day, ITEMS[0], "days_to_event", 3))  # the next event is outside bucket 1
    assert value(day, ITEMS[0], "days_to_event", 15, bucket=BUCKETS[1]) == ahead - 15


def test_bucket_1_does_not_depend_on_the_horizon_of_the_calendar():
    """28-day backtest and 14-day simulation must see the same features at the same review."""
    src, sl = source(300)
    v = Vocabulary.from_history(sl.history)
    a = Lookahead.from_future(future_at(DATA, 300, 28, sl.rows), 14)
    b = Lookahead.from_future(future_at(DATA, 300, 14, sl.rows), 14)
    assert np.array_equal(src.rows(300, range(1, 15), a, v), src.rows(300, range(1, 15), b, v), equal_nan=True)
    with pytest.raises(ValueError, match="needs 28"):
        Lookahead.from_future(future_at(DATA, 300, 14, sl.rows), 28)


def test_closure_distances():
    assert value(325, ITEMS[0], "days_to_closure", 1) == 5  # day 326 -> day 331
    assert value(335, ITEMS[0], "days_since_closure", 1) == 5
    assert value(300, ITEMS[0], "days_since_closure", 1) == 28  # capped


def test_seasonal_features():
    y = DATA.sales[ROW[ITEMS[0]]].astype(float)
    s, h = 450, 5
    target = s + h - 1
    same = [target - 7 * k for k in range(1, 12) if target - 7 * k < s][:8]
    same = [c for c in same if c != CLOSED and c >= s - 56]
    assert value(s, ITEMS[0], "weekday_mean_8w", h) == pytest.approx(y[same].mean())
    assert value(s, ITEMS[0], "yearago_7", h) == pytest.approx(y[target - 364 - 3 : target - 364 + 4].mean())
    assert np.isnan(value(200, ITEMS[0], "yearago_7", h))


def test_price_features():
    cheap, dear = ITEMS[0], ITEMS[3]
    assert value(350, cheap, "price_rel_91") == 1.0 and value(350, cheap, "price_target_rel_now", 1) == 0.5
    assert value(350, cheap, "price_target_change", 1) == -1
    assert value(364, cheap, "price_rel_28") == pytest.approx(1 / 1.5, abs=1e-4)
    assert value(364, cheap, "price_rel_max_364") == 0.5 and value(364, cheap, "days_since_price_change") == 13
    assert value(405, dear, "price_target_change", 5) == 0 and value(405, dear, "price_target_change", 6) == 1


def test_noprice_drops_only_target_day_prices():
    assert set(FEATURES) - set(feature_names(future_price=False)) == set(FUTURE_PRICE_FEATURES)
    assert "price_rel_91" in feature_names(future_price=False) and "snap" in feature_names(future_price=False)
    assert set(FEATURES) - set(feature_names(item_id=False)) == {"item"}


@pytest.mark.parametrize("bucket", BUCKETS)
def test_shuffling_the_future_leaves_every_feature_unchanged(bucket):
    steps = range(bucket[0], bucket[1] + 1)
    a, _ = feat(400, steps, bucket=bucket)
    b, _ = feat(400, steps, data=perturb_future(DATA, 400), bucket=bucket)
    assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("bucket", BUCKETS)
def test_features_do_not_depend_on_the_history_that_follows(bucket):
    """Features of day s read from a longer history equal those from the history truncated at s."""
    s = 400
    long, sl = source(470)
    short, sl_s = source(s)
    v = Vocabulary.from_history(sl_s.history)
    keep = np.isin(sl.history.item_ids, sl_s.history.item_ids)
    steps = range(bucket[0], bucket[1] + 1)
    a = long.rows(s, steps, long.training_lookahead(s, bucket[1]), v)[keep]
    b = short.rows(s, steps, Lookahead.from_future(future_at(DATA, s, 28, sl_s.rows), bucket[1]), v)
    # dept_trend sums over the items of the history at hand; items that have not sold add zero
    assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("bucket", BUCKETS)
def test_training_rows_end_before_the_cutoff(bucket):
    cutoff = 500
    sl = history_at(DATA, cutoff, "base", SEG)
    t = training_table(sl.history, bucket, weeks=30, seed=1)
    assert (t.origin + 28 <= cutoff).all() and t.target.max() <= cutoff
    assert ((t.origin - cutoff) % 7 == 0).all()  # same weekday as the cutoff
    step = t.target - t.origin
    assert step.min() >= bucket[0] and step.max() <= bucket[1]
    assert (t.x[:, F["h"]] == step).all()
    assert CLOSED + 1 not in t.target
    code = t.x[:, F["item"]].astype(int)
    rows = [ROW[t.vocab.item[c]] for c in code]
    assert (t.y == DATA.sales[rows, t.target - 1]).all()
    first = np.array([(DATA.sales[r] > 0).argmax() + 1 for r in rows])
    assert (t.origin >= first).all()


def test_training_table_does_not_see_data_after_the_cutoff():
    a = training_table(history_at(DATA, 450, "base", SEG).history, BUCKETS[1], 20, 1)
    b = training_table(history_at(perturb_future(DATA, 450), 450, "base", SEG).history, BUCKETS[1], 20, 1)
    assert np.array_equal(a.x, b.x, equal_nan=True) and np.array_equal(a.y, b.y)


def test_every_weekday_is_sampled_once():
    for s in range(100, 160, 7):
        for lo, hi in BUCKETS:
            steps = sampled_steps(s, (lo, hi), seed=3)
            assert len(steps) == 7 and {(h - lo) % 7 for h in steps} == set(range(7))
            assert steps == sampled_steps(s, (lo, hi), seed=3)
    assert training_origins(500, 3) == [458, 465, 472]


def test_unseen_items_are_missing_not_miscoded():
    v = Vocabulary.from_history(history_at(DATA, 399, "base", SEG).history)
    later = history_at(DATA, 420, "base", SEG).history
    codes = v.codes(later)["item"]
    assert np.isnan(codes[list(later.item_ids).index(ONCE)]) and np.isfinite(codes).sum() == 5


def test_missing_optional_fields_fail_loudly():
    h = history_at(DATA, 400, "base", SEG).history
    with pytest.raises(ValueError, match="needs History"):
        FeatureSource(dataclasses.replace(h, price=None))
