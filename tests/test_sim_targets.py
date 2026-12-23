"""Weekly targets: causality, eligibility, closure days, parallel = serial, Phase 3 consistency."""

import dataclasses

import numpy as np
import pytest
from helpers import make_backtest_data

from dfio.config import load_backtest_config, load_segment_config, load_simulation_config
from dfio.evaluation.leakage import perturb_future
from dfio.simulation.targets import build_inputs, crosscheck_phase3, targets_frame

SEG, BT = load_segment_config(), load_backtest_config()
CFG = dataclasses.replace(load_simulation_config(), first_review=150, last_review=192, n_jobs=1)  # 7 reviews
CLOSED = 170  # 0-based day index


def panel(n_items=6, n_days=206, seed=1):
    rng = np.random.default_rng(seed)
    s = rng.poisson(rng.uniform(0.3, 4, (n_items, 1)), (n_items, n_days))
    s[:, 0] = 1
    s[4, :160] = 0  # first sale on d_161 -> enters at the review of d_164
    s[4, 160] = 3
    s[5, :] = 0  # sells only after the last review: never enters
    s[5, 200] = 2
    s[:, CLOSED] = 0
    return make_backtest_data(s, closed_days=[CLOSED], launch_day={4: 150})


@pytest.fixture(scope="module")
def inputs():
    return build_inputs(panel(), CFG, BT, SEG)


def test_eligibility_is_causal(inputs):
    assert len(inputs.items) == 5 and inputs.n_never_entered == 1
    assert inputs.entry.tolist() == [0, 0, 0, 2, 0]  # d_164; the panel sorts items by name
    late = inputs.items.tolist().index("HOBBIES_1_004")
    for s in inputs.targets.values():
        assert (s[:, late, :2] == 0).all()
    data = panel()
    assert inputs.excluded_units == data.sales[late, 150:164].sum() + data.sales[5, 150:206].sum()


def test_alignment_of_demand_and_windows(inputs):
    data = panel()
    assert inputs.dates[0] == data.dates[150] and len(inputs.dates) == CFG.last_day - 150
    assert (inputs.demand[0] == data.sales[0, 150:206]).all()
    assert inputs.window_demand[1, 3] == data.sales[1, 171:185].sum()  # review d_171 -> d_172 .. d_185
    assert inputs.closed[CLOSED - 150] and inputs.closed.sum() == 1


def test_targets_are_monotone_in_the_level(inputs):
    for s in inputs.targets.values():
        assert (np.diff(s, axis=0) >= 0).all() and s.sum() > 0


def test_targets_do_not_depend_on_the_future(inputs):
    """Randomising sales after the third review leaves the first three targets unchanged."""
    data = panel()
    shuffled = perturb_future(data, CFG.reviews[2])
    shuffled.sales[:, data.closed] = 0
    other = build_inputs(shuffled, CFG, BT, SEG)
    pos = [list(other.items).index(i) for i in inputs.items]
    for name in CFG.drivers:
        assert np.array_equal(inputs.targets[name][:, :, :3], other.targets[name][:, pos, :3])
        assert not np.array_equal(inputs.targets[name], other.targets[name][:, pos])


def test_parallel_equals_serial(inputs):
    par = build_inputs(panel(), dataclasses.replace(CFG, n_jobs=2), BT, SEG)
    for name in CFG.drivers:
        assert np.array_equal(par.targets[name], inputs.targets[name])
    assert np.array_equal(par.dormant, inputs.dormant)


def test_simulation_cannot_reach_past_the_data():
    with pytest.raises(ValueError, match="holdout"):
        build_inputs(panel(n_days=205), CFG, BT, SEG)


def test_targets_match_the_backtest_at_shared_origins(inputs, tmp_path):
    from dfio.evaluation.backtest import run_backtest
    from dfio.evaluation.origins import OriginSchedule
    from dfio.forecasting.base import ForecastSpec
    from dfio.forecasting.registry import build_model

    spec = ForecastSpec.build(28, BT.quantiles, BT.windows)
    models = {m: build_model(m, BT) for m in CFG.drivers}
    run_backtest(
        panel(), OriginSchedule((150, 178), 28, 207), spec, models, {m: ("base",) for m in models}, SEG, tmp_path, lambda *_: None
    )
    res = crosscheck_phase3(inputs, tmp_path, "base")
    assert set(res) == set(CFG.drivers)
    assert all(r == {"compared": 5 * (4 + 5), "mismatches": 0} for r in res.values())
    bad = dataclasses.replace(inputs, targets={k: v + 1 for k, v in inputs.targets.items()})
    assert crosscheck_phase3(bad, tmp_path, "base")["ses"]["mismatches"] == 45


def test_targets_frame_has_one_row_per_entered_item_review(inputs):
    df = targets_frame(inputs)
    assert len(df) == 4 * (4 * 7 + 5)
    assert not df.duplicated(["driver", "review", "item_id"]).any()
