"""Integration: Phase 7 inputs on the real CA_1 data. Skipped without the earlier outputs.

Checks identities only and prints no policy result. The full L = 7 regression against Phase 6 runs
inside every `python -m dfio stress`.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from stress_helpers import scramble_after

from dfio.config import (
    load_backtest_config, load_cost_config, load_data_config, load_lgbm_config, load_policy_config, load_segment_config, load_simulation_config,
    load_stress_config,
)  # fmt: skip
from dfio.evaluation import known as known_module
from dfio.evaluation.data import history_at
from dfio.evaluation.known import load_known_inputs
from dfio.forecasting.frozen import model_remap
from dfio.forecasting.registry import build_model
from dfio.inventory.stress_policies import planner_weights, stress_targets
from dfio.simulation.shocks import shocked_sales
from dfio.simulation.stress_forecast import DIST_FIELDS, _fit, fit_scenario

DATA, SEG, BT, CFG = load_data_config(), load_segment_config(), load_backtest_config(), dataclasses.replace(load_stress_config(), n_jobs=1)
PHASE6 = load_policy_config().policy_dir / "targets.parquet"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (DATA.sales_long_path.is_file() and SEG.item_segments_path.is_file() and PHASE6.is_file() and load_lgbm_config().cache_dir.is_dir()),
        reason="Phase 1-6 outputs or the model cache missing",
    ),
]


@pytest.fixture(scope="module")
def loaded():
    sold, real = [], pd.read_parquet

    def spy(path, *a, **kw):
        out = real(path, *a, **kw)
        if "sales" in out:
            sold.append(out["date"].max())
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(known_module.pd, "read_parquet", spy)
        data, known, _ = load_known_inputs(DATA, SEG, BT, CFG.known_until)
    assert sold == [pd.Timestamp("2016-04-24")]  # d_1913: no holdout sales were read
    return data, known


def test_loaded_ranges(loaded):
    data, known = loaded
    assert data.sales.shape == (3049, 1913) and known.price.shape == (3049, 1927) and known.dates[-1] == pd.Timestamp("2016-05-08")
    assert not known.closed[CFG.shock_first - 1 : CFG.shock_last].any() and not known.closed[1913:].any()
    assert data.dates[CFG.shock_first - 1].dayofweek == 0


def test_last_review_reproduces_phase_6(loaded):
    """d_1899 needs the calendar and prices up to d_1927."""
    data, known = loaded
    sim = dataclasses.replace(load_simulation_config(), first_review=1899)
    panel = fit_scenario(data, known, "base", sim, CFG, BT, SEG)
    price = data.price[:, [1898]].astype(float)
    s_up, s = stress_targets(CFG.policies, panel.dists, planner_weights("unaware", CFG.lead_probs), panel.entered, panel.dormant, price,
                             load_cost_config(), load_policy_config(), 7)  # fmt: skip
    old = pd.read_parquet(PHASE6, filters=[("driver", "==", "lgbm"), ("review", "==", pd.Timestamp("2016-04-10"))])
    for k, name in enumerate(("U95", "NV", "RSS")):
        t = old[old["policy"] == name]
        t = t.set_index(t["item_id"].astype(str)).reindex(data.items.astype(str)[panel.entered[:, 0]])
        assert (t["target"].to_numpy() == s_up[k][panel.entered[:, 0], 0]).all() and (t["reorder"].to_numpy() == s[k][panel.entered[:, 0], 0]).all()


def test_shocked_review_ignores_later_sales(loaded):
    data, known = loaded
    t = 1717  # needs the model whose cutoff lies at the end of the shock
    up = dataclasses.replace(data, sales=shocked_sales(data.sales, data.closed, CFG, "up"))
    h = [history_at(x, t, "base", SEG).history for x in (data, up)]
    remap = model_remap(build_model(CFG.driver, BT), *h, CFG.shock_first)
    assert len(remap) == 1
    a, b = (_fit(x, known, [t], CFG, (0.95,), BT, SEG, remap)[0] for x in (up, dataclasses.replace(up, sales=scramble_after(up.sales, t))))
    assert (a[1] == b[1]).all() and (a[2] == b[2]).all() and all(np.array_equal(getattr(a[3], f), getattr(b[3], f)) for f in DIST_FIELDS)
