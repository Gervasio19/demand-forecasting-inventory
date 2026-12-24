"""Integration: the budget allocation on real CA_1 forecasts of one review. Skipped without the earlier outputs.

Checks identities only and prints no result. The full regression runs inside every `python -m dfio allocate`.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from dfio.config import (
    load_allocation_config, load_backtest_config, load_cost_config, load_data_config, load_lgbm_config, load_policy_config, load_segment_config,
    load_simulation_config, load_stress_config,
)  # fmt: skip
from dfio.evaluation import known as known_module
from dfio.evaluation.known import load_known_inputs
from dfio.evaluation.label_check import causal_abc
from dfio.inventory.allocation import ABC, CYC_MIN, PROP, UNI, allocate, allocate_with_floors, build_steps, buying_order
from dfio.inventory.costs import critical_ratio
from dfio.simulation.allocation_run import WindowedStress
from dfio.simulation.stress_forecast import DIST_FIELDS, fit_scenario

DATA, SEG, BT, CFG, STRESS = load_data_config(), load_segment_config(), load_backtest_config(), load_allocation_config(), load_stress_config()
PHASE7 = CFG.regression_dir / "targets.parquet"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (DATA.sales_long_path.is_file() and SEG.item_segments_path.is_file() and PHASE7.is_file() and load_lgbm_config().cache_dir.is_dir()),
        reason="Phase 1-7 outputs or the model cache missing",
    ),
]


def test_one_review_reproduces_phase_7_and_respects_the_budget():
    sold, real = [], pd.read_parquet

    def spy(path, *a, **kw):
        out = real(path, *a, **kw)
        if "sales" in out:
            sold.append(out["date"].max())
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(known_module.pd, "read_parquet", spy)
        data, known, _ = load_known_inputs(DATA, SEG, BT, STRESS.known_until)
    assert sold == [pd.Timestamp("2016-04-24")]  # d_1913: no holdout sales were read

    sim = dataclasses.replace(load_simulation_config(), first_review=1899)
    fields = {f.name: getattr(STRESS, f.name) for f in dataclasses.fields(STRESS)} | {"windows": CFG.windows, "n_jobs": 1}
    panel = fit_scenario(data, known, "base", sim, WindowedStress(**fields), BT, SEG)
    at = {w: type(d)(*(getattr(d, f)[:, 0] for f in DIST_FIELDS)) for w, d in zip(CFG.windows, panel.dists)}
    costs, entered = load_cost_config().base, panel.entered[:, 0]
    tau = critical_ratio(costs, 7, load_policy_config().tau_clip)
    steps = build_steps([at[w] for w in CFG.long_windows], [at[w] for w in CFG.short_windows], STRESS.lead_probs, tau, entered)

    old = pd.read_parquet(PHASE7, filters=[("scenario", "==", "base"), ("planner", "==", "aware"), ("review", "==", pd.Timestamp("2016-04-10"))])
    old = old.set_index(old["item_id"].astype(str)).reindex(data.items.astype(str)[entered])
    assert (old["target_NV"].to_numpy() == steps.top[entered]).all() and (steps.top[~entered] == 0).all()

    klass = pd.Series(causal_abc(data, CFG.abc_until, SEG)).map({"A": 0, "B": 1, "C": 2}).to_numpy()
    c = np.where(entered, data.price[:, 1898].astype(float), 0.0) * costs.unit_cost
    budget, nothing = 0.6 * float(steps.top @ c), np.zeros(len(c), np.int64)
    group = np.unique(data.cat_ids.astype(str), return_inverse=True)[1]
    for m in CFG.methods:
        order = buying_order(m, steps, costs.underage / costs.unit_cost, costs.overage(7) / costs.unit_cost, klass if m == ABC else None)
        a = allocate_with_floors(order, steps, nothing, c, budget, group, CFG.min_fill) if m == CYC_MIN else allocate(order, steps, nothing, c, budget)
        assert 0.99 * budget < a.used <= budget + 1e-6 and (a.level <= steps.top).all()
        assert a.price > 0 or m in (PROP, ABC)  # the keys of these two are not dollars
        if m == UNI:
            assert (allocate(order, steps, nothing, c, np.inf).level == steps.top).all()
