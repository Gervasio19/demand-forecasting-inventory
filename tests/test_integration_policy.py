"""Integration: Phase 6 on the real CA_1 data (few reviews). Skipped without the earlier outputs.

Writes to a temporary directory. The full regression of U95 against Phase 5 runs inside every
`simulate --policy-config`.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from dfio.config import (
    load_backtest_config, load_cost_config, load_data_config, load_lgbm_config, load_policy_config, load_segment_config, load_simulation_config,
)  # fmt: skip
from dfio.evaluation.pipeline import load_inputs
from dfio.inventory.optimize import run_optimize
from dfio.simulation.policy_pipeline import run_policies

DATA, SEG, BT = load_data_config(), load_segment_config(), load_backtest_config()
PHASE5 = load_policy_config().regression_dir / "targets.parquet"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (DATA.sales_long_path.is_file() and SEG.item_segments_path.is_file() and PHASE5.is_file() and load_lgbm_config().cache_dir.is_dir()),
        reason="Phase 1-5 outputs or the model cache missing",
    ),
]


def test_short_real_run(tmp_path):
    data, segments = load_inputs(DATA, SEG, BT)
    sim = dataclasses.replace(
        load_simulation_config(), first_review=1773, last_review=1801, n_jobs=2, warmup_weeks=2, warmup_sensitivity_weeks=1, bootstrap_resamples=50
    )
    cfg = dataclasses.replace(load_policy_config(), policy_dir=tmp_path / "policy", simulation_dir=tmp_path / "sim")
    costs = load_cost_config()
    opt = run_optimize(data, segments, sim, BT, SEG, costs, cfg, log=lambda *_: None)
    rep = run_policies(data, segments, sim, costs, cfg, log=lambda *_: None, regression=False)  # another opening stock
    assert len(opt.taus) == 18 and opt.checked > 0

    new = pd.read_parquet(cfg.policy_dir / "targets.parquet")
    new = new[new["policy"] == "U95"].astype({"driver": str, "item_id": str})
    old = pd.read_parquet(PHASE5, columns=["driver", "review", "item_id", "s95", "dormant_at_review"])
    old = old[old["driver"].isin(["lgbm", "ses"]) & old["review"].isin(new["review"])].astype({"driver": str, "item_id": str})
    both = new.merge(old, on=["driver", "review", "item_id"], how="outer", suffixes=("", "_old"), indicator=True)
    assert (both["_merge"] == "both").all() and (both["target"] == both["s95"]).all()
    assert (both["dormant_at_review"] == both["dormant_at_review_old"]).all()

    k = rep.tables["policy_kpis"]
    k = k[(k["slice_dim"] == "all") & (k["driver"] == "lgbm")].set_index("policy")
    assert k.loc["NV", "fill_rate"] > k.loc["U95", "fill_rate"] and k.loc["RSS", "n_orders"] < k.loc["NV", "n_orders"]
    assert np.isfinite(rep.tables["comparisons"][["difference", "ci_low", "ci_high"]]).all().all()
