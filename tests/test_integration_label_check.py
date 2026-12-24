"""Real data: the registered values come back with the old labels, and holdout sales are not read."""

import pytest

from dfio.config import REPO_ROOT, load_backtest_config, load_data_config, load_segment_config
from dfio.evaluation.known import load_known_inputs
from dfio.evaluation.label_check import _with_labels, backtest_checks, causal_abc

DATA, SEG, BT = load_data_config(), load_segment_config(), load_backtest_config()
PHASE5 = REPO_ROOT / "data" / "processed" / "phase5" / "backtest"

pytestmark = pytest.mark.skipif(
    not (DATA.sales_long_path.is_file() and SEG.item_segments_path.is_file() and (PHASE5 / "scoreboard.parquet").is_file()),
    reason="needs the Phase 5 backtest",
)


def test_c2a_and_c4_with_old_and_causal_labels():
    data, _, segments = load_known_inputs(DATA, SEG, BT, BT.holdout_start - 1)
    assert data.n_days == BT.holdout_start - 1
    old = segments[["item_id", "abc_class"]].astype(str)
    causal = causal_abc(data, BT.first_origin, SEG)
    checks = backtest_checks({m: PHASE5 for m in ("lgbm", "ses", "ma28_dow")}, old, _with_labels(segments, causal, data.items), BT, lambda m: None)
    c2a, c4 = checks[checks["rule"] == "C2a"], checks[checks["rule"] == "C4"]
    assert len(c2a) == 12 and c2a["old_pass"].all() and c2a["new_pass"].all()
    assert len(c4) == 9 and c4["old_pass"].sum() == 8 and c4["new_pass"].all()  # D190: the failed class C check is a narrow pass
