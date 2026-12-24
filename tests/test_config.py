"""Tests for configuration loading and path resolution."""

import pandas as pd

from dfio.config import REPO_ROOT, load_data_config


def test_default_config_resolves_against_repo_root():
    cfg = load_data_config()
    assert cfg.raw_dir == REPO_ROOT / "data" / "raw"
    assert cfg.sales_path == REPO_ROOT / "data" / "raw" / "sales_train_evaluation.csv"
    assert cfg.sales_long_path == REPO_ROOT / "data" / "interim" / "ca1_sales_long.parquet"
    assert cfg.store_id == "CA_1"
    assert cfg.n_series == 3049 and cfg.n_days == 1941
    assert cfg.first_date == pd.Timestamp("2011-01-29")
    # Expected day count must agree with the date range.
    assert (cfg.last_date - cfg.first_date).days + 1 == cfg.n_days


def test_root_override(tmp_path):
    cfg = load_data_config(root=tmp_path)
    assert cfg.calendar_path == tmp_path.resolve() / "data" / "raw" / "calendar.csv"
    assert set(cfg.raw_files) == {"calendar", "sell_prices", "sales"}


def test_segment_config_loads():
    from dfio.config import load_segment_config

    seg = load_segment_config()
    assert seg.item_segments_path == REPO_ROOT / "data" / "processed" / "item_segments.parquet"
    assert (seg.adi_cutoff, seg.cv2_cutoff, seg.ddof) == (1.32, 0.49, 0)
    assert seg.stockout_alpha == 1e-4 and seg.max_stockout_days == 28
    assert seg.abc_cuts == (0.80, 0.95) and seg.hac_maxlags == 14


def test_backtest_config_loads():
    from dfio.config import load_backtest_config, parse_day

    bt = load_backtest_config()
    assert (bt.first_origin, bt.last_origin, bt.step_days, bt.horizon) == (1549, 1885, 28, 28)
    assert (bt.holdout_start, bt.holdout_end) == (1914, 1941)
    assert bt.last_origin + bt.horizon < bt.holdout_start
    assert bt.quantiles == (0.5, 0.8, 0.9, 0.95, 0.99)
    assert [w.length for w in bt.windows] == [7, 14, 28]
    assert bt.primary_scenario == "A"
    assert {s.name: s.fit_mask for s in bt.scenarios} == {"A": "base", "B": "causal", "C": "causal", "S": "base"}
    assert bt.output_dir == REPO_ROOT / "data" / "processed" / "backtest"
    assert parse_day("d_1913") == 1913


def test_backtest_config_rejects_bad_quantiles(tmp_path):
    import pytest
    import yaml

    from dfio.config import DEFAULT_BACKTEST_CONFIG, load_backtest_config

    raw = yaml.safe_load(DEFAULT_BACKTEST_CONFIG.read_text())
    raw["quantiles"] = [0.9, 0.5]
    bad = tmp_path / "bt.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="strictly increasing"):
        load_backtest_config(bad)


def test_simulation_config_loads_and_stays_out_of_the_holdout():
    from dfio.config import load_backtest_config, load_simulation_config

    sim = load_simulation_config()
    assert (sim.review_period, sim.lead_time, sim.protection) == (7, 7, 14)
    assert len(sim.reviews) == 51 and sim.reviews[-1] == 1899
    assert sim.last_day == 1913 < load_backtest_config().holdout_start
    assert sim.headline_level == 0.95 and sim.levels == (0.8, 0.9, 0.95, 0.99)
    assert sim.all_levels == (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
    assert (sim.warmup_weeks, sim.warmup_sensitivity_weeks) == (8, 4)
    assert sim.drivers == ("ses", "ses_indep", "snaive7", "naive") and sim.reference == "ses"


def test_simulation_config_rejects_misaligned_reviews():
    import dataclasses

    import pytest

    from dfio.config import load_simulation_config

    with pytest.raises(ValueError, match="multiple of review_period"):
        dataclasses.replace(load_simulation_config(), last_review=1900)


def test_allocation_config_and_its_checks():
    import dataclasses

    import pytest

    from dfio.config import load_allocation_config, load_stress_config

    cfg, stress = load_allocation_config(), load_stress_config()
    assert cfg.budget_levels == (0.6, 0.7, 0.8, 0.9) and cfg.criterion_policies == ("CYC", "UNI") and cfg.min_fill == 0.95
    assert cfg.long_windows == stress.windows and cfg.short_windows == stress.lead_days and cfg.windows == (7, 10, 14, 17, 21)
    assert len(cfg.methods) * 4 + len(cfg.unconstrained) == 28  # x 30 seeds = 840 simulations (D204)
    for bad in ({"budget_levels": (0.9, 0.6)}, {"budget_levels": (0.5, 1.0)}, {"min_fill": 1.0}, {"short_windows": (7, 10, 21)}, {"unconstrained": ("X",)}):
        with pytest.raises(ValueError):
            dataclasses.replace(cfg, **bad)
