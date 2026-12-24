"""Command-line entry point: ``python -m dfio <command>``.

Commands are added phase by phase. Running a command that is not implemented
yet exits with a clear message instead of failing silently.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

COMMANDS = {
    "prepare": "Phase 1 - validate raw M5 files and build the CA_1 long-format Parquet table",
    "segment": "Phase 2 - closure days, suspected stockout runs and per-item demand segments",
    "backtest": "Phase 3 - run rolling-origin backtests for forecasting models",
    "tune-lgbm": "Phase 5 - choose LightGBM hyperparameters on data before the first backtest origin, or rehearse",
    "evaluate-ml": "Phase 5 - pre-registered criteria, diagnostics, importance and figures from saved results",
    "optimize": "Phase 6 - cost-based order-up-to levels, reorder points, tail coverage and EOQ reference",
    "stress": "Phase 7 - the Phase 6 policies under random lead times and demand shocks",
    "check-labels": "Phase 8, step 0 - repeat the checks that used full-history ABC labels with causal labels (report-only)",
    "check-loss": "Phase 8 - synthetic check of the per-cycle loss formula (no real data)",
    "allocate": "Phase 8 - split a stock budget over all items: six methods, simulated and costed",
    "build-app-data": "Phase 9 - everything the app reads in full mode, checked against the saved results (local M5 files)",
    "build-demo": "Phase 9 - the synthetic demo data of the app (no M5 files needed)",
    "reproduce": "Phase 10 - rerun CA_1 into a separate folder and compare every table with the saved one",
    "final-holdout": "Phase 10 - H1 on the holdout of CA_1, once; --rehearsal runs the same code on earlier days",
    "external-check": "Phase 10 - the frozen pipeline on the second store, then T1, T2 and S1-S7",
    "simulate": "Phase 4 - weekly forecasts -> (R, S) policy -> daily lost-sales simulation and KPIs",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dfio",
        description="Demand Forecasting & Inventory Optimization pipeline.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name, help_text in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name in ("prepare", "segment", "backtest", "simulate", "tune-lgbm", "evaluate-ml", "optimize", "stress", "check-labels", "allocate"):
            p.add_argument("--config", default=None, help="data config YAML (default: configs/data.yaml)")
        if name in ("segment", "backtest", "simulate", "tune-lgbm", "evaluate-ml", "optimize", "stress", "check-labels", "allocate"):
            p.add_argument("--segment-config", default=None, help="Phase 2 config (default: configs/segment.yaml)")
        if name == "check-labels":
            p.add_argument("--output-dir", default=None, help="default: data/processed/phase8/label_check")
        if name == "stress":
            p.add_argument("--stress-config", default=None, help="scenarios (default: configs/stress.yaml)")
            p.add_argument("--output-dir", default=None, help="write here instead of the directory in the config")
            p.add_argument("--figures-only", action="store_true", help="only regenerate reports/figures/phase7_*.png from the saved tables")
        if name == "allocate":
            p.add_argument("--allocation-config", default=None, help="budgets and methods (default: configs/allocation.yaml)")
            p.add_argument("--stress-config", default=None, help="lead times and bootstrap (default: configs/stress.yaml)")
            p.add_argument("--output-dir", default=None, help="write here instead of the directory in the config")
            p.add_argument("--figures-only", action="store_true", help="only regenerate reports/figures/phase8_*.png from the saved tables")
        if name in ("optimize", "stress", "allocate"):
            p.add_argument("--backtest-config", default=None, help="Phase 3 config (default: configs/backtest.yaml)")
            p.add_argument("--simulation-config", default=None, help="Phase 4 config (default: configs/simulation.yaml)")
            p.add_argument("--policy-config", default=None, help="Phase 6 policies (default: configs/policy.yaml)")
            p.add_argument("--jobs", type=int, default=None, help="worker processes; results do not depend on it (default: the config)")
        if name in ("optimize", "simulate", "stress", "allocate"):
            p.add_argument("--cost-config", default=None, help="hypothetical costs (default: configs/costs.yaml)")
        if name in ("backtest", "simulate"):
            p.add_argument("--backtest-config", default=None, help="Phase 3 config (default: configs/backtest.yaml)")
            p.add_argument("--output-dir", default=None, help="write here instead of the directory in the config")
        if name == "simulate":
            p.add_argument(
                "--backtest-dir", default=None, help="saved backtest to cross-check S against (default: the Phase 3 output)"
            )
            p.add_argument("--simulation-config", default=None, help="Phase 4 config (default: configs/simulation.yaml)")
            p.add_argument("--drivers", default=None, help="comma-separated forecast drivers (default: forecast.drivers)")
            p.add_argument(
                "--policy-config", nargs="?", const="", default=None,
                help="simulate and cost the policies written by `optimize` (default file: configs/policy.yaml)",
            )  # fmt: skip
            p.add_argument(
                "--figures-only",
                action="store_true",
                help="only regenerate reports/figures/phase4_*.png from the saved simulation tables",
            )
        if name in ("reproduce", "external-check"):
            p.add_argument("--steps", default=None, help="comma-separated steps (default: all, in order)")
        if name == "final-holdout":
            p.add_argument("--rehearsal", action="store_true", help="reviews that end on d_1913, compared with the saved results; does not open the holdout")
        if name in ("build-app-data", "build-demo"):
            p.add_argument("--output-dir", default=None, help=f"default: {'artifacts/app' if name == 'build-app-data' else 'app/demo_data'}")
        if name == "evaluate-ml":
            for flag in ("backtest", "simulation", "output"):
                sub_dir = "evaluation" if flag == "output" else flag
                p.add_argument(f"--{flag}-dir", default=None, help=f"default: data/processed/phase5/{sub_dir}")
            p.add_argument("--skip-importance", action="store_true", help="do not recompute gain and SHAP (needs the models)")
        if name == "tune-lgbm":
            p.add_argument("--lgbm-config", default=None, help="Phase 5 config (default: configs/lgbm.yaml)")
            p.add_argument(
                "--rehearsal", action="store_true", help="run the frozen forecaster at the rehearsal origins instead (D104)"
            )
            p.add_argument("--select-head", action="store_true", help="repeat the rehearsal with both dormant-item heads and choose one (D119)")
        if name == "backtest":
            p.add_argument("--models", default=None, help="comma-separated model names (default: models.default)")
            p.add_argument("--sensitivity", action="store_true", help="also run models.sensitivity variants")
            p.add_argument("--optional", action="store_true", help="also run models.optional (ets_ana)")
            p.add_argument(
                "--comparison", action="store_true", help="also run models.comparison (old independence window head)"
            )
            p.add_argument(
                "--figures-only",
                action="store_true",
                help="only regenerate reports/figures/phase3_*.png from the saved backtest tables",
            )
    return parser


def _with_dir(cfg, path: str | None):
    """Config with another output directory (keeps earlier phases' outputs intact)."""
    import dataclasses
    from pathlib import Path

    return cfg if path is None else dataclasses.replace(cfg, output_dir=Path(path).resolve())


def run_prepare(config: str | None) -> int:
    from dfio.config import load_data_config
    from dfio.data.errors import DataContractError, RawDataMissingError
    from dfio.data.prepare import format_summary, prepare

    try:
        report = prepare(load_data_config(config))
    except (RawDataMissingError, DataContractError) as err:
        print(f"prepare: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1
    print(format_summary(report))
    return 0


def run_segment(config: str | None, segment_config: str | None) -> int:
    from dfio.analysis.pipeline import format_segment_summary, segment
    from dfio.config import load_data_config, load_segment_config
    from dfio.data.errors import DataContractError, MissingInputError

    seg_cfg = load_segment_config(segment_config)
    try:
        report = segment(load_data_config(config), seg_cfg)
    except (MissingInputError, DataContractError) as err:
        print(f"segment: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1
    print(format_segment_summary(report, seg_cfg))
    return 0


def run_backtest_cmd(args: argparse.Namespace) -> int:
    from dfio.config import load_backtest_config, load_data_config, load_segment_config
    from dfio.data.errors import DataContractError, MissingInputError
    from dfio.evaluation.pipeline import backtest, format_backtest_summary
    from dfio.forecasting.base import ForecastContractError, LeakageError

    cfg = _with_dir(load_backtest_config(args.backtest_config), args.output_dir)
    if args.figures_only:
        from dfio.config import REPO_ROOT
        from dfio.evaluation.plots import write_figures

        if not (cfg.output_dir / "scoreboard.parquet").is_file():
            print(f"backtest: FAILED - no backtest tables in {cfg.output_dir}; run without --figures-only first", file=sys.stderr)
            return 1
        for path in write_figures(
            cfg.output_dir, REPO_ROOT / "reports" / "figures", cfg.primary_scenario, list(cfg.default_models)
        ):
            print(f"wrote {path}")
        return 0
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    try:
        report = backtest(
            load_data_config(args.config),
            load_segment_config(args.segment_config),
            cfg,
            models,
            args.sensitivity,
            optional=args.optional,
            comparison=args.comparison,
        )
    except (MissingInputError, DataContractError, ForecastContractError, LeakageError, KeyError) as err:
        print(f"backtest: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1
    print(format_backtest_summary(report, cfg))
    return 0


def run_simulate_cmd(args: argparse.Namespace) -> int:
    from dfio.config import REPO_ROOT, load_backtest_config, load_data_config, load_segment_config, load_simulation_config
    from dfio.data.errors import DataContractError, MissingInputError
    from dfio.forecasting.base import ForecastContractError, LeakageError
    from dfio.simulation.engine import SimulationInvariantError
    from dfio.simulation.pipeline import format_simulation_summary, simulate_command

    if args.policy_config is not None:
        return run_policy_simulation_cmd(args)
    cfg = _with_dir(load_simulation_config(args.simulation_config), args.output_dir)
    if args.figures_only:
        from dfio.simulation.plots import write_figures

        if not (cfg.output_dir / "kpis.parquet").is_file():
            print(f"simulate: FAILED - no tables in {cfg.output_dir}; run without --figures-only first", file=sys.stderr)
            return 1
        for path in write_figures(
            cfg.output_dir, REPO_ROOT / "reports" / "figures", cfg.headline_level, cfg.levels, cfg.reference
        ):
            print(f"wrote {path}")
        return 0
    drivers = [d.strip() for d in args.drivers.split(",") if d.strip()] if args.drivers else None
    try:
        report = simulate_command(
            load_data_config(args.config),
            load_segment_config(args.segment_config),
            _with_dir(load_backtest_config(args.backtest_config), args.backtest_dir),
            cfg,
            drivers,
        )
    except (
        MissingInputError, DataContractError, ForecastContractError, LeakageError, SimulationInvariantError, KeyError, ValueError
    ) as err:  # fmt: skip
        print(f"simulate: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1
    print(format_simulation_summary(report, cfg))
    return 0


def run_optimize_cmd(args: argparse.Namespace) -> int:
    from dfio.config import (
        load_backtest_config, load_cost_config, load_data_config, load_policy_config, load_segment_config, load_simulation_config,
    )  # fmt: skip
    from dfio.data.errors import DataContractError, MissingInputError
    from dfio.forecasting.base import ForecastContractError, LeakageError
    from dfio.inventory.optimize import format_optimize_summary, optimize_command

    sim = load_simulation_config(args.simulation_config)
    if args.jobs:
        sim = dataclasses.replace(sim, n_jobs=args.jobs)
    try:
        report = optimize_command(
            load_data_config(args.config), load_segment_config(args.segment_config), load_backtest_config(args.backtest_config), sim,
            load_cost_config(args.cost_config), load_policy_config(args.policy_config),
        )  # fmt: skip
    except (MissingInputError, DataContractError, ForecastContractError, LeakageError, ValueError) as err:
        print(f"optimize: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1
    print(format_optimize_summary(report))
    return 0


def run_policy_simulation_cmd(args: argparse.Namespace) -> int:
    from dfio.config import (
        REPO_ROOT, load_backtest_config, load_cost_config, load_data_config, load_policy_config, load_segment_config, load_simulation_config,
    )  # fmt: skip
    from dfio.data.errors import DataContractError, MissingInputError
    from dfio.simulation.costing import CostReconciliationError
    from dfio.simulation.engine import SimulationInvariantError
    from dfio.simulation.policy_pipeline import RegressionError, format_policy_summary, simulate_policies_command
    from dfio.simulation.policy_plots import write_policy_figures

    policy = load_policy_config(args.policy_config or None)
    if args.output_dir:
        policy = dataclasses.replace(policy, simulation_dir=Path(args.output_dir))
    try:
        if not args.figures_only:
            report = simulate_policies_command(
                load_data_config(args.config), load_segment_config(args.segment_config), load_backtest_config(args.backtest_config),
                load_simulation_config(args.simulation_config), load_cost_config(args.cost_config), policy,
            )  # fmt: skip
            print(format_policy_summary(report))
        elif not (policy.simulation_dir / "comparisons.parquet").is_file():
            raise MissingInputError(f"no tables in {policy.simulation_dir}; run without --figures-only first")
        else:
            for path in write_policy_figures(policy.simulation_dir, REPO_ROOT / "reports" / "figures", policy.primary, policy.reference):
                print(f"wrote {path}")
    except (MissingInputError, DataContractError, SimulationInvariantError, CostReconciliationError, RegressionError, ValueError) as err:
        print(f"simulate: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1
    return 0


def run_stress_cmd(args: argparse.Namespace) -> int:
    from dfio.config import (
        REPO_ROOT, load_backtest_config, load_cost_config, load_data_config, load_policy_config, load_segment_config, load_simulation_config,
        load_stress_config,
    )  # fmt: skip
    from dfio.data.errors import DataContractError, MissingInputError
    from dfio.forecasting.base import ForecastContractError, LeakageError
    from dfio.forecasting.frozen import FrozenModelError
    from dfio.simulation.costing import CostReconciliationError
    from dfio.simulation.engine import SimulationInvariantError
    from dfio.simulation.policy_pipeline import RegressionError
    from dfio.simulation.stress import format_stress_summary, stress_command
    from dfio.simulation.stress_plots import write_stress_figures

    cfg = _with_dir(load_stress_config(args.stress_config), args.output_dir)
    if args.jobs:
        cfg = dataclasses.replace(cfg, n_jobs=args.jobs)
    try:
        if args.figures_only:
            if not (cfg.output_dir / "criteria.parquet").is_file():
                raise MissingInputError(f"no tables in {cfg.output_dir}; run without --figures-only first")
            for path in write_stress_figures(cfg.output_dir, REPO_ROOT / "reports" / "figures"):
                print(f"wrote {path}")
            return 0
        report = stress_command(
            load_data_config(args.config), load_segment_config(args.segment_config), load_backtest_config(args.backtest_config),
            load_simulation_config(args.simulation_config), load_cost_config(args.cost_config), load_policy_config(args.policy_config), cfg,
            log=lambda m: print(m, flush=True),
        )  # fmt: skip
    except (
        MissingInputError, DataContractError, ForecastContractError, LeakageError, FrozenModelError, SimulationInvariantError,
        CostReconciliationError, RegressionError, ValueError,
    ) as err:  # fmt: skip
        print(f"stress: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1
    print(format_stress_summary(report))
    return 0


def run_check_labels_cmd(args: argparse.Namespace) -> int:
    from dfio.config import REPO_ROOT, load_backtest_config, load_data_config, load_lgbm_config, load_segment_config
    from dfio.data.errors import DataContractError, MissingInputError
    from dfio.evaluation.known import load_known_inputs
    from dfio.evaluation.label_check import LabelCheckError, check_labels

    bt, seg_cfg = load_backtest_config(), load_segment_config(args.segment_config)
    root = REPO_ROOT / "data" / "processed"
    phase3, phase5 = root / "backtest", root / "phase5" / "backtest"
    out = Path(args.output_dir).resolve() if args.output_dir else root / "phase8" / "label_check"
    try:
        # sales of the holdout are never read
        data, _, segments = load_known_inputs(load_data_config(args.config), seg_cfg, bt, bt.holdout_start - 1)
        report = check_labels(
            data, segments, bt, seg_cfg, load_lgbm_config(), bt.first_origin,
            {"ses": phase3, "ma28_dow": phase3, "tsb": phase3, "lgbm": phase5}, REPO_ROOT / "reports" / "phase5_head_selection.json", out,
            log=lambda m: print(m, flush=True),
        )  # fmt: skip
    except (MissingInputError, DataContractError, FileNotFoundError, LabelCheckError, ValueError) as err:
        print(f"check-labels: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1
    print(f"\nitems by class (rows: full history, columns: causal):\n{report.moves.to_string()}")
    counts = report.checks.groupby("rule", sort=False).agg(checks=("old_pass", "size"), old_pass=("old_pass", "sum"), new_pass=("new_pass", "sum"))
    print(f"\n{counts.to_string()}\n\nchecks that change: {len(report.changed)}")
    if len(report.changed):
        print(report.changed.round(4).to_string(index=False))
    print(f"wrote {report.out_dir}")
    if any(s["selected"] != report.selections["old"]["selected"] for s in report.selections.values()):
        print("STOP: causal labels would have selected the other head (D119)", file=sys.stderr)
        return 2
    return 0


def run_allocate_cmd(args: argparse.Namespace) -> int:
    from dfio.config import (
        REPO_ROOT, load_allocation_config, load_backtest_config, load_cost_config, load_data_config, load_policy_config, load_segment_config,
        load_simulation_config, load_stress_config,
    )  # fmt: skip
    from dfio.data.errors import DataContractError, MissingInputError
    from dfio.forecasting.base import ForecastContractError, LeakageError
    from dfio.forecasting.frozen import FrozenModelError
    from dfio.simulation.allocation_loop import BudgetError
    from dfio.simulation.allocation_plots import write_allocation_figures
    from dfio.simulation.allocation_run import allocation_command, format_allocation_summary
    from dfio.simulation.costing import CostReconciliationError
    from dfio.simulation.engine import SimulationInvariantError
    from dfio.simulation.policy_pipeline import RegressionError

    cfg = _with_dir(load_allocation_config(args.allocation_config), args.output_dir)
    if args.jobs:
        cfg = dataclasses.replace(cfg, n_jobs=args.jobs)
    try:
        if args.figures_only:
            if not (cfg.output_dir / "criteria.parquet").is_file():
                raise MissingInputError(f"no tables in {cfg.output_dir}; run without --figures-only first")
            for path in write_allocation_figures(cfg.output_dir, REPO_ROOT / "reports" / "figures"):
                print(f"wrote {path}")
            return 0
        report = allocation_command(
            load_data_config(args.config), load_segment_config(args.segment_config), load_backtest_config(args.backtest_config),
            load_simulation_config(args.simulation_config), load_cost_config(args.cost_config), load_policy_config(args.policy_config),
            load_stress_config(args.stress_config), cfg, REPO_ROOT / "data" / "processed" / "phase5" / "backtest", log=lambda m: print(m, flush=True),
        )  # fmt: skip
    except (
        MissingInputError, DataContractError, ForecastContractError, LeakageError, FrozenModelError, SimulationInvariantError,
        CostReconciliationError, RegressionError, BudgetError, RuntimeError, ValueError,
    ) as err:  # fmt: skip
        print(f"allocate: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1
    print(format_allocation_summary(report))
    return 0


def run_check_loss_cmd() -> int:
    from dfio.inventory.loss_check import check_loss

    for table in check_loss():
        print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return 0


def run_tune_cmd(args: argparse.Namespace) -> int:
    import yaml

    from dfio.config import load_backtest_config, load_data_config, load_lgbm_config, load_segment_config
    from dfio.data.errors import DataContractError, MissingInputError
    from dfio.data.prepare import peak_memory_mb
    from dfio.evaluation.pipeline import load_inputs
    from dfio.forecasting.tune import Tuner, rehearse, write_report

    cfg, seg_cfg, bt = load_lgbm_config(args.lgbm_config), load_segment_config(args.segment_config), load_backtest_config()
    if (args.rehearsal or args.select_head) and cfg.frozen is None:
        print("tune-lgbm: FAILED - nothing is frozen yet; run without --rehearsal first", file=sys.stderr)
        return 1
    try:
        data, segments = load_inputs(load_data_config(args.config), seg_cfg, bt)
    except (MissingInputError, DataContractError) as err:
        print(f"tune-lgbm: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1

    def log(msg: str) -> None:
        print(msg, flush=True)

    if args.select_head:
        from dfio.forecasting.select_head import rehearse_heads

        result = rehearse_heads(data, segments, cfg, bt, seg_cfg, log)
        path = cfg.tuning_report.with_name("phase5_head_selection.json")
        tables = {**result["calibration"], "classifier": result["classifier"]}
        write_report({**result, "calibration": {h: t.to_dict("records") for h, t in result["calibration"].items()},
                      "classifier": result["classifier"].to_dict("records")}, path)  # fmt: skip
        for name, table in tables.items():
            print(f"\n{name}:\n{table.round(3).to_string(index=False)}")
        print(yaml.safe_dump(result["selection"], sort_keys=False))
        print(f"wrote {path}; set dormant_head: {result['selection']['selected']} in configs/lgbm.yaml")
        return 0
    if args.rehearsal:
        table, summary = rehearse(data, segments, cfg, bt, seg_cfg, log)
        path = cfg.tuning_report.with_name("phase5_rehearsal.json")
        write_report({**summary, "origins": list(cfg.rehearsal_origins), "calibration": table.to_dict("records")}, path)
        print(table.round(3).to_string(index=False))
        print(summary)
        verdict = "STOP: calibration is clearly broken (D104)" if summary["broken_cells"] else "OK: no cell breaks the stop rule"
        print(f"{verdict}; wrote {path}; peak memory {peak_memory_mb()} MB")
        return 2 if summary["broken_cells"] else 0
    report = Tuner(data, cfg, seg_cfg, bt.quantiles, log).run()
    write_report(report, cfg.tuning_report)
    for name in ("screen", "final"):
        print(f"\n{name}:")
        for r in report[name]:
            print("  " + ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("fold_scores", "score_by_rounds")))
    print(f"\nwrote {cfg.tuning_report} in {report['runtime_s']:.0f}s, peak memory {peak_memory_mb()} MB (main process)")
    print("copy into configs/lgbm.yaml:\n" + yaml.safe_dump({"frozen": report["frozen"]}, sort_keys=False))
    return 0


def run_evaluate_ml_cmd(args: argparse.Namespace) -> int:
    from pathlib import Path

    from dfio.config import (
        REPO_ROOT, load_backtest_config, load_data_config, load_segment_config, load_simulation_config,
    )  # fmt: skip
    from dfio.evaluation.explain import explain
    from dfio.evaluation.ml_report import evaluate, write_figures, write_tables
    from dfio.evaluation.origins import OriginSchedule
    from dfio.evaluation.pipeline import load_inputs
    from dfio.forecasting.registry import build_model

    root = REPO_ROOT / "data" / "processed" / "phase5"
    bt_dir, sim_dir, out = (
        Path(given).resolve() if given else root / name
        for given, name in ((args.backtest_dir, "backtest"), (args.simulation_dir, "simulation"), (args.output_dir, "evaluation"))
    )
    for path in (bt_dir / "scoreboard.parquet", sim_dir / "tradeoff_secondary.parquet"):
        if not path.is_file():
            print(f"evaluate-ml: FAILED - {path} not found; run the backtest and the simulation first", file=sys.stderr)
            return 1
    bt, seg_cfg = load_backtest_config(), load_segment_config(args.segment_config)
    data, segments = load_inputs(load_data_config(args.config), seg_cfg, bt)
    tables = evaluate(bt_dir, sim_dir, segments, bt)
    if not args.skip_importance:
        tables["importance"] = explain(build_model("lgbm", bt), data, tuple(OriginSchedule.from_config(bt).origins), seg_cfg, bt)
    write_tables(tables, out)
    print(tables["criteria_summary"].to_string(index=False))
    print(tables["criteria"][~tables["criteria"]["passed"]].to_string(index=False))
    for path in write_figures(bt_dir, sim_dir, out, REPO_ROOT / "reports" / "figures", bt, load_simulation_config().headline_level):
        print(f"wrote {path}")
    return 0


def run_build_app_cmd(args: argparse.Namespace) -> int:
    """`build-app-data` and `build-demo`."""
    from dfio.app.build import build_app_data, default_sources, write_study_results
    from dfio.app.demo import build_demo
    from dfio.config import REPO_ROOT
    from dfio.data.errors import DataContractError, MissingInputError
    from dfio.forecasting.frozen import FrozenModelError
    from dfio.simulation.allocation_loop import BudgetError
    from dfio.simulation.policy_pipeline import RegressionError

    demo = args.command == "build-demo"
    out = Path(args.output_dir).resolve() if args.output_dir else REPO_ROOT / ("app/demo_data" if demo else "artifacts/app")
    try:
        report = build_demo(out) if demo else build_app_data(default_sources(), out)
        if not demo and not args.output_dir:
            print(f"wrote {write_study_results(default_sources(), REPO_ROOT / 'app' / 'study_results.json')}")
    except (MissingInputError, DataContractError, FrozenModelError, RegressionError, BudgetError, ValueError) as err:
        print(f"{args.command}: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1
    print("\n".join([f"{args.command}: OK - {report.out_dir} ({report.size_mb:.1f} MB, {report.seconds:.0f} s)", *(f"  {c}" for c in report.checks)]))
    return 0


def run_audit_cmd(args: argparse.Namespace) -> int:
    """`reproduce`, `final-holdout` and `external-check` (docs/phase10_registration.md)."""
    from dfio.config import REPO_ROOT
    from dfio.evaluation.audit import load_audit_config

    def log(m):
        print(m, flush=True)

    folder = REPO_ROOT / "data" / "processed" / "phase10"
    steps = tuple(x.strip() for x in args.steps.split(",")) if getattr(args, "steps", None) else None
    if args.command == "reproduce":
        from dfio.evaluation import reproduce

        reproduce.run_reproduction(folder / "reproduction", steps or reproduce.STEPS, log=log)
        return 0
    if args.command == "external-check":
        from dfio.evaluation import external
        from dfio.stores import load_store

        cfg = load_audit_config()
        external.run_store(load_store(cfg.store), cfg, steps or external.STEPS, log)
        return 0
    from dfio.evaluation import holdout
    from dfio.stores import base_settings

    base, cfg = base_settings(), load_audit_config()
    if args.rehearsal:
        run = holdout.rehearse_holdout(base, cfg, folder / "rehearsal", log=log)
        print(holdout.format_run(run, "final-holdout: REHEARSAL (d_1886 to d_1913, not the holdout)"))
        return 0
    try:
        run = holdout.open_holdout(base, cfg, folder / "holdout", folder / "rehearsal", log=log)
    except holdout.HoldoutLockError as err:
        print(f"final-holdout: REFUSED - {err}", file=sys.stderr)
        return 1
    print(holdout.format_run(run, "final-holdout: OPENED"))
    return 0


def _use_utf8_output() -> None:
    """Redirected output on Windows defaults to cp1252, which cannot encode the summaries (e.g. tau)."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "utf-8").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    _use_utf8_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "prepare":
        return run_prepare(args.config)
    if args.command == "segment":
        return run_segment(args.config, args.segment_config)
    if args.command == "backtest":
        return run_backtest_cmd(args)
    if args.command == "simulate":
        return run_simulate_cmd(args)
    if args.command == "optimize":
        return run_optimize_cmd(args)
    if args.command == "stress":
        return run_stress_cmd(args)
    if args.command == "check-labels":
        return run_check_labels_cmd(args)
    if args.command == "allocate":
        return run_allocate_cmd(args)
    if args.command in ("build-app-data", "build-demo"):
        return run_build_app_cmd(args)
    if args.command == "check-loss":
        return run_check_loss_cmd()
    if args.command in ("reproduce", "final-holdout", "external-check"):
        return run_audit_cmd(args)
    if args.command == "tune-lgbm":
        return run_tune_cmd(args)
    if args.command == "evaluate-ml":
        return run_evaluate_ml_cmd(args)
    print(f"'{args.command}' is not implemented yet ({COMMANDS[args.command]}).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
