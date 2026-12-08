"""Command-line entry point: ``python -m dfio <command>``.

Commands are added phase by phase. Running a command that is not implemented
yet exits with a clear message instead of failing silently.
"""

from __future__ import annotations

import argparse
import sys

COMMANDS = {
    "prepare": "Phase 1 - validate raw M5 files and build the CA_1 long-format Parquet table",
    "segment": "Phase 2 - closure days, suspected stockout runs and per-item demand segments",
    "backtest": "Phase 3 - run rolling-origin backtests for forecasting models",
    "optimize": "Phase 6 - compute inventory policy parameters",
    "simulate": "Phase 7 - simulate and compare inventory policies",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dfio",
        description="Demand Forecasting & Inventory Optimization pipeline.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name, help_text in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name in ("prepare", "segment", "backtest"):
            p.add_argument("--config", default=None, help="data config YAML (default: configs/data.yaml)")
        if name in ("segment", "backtest"):
            p.add_argument("--segment-config", default=None, help="Phase 2 config (default: configs/segment.yaml)")
        if name == "backtest":
            p.add_argument("--backtest-config", default=None, help="Phase 3 config (default: configs/backtest.yaml)")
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

    cfg = load_backtest_config(args.backtest_config)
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


def main(argv: list[str] | None = None) -> int:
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
    print(f"'{args.command}' is not implemented yet ({COMMANDS[args.command]}).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
