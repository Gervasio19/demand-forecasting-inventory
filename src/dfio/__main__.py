"""Command-line entry point: ``python -m dfio <command>``.

Commands are added phase by phase. Running a command that is not implemented
yet exits with a clear message instead of failing silently.
"""

from __future__ import annotations

import argparse
import sys

COMMANDS = {
    "prepare": "Phase 1 - validate raw M5 files and build the CA_1 long-format Parquet table",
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
        if name == "prepare":
            p.add_argument("--config", default=None, help="data config YAML (default: configs/data.yaml)")
    return parser


def run_prepare(config: str | None) -> int:
    from dfio.config import load_data_config
    from dfio.data.load import RawDataMissingError
    from dfio.data.prepare import format_summary, prepare
    from dfio.data.validate import DataContractError

    try:
        report = prepare(load_data_config(config))
    except (RawDataMissingError, DataContractError) as err:
        print(f"prepare: FAILED - {type(err).__name__}\n{err}", file=sys.stderr)
        return 1
    print(format_summary(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "prepare":
        return run_prepare(args.config)
    print(f"'{args.command}' is not implemented yet ({COMMANDS[args.command]}).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
