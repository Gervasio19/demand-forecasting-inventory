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
        sub.add_parser(name, help=help_text)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    print(f"'{args.command}' is not implemented yet ({COMMANDS[args.command]}).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
