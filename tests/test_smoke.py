"""Smoke tests: the package installs, imports and exposes its CLI."""

import dfio
from dfio.__main__ import COMMANDS, main


def test_package_imports():
    assert dfio.__version__


def test_cli_without_command_prints_help(capsys):
    assert main([]) == 0
    assert "prepare" in capsys.readouterr().out


def test_unimplemented_command_fails_loudly():
    assert "prepare" in COMMANDS
    assert main(["prepare"]) == 1
