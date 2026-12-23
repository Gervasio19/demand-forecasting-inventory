"""Smoke tests: the package installs, imports and exposes its CLI."""

import io
import sys

import dfio
from dfio.__main__ import COMMANDS, main


def test_package_imports():
    assert dfio.__version__


def test_cli_without_command_prints_help(capsys):
    assert main([]) == 0
    assert "prepare" in capsys.readouterr().out


def test_unimplemented_command_fails_loudly():
    assert "optimize" in COMMANDS
    assert main(["optimize"]) == 1


def test_summaries_can_be_redirected_on_a_cp1252_console(monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    assert main([]) == 0
    print("\u03c4 \u2208 [0, 1]")
    sys.stdout.flush()
    assert "\u03c4 \u2208" in raw.getvalue().decode("utf-8")
