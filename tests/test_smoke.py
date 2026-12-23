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


def test_every_command_is_implemented(monkeypatch, capsys):
    monkeypatch.setitem(COMMANDS, "later", "a command of a later phase")
    assert main(["later"]) == 1
    assert "not implemented" in capsys.readouterr().out


def test_optimize_without_inputs_fails_loudly(tmp_path, capsys):
    from helpers import write_config

    assert main(["optimize", "--config", str(write_config(tmp_path, absolute=True))]) == 1
    assert "optimize: FAILED" in capsys.readouterr().err


def test_summaries_can_be_redirected_on_a_cp1252_console(monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    assert main([]) == 0
    print("\u03c4 \u2208 [0, 1]")
    sys.stdout.flush()
    assert "\u03c4 \u2208" in raw.getvalue().decode("utf-8")
