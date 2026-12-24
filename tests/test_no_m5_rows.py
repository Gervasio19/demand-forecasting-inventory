"""No M5 item id next to numbers in anything that is published as text (D215).

Images cannot be read here: figures must not plot single M5 items, and notebooks must not embed images.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ITEM_ID = re.compile(r"(?:FOODS|HOBBIES|HOUSEHOLD)_\d_\d{3}")
NUMBER = re.compile(r"(?<![A-Za-z_\d])\d+(?:[.,]\d+)*")
TEXT = [ROOT / "README.md", *(p for d in ("reports", "docs", "app") for s in ("md", "json", "csv", "html") for p in sorted((ROOT / d).rglob(f"*.{s}")))]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def blocks(text: str) -> list[str]:
    """Paragraphs; every row of a table is a block of its own."""
    out = []
    for part in re.split(r"\n\s*\n", text):
        rows = [r for r in part.splitlines() if r.lstrip().startswith("|")]
        out += rows + ["\n".join(r for r in part.splitlines() if not r.lstrip().startswith("|"))]
    return out


def leaks(parts: list[str]) -> list[str]:
    return [b[:120] for b in parts if ITEM_ID.search(b) and NUMBER.search(ITEM_ID.sub("", b))]


def notebook_parts(nb: dict) -> list[str]:
    parts = []
    for cell in nb["cells"]:
        parts += blocks("".join(cell["source"]))
        for o in cell.get("outputs", []):
            # an output is one block: an HTML table puts the id and its values on different lines
            parts += ["".join(o.get("text", []))] + ["".join(v) for v in o.get("data", {}).values() if not isinstance(v, dict)]
    return parts


@pytest.mark.parametrize("path", TEXT, ids=lambda p: p.name)
def test_no_item_values_in_documents(path):
    text = path.read_text(encoding="utf-8")
    assert leaks([text] if path.suffix != ".md" else blocks(text)) == []


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_no_item_values_in_notebooks(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert leaks(notebook_parts(nb)) == []
    assert not any(k.startswith("image/") for c in nb["cells"] for o in c.get("outputs", []) for k in o.get("data", {}))


def test_the_check_finds_what_was_exposed():
    """Same shapes as the old outputs, with invented values."""
    html = "<tr>\n<td>FOODS_9_999</td>\n<td>7</td>\n</tr>"
    assert leaks([html]) and leaks(blocks("`FOODS_9_999`: 12 units\non one day")) and leaks(blocks("| FOODS_9_999 | 1.23 |"))
    assert leaks(notebook_parts({"cells": [{"source": [], "outputs": [{"text": ["0  FOODS_9_999  5"]}]}]}))
    assert not leaks(blocks("| item | `FOODS_9_999` |\n| rows | 12 |")) and not leaks(blocks("12 items of FOODS_9"))
