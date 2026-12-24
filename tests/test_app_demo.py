"""The demo is invented: it can be rebuilt byte for byte in a folder without any M5 file (D227)."""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from dfio.app.demo import HOLDOUT_START, make_shop
from dfio.app.store import SYNTHETIC, open_store
from dfio.config import REPO_ROOT

DEMO = REPO_ROOT / "app" / "demo_data"
SCRAMBLED = f"""
import sys, numpy as np, dfio.app.demo as d
real = d.make_shop
def shop(seed):
    t = real(seed)
    late = t["d"].astype(str).str[2:].astype(int) >= {HOLDOUT_START}
    t.loc[late, "sales"] = np.random.default_rng(5).integers(0, 60, late.sum()).astype("int16")
    return t
d.make_shop = shop
d.build_demo(__import__("pathlib").Path(sys.argv[1]))
"""


def test_shop_is_invented_and_repeatable():
    a = make_shop()
    assert a.equals(make_shop()) and set(a["item_id"].str[:5]) == {"DEMO_"} and a["date"].min().year == 2030
    app = open_store(DEMO)
    n = len(app.dates)
    sold = a.sort_values(["item_id", "date"])["sales"].to_numpy().reshape(a["item_id"].nunique(), -1)
    assert app.synthetic and app.manifest["source"] == SYNTHETIC and (app.sales() == sold[:, :n]).all() and n == HOLDOUT_START - 1


@pytest.fixture(scope="module")
def clean_copy(tmp_path_factory):
    """The files git would hold, nothing else: no data/, no artifacts/."""
    root = tmp_path_factory.mktemp("clone") / "repo"
    names = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "src", "configs"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.split()
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / name, root / name)
    assert not (root / "data").exists()
    return root


def test_rebuild_without_m5_files_and_with_other_holdout_sales_gives_the_same_bytes(clean_copy):
    env = {**__import__("os").environ, "PYTHONPATH": str(clean_copy / "src"), "PYTHONIOENCODING": "utf-8"}
    outs = [clean_copy / "app" / "demo_data", clean_copy / "scrambled"]
    runs = [subprocess.Popen([sys.executable, *cmd], cwd=clean_copy, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
            for cmd in (["-m", "dfio", "build-demo"], ["-c", SCRAMBLED, str(outs[1])])]  # fmt: skip
    logs = [r.communicate()[0] for r in runs]
    assert [r.returncode for r in runs] == [0, 0], "\n".join(logs)
    committed = json.loads((DEMO / "manifest.json").read_text(encoding="utf-8"))["sha256"]
    for out in outs:
        assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["sha256"] == committed
        for name in committed:
            assert (out / name).read_bytes() == (DEMO / name).read_bytes(), name
    assert np.load(outs[1] / "sales.npy").shape[1] == HOLDOUT_START - 1
