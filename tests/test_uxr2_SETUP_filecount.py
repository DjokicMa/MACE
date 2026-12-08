"""The plan's file count against a real install: each wheel in MACE_TEST_SETUP_WHEELS (PROPKA and PDB2PQR, small pure
wheels fetched once beforehand) is installed with pip into a folder of this test's own (``--no-deps --no-index
--target``: nothing reaches an index and nothing lands in the environment), the folder is walked, and the count of
``pyextras.files_of`` over the wheel's RECORD (with what pip adds) must be within 2 % of the entries on disk; so must
the count over the installed RECORD.

Skipped without MACE_TEST_SETUP_WHEELS (CI has no wheels and no index).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

WHEELS = os.environ.get("MACE_TEST_SETUP_WHEELS")
NAMES = ("propka", "pdb2pqr")
pytestmark = pytest.mark.skipif(not WHEELS, reason="MACE_TEST_SETUP_WHEELS names no folder of wheels")


def _wheel(name):
    found = sorted(p for p in Path(WHEELS).glob("*.whl") if p.name.lower().startswith(name + "-"))
    assert found, f"no {name} wheel in {WHEELS}"
    return found[-1]


def _entries(top):
    n = 0
    for _, dirs, files in os.walk(top):
        n += len(dirs) + len(files)
    return n


@pytest.mark.parametrize("name", NAMES)
def test_the_formula_counts_what_pip_installs_within_two_percent(tmp_path, name):
    from mace.setup import pyextras
    whl = _wheel(name)
    target = tmp_path / "target"
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--find-links", WHEELS,
                        "--target", str(target), "--disable-pip-version-check", name], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    disk = _entries(target)
    formula = pyextras.files_of(pyextras.wheel_paths(whl, requested=True))
    info = next(p for p in target.iterdir() if p.name.endswith(".dist-info"))
    installed = pyextras.files_of(line.split(",")[0] for line in (info / "RECORD").read_text().splitlines() if line)
    for count in (formula, installed):
        assert abs(count - disk) <= 0.02 * disk, (name, formula, installed, disk)
    assert disk > 50, disk                    # a real package, not an empty folder
