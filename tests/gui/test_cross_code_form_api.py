"""GUI Setup's form after another code's run shows the defaults the input is written with: the method the hand-off
maps from the parent (origin ``parent-mapped``), as ``mace convert --explain-defaults`` names them (F456-124, QL-NEXT-c's
second leftover; FIX-P456g3).

The suite's CRYSTAL HSEsol-3c SP of SOD (``SOD_sp.out``) into a QE SP: the CLI maps HSEsol-3c to its base functional
HSEsol and carries the spin setting (``mace.codes.handoff``'s verdict); the form showed QE's own HSE06 from MACE.
Expected texts: the CLI's own ``--explain-defaults`` lines, read at test time."""
import lzma
import os
import re
import shutil
import subprocess
import sys

import pytest

from test_code_setup_api import form

import guiharness as H

pytest.importorskip("ase")

REPO = H.REPO_ROOT
SOD = REPO / "examples" / "suite" / "1-porous" / "SOD" / "SP" / "SOD_sp.out.xz"


def test_the_cross_code_form_shows_the_mapped_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    root = tmp_path / "proj"
    root.mkdir()
    (root / "SOD_sp.out").write_bytes(lzma.decompress(SOD.read_bytes()))
    shutil.copyfile(SOD.parent / "SOD_sp.d12", root / "SOD_sp.d12")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "convert", "--code", "qe", "--batch",
                        "--calc-type", "SP", "--explain-defaults", "SOD_sp.out"], cwd=str(root), env=env,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    line = next(l for l in p.stdout.splitlines() if l.strip().startswith("Functional:"))
    assert "(from the parent" in line, line
    name = re.search(r"Functional: (?:.*? - )?(\S+) \(", line).group(1)
    f = form(root, {"code": "qe", "calc_type": "SP"}, path="SOD_sp.out")
    f = f[1] if isinstance(f, tuple) else f
    by = {x["key"]: x["default"] for x in f["fields"]}
    assert by["method.functional"]["origin"] == "parent-mapped", by["method.functional"]
    assert by["method.functional"]["value"].upper() == name.upper(), (by["method.functional"], line)
