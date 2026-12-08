"""MAG-a: the import law of ``mace.magnetic`` (MAG-a brief, "Import law").

``import mace``, ``import mace.magnetic`` and ``import mace.magnetic.sites`` load none of numpy, spglib, ase,
``mace.builder`` and ``mace.codes``; ``sites`` stays on the standard library when it is called (the question of
MAG-SPEC §6.2 imports it in an interactive run). Checked on ``sys.modules`` in a fresh interpreter.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HEAVY = ("numpy", "spglib", "ase", "mace.builder", "mace.codes")


def _loaded(code: str):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    script = code + "\nimport json, sys\nprint(json.dumps(sorted(sys.modules)))\n"
    out = subprocess.run([sys.executable, "-c", script], cwd=str(REPO), env=env, capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    mods = json.loads(out.stdout.strip().splitlines()[-1])
    return [m for m in mods if any(m == h or m.startswith(h + ".") for h in HEAVY)]


def test_import_mace_and_the_package_loads_nothing_heavy():
    assert _loaded("import mace, mace.magnetic") == []


def test_import_sites_loads_nothing_heavy():
    assert _loaded("import mace.magnetic.sites") == []


def test_sites_and_asks_run_on_the_standard_library():
    code = ("from mace.core.structure import Structure\n"
            "from mace.magnetic import sites\n"
            "s = Structure.from_cell([28, 8], [[0, 0, 0], [2.085, 2.085, 2.085]],"
            " [[0, 2.085, 2.085], [2.085, 0, 2.085], [2.085, 2.085, 0]], pbc=(True, True, True))\n"
            "assert sites.asks(s) == ['Ni']\n"
            "t = sites.sites(s, {'O': 1}, oxidation={'Ni': (2,)})\n"
            "assert t.marks() == ((28, 2.0), (8, 1.0)), t.marks()\n")
    assert _loaded(code) == []


def test_the_other_modules_import_lazily():
    assert _loaded("import mace.magnetic.cells, mace.magnetic.symmetry, mace.magnetic.orderings,"
                   " mace.magnetic.describe") == []
