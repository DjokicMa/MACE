"""FIX-P3f: a broken package is the Builder kind's refusal (BK82, F3-131), never a traceback, and nothing else is
(F3-61's guard); ``enumerate.groups`` refuses under its own title (F3-49) and its ``--groups-sites`` help says the
form (F3-47). Every kind runs through ``mace_cli`` (or, where the CLI's own file reader would refuse first, through
``mace.builder.run`` in a child process, the call the CLI, the GUI and the MCP tools make).

Sources of the expected values (VERIFY_RULES V2):
- the refusal: BK81's ``MISSING_PACKAGE`` sentence, "{kind} needs the Python package {package} ({hint})", typed here
  from ``contracts/BUILDER.md`` BK81/BK82, with each kind's title from its manifest (BK82: the reason the manifest
  shows) and the install hint "pip install <package>";
- the broken package: ``tests/data/import_break/sitecustomize.py`` (P6 README §10's finder): every import of a name in
  ``MACE_TEST_BREAK`` raises ``ImportError("broken wheel")`` while ``find_spec`` still finds it;
- MgO: rock salt, a = 4.212 Å (the two-atom CIF of P6 §10's commands), Mg on 4a and O on 4b of Fm-3m;
- benzene: a regular hexagon, C-C 1.39 Å and C-H 1.09 Å, H outward (its atoms 7-12 are the H);
- the healthy tube's line "(6, 6) tube, C24, 24 atoms": P6 §10's recorded run of the same command;
- the fetch recordings: ``tests/data/builder_fetch/`` and its MANIFEST (test_bld_fetch's ``Wire``).
"""
import json
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

from mace.builder import deps
from mace.core.refusal import RefusedError

BREAK = REPO_ROOT / "tests" / "data" / "import_break"
#: BK81's sentence (contracts/BUILDER.md), typed here
MISSING = "{kind} needs the Python package {package} (pip install {package})"
MGO_CIF = """data_MgO
_cell_length_a 4.212
_cell_length_b 4.212
_cell_length_c 4.212
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
_symmetry_Int_Tables_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Mg1 Mg 0 0 0
O1 O 0.5 0.5 0.5
"""


def benzene_xyz():
    import math
    lines = []
    for r, el in ((1.39, "C"), (1.39 + 1.09, "H")):
        for k in range(6):
            t = math.radians(60 * k)
            lines.append(f"{el} {r * math.cos(t):.6f} {r * math.sin(t):.6f} 0.000000")
    return f"12\nbenzene\n" + "\n".join(lines) + "\n"


def title(kind_id):
    from mace import builder
    return builder.get(kind_id).title


def mace(tmp_path, *args, broken=None):
    env = mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                   XDG_DATA_HOME=str(tmp_path / "xdgd"))
    if broken:
        env.update(PYTHONPATH=str(BREAK), MACE_TEST_BREAK=broken)
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(tmp_path), env=env,
                          text=True, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)


def child(tmp_path, code, broken, *args):
    """``code`` (with ``args``) in a child process with ``broken`` broken; its last line of output, as JSON."""
    env = mace_env(tmp_path, MACE_CONFIG_DIR=str(tmp_path / "cfg"), XDG_DATA_HOME=str(tmp_path / "xdgd"),
                   PYTHONPATH=f"{BREAK}:{REPO_ROOT}", MACE_TEST_BREAK=broken)
    p = subprocess.run([sys.executable, "-c", code, *args], cwd=str(tmp_path), env=env, text=True, capture_output=True,
                       timeout=600, stdin=subprocess.DEVNULL)
    assert p.returncode == 0 and "Traceback" not in p.stderr, (p.stdout[-3000:], p.stderr[-3000:])
    return json.loads(p.stdout.strip().splitlines()[-1])


def assert_refused(r, kind_id, package):
    out = r.stdout + r.stderr
    assert r.returncode == 2 and "Traceback" not in out, out[-3000:]
    assert f"mace build run: {MISSING.format(kind=title(kind_id), package=package)}" in out.splitlines(), out[-3000:]


# --- F3-131: the CLI, under a broken package -------------------------------------------------------------------

@pytest.mark.parametrize("kind_id, args", [
    ("nano.tube", ["--tube-n", "6"]),
    ("nano.ribbon", []),
    ("nano.wulff", ["--wulff-element", "Cu", "--wulff-e100", "1", "--wulff-e111", "0.8"]),
    ("nano.cluster", ["--cluster-element", "Cu"]),
])
def test_a_broken_ase_refuses_the_nanostructure_kinds(tmp_path, kind_id, args):
    r = mace(tmp_path, "build", "run", kind_id, *args, "--no-input", "--out", "o.extxyz", broken="ase")
    assert_refused(r, kind_id, "ase")
    assert not (tmp_path / "o.extxyz").exists()


@pytest.mark.parametrize("kind_id, args", [
    ("cell.standardize", []), ("cell.symmetrize", []), ("cell.defect", ["--defect-site", "1"]),
])
def test_a_broken_spglib_refuses_the_cell_kinds(tmp_path, kind_id, args):
    pytest.importorskip("ase")                         # the CLI reads the CIF with ase
    (tmp_path / "d.cif").write_text(MGO_CIF)
    r = mace(tmp_path, "build", "run", kind_id, "--input", "d.cif", *args, "--no-input", "--out", "o.cif",
             broken="spglib")
    assert_refused(r, kind_id, "spglib")
    assert not (tmp_path / "o.cif").exists()


def test_the_healthy_tube_is_unchanged(tmp_path):
    pytest.importorskip("ase")
    r = mace(tmp_path, "build", "run", "nano.tube", "--tube-n", "6", "--no-input", "--out", "t.extxyz")
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    assert "(6, 6) tube, C24, 24 atoms" in r.stdout + r.stderr


# --- F3-131: the API (the CLI's reader would refuse a broken ase first), grayed until reset() ----------------------

WIRE = """
import json, sys
from mace import builder
from mace.builder import deps
from mace.core.refusal import RefusedError
from mace.core.refusal import RefusedError
from mace.core.structure import Structure
a = 4.212
src = Structure.from_cell([12, 12, 12, 12, 8, 8, 8, 8], [(0, 0, 0), (0, a / 2, a / 2), (a / 2, 0, a / 2), (a / 2, a / 2, 0),
    (a / 2, 0, 0), (0, a / 2, 0), (0, 0, a / 2), (a / 2, a / 2, a / 2)], [(a, 0, 0), (0, a, 0), (0, 0, a)], pbc=(True,) * 3)
kind = builder.get("nano.wire")
try:
    builder.run(kind, source=src, values={})
    got = None
except RefusedError as exc:
    got = [r.reason for r in exc.refusals]
grayed = [r.reason for r in builder.availability(kind)]
deps.reset()
print(json.dumps({"refused": got, "grayed": grayed, "after_reset": [r.reason for r in builder.availability(kind)]}))
"""


def test_a_broken_ase_refuses_a_kind_with_a_source_and_grays_it_until_reset(tmp_path):
    out = child(tmp_path, WIRE, "ase")
    want = MISSING.format(kind=title("nano.wire"), package="ase")
    assert out == {"refused": [want], "grayed": [want], "after_reset": []}


ARRAYS = """
import json, sys
from mace import builder
from mace.core.refusal import RefusedError
from mace.core.structure import Structure
a = 4.212
src = Structure.from_cell([12, 12, 12, 12, 8, 8, 8, 8], [(0, 0, 0), (0, a / 2, a / 2), (a / 2, 0, a / 2), (a / 2, a / 2, 0),
    (a / 2, 0, 0), (0, a / 2, 0), (0, 0, a / 2), (a / 2, a / 2, a / 2)], [(a, 0, 0), (0, a, 0), (0, 0, a)], pbc=(True,) * 3)
values = {"cell.supercell": {"supercell.matrix": ((2, 0, 0), (0, 1, 0), (0, 0, 1))}, "cell.defect": {"defect.site": (0,)}}
kind = builder.get(sys.argv[1])
try:
    builder.run(kind, source=src, values=values.get(kind.id, {}))
    got = None
except RefusedError as exc:
    got = [r.reason for r in exc.refusals]
print(json.dumps({"refused": got}))
"""


@pytest.mark.parametrize("kind_id", ["cell.supercell", "cell.slab", "cell.defect", "cell.standardize",
                                     "cell.symmetrize"])
def test_a_broken_ase_refuses_the_cell_kinds_through_the_api(tmp_path, kind_id):
    """The kinds that take the source as arrays read it with ase before the kind runs (``Registry._call_arrays``):
    the GUI's and the MCP tools' call, where no file reader refuses first."""
    out = child(tmp_path, ARRAYS, "ase", kind_id)
    assert out == {"refused": [MISSING.format(kind=title(kind_id), package="ase")]}


FETCH = """
import json
from pathlib import Path
from mace import builder
from mace.builder import fetch
from mace.core.refusal import RefusedError
data = Path(%r)
routes = {e["url"]: e for e in json.loads((data / "MANIFEST.json").read_text())["entries"]}
class Answer:
    def __init__(self, url, body): self.url, self.body = url, body
    def geturl(self): return self.url
    def read(self, n=-1): return self.body if n is None or n < 0 else self.body[:n]
    def __enter__(self): return self
    def __exit__(self, *a): return False
fetch._open = lambda request, timeout: Answer(request.full_url, (data / routes[request.full_url]["file"]).read_bytes())
out = {}
for kid, values in (("fetch.rcsb", {"rcsb.id": "1P9I", "rcsb.crystal": True}), ("fetch.cod", {"cod.id": 1000053})):
    try:
        builder.run(builder.get(kid), values=values)
        out[kid] = None
    except RefusedError as exc:
        out[kid] = [r.reason for r in exc.refusals]
print(json.dumps(out))
"""


def test_a_broken_ase_refuses_the_fetch_kinds_that_read_with_it(tmp_path):
    """fetch.py's ase imports (rcsb.crystal's expansion, COD's reader) run inside ``deps.require`` (a guard, green at
    the base: the recorded answers, no network)."""
    out = child(tmp_path, FETCH % str(REPO_ROOT / "tests" / "data" / "builder_fetch"), "ase")
    assert out == {"fetch.rcsb": ["Structure from the PDB needs the Python package ase (pip install ase)"],
                   "fetch.cod": ["Crystal from COD needs the Python package ase (pip install ase)"]}


# --- F3-61 (not changed, by decision): only the named package's ImportError is "package missing" ---------------

def test_an_error_inside_require_is_not_a_missing_package():
    """Guard (green at the base): a ``require`` body that raises ValueError with the package healthy stays a
    ValueError, and the component is not grayed."""
    deps.reset()
    try:
        with pytest.raises(ValueError, match="^a bad SMILES$"):
            with deps.require("ase", "Test kind"):
                raise ValueError("a bad SMILES")
        assert "ase" not in deps._BROKEN
    finally:
        deps.reset()


def test_load_converts_only_an_import_error(monkeypatch):
    """``deps.load``: an import that raises something other than ImportError is not converted and grays nothing; a
    missing package is BK82's refusal and grays its component until reset()."""
    import importlib.abc
    import importlib.machinery

    class Boom(importlib.abc.Loader):
        def create_module(self, spec):
            raise RuntimeError("a broken extension")

        def exec_module(self, module):
            pass

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            return importlib.machinery.ModuleSpec(name, Boom()) if name == "bsym" else None

    for name in ("bsym", "icet"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [Finder()] + sys.meta_path)
    deps.reset()
    try:
        with pytest.raises(RuntimeError, match="^a broken extension$"):
            deps.load("bsym", "Test kind")
        assert "bsym" not in deps._BROKEN
        monkeypatch.setitem(sys.modules, "icet", None)            # import icet -> ImportError
        with pytest.raises(RefusedError) as exc:
            deps.load("icet", "Test kind")
        assert [r.reason for r in exc.value.refusals] == [MISSING.format(kind="Test kind", package="icet")]
        assert deps.status("icet")[0] is False and "icet" in deps._BROKEN
    finally:
        deps.reset()


# --- F3-49 and F3-47: enumerate.groups ------------------------------------------------------------------------

def test_a_broken_rdkit_refuses_the_enumeration_under_its_own_title(tmp_path):
    pytest.importorskip("ase")
    (tmp_path / "bz.xyz").write_text(benzene_xyz())
    r = mace(tmp_path, "build", "run", "enumerate.groups", "--input", "bz.xyz", "--groups-sites", "7",
             "--groups-set", "F", "--no-input", "--out", "D", broken="rdkit")
    assert_refused(r, "enumerate.groups", "rdkit")
    assert not (tmp_path / "D").exists()


def test_the_groups_sites_help_says_the_form(tmp_path):
    r = mace(tmp_path, "build", "run", "enumerate.groups", "--help")
    assert r.returncode == 0, r.stderr[-2000:]
    text = " ".join(r.stdout.split())
    assert "--groups-sites ATOMS The hydrogens (or other atoms) where a group may go (the selection): atom numbers " \
           "from 1, comma-separated" in text, r.stdout


def test_the_groups_sites_error_says_the_form(tmp_path):
    """REV-B n4: ``--groups-sites H`` answered "'groups.sites' must be an integer, not 'H'"."""
    pytest.importorskip("ase")
    (tmp_path / "bz.xyz").write_text(benzene_xyz())
    r = mace(tmp_path, "build", "run", "enumerate.groups", "--input", "bz.xyz", "--groups-sites", "7,H",
             "--groups-set", "F", "--no-input", "--out", "D")
    out = r.stdout + r.stderr
    assert r.returncode == 2 and "Traceback" not in out, out[-3000:]
    assert "mace build run: 'groups.sites' takes atom numbers from 1, comma-separated, not 'H'" in out.splitlines(), \
        out[-3000:]
    assert not (tmp_path / "D").exists()

