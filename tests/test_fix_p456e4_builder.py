"""FIX-P456e4: the Builder rows of REV-P456 after e2. A missing optional package refuses only what needs it
(R456-D-3 Identify Topology (RCSR) without RDKit, R456-D-10 a one-atom adsorbate without RDKit, R456-F-5 CrystalNets.jl
offered only when Julia has the package), the help shows the off switch of a setting that is on by default
(R456-D-6), PORMAKE's reading of a net file is said to depend on the computer (R456-D-9), the license document's
rows (F456-161) and the fragment library's notice (F456-162), and a detected 3DNA v2.4.8 build is academic-only
(F456-146 part 2, Marcus's answer 13 "a").

Sources of the expected values (VERIFY_RULES V2):
- the net names are RCSR's own, as ``tests/test_bld_topoview.py`` cites them: rock salt ``pcu``, sodalite ``sod``,
  HKUST-1 ``tbo``; ``mace analyze topology`` on NaCl answers without RDKit (REVIEW-P456-D D3's run: "8 x 6-c CS 6 18
  38 ... (Cl, Na)"); HKUST-1's one organic building unit is BTC (the COD 4002052 CIF's formula, read in
  ``test_bld_topoview``);
- a missing Python package: BK81's sentence ``"{kind} needs the Python package {package} ({hint})"``, typed here;
- the one-atom adsorbates on h-BN: REVIEW-P456-D D10's run with RDKit, "BHN, 3 atoms; H on ontop site 1 of 2" (the
  layer's 2 atoms from the suite's ``hBN_opt.out`` plus one); ``CO`` is a molecule (two atoms), which needs RDKit;
- the 18 settings that are on by default: REVIEW-P456-D D6's registry walk (``bio.repair`` x3, ``bio.trim``,
  ``enumerate.groups``, ``fetch.search``, ``fragment.*`` x3, ``molecule.*`` x6, ``screen.mlip``, ``bio.nucleic``,
  ``nano.carve``, ``molecule.sketch``), listed here by key; the help words "(on by default)": FIX-P456e4 decision 3;
- CrystalNets.jl: the error Julia prints for a package it cannot load (``tests/test_bld_topoview.py`` ``MISSING``,
  Julia's ``ArgumentError``); the hint "install Julia and the CrystalNets.jl package" (``deps.COMPONENTS``, BK106);
- PORMAKE's reading: REVIEW-P456-D D9 and ``docs/builder.md`` (package m): "PORMAKE's reading of a net file can differ
  between computers; MACE builds only on the reading it can check here";
- 3DNA: the forum's download page "3DNA v2.4.8-2023nov10 (with C source code, distributed under the CC-BY-NC-4.0
  license ...)" and the v2.4.9 tag's LICENSE "BSD 3-Clause License" (both quoted in ``tests/test_fix_p456e_3dna.py``);
  Marcus's answer 13 "a" (``briefs/P456/W-LANE-20261120.md``): "a detected 3DNA v2.4.8 is academic-only (opt-in,
  dated, tagged)"; the acknowledgment's texts and tag are the Builder's other non-commercial parts' (``licenses``);
- the fiber-models row: ``licenses.COMPONENTS["fiber-models"]`` (Marcus's "4 a", ``MARCUS_RULINGS.md:1536``: "keep
  bundled with the BSD-2 notice"); the fragment library: ``BUILDER_LICENSES.md`` "MACE's own SMILES list (MIT)".
Every acknowledgment here is recorded in the test's own scratch HOME (question 19, "19a").
"""
import datetime
import json
import lzma
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

NACL = REPO_ROOT / "examples" / "gui" / "structures" / "NaCl.cif"
SOD_CIF = REPO_ROOT / "examples" / "suite" / "1-porous" / "SOD" / "structure" / "SOD.cif"
HKUST_CIF = REPO_ROOT / "tests" / "data" / "analysis" / "HKUST1_COD4002052.cif"
HBN_OUT_XZ = REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "OPT" / "hBN_opt.out.xz"
FIBER_PDB = REPO_ROOT / "tests" / "data" / "builder_bio" / "fiber_B-DNA_ACGT.pdb"
FRAGMENTS = REPO_ROOT / "mace" / "builder" / "data" / "fragments.json"

MISSING_PY = "{kind} needs the Python package {package} (pip install {package})"
IDENTIFY = "Identify topology (RCSR)"
ADSORBATE = "Adsorbate on a surface"
CRYSTALNETS = "Identify topology (CrystalNets.jl)"
NO_DRAWING = "No drawing (RDKit is not installed)"
JULIA_MISSING = "ERROR: ArgumentError: Package CrystalNets not found in current path."
CN_HINT = "install Julia (conda install -c conda-forge julia, or julialang.org) and the CrystalNets.jl package"
PORMAKE_CLAUSE = ("PORMAKE's reading of a net file can differ between computers; MACE builds only on the reading it "
                  "can check here")
NC_TAG = "(non-commercial)"
TITLE_3DNA = "DNA or RNA helix (3DNA fiber)"

BLOCKER = '''
import importlib.abc, os, sys
_HIDE = frozenset(n for n in os.environ.get("MACE_TEST_HIDE", "").split(",") if n)
class _Hide(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in _HIDE:
            raise ModuleNotFoundError("No module named %r" % name, name=name)
        return None
if _HIDE:
    sys.meta_path.insert(0, _Hide())
'''


@pytest.fixture(scope="module")
def blocker(tmp_path_factory):
    """A folder whose ``sitecustomize`` hides the packages ``MACE_TEST_HIDE`` names (``find_spec`` raises
    ModuleNotFoundError, so ``deps`` probes them as not installed and an import fails as for a missing package)."""
    d = tmp_path_factory.mktemp("hide")
    (d / "sitecustomize.py").write_text(BLOCKER, encoding="utf-8")
    return d


def _env(tmp, blocker=None, hide=(), path=None, **extra):
    tmp.mkdir(parents=True, exist_ok=True)
    env = mace_env(tmp, MACE_CONFIG_DIR=str(tmp / "cfg"), XDG_DATA_HOME=str(tmp / "xdgd"),
                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
    env.pop("PYTHONPATH", None)
    env.pop("X3DNA", None)
    if blocker is not None:
        env["PYTHONPATH"] = str(blocker)
        env["MACE_TEST_HIDE"] = ",".join(hide)
    if path is not None:
        env["PATH"] = path
    env.update(extra)
    return env


def _mace(tmp, env, *args, timeout=600):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]], cwd=str(tmp),
                          env=env, text=True, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)


def _ok(r):
    assert r.returncode == 0, (r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    assert "Traceback" not in r.stderr, r.stderr[-3000:]
    return r


def _manifest(tmp, env):
    r = _ok(_mace(tmp, env, "build", "list", "--all", "--json"))
    return {k["id"]: k for k in json.loads(r.stdout)["kinds"]}


def _path(*folders):
    return os.pathsep.join([str(f) for f in folders] + [os.path.dirname(sys.executable), "/usr/bin", "/bin"])


# --- R456-D-3: Identify Topology (RCSR) without RDKit ----------------------------------------------------------------

def _identify(tmp, env, source, name):
    r = _ok(_mace(tmp, env, "build", "run", "topology.identify", "--input", source, "--no-input", "--out",
                  f"{name}.json"))
    return r, json.loads((tmp / f"{name}.json").read_text())


def test_identify_topology_names_rock_salt_and_sodalite_without_rdkit(tmp_path, blocker):
    pytest.importorskip("ase", reason="the CLI reads the CIF with ase")
    env = _env(tmp_path, blocker, hide=("rdkit",))
    for source, name, net in ((NACL, "nacl", "pcu"), (SOD_CIF, "sod", "sod")):
        _, report = _identify(tmp_path, env, source, name)
        assert report["summary"]["topologies"] == [net], (name, report["summary"])
        assert report["units"] == [], name                       # no metal and carbon: no building unit to draw


def test_identify_topology_names_hkust1_and_says_why_its_unit_is_not_drawn(tmp_path, blocker):
    pytest.importorskip("ase", reason="the CLI reads the CIF with ase")
    env = _env(tmp_path, blocker, hide=("rdkit",))
    r, report = _identify(tmp_path, env, HKUST_CIF, "hkust")
    assert "tbo" in report["summary"]["topologies"], report["summary"]
    units = report["units"]
    assert [u["label"] for u in units] == ["C9H3O6"] and units[0]["count"] == 32
    assert [(u["svg"], u["note"]) for u in units] == [(None, NO_DRAWING)]
    assert "drawn" not in r.stdout.replace("not drawn", ""), r.stdout


def test_the_build_menu_offers_identify_topology_without_rdkit(tmp_path, blocker):
    kinds = _manifest(tmp_path, _env(tmp_path, blocker, hide=("rdkit",)))
    entry = kinds["topology.identify"]
    assert entry["available"] is True, entry["refusals"]
    assert "rdkit" not in [c["name"] for c in entry["components"]]


# --- R456-D-10: a one-atom adsorbate without RDKit -------------------------------------------------------------------

@pytest.fixture
def hbn(tmp_path):
    out = tmp_path / "hBN_opt.out"
    out.write_text(lzma.open(HBN_OUT_XZ, "rt").read())
    return out


def _adsorb(tmp, env, source, molecule, name):
    return _mace(tmp, env, "build", "run", "surface.adsorbate", "--input", source, "--adsorbate-molecule", molecule,
                 "--adsorbate-site", "ontop", "--no-input", "--out", f"{name}.extxyz")


def _positions(path):
    import ase.io
    a = ase.io.read(str(path), format="extxyz")
    return list(a.get_chemical_symbols()), a.positions.round(6).tolist()


@pytest.mark.parametrize("molecule, symbol", [("[H]", "H"), ("O", "O"), ("[O]", "O"), ("[Pt]", "Pt")])
def test_a_one_atom_adsorbate_is_placed_without_rdkit(tmp_path, blocker, hbn, molecule, symbol):
    pytest.importorskip("pymatgen", reason="the adsorbate's site finder is pymatgen's")
    env = _env(tmp_path, blocker, hide=("rdkit",))
    r = _ok(_adsorb(tmp_path, env, hbn, molecule, "one"))
    formula = "".join(sorted(["B", "N", symbol]))      # Hill order of B, N and one atom: no carbon here
    assert f"{formula}, 3 atoms; {symbol} on ontop site 1 of 2" in r.stdout, r.stdout
    symbols, _ = _positions(tmp_path / "one.extxyz")
    assert sorted(symbols[:2]) == ["B", "N"] and symbols[2] == symbol


def test_a_molecule_still_needs_rdkit_and_says_so(tmp_path, blocker, hbn):
    pytest.importorskip("pymatgen", reason="the adsorbate's site finder is pymatgen's")
    env = _env(tmp_path, blocker, hide=("rdkit",))
    r = _adsorb(tmp_path, env, hbn, "CO", "co")
    assert r.returncode == 2 and "Traceback" not in r.stderr, (r.returncode, r.stderr[-2000:])
    assert MISSING_PY.format(kind=ADSORBATE, package="rdkit") in r.stderr, r.stderr
    r = _mace(tmp_path, env, "build", "run", "surface.adsorbate", "--input", hbn, "--adsorbate-molecule", "O",
              "--adsorbate-hydrogens", "--no-input", "--out", "water.extxyz")
    assert r.returncode == 2 and MISSING_PY.format(kind=ADSORBATE, package="rdkit") in r.stderr, r.stderr


def test_one_atom_is_the_same_with_and_without_rdkit(tmp_path, blocker, hbn):
    pytest.importorskip("pymatgen", reason="the adsorbate's site finder is pymatgen's")
    pytest.importorskip("rdkit", reason="the comparison needs an install with RDKit")
    _ok(_adsorb(tmp_path, _env(tmp_path, blocker, hide=("rdkit",)), hbn, "[H]", "hidden"))
    _ok(_adsorb(tmp_path, _env(tmp_path, blocker, hide=()), hbn, "[H]", "shown"))
    assert _positions(tmp_path / "hidden.extxyz") == _positions(tmp_path / "shown.extxyz")


def test_the_build_menu_offers_adsorbate_without_rdkit(tmp_path, blocker):
    pytest.importorskip("pymatgen", reason="the kind still needs pymatgen")
    kinds = _manifest(tmp_path, _env(tmp_path, blocker, hide=("rdkit",)))
    entry = kinds["surface.adsorbate"]
    assert entry["available"] is True, entry["refusals"]
    assert [c["name"] for c in entry["components"]] == ["pymatgen"]


# --- R456-F-5: CrystalNets.jl only where Julia has the package --------------------------------------------------------

def _julia(folder, *, rc=1, err=JULIA_MISSING, sleep=0):
    """A stand-in ``julia`` that appends its arguments to ``calls.txt``, sleeps, prints ``err`` and exits ``rc``."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "err.txt").write_text(err + "\n", encoding="utf-8")
    script = folder / "julia"
    script.write_text(f'#!/bin/sh\necho "$*" >> "{folder}/calls.txt"\nsleep {sleep}\ncat "{folder}/err.txt" >&2\n'
                      f'exit {rc}\n', encoding="utf-8")
    script.chmod(0o755)
    return folder


def _julia_reason():
    return f"{CRYSTALNETS} needs the Julia package CrystalNets ({CN_HINT})"


def test_without_the_julia_package_the_kind_is_grayed_with_the_hint(tmp_path):
    jbin = _julia(tmp_path / "jbin")
    kinds = _manifest(tmp_path, _env(tmp_path, path=_path(jbin)))
    entry = kinds["topology.crystalnets"]
    assert entry["available"] is False
    assert [r["reason"] for r in entry["refusals"]] == [_julia_reason()]
    assert len((jbin / "calls.txt").read_text().splitlines()) == 1        # one probe per process (cached)


def test_without_the_julia_package_the_run_is_a_mace_sentence(tmp_path):
    pytest.importorskip("ase", reason="the CLI reads the CIF with ase")
    jbin = _julia(tmp_path / "jbin")
    r = _mace(tmp_path, _env(tmp_path, path=_path(jbin)), "build", "run", "topology.crystalnets", "--input", NACL,
              "--no-input", "--out", "cn.json")
    assert r.returncode == 2 and "Traceback" not in r.stderr, (r.returncode, r.stderr[-2000:])
    assert "mace build run: " + _julia_reason() in r.stderr, r.stderr
    assert "julia stopped" not in r.stderr and "ArgumentError" not in r.stderr, r.stderr


def test_the_mcp_list_and_the_gui_manifest_say_the_same(tmp_path, monkeypatch):
    jbin = _julia(tmp_path / "jbin")
    monkeypatch.setenv("PATH", _path(jbin))
    from mace.builder import deps, mcp
    from mace import builder
    deps.reset()
    try:
        listed = {k["id"]: k for k in mcp.builder_list(full=True)["kinds"]}
        assert [r["reason"] for r in listed["topology.crystalnets"]["refusals"]] == [_julia_reason()]
        gui = {k["id"]: k for k in builder.manifest()["kinds"]}            # the GUI's Build menu reads this manifest
        assert gui["topology.crystalnets"]["refusals"] == listed["topology.crystalnets"]["refusals"]
    finally:
        deps.reset()


def test_a_julia_run_that_cannot_load_the_package_grays_the_kind(tmp_path, monkeypatch):
    """The probe passed (a julia that answers 0 to it), then the run finds the package missing: the refusal is the
    manifest's sentence, and the kind is grayed from then on."""
    pytest.importorskip("ase")
    folder = tmp_path / "jbin"
    folder.mkdir()
    script = folder / "julia"
    script.write_text('#!/bin/sh\ncase "$*" in *find_package*) exit 0;; esac\n'
                      f'echo "{JULIA_MISSING}" >&2\necho "Stacktrace:" >&2\nexit 1\n', encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", _path(folder))
    from mace import builder
    from mace.builder import deps
    from mace.core.refusal import RefusedError
    from mace.core.structure import Structure
    import ase.io
    a = ase.io.read(str(NACL))
    s = Structure.from_cell([int(z) for z in a.numbers], a.positions.tolist(), a.cell[:].tolist(), pbc=(True,) * 3)
    deps.reset()
    try:
        k = builder.get("topology.crystalnets")
        assert builder.availability(k) == ()
        with pytest.raises(RefusedError) as e:
            builder.run(k, source=s, values={}, ctx=_Ctx(tmp_path))
        assert [r.reason for r in e.value.refusals] == [_julia_reason()]
        assert [r.reason for r in builder.availability(k)] == [_julia_reason()]
    finally:
        deps.reset()


class _Ctx:
    canceled = False

    def __init__(self, work):
        self.work_dir = str(work)

    def progress(self, fraction, message="", force=False):
        pass

    def check(self):
        pass


def test_the_julia_probe_is_bounded_in_time(tmp_path):
    jbin = _julia(tmp_path / "jbin", sleep=30)
    t0 = time.monotonic()
    kinds = _manifest(tmp_path, _env(tmp_path, path=_path(jbin), MACE_JULIA_PROBE_TIMEOUT="2"))
    assert time.monotonic() - t0 < 25
    assert kinds["topology.crystalnets"]["available"] is True     # undecided: grayed by nothing; the run decides


def test_the_julia_package_sentence_passes_the_reason_lint():
    from mace.codes.base import lint_reason
    assert lint_reason(_julia_reason()) == []


# --- R456-D-6: the help shows the off switch of a setting that is on by default --------------------------------------

#: REVIEW-P456-D D6's registry walk: kind -> its bool settings that are on by default
DEFAULT_ON = {
    "bio.repair": ("repair.missing_atoms", "repair.nonstandard", "repair.hydrogens"),
    "bio.trim": ("trim.whole_residues",),
    "bio.nucleic": ("nucleic.double",),
    "enumerate.groups": ("groups.clean",),
    "fetch.search": ("search.exclusive",),
    "fragment.swap": ("swap.clean",),
    "fragment.attach": ("attach.clean",),
    "fragment.remove": ("remove.clean",),
    "molecule.from_smiles": ("smiles.hydrogens",),
    "molecule.from_file": ("file.hydrogens",),
    "molecule.embed": ("embed.hydrogens", "embed.keep_stereo"),
    "molecule.perceive": ("perceive.orders",),
    "molecule.sketch": ("sketch.hydrogens",),
    "nano.carve": ("carve.symmetric",),
    "screen.mlip": ("screen.save",),
}


def _flag(key):
    return key.replace(".", "-").replace("_", "-")


def test_the_eighteen_default_on_settings_are_the_registrys():
    from mace import builder
    walk = {}
    for k in builder.default_registry().kinds(include_hidden=True):
        keys = tuple(s.key for s in k.params if s.type == "bool" and s.default is True)
        if keys:
            walk[k.id] = keys
    assert walk == DEFAULT_ON
    assert sum(len(v) for v in walk.values()) == 18


def _help_entries(text):
    """{option: its help text, joined} from argparse's help: an option line starts with two spaces and "-"."""
    out, current = {}, None
    for line in text.splitlines():
        m = re.match(r"^  (-[^ ,]+)(?:[ ,][^ ]*)*?(?:  +(.*))?$", line)
        if m and line.startswith("  -"):
            current = m.group(1)
            out[current] = (m.group(2) or "").strip()
        elif current and line.startswith("    ") and line.strip():
            out[current] = (out[current] + " " + line.strip()).strip()
        else:
            current = None if not line.strip() or not line.startswith(" ") else current
    return out


@pytest.mark.parametrize("kind", sorted(DEFAULT_ON))
def test_the_help_shows_the_off_switch_and_says_on_by_default(tmp_path, kind):
    r = _ok(_mace(tmp_path, _env(tmp_path), "build", "run", kind, "--help"))
    entries = _help_entries(r.stdout)
    for key in DEFAULT_ON[kind]:
        off = "--no-" + _flag(key)
        assert off in entries, (off, sorted(entries))
        assert entries[off].startswith("Do not "), (off, entries[off])           # what off does (U-065)
        assert "--" + _flag(key) not in entries, key              # the switch that does nothing is not listed
        assert off in " ".join(r.stdout.split("\n\n")[0].split())  # the usage line names it too


def test_both_switches_still_parse():
    import argparse
    from mace import builder
    from mace.codes import schema
    spec = next(s for s in builder.get("bio.nucleic").params if s.key == "nucleic.double")
    p = argparse.ArgumentParser()
    schema.add_arguments(p, [spec])
    assert vars(p.parse_args([])) == {}
    assert vars(p.parse_args(["--nucleic-double"])) == {"nucleic.double": True}
    assert vars(p.parse_args(["--no-nucleic-double"])) == {"nucleic.double": False}


def test_a_setting_off_by_default_keeps_its_help():
    import argparse
    from mace import builder
    from mace.codes import schema
    spec = next(s for s in builder.get("bio.nucleic_3dna").params if s.key == "fiber.single")
    p = argparse.ArgumentParser()
    schema.add_arguments(p, [spec])
    text = " ".join(p.format_help().split())
    assert "--fiber-single Only the strand of the sequence, without its partner" in text
    assert "--no-fiber-single" not in text and "on by default" not in text


# --- R456-D-9: PORMAKE's reading of a net file -----------------------------------------------------------------------

def test_no_read_says_the_reading_can_differ_and_keeps_the_exception_out():
    from mace.builder import frameworks
    assert PORMAKE_CLAUSE in frameworks.NO_READ
    assert "{message}" not in frameworks.NO_READ
    assert frameworks.NO_READ.endswith("try the other embedding")


# --- F456-146 part 2: a detected 3DNA v2.4.8 build is academic-only --------------------------------------------------

VERSIONS = {"v2.4.8": "3DNA v2.4.8-2023nov10", "v2.4.9": "3DNA v2.4.9-2025dec09", "v2.4.10": "3DNA v2.4.10-2026nov01"}


def _fiber(folder):
    """A stand-in ``fiber`` on PATH that writes the recorded PDB to its last argument (``test_fix_p456e_3dna``'s)."""
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / "fiber"
    f.write_text(f'#!/bin/sh\nfor a in "$@"; do last="$a"; done\ncp "{FIBER_PDB}" "$last"\n')
    f.chmod(0o755)
    return folder


def _x3dna(root, version):
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "config" / "version").write_text(f"{VERSIONS[version]}, created and maintained by the 3DNA authors\n")
    return root


def _env3dna(tmp, version=None):
    env = _env(tmp, path=_path(_fiber(tmp / "bin")))
    if version is not None:
        env["X3DNA"] = str(_x3dna(tmp / "x3dna", version))
    return env


def _needs_ack_reason():
    from mace.core.refusal import NEEDS_ACK
    from mace.builder import licenses
    return NEEDS_ACK.format(what=TITLE_3DNA, how=licenses.ACK_HOW.format(tool="3dna-nc"))


def test_the_v248_license_row():
    from mace.builder import licenses
    c = licenses.COMPONENTS["3dna-nc"]
    assert (c.license, c.verdict, c.commercial, c.ack_required, c.source, c.tag) == (
        "CC-BY-NC-4.0 (3DNA v2.4.8)", "opt-in", False, True, "user", NC_TAG)
    assert licenses.COMPONENTS["3dna"].verdict == "default"                # v2.4.9 or later: ruling C4


def test_v248_without_the_acknowledgment_is_refused_and_grayed(tmp_path):
    env = _env3dna(tmp_path, "v2.4.8")
    entry = _manifest(tmp_path, env)["bio.nucleic_3dna"]
    assert entry["available"] is False
    assert [(r["reason"], r["value"], r["category"], r["fix"]) for r in entry["refusals"]] == [
        (_needs_ack_reason(), "3dna-nc", "license", "acknowledge")]
    assert entry["license"]["verdict"] == "opt-in" and entry["license"]["tag"] == NC_TAG
    r = _mace(tmp_path, env, "build", "run", "bio.nucleic_3dna", "--fiber-sequence", "ACGT", "--no-input", "--out",
              "helix.extxyz")
    assert r.returncode == 2 and _needs_ack_reason() in r.stderr, (r.returncode, r.stderr[-2000:])
    assert not (tmp_path / "helix.extxyz").exists()


@pytest.mark.parametrize("version", ["v2.4.9", "v2.4.10"])
def test_v249_or_later_runs_as_a_normal_tool(tmp_path, version):
    pytest.importorskip("ase", reason="the CLI writes the built helix with ase")
    env = _env3dna(tmp_path, version)
    entry = _manifest(tmp_path, env)["bio.nucleic_3dna"]
    assert entry["available"] is True and entry["license"]["verdict"] == "default", entry["refusals"]
    _ok(_mace(tmp_path, env, "build", "run", "bio.nucleic_3dna", "--fiber-sequence", "ACGT", "--no-input", "--out",
              "helix.extxyz"))
    from mace.builder import record
    rec = record.read_sidecar(tmp_path / "helix.build.json")
    assert rec.recipe_dict()["components"]["3dna"] == VERSIONS[version]
    assert not [p for p in rec.provenance if p[0] in ("license_tag", "acknowledged")]


def test_v248_after_the_dated_acknowledgment_runs_and_is_tagged(tmp_path):
    pytest.importorskip("ase", reason="the CLI writes the built helix with ase")
    env = _env3dna(tmp_path, "v2.4.8")
    r = _mace(tmp_path, env, "build", "setup", "3dna-nc", "--yes")              # no flag: nothing recorded
    assert r.returncode != 0 and not (tmp_path / "cfg" / "licenses" / "3dna-nc.json").exists()
    _ok(_mace(tmp_path, env, "build", "setup", "3dna-nc", "--accept-academic-license", "--yes"))
    ack = json.loads((tmp_path / "cfg" / "licenses" / "3dna-nc.json").read_text())
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    assert str(ack["acknowledged_utc"])[:10] == today and ack["license"] == "CC-BY-NC-4.0 (3DNA v2.4.8)"
    assert _manifest(tmp_path, env)["bio.nucleic_3dna"]["available"] is True
    _ok(_mace(tmp_path, env, "build", "run", "bio.nucleic_3dna", "--fiber-sequence", "ACGT", "--no-input", "--out",
              "helix.extxyz"))
    from mace.builder import record
    rec = record.read_sidecar(tmp_path / "helix.build.json")
    assert rec.recipe_dict()["components"]["3dna"] == VERSIONS["v2.4.8"]
    assert ("license_tag", NC_TAG) in rec.provenance
    assert ("acknowledged", f"3dna-nc {today}") in rec.provenance


def test_the_gui_offers_the_acknowledgment_for_v248(tmp_path, monkeypatch):
    """The GUI's acknowledgment route (F456-30) takes the v2.4.8 row: a 409 with its license, then the record."""
    monkeypatch.setenv("MACE_CONFIG_DIR", str(tmp_path / "cfg"))
    from mace.gui import builder_routes

    class H:
        def __init__(self):
            self.answers = []

        def _json(self, obj, status=200, timing=None):
            self.answers.append((status, obj))
            return obj

        def _error(self, status, text):
            self.answers.append((status, text))
            return text

    h = H()
    builder_routes._acknowledge(h, "3dna-nc", {})
    assert h.answers[-1][0] == 409 and h.answers[-1][1]["license"]["license"] == "CC-BY-NC-4.0 (3DNA v2.4.8)"
    builder_routes._acknowledge(h, "3dna-nc", {"accept": True})
    assert h.answers[-1][0] == 200 and (tmp_path / "cfg" / "licenses" / "3dna-nc.json").is_file()


# --- F456-161, F456-162: the license document's rows and the fragment library's notice -------------------------------

def _rows():
    import test_bld_licenses as T
    return T._doc_rows(T._planning_doc(T.LICENSES_DOC))


def test_the_license_document_has_the_fiber_models_and_the_v248_rows():
    rows = _rows()
    assert rows["fiber-models"]["verdict"].startswith("**default**") and rows["fiber-models"]["commercial"].startswith(
        "yes")
    assert rows["3dna-nc"]["verdict"].startswith("**opt-in** (academic acknowledgment)")
    assert rows["3dna-nc"]["commercial"].startswith("**no**")


def test_the_fragment_library_has_its_notice():
    notice = FRAGMENTS.parent / "README.md"
    assert notice.is_file()
    text = " ".join(notice.read_text(encoding="utf-8").split())
    assert "`fragments.json`" in text and "MACE's own" in text and "MIT" in text
    names = list(json.loads(FRAGMENTS.read_text(encoding="utf-8"))["groups"])
    assert len(names) > 10
    from mace.builder import licenses
    assert "fragments" not in licenses.COMPONENTS                  # attribution only (BUILDER_LICENSES.md:62)
