"""FIX-P456e3: ``mace build save``'s edit rule on a CIF and on a machine that does not rebuild a record bit for bit
(PB-T1's D1; F456-198), through ``mace_cli``.

D1: ASE's CIF writer keeps a 3D cell's lengths, angles and fractional coordinates, not its orientation (it writes
the cell turned into the standard one, a along x), so a just-built CIF of a cell in another orientation (the example
suite's primitive MgO, ``examples/suite/builder/cell/mgo-supercell/MgO.extxyz``) was called edited by the save.

F456-198: on a machine whose floating point differs (another OpenBLAS kernel family: the suite's recipes were
recorded on an AVX-512 node, dev-amd20 has AVX2 only), a rebuild's fingerprint is not the record's although the
structure is the same within 4e-14 Å, so the save said "could not be checked (rebuild: different)" where
``mace build rebuild <file>`` says "same (float noise)". A record whose fingerprint the rebuild does not give stands
for that machine here (its fingerprint replaced), so the case runs on any machine.

Sources (V2): the verdicts and exit codes from ``mace build rebuild`` run on the same file (``record._EXIT``); the
refusal texts from ``mace.builder.cli`` (EDITED, UNCHECKED); the moved atom by hand (0.01 Å, 1e4 times
``record.EXACT_TOL``).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

MGO = REPO_ROOT / "examples" / "suite" / "builder" / "cell" / "mgo-supercell" / "MgO.extxyz"


def _mace(cwd, *args):
    env = mace_env(Path(cwd) / "env", MACE_CONFIG_DIR=str(Path(cwd) / "cfg"), MACE_SITE_CONFIG=str(Path(cwd) / "site.toml"),
                   XDG_DATA_HOME=str(Path(cwd) / "xdgd"))
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]], cwd=str(cwd), env=env,
                          text=True, capture_output=True, timeout=900, stdin=subprocess.DEVNULL)


def _ok(r):
    assert r.returncode == 0, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    return r


def _wrote(r):
    """The file ``mace build run`` wrote (its 'Wrote <file> (...' line)."""
    line = next(x for x in r.stdout.splitlines() if x.startswith("Wrote "))
    return line.split()[1]


def _saved(r):
    """The save's own line (a new database may print its set-up lines first)."""
    return any(x.startswith("Saved ") for x in r.stdout.splitlines())


def _refusal(r, text):
    assert r.returncode == 2, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    assert text in r.stderr, r.stderr[-2000:]


def _edited_text():
    from mace.builder import cli
    return cli.EDITED


def _unchecked_head():
    from mace.builder import cli
    return cli.UNCHECKED.split("{why}")[0]


def _not_reproduced(sidecar: Path) -> None:
    """The record as another machine sees it: a fingerprint the rebuild here does not give."""
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    pairs = data["record"]["provenance"]
    assert any(k == "fingerprint" for k, _ in pairs)
    data["record"]["provenance"] = [[k, "0" * 64 if k == "fingerprint" else v] for k, v in pairs]
    sidecar.write_text(json.dumps(data), encoding="utf-8")


def _move_first_atom(path: Path, by: float) -> None:
    from ase.io import read, write
    atoms = read(str(path))
    atoms.positions[0, 0] += by
    fmt = "cif" if path.suffix == ".cif" else "extxyz"
    write(str(path), atoms, format=fmt)


# ------------------------------------------------------------------------------------------------ D1: a CIF

def _supercell_cif(tmp_path):
    pytest.importorskip("ase")
    shutil.copyfile(MGO, tmp_path / "MgO.extxyz")
    r = _ok(_mace(tmp_path, "build", "run", "cell.supercell", "--input", "MgO.extxyz", "--supercell-matrix",
                  "2 0 0 0 2 0 0 0 2", "--no-input"))
    cif = tmp_path / _wrote(r)
    assert cif.suffix == ".cif", cif
    return cif


def test_a_just_built_cif_of_a_turned_cell_saves_with_its_record(tmp_path):
    cif = _supercell_cif(tmp_path)
    assert "_cell_angle_alpha" in cif.read_text(encoding="utf-8")
    r = _mace(tmp_path, "build", "rebuild", cif.name)
    assert r.returncode == 0 and r.stdout.startswith("Rebuild: same"), (r.stdout, r.stderr)
    r = _ok(_mace(tmp_path, "build", "save", cif.name, "--db", "m.db"))
    assert _saved(r), r.stdout


def test_a_cif_with_a_moved_atom_is_still_edited(tmp_path):
    """Guard (green before the fix): the turned cell is undone, a moved atom is not."""
    cif = _supercell_cif(tmp_path)
    _move_first_atom(cif, 0.01)
    _refusal(_mace(tmp_path, "build", "save", cif.name, "--db", "m.db"), _edited_text())


# ------------------------------------------------------------------- F456-198: a rebuild that is not bit for bit

def _tube(tmp_path):
    pytest.importorskip("ase")
    r = _ok(_mace(tmp_path, "build", "run", "nano.tube", "--tube-n", "6", "--no-input"))
    f = tmp_path / _wrote(r)
    return f, f.with_name(f.stem + ".build.json")


def test_save_agrees_with_rebuild_when_the_fingerprint_is_not_reproduced_exact_kind(tmp_path):
    f, side = _tube(tmp_path)
    _not_reproduced(side)
    r = _mace(tmp_path, "build", "rebuild", f.name)
    assert r.returncode == 0 and r.stdout.startswith("Rebuild: same"), (r.stdout, r.stderr)
    r = _ok(_mace(tmp_path, "build", "save", f.name, "--db", "m.db"))
    assert _saved(r), r.stdout


def test_save_agrees_with_rebuild_when_the_fingerprint_is_not_reproduced_tolerance_kind(tmp_path):
    pytest.importorskip("rdkit")
    pytest.importorskip("ase")
    r = _ok(_mace(tmp_path, "build", "run", "molecule.from_smiles", "--smiles-text", "CCO", "--seed", "1",
                  "--no-input"))
    f = tmp_path / _wrote(r)
    _not_reproduced(f.with_name(f.stem + ".build.json"))
    r = _mace(tmp_path, "build", "rebuild", f.name)
    assert r.returncode == 0 and r.stdout.startswith("Rebuild: within_tolerance"), (r.stdout, r.stderr)
    r = _ok(_mace(tmp_path, "build", "save", f.name, "--db", "m.db"))
    assert _saved(r), r.stdout


def test_a_moved_atom_is_not_saved_on_either_machine(tmp_path):
    """Guard (green before the fix): where the record is rebuilt bit for bit a moved atom is edited; where it is
    not, the rebuild against the file is different, so the record cannot be checked (never saved, never edited)."""
    f, side = _tube(tmp_path)
    _move_first_atom(f, 0.01)
    _refusal(_mace(tmp_path, "build", "save", f.name, "--db", "m.db"), _edited_text())
    _not_reproduced(side)
    r = _mace(tmp_path, "build", "rebuild", f.name)
    assert r.returncode == 1 and r.stdout.startswith("Rebuild: different"), (r.stdout, r.stderr)
    _refusal(_mace(tmp_path, "build", "save", f.name, "--db", "m.db"), _unchecked_head())
