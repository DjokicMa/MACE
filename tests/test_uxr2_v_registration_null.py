"""A slab, chain or molecule stores no space group, whatever route registers it (U-457, S-45).

A CRYSTAL material that is not 3D has a layer, rod or point group, not one of the 230 space groups: its
`materials.space_group` is NULL (a 3D material keeps its group). The routes: a folder build of a finished
output (`mace analyze --extract-properties . --register`), of a run that stopped (a recorded failure), a build
with Register off (the material made for an output with no calculation row), the completion step of a tracked
run (`update_materials_table_info`, what the queue calls when a run ends), and the Quantum ESPRESSO and LAMMPS
registrations and builds. Real outputs: the example suite's diamond, hBN, polyacetylene and EC single points,
Quantum ESPRESSO F08a (hBN slab), the suite's LAMMPS hBN."""
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_uxr2_v_registration import F08A, LMP, _env, _lmp_folder, _qe_folder

MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
#: structure -> (its SP folder, stem, the dimensionality and space group every route stores)
CRY = {"diamond": ("2-dense-3d/diamond/SP", "diamond_sp", "CRYSTAL", 227),
       "hBN": ("3-slab-2d/hBN/SP", "hBN_sp", "SLAB", None),
       "polyacetylene": ("4-polymer-1d/polyacetylene/SP", "polyacetylene_sp", "POLYMER", None),
       "EC": ("5-molecule-0d/EC/SP", "EC_sp", "MOLECULE", None)}

ase = pytest.importorskip("ase", reason="the output's cell is read with ASE")


def _rows(db):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        return conn.execute("SELECT dimensionality, space_group FROM materials").fetchall()


def _cli(folder, tmp_path, *extra):
    r = subprocess.run([sys.executable, str(MACE_CLI), "analyze", "--extract-properties", ".", "--db-path",
                        "materials.db", *extra], cwd=str(folder), env=_env(tmp_path), capture_output=True, text=True,
                       timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return _rows(folder / "materials.db")


def _crystal_folder(where, name, cut=False):
    sub, stem, _, _ = CRY[name]
    where.mkdir(parents=True)
    shutil.copyfile(SUITE / sub / f"{stem}.d12", where / f"{stem}.d12")
    text = lzma.decompress((SUITE / sub / f"{stem}.out.xz").read_bytes()).decode(errors="replace")
    if cut:                                  # the run stopped in its first SCF cycles: no termination line
        lines = text.splitlines()
        at = next(i for i, l in enumerate(lines) if "CYC   0" in l)
        text = "\n".join(lines[:at + 5]) + "\n"
    out = where / f"{stem}.out"
    out.write_text(text)
    os.utime(out, (1e9, 1e9))                # an old output: not a run still going
    return out


@pytest.mark.parametrize("name", sorted(CRY))
def test_crystal_builds(tmp_path, name):
    want = [CRY[name][2:]]
    assert _cli(_crystal_folder(tmp_path / "build", name).parent, tmp_path, "--register") == want
    assert _cli(_crystal_folder(tmp_path / "recorded", name, cut=True).parent, tmp_path, "--register") == want
    assert _cli(_crystal_folder(tmp_path / "untracked", name).parent, tmp_path, "--backup") == want


@pytest.mark.parametrize("name", sorted(CRY))
def test_crystal_completion_step(tmp_path, monkeypatch, name):
    """The tracked route registers the material from its deck with no group; the completion step reads the
    finished output and writes a group only for a 3D material."""
    from mace.database.materials import MaterialDatabase
    from mace.utils.formula_extractor import update_materials_table_info
    out = _crystal_folder(tmp_path / "w", name)
    monkeypatch.chdir(out.parent)
    db = MaterialDatabase(str(out.parent / "materials.db"), str(out.parent / "structures.db"))
    db.create_material(material_id=name, formula="Unknown", dimensionality="CRYSTAL", source_type="d12",
                       source_file=str(out.with_suffix(".d12")))
    update_materials_table_info(db, name, d12_file=out.with_suffix(".d12"), output_file=out)
    assert _rows(out.parent / "materials.db") == [("CRYSTAL", CRY[name][3])]


def test_other_codes_slab(tmp_path, monkeypatch):
    from test_uxr2_v_registration import _register
    assert _register(_qe_folder(tmp_path / "qe-register", F08A), monkeypatch) == ("BN", "BN", "SLAB")
    assert _rows(tmp_path / "qe-register" / "materials.db") == [("SLAB", None)]
    assert _cli(_qe_folder(tmp_path / "qe-build", F08A, F08A.with_suffix(".pwo")).parent, tmp_path,
                "--register") == [("SLAB", None)]
    src = LMP / "3-slab-2d/hBN/SP"
    assert _register(_lmp_folder(tmp_path / "lmp-register", src, False), monkeypatch) == ("BN", "BN", "SLAB")
    assert _rows(tmp_path / "lmp-register" / "materials.db") == [("SLAB", None)]
    assert _cli(_lmp_folder(tmp_path / "lmp-build", src, True).parent, tmp_path, "--register") == [("SLAB", None)]
