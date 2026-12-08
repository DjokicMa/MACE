"""Carrier values of a molecule in a periodic box are marked, never removed (Marcus, round 27 item 14 "c").

The derived property carrier_concentration stores its values for every insulating DOSS run; when the run's
structure has vacuum (>= 5 Å, mace.core.dimensionality.detect) along all three lattice vectors, the GUI's
Properties tab and `mace database --action properties` both mark each of its outputs with
mace.properties.molecule_box.NOTE (one shared helper). Real paths: the database is built by the CLI
(`mace analyze --extract-properties`), the tab through properties_routes.run_view/compute_job, the CLI as a
subprocess. Pins: the corpus conf1 molecule (1LiFSI-1DEC-conf1 DOSS) is marked; the example suite's diamond
(3D) and hBN (2D) DOSS runs are not; every corpus output the rule marks is a molecule run in a 3D box.
"""
import glob
import lzma
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT, find_data
from mace.properties import molecule_box as MB

SUITE = REPO_ROOT / "examples" / "suite"
CARRIER_KEYS = {"carrier_concentration_298k", "carrier_concentration_300k", "intrinsic_fermi_level_298k_ev",
                "intrinsic_fermi_level_300k_ev", "intrinsic_carrier_concentration_298k_cm3",
                "intrinsic_carrier_concentration_300k_cm3", "intrinsic_carrier_concentration_298k_cm2",
                "intrinsic_carrier_concentration_300k_cm2"}


def _env():
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e["OMP_NUM_THREADS"] = "1"
    return e


def _cli(cwd, *args):
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *args], capture_output=True,
                       text=True, env=_env(), cwd=str(cwd), timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout


class St:
    """The server state properties_routes.run_view uses (as tests/test_property_parity.py's)."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root_gen = 0
        self.test_hooks = False

    def resolve(self, rel, must_exist=True):
        t = (self.root / rel).resolve()
        if t != self.root and self.root not in t.parents:
            raise PermissionError("outside the served directory")
        if must_exist and not t.exists():
            raise FileNotFoundError(rel)
        return t

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


def _suite_doss(dst: Path, material: str) -> Path:
    """The example suite's DOSS run of ``material``, decompressed into ``dst``; its .out."""
    src = next(SUITE.glob(f"*/{material}/DOSS"))
    for f in src.iterdir():
        if f.suffix == ".xz":
            (dst / f.stem).write_bytes(lzma.decompress(f.read_bytes()))
        else:
            shutil.copy2(f, dst / f.name)
    return dst / f"{material}_doss.out"


def _boxed_copy(out: Path, dst: Path) -> Path:
    """The suite's diamond DOSS run with only its printed lattice replaced by a 30 Å cubic box: the two
    carbon atoms (0.443 0.443 0.443 and its inverse, the .out's atom table) are then a molecule in a box.
    The DOS file is the real run's."""
    text = out.read_text()
    box = " DIRECT LATTICE VECTOR COMPONENTS (ANGSTROM)\n" + "".join(
        "   " + "  ".join(f"{30.0 if i == j else 0.0:9.5f}" for j in range(3)) + "\n" for i in range(3))
    new, n = re.subn(r" DIRECT LATTICE VECTOR COMPONENTS \(ANGSTROM\)\n(?:.*\n){3}", box, text)
    assert n == 1
    name = "boxed_doss"
    (dst / f"{name}.out").write_text(new)
    for f in out.parent.glob(out.stem + ".*"):
        if f.suffix != ".out":
            shutil.copy2(f, dst / (name + f.name[len(out.stem):]))
    return dst / f"{name}.out"


def _rows_by_name(view):
    return {r["name"]: r for r in view["rows"]}


# ------------------------------------------------------------------ the shared helper
def test_the_note_is_the_rulings_text_and_only_for_carrier_keys():
    # MARCUS_RULINGS round 27 item 14: 'the GUI marks it "molecule in a periodic box: not meaningful"'
    assert MB.NOTE == "molecule in a periodic box: not meaningful"
    for k in CARRIER_KEYS:
        assert MB.is_carrier_key(k), k
        assert MB.note(k, True) == MB.NOTE
        assert MB.note(k, False) is None and MB.note(k, None) is None
    for k in ("band_gap", "fermi_energy", "total_energy", "dos_is_metallic"):
        assert not MB.is_carrier_key(k) and MB.note(k, True) is None


def test_suite_runs_read_their_structure_and_have_a_periodic_axis(tmp_path):
    pytest.importorskip("ase")
    dia = _suite_doss(tmp_path, "diamond")
    cell, cart, numbers = MB.structure_of_output(dia)
    # diamond_doss.out:73-76 and :91-92 (the .out's lattice block and atom table)
    assert cell == [[0.0, 1.77241, 1.77241], [1.77241, 0.0, 1.77241], [1.77241, 1.77241, 0.0]]
    assert numbers == [6, 6] and cart == [[0.443, 0.443, 0.443], [-0.443, -0.443, -0.443]]
    assert MB.molecule_in_output(dia) is False
    assert MB.molecule_in_output(_suite_doss(tmp_path, "hBN")) is False      # a slab: vacuum along c only
    assert MB.molecule_in_output(_boxed_copy(dia, tmp_path)) is True


def test_no_structure_or_no_ase_is_unknown(tmp_path, monkeypatch):
    dia = _suite_doss(tmp_path, "diamond")
    (tmp_path / "empty.out").write_text("nothing here\n")
    assert MB.molecule_in_output(tmp_path / "empty.out") is None
    assert MB.molecule_in_output(tmp_path / "missing.out") is None
    MB._CACHE.clear()
    # without ASE the radii are the same published ones (preopt.structure_util._cordero, F456-58): a verdict
    monkeypatch.setitem(sys.modules, "ase.data", None)
    assert MB.molecule_in_output(dia) is False
    assert MB.molecule_in_box([tmp_path / "missing.out", dia]) is False
    MB._CACHE.clear()


# ------------------------------------------------------------------ both surfaces, through the CLI-built database
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    pytest.importorskip("ase")
    root = tmp_path_factory.mktemp("mbox") / "root"
    runs = root / "runs"
    runs.mkdir(parents=True)
    dia = _suite_doss(runs, "diamond")
    _suite_doss(runs, "hBN")
    _boxed_copy(dia, runs)
    _cli(root, "analyze", "--extract-properties", "runs", "--db-path", "runs/materials.db")
    return root


@pytest.mark.parametrize("material,marked", [("boxed", True), ("diamond", False), ("hBN", False)])
def test_the_tab_and_the_cli_mark_the_same_rows(built, material, marked):
    from mace.gui import properties_routes as PR
    runs = built / "runs"
    view = PR.run_view(St(built), runs / f"{material}_doss.out")
    assert view["state"] == "db", view.get("state")
    rows = _rows_by_name(view)
    carriers = {n for n in rows if MB.is_carrier_key(n)}
    assert carriers, "the run stores no carrier value"
    noted = {n for n, r in rows.items() if r.get("note")}
    assert noted == (carriers if marked else set())
    assert all(rows[n]["note"] == MB.NOTE for n in noted)
    assert all(rows[n]["value"] is not None or rows[n]["json"] for n in carriers)    # the values stay
    # the material scope of the tab and the run computed on the fly agree
    mat = PR.run_view(St(built), runs / f"{material}_doss.out", scope="material")
    assert {r["name"] for r in mat["rows"] if r.get("note")} == noted
    comp = PR.compute_job(path=str(runs / f"{material}_doss.out"))
    assert {r["name"] for r in comp["rows"] if r.get("note")} == noted
    # the CLI: every carrier line and only those carry the note
    conn = sqlite3.connect(str(runs / "materials.db"))
    mid = conn.execute("SELECT material_id FROM calculations WHERE output_file LIKE ?",
                       (f"%{material}_doss.out",)).fetchone()[0]
    conn.close()
    for extra in ((), ("--compact",)):
        out = _cli(built, "database", "--action", "properties", "--material-id", mid, "--db-path",
                   "runs/materials.db", *extra)
        lines = [ln for ln in out.splitlines() if MB.NOTE in ln]
        if not marked:
            assert lines == []
            continue
        assert len(lines) == len(carriers), lines
        if extra:
            assert {ln.split(":")[0].strip() for ln in lines} == carriers


def test_a_run_whose_output_is_gone_takes_the_materials_other_run(built, tmp_path):
    from mace.gui import properties_routes as PR
    db = tmp_path / "copy.db"
    shutil.copy2(built / "runs" / "materials.db", db)
    conn = sqlite3.connect(str(db))
    cid = conn.execute("SELECT calc_id, material_id FROM calculations WHERE output_file LIKE '%boxed_doss.out'").fetchone()
    conn.execute("UPDATE calculations SET output_file = ? WHERE calc_id = ?", (str(tmp_path / "gone.out"), cid[0]))
    conn.execute("INSERT INTO calculations (calc_id, material_id, calc_type, status, created_at, output_file) "
                 "VALUES ('other_SP', ?, 'SP', 'completed', '2026-11-04', ?)",
                 (cid[1], str(built / "runs" / "boxed_doss.out")))
    conn.commit()
    calc = dict(calc_id=cid[0], material_id=cid[1], calc_type="DOSS", status="completed", output_file=None,
                completed_at=None)
    rows, _, _ = PR._rows_of(conn, calc)
    assert {r["name"] for r in rows if r.get("note")} == {r["name"] for r in rows if MB.is_carrier_key(r["name"])}
    conn.execute("DELETE FROM calculations WHERE calc_id = 'other_SP'")
    rows, _, _ = PR._rows_of(conn, calc)
    assert not any(r.get("note") for r in rows)         # no structure anywhere: unknown, nothing marked
    conn.close()


# ------------------------------------------------------------------ the real case: the corpus conf1 molecule
def test_conf1_molecule_in_a_box_is_marked_on_both_surfaces(tmp_path):
    pytest.importorskip("ase")
    out = find_data("DOSS/1LiFSI-1DEC-conf1_MOLECULE_OPT_*_CRYSTAL_SP_*_doss.out")
    cell, cart, numbers = MB.structure_of_output(out)
    # test/DOSS/1LiFSI-1DEC-conf1_..._doss.out:129-132 (the printed box) and :138 "N. OF ATOMS PER CELL 28"
    assert cell == [[45.44771, 0.0, 0.0], [0.0, 47.13695, 0.0], [0.0, 0.0, 48.28567]]
    assert len(cart) == 28 and numbers.count(3) == 1                      # one Li (:156, atom 10)
    assert MB.molecule_in_output(out) is True
    runs = tmp_path / "runs"
    runs.mkdir()
    for suffix in (".out", ".DOSS.DAT", ".d3"):         # copies: the tab resolves symlinks to the corpus
        shutil.copy2(out.with_name(out.name[:-len(".out")] + suffix), runs)
    _cli(tmp_path, "analyze", "--extract-properties", "runs", "--db-path", "runs/materials.db")
    from mace.gui import properties_routes as PR
    view = PR.run_view(St(tmp_path), runs / out.name)
    rows = _rows_by_name(view)
    carriers = {n for n in rows if MB.is_carrier_key(n)}
    # the stored values stay: the 298.15 K intrinsic concentration is in the database
    assert "intrinsic_carrier_concentration_298k_cm3" in carriers and rows["intrinsic_carrier_concentration_298k_cm3"]["value"]
    assert {n for n, r in rows.items() if r.get("note")} == carriers
    text = _cli(tmp_path, "database", "--action", "properties", "--material-id", "1LiFSI-1DEC-conf1", "--db-path",
                "runs/materials.db", "--compact")
    assert {ln.split(":")[0].strip() for ln in text.splitlines() if MB.NOTE in ln} == carriers


def test_every_corpus_output_the_rule_marks_is_a_molecule_in_a_3d_box():
    find_data("DOSS/1LiFSI-1DEC-conf1_MOLECULE_OPT_*_CRYSTAL_SP_*_doss.out")
    pytest.importorskip("ase")
    from mace.codes.crystal import dimensionality
    root = REPO_ROOT / "test"
    marked, periodic = [], []
    for f in sorted(glob.glob(str(root / "*" / "*.out"))):
        v = MB.molecule_in_output(f)
        (marked if v else periodic if v is False else []).append(Path(f).name)
    # the molecule runs set in a CRYSTAL box (name: <molecule>_MOLECULE_OPT_..._CRYSTAL_SP_..., CRYSTAL dimension 3)
    assert marked and all("_MOLECULE_OPT" in n and "_CRYSTAL_SP_" in n for n in marked), marked[:5]
    boxes = [Path(f).name for f in glob.glob(str(root / "*" / "*_MOLECULE_OPT*_CRYSTAL_SP_*.out"))
             if dimensionality.of_output(f)[0] == 3]
    assert set(boxes) <= set(marked)
    assert not any("_MOLECULE_OPT" in n and "_CRYSTAL_SP_" in n for n in periodic)
