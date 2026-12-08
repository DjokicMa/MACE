"""The QE store path (mace/codes/qe/extract.py; contracts/QE.md Q11, Q17, QC13): property rows in materials.db,
the six run columns of the calculation row, and the final-structure files beside the run.

Values come from ``mace.codes.qe.read.extract`` (PQ-C, checked against the outputs in test_codes_qe_read.py);
these tests compare what ``store`` writes with it (differential) and read the rows back through the readers the
GUI uses. Expected units and categories are the Q11 key/unit table's (cited per key below)."""
import dataclasses
import gzip
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from mace import codes
from mace.core.identity import canonical_json
from mace.core.methods import MethodDescriptor
from mace.core.run import RunRecord

# the output names of the two derived definitions of mace/properties/defs/magnetic_order.py (UXR2 wave 4,
# MAG-g): a spin-polarized run stores some of them beside the code's own keys (test_mag_g_extract.py)
MAG_DERIVED = {"magnetic_total_moment_mub", "magnetic_absolute_moment_mub", "magnetic_site_moments",
                "magnetic_max_site_moment_mub", "magnetic_state_reached", "magnetic_order_intended",
                "magnetic_ordering_id", "magnetic_order_kept", "magnetic_order_details",
                "magnetic_space_group_without_moments", "magnetic_energy_vs_fm_mev"}

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "qe"
MANIFEST = json.loads((DATA / "MANIFEST.json").read_text())["fixtures"]

# contracts/QE.md Q11 key/unit table, the "new" rows (category, unit, type). Q11 writes the k grid's unit as
# "text" and the k count's as "count": the registry spells a text unit "category" and a count "dimensionless"
# (tests/test_property_keys.py test_entries_are_well_formed; total_kpoints, chargepot_grid_dims). The basis drift
# is stored in Q11's "meV/atom" (mace/properties/units.py STORED, FIX-W16). qe_sym_ops, qe_unvalidated_features
# and qe_notes have no Q11 row (PQ-C hand-off).
QE_KEYS = {
    "qe_total_magnetization_mub": ("electronic", "μB", "float"),        # Q11 row qe_total/absolute magnetization
    "qe_absolute_magnetization_mub": ("electronic", "μB", "float"),
    "qe_site_magnetic_moments": ("electronic", "μB", "json"),           # Q11 "μB (json)"
    "qe_final_max_force_ev_per_a": ("optimization", "eV/Å", "float"),   # Q11 "eV/Å"
    "qe_final_pressure_gpa": ("optimization", "GPa", "float"),          # Q11 "GPa"
    "qe_final_stress_gpa": ("optimization", "GPa", "json"),             # Q11 "(json 3×3)", GPa
    "qe_basis_drift_mev_per_atom": ("optimization", "meV/atom", "float"),   # Q11 "meV/atom"
    "qe_ecutwfc_ry": ("computational", "Ry", "float"),                  # Q11 "Ry"
    "qe_ecutrho_ry": ("computational", "Ry", "float"),
    "qe_kpoint_grid": ("computational", "category", "text"),            # Q11 "text"
    "qe_kpoints_irreducible": ("computational", "dimensionless", "int"),  # Q11 "count"
    "qe_sym_ops": ("crystallographic", "dimensionless", "int"),         # pw.x "N Sym. Ops." count
    "qe_unvalidated_features": ("computational", "JSON", "json"),
    "qe_notes": ("computational", "JSON", "json"),
    # PQ-B2's EXX loop of a hybrid (W19 README §6.3; PL-G stores them)
    "qe_exx_outer_iterations": ("computational", "cycles", "int"),
    "qe_exx_dexx": ("computational", "Ry", "json"),
    "qe_exx_est_exchange_err": ("computational", "Ry", "float"),
    "qe_exx_converged": ("computational", "boolean", "bool"),
}
# PQ-H0 fixtures named by the brief (§2 (1)): F3 SP, an OPT, Fe FM, NiO AFM, hBN 2D
FIXTURES = ("F03_diamond_pbe_scf", "F04_diamond_relax", "F10_fe_bcc_fm", "F11_nio_afm_741", "F08a_hbn_relax_2d")
# the method of a MACE-written sidecar (tests/data/qe/golden_inputs/hbn_sp/job.mace.json, run.method_json)
METHOD = json.loads(json.loads((DATA / "golden_inputs" / "hbn_sp" / "job.mace.json").read_text())["run"]["method_json"])
ENTRY = codes.entry("qe")  # the registry's own entry, every field (REV-W20b 10)


@pytest.fixture(autouse=True)
def qe_registered():
    """``qe`` in the registry (PQ-H1a registers it for real; then this fixture leaves it alone)."""
    try:
        codes.entry("qe")
    except codes.UnknownCode:
        codes.register(ENTRY)
        try:
            yield
        finally:
            codes._unregister("qe")
        return
    yield


def stage(fid, dest_root):
    """Copy fixture ``fid`` into ``dest_root/fid`` (``.gz`` files gunzipped) and return its ``.pwo``."""
    dest = dest_root / fid
    dest.mkdir(parents=True, exist_ok=True)
    for name in MANIFEST[fid]["files"]:
        src = DATA / fid / name
        target = dest / (name[:-3] if name.endswith(".gz") else name)
        if name.endswith(".gz"):
            with gzip.open(src, "rb") as fin, open(target, "wb") as fout:
                shutil.copyfileobj(fin, fout)
        else:
            shutil.copyfile(src, target)
    return dest / (fid + ".pwo")


def sidecar(out, material_id, *, periodicity=3, method=METHOD, flags=None, settings=None, parent=None):
    """``<name>.mace.json`` in qe/write.py's schema (write.py:962-963): ``{"schema": 1, "run": ..., ...}``."""
    record = RunRecord(code="qe", calc_type="SP", material_id=material_id,
                       method=None if method is None else MethodDescriptor.from_dict(method),
                       geometry_source_calc_id=parent, flags=flags or {}, settings=settings or {})
    run = {**record.to_columns(), **record.settings_json_additions()}
    path = out.with_suffix(".mace.json")
    path.write_text(canonical_json({"schema": 1, "run": run, "material_id": material_id,
                                    "periodicity": periodicity}) + "\n")
    return record


def new_db(tmp_path, material_id, calc_type="SP"):
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(tmp_path / "materials.db"), str(tmp_path / "structures.db"))
    if db.get_material(material_id) is None:
        db.create_material(material_id, "X", dimensionality="CRYSTAL")
    return db, db.create_calculation(material_id, calc_type)


def rows(db_path, calc_id):
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        return {r["property_name"]: dict(r) for r in conn.execute(
            "SELECT * FROM properties WHERE calc_id = ? UNION ALL SELECT NULL, material_id, calc_id, "
            "property_category, property_name, NULL, property_value_text, property_unit, NULL, extracted_at, "
            "extractor_script FROM property_blobs WHERE calc_id = ?", (calc_id, calc_id))}


def stored_value(row, typ):
    if row["property_value"] is not None:
        return row["property_value"]
    text = row["property_value_text"]
    return json.loads(text) if typ == "json" else text


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return float(a) == float(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


# ------------------------------------------------------------------ (1) one row per non-None key
@pytest.mark.parametrize("fid", FIXTURES)
def test_store_writes_every_key_in_its_unit(fid, tmp_path):
    from mace.codes.qe import extract, read
    from mace.utils import property_keys as PK
    out = stage(fid, tmp_path)
    sidecar(out, fid, periodicity=2 if "hbn" in fid else 3)
    db, calc = new_db(tmp_path, fid)
    expected = read.extract(out, fid, calc)
    report = extract.store(db, out, calc_id=calc)
    got = rows(tmp_path / "materials.db", calc)
    keep = {k: v for k, v in expected.items() if v is not None}
    derived = set(got) & MAG_DERIVED
    assert set(got) - derived == set(keep) == set(report["stored"]) - derived
    for name, value in keep.items():
        k = PK.key(name)
        assert k is not None, name
        row = got[name]
        assert (row["property_category"], row["property_unit"]) == (k.category, k.unit), name
        assert row["extractor_script"] == "qe_property_extractor.py"            # contracts/QE.md Q17
        assert row["material_id"] == fid
        assert same(stored_value(row, k.type), value), name
        if name in QE_KEYS:
            assert (k.category, k.unit, k.type) == QE_KEYS[name], name


def test_rows_read_back_through_the_gui_reader(tmp_path):
    """DB <-> GUI parity: the Properties tab's reader (mace.gui.db.material) and get_material_properties."""
    from mace.codes.qe import extract, read
    from mace.gui import db as gui_db
    fid = "F10_fe_bcc_fm"
    out = stage(fid, tmp_path)
    sidecar(out, fid)
    db, calc = new_db(tmp_path, fid)
    extract.store(db, out, calc_id=calc)
    ex = {k: v for k, v in read.extract(out, fid, calc).items() if v is not None}
    shown = {p["property_name"]: p for p in gui_db.material(tmp_path / "materials.db", fid)["properties"]}
    listed = {p["property_name"]: p for p in db.get_material_properties(fid)}
    assert set(shown) - MAG_DERIVED == set(listed) - MAG_DERIVED == set(ex)
    for name in ("qe_total_magnetization_mub", "qe_absolute_magnetization_mub", "qe_site_magnetic_moments"):
        assert shown[name]["property_unit"] == listed[name]["property_unit"] == "μB"
    # F10_fe_bcc_fm: the XML total magnetization (PQ-C reads it; test_codes_qe_read.py checks the number)
    assert shown["qe_total_magnetization_mub"]["property_value"] == ex["qe_total_magnetization_mub"]
    assert json.loads(listed["qe_site_magnetic_moments"]["property_value"]) == pytest.approx(
        ex["qe_site_magnetic_moments"], abs=0)


def test_store_again_replaces_its_rows(tmp_path):
    from mace.codes.qe import extract
    fid = "F03_diamond_pbe_scf"
    out = stage(fid, tmp_path)
    sidecar(out, fid)
    db, calc = new_db(tmp_path, fid)
    first = extract.store(db, out, calc_id=calc)
    second = extract.store(db, out, calc_id=calc)
    assert first["stored"] == second["stored"]
    with sqlite3.connect(str(tmp_path / "materials.db")) as conn:
        # the derived site moments are a property blob (MAG-g)
        assert sum(conn.execute("SELECT COUNT(*) FROM %s WHERE calc_id = ?" % t, (calc,)).fetchone()[0]
                   for t in ("properties", "property_blobs")) == len(first["stored"])


# ------------------------------------------------------------------ the six run columns
def test_store_fills_the_run_columns(tmp_path):
    from mace.codes.qe import extract
    fid = "F03_diamond_pbe_scf"
    out = stage(fid, tmp_path)
    record = sidecar(out, fid, parent="parent_calc_1", flags={"pseudo_mismatch": "PBE0 on PBE"})
    db, calc = new_db(tmp_path, fid)
    report = extract.store(db, out, calc_id=calc)
    row = db.get_calculation(calc)
    assert row["code"] == "qe"
    assert row["code_version"] == "7.4.1"          # F03_diamond_pbe_scf.pwo:2 "Program PWSCF v.7.4.1 starts"
    assert row["method_json"] == record.to_columns()["method_json"]
    assert row["method_fingerprint"] == record.method.fingerprint()
    assert row["geometry_source_calc_id"] == "parent_calc_1"
    assert json.loads(row["flags_json"]) == {"pseudo_mismatch": "PBE0 on PBE"}
    assert report["columns"] == {k: row[k] for k in report["columns"]}
    assert RunRecord.from_row(row).code == "qe"


def test_zero_d_is_not_flagged_experimental(tmp_path):
    # "we should support whatever QE actually supports" (Marcus Djokic, 2026-11-14): a 0D run is a run like any
    # other, with no experimental flag
    from mace.codes.qe import extract
    fid = "F26_ec_mt_vac20"                         # EC 0D, assume_isolated='mt' (MANIFEST case)
    out = stage(fid, tmp_path)
    sidecar(out, fid, periodicity=0)
    db, calc = new_db(tmp_path, fid)
    extract.store(db, out, calc_id=calc)
    assert "experimental" not in json.loads(db.get_calculation(calc)["flags_json"] or "{}")


def test_basis_drift_is_flagged(tmp_path, monkeypatch):
    from mace.codes.qe import extract, read
    fid = "F04_diamond_relax"
    out = stage(fid, tmp_path)
    sidecar(out, fid)
    db, calc = new_db(tmp_path, fid, "OPT")
    real = read.facts
    # no PQ-H0 output is OPT_BASIS_DRIFT (MANIFEST classes); the class as classify would give it
    monkeypatch.setattr(read, "facts", lambda o: dataclasses.replace(real(o), error_class="OPT_BASIS_DRIFT"))
    extract.store(db, out, calc_id=calc)
    assert json.loads(db.get_calculation(calc)["flags_json"])["basis_drift"] is True     # QE.md Q12 row


# ------------------------------------------------------------------ (2) keys known without QE imported
KEYS_ALONE = r"""
import json, sys
import mace.utils.property_keys as PK
names = json.loads(sys.argv[1])
print(json.dumps({"known": {n: [PK.known(n), PK.category(n), PK.unit(n)] for n in names},
                  "qe_loaded": sorted(m for m in sys.modules if m.startswith("mace.codes"))}))
"""


def test_keys_are_known_after_property_keys_alone(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(ROOT), PYTHONNOUSERSITE="1")
    r = subprocess.run([sys.executable, "-c", KEYS_ALONE, json.dumps(sorted(QE_KEYS))], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["qe_loaded"] == []
    for name, (cat, unit, _) in QE_KEYS.items():
        assert got["known"][name] == [True, cat, unit], name


def test_qe_keys_are_extra_not_keys():
    from mace.utils import property_keys as PK
    for name, (cat, unit, typ) in QE_KEYS.items():
        assert name not in PK.KEYS and name in PK.EXTRA, name
        assert PK.EXTRA[name][:3] == (cat, unit, typ) and PK.EXTRA[name].description
        assert not PK.is_blob(name)


# ------------------------------------------------------------------ (3) the final-structure files
def _cellpar(cell):
    rows = [list(r) for r in cell]
    n = [math.sqrt(sum(x * x for x in r)) for r in rows]

    def ang(i, j):
        return math.degrees(math.acos(sum(a * b for a, b in zip(rows[i], rows[j])) / (n[i] * n[j])))
    return n + [ang(1, 2), ang(0, 2), ang(0, 1)]


@pytest.mark.parametrize("fid", ("F04_diamond_relax", "F08a_hbn_relax_2d", "F11_nio_afm_741"))
def test_final_files_read_back(fid, tmp_path):
    pytest.importorskip("ase", reason="ASE is optional: without it the files are skipped (next test)")
    import ase.io
    import numpy as np
    from mace.codes.qe import extract, read
    out = stage(fid, tmp_path)
    sidecar(out, fid, periodicity=2 if "hbn" in fid else 3)
    db, calc = new_db(tmp_path, fid)
    report = extract.store(db, out, calc_id=calc)
    cif, xyz = out.with_suffix(".final.cif"), out.with_suffix(".final.extxyz")
    assert sorted(report["files"]) == sorted([str(cif), str(xyz)])
    s = read.final_structure(out)
    pos = np.array(s.positions)
    x = ase.io.read(str(xyz))
    assert x.get_atomic_numbers().tolist() == list(s.numbers)
    assert np.abs(x.positions - pos).max() < 1e-6
    for i, row in enumerate(s.lattice):
        if row is not None:
            assert np.abs(x.cell.array[i] - np.array(row)).max() < 1e-6
    assert x.pbc.tolist() == list(s.pbc)
    c = ase.io.read(str(cif))
    assert c.get_atomic_numbers().tolist() == list(s.numbers)
    # a CIF stores cell parameters and fractions (ASE reads it back in its standard orientation, its fractions
    # wrapped into the cell: the same site up to a whole lattice vector)
    assert np.abs(np.array(c.cell.cellpar()) - np.array(_cellpar(x.cell.array))).max() < 1e-6
    d = c.get_scaled_positions(wrap=False) - x.get_scaled_positions(wrap=False)
    assert np.abs((d - np.round(d)) @ c.cell.array).max() < 1e-6


def test_final_files_skipped_without_ase(tmp_path, monkeypatch):
    from mace.codes.qe import extract
    fid = "F03_diamond_pbe_scf"
    out = stage(fid, tmp_path)
    sidecar(out, fid)
    db, calc = new_db(tmp_path, fid)
    for mod in [m for m in sys.modules if m == "ase" or m.startswith("ase.")]:
        monkeypatch.delitem(sys.modules, mod)
    monkeypatch.setitem(sys.modules, "ase", None)            # import ase -> ImportError
    report = extract.store(db, out, calc_id=calc)
    assert report["files"] == []
    assert not out.with_suffix(".final.cif").exists() and not out.with_suffix(".final.extxyz").exists()
    assert any("ASE" in n and ".final.cif" in n for n in report["notes"])
    assert report["stored"]                                   # the rows do not need ASE


# ------------------------------------------------------------------ (4) layer groups in CRYSTAL's numbering
def test_hbn_layer_group_is_crystals_number(tmp_path):
    pytest.importorskip("spglib")
    from mace.codes.qe import extract
    from mace.core.layer_groups import ITE_TO_CRYSTAL
    fid = "F08a_hbn_relax_2d"
    out = stage(fid, tmp_path)
    sidecar(out, fid, periodicity=2)
    db, calc = new_db(tmp_path, fid)
    extract.store(db, out, calc_id=calc)
    row = rows(tmp_path / "materials.db", calc)["layer_group_number"]
    # examples/suite/3-slab-2d/hBN/OPT/hBN_opt.out.xz:66 "TWO-SIDED PLANE GROUP N. 78 :  P -6 M 2" (CRYSTAL);
    # hexagonal groups carry the same number in both orders (mace/core/layer_groups.py, ITE 78 = CRYSTAL 78)
    assert row["property_value"] == 78 == ITE_TO_CRYSTAL[78]
    assert "space_group_number" not in rows(tmp_path / "materials.db", calc)


def test_an_ite_differing_group_is_stored_in_crystals_number(tmp_path, monkeypatch):
    spglib = pytest.importorskip("spglib")
    from mace.codes.qe import extract
    fid = "F08a_hbn_relax_2d"
    out = stage(fid, tmp_path)
    sidecar(out, fid, periodicity=2)
    db, calc = new_db(tmp_path, fid)
    # spglib's International Tables layer group 18 is c2/m11, CRYSTAL's 16 ("C 2/M 1 1", CRYSTAL23 manual
    # Appendix A.2; mace/core/layer_groups.py _ITE_TO_CRYSTAL_DIFF 18: 16)
    fake = lambda *a, **k: {"international": "c2/m11", "number": 18}  # noqa: E731
    monkeypatch.setattr(spglib, "get_symmetry_layerdataset", fake, raising=False)
    extract.store(db, out, calc_id=calc)
    assert rows(tmp_path / "materials.db", calc)["layer_group_number"]["property_value"] == 16


# ------------------------------------------------------------------ (5) hand-written runs
def test_hand_written_sidecar_gives_the_flag_and_material(tmp_path):
    from mace.codes.qe import extract
    fid = "F27_handwritten_default_outdir"
    out = stage(fid, tmp_path)
    # PQ-E's foreign.py sidecar: write.py's schema, settings qe.foreign_input (QE.md QC13)
    sidecar(out, "F27_handwritten_default_outdir_si", method=None, settings={"qe": {"foreign_input": True}})
    db, calc = new_db(tmp_path, "F27_handwritten_default_outdir_si")
    report = extract.store(db, out, calc_id=calc)
    assert report["material_id"] == "F27_handwritten_default_outdir_si"
    flags = json.loads(db.get_calculation(calc)["flags_json"])
    assert flags["hand_written"] is True
    got = rows(tmp_path / "materials.db", calc)
    assert got and {r["material_id"] for r in got.values()} == {"F27_handwritten_default_outdir_si"}


def test_no_sidecar_is_refused(tmp_path):
    from mace.codes.qe import extract
    fid = "F03_diamond_pbe_scf"
    out = stage(fid, tmp_path)
    db, calc = new_db(tmp_path, fid)
    with pytest.raises(extract.StoreRefused) as e:
        extract.store(db, out, calc_id=calc)
    assert e.value.reason.startswith("%s has no MACE sidecar" % out.name)
    assert rows(tmp_path / "materials.db", calc) == {}
    assert db.get_calculation(calc)["code"] == "crystal"


def test_a_material_mismatch_is_refused(tmp_path):
    from mace.codes.qe import extract
    fid = "F03_diamond_pbe_scf"
    out = stage(fid, tmp_path)
    sidecar(out, "diamond_a")
    db, calc = new_db(tmp_path, "diamond_b")
    with pytest.raises(extract.StoreRefused):
        extract.store(db, out, material_id="diamond_b", calc_id=calc)
    assert rows(tmp_path / "materials.db", calc) == {}


def test_an_unknown_calc_row_is_refused(tmp_path):
    from mace.codes.qe import extract
    fid = "F03_diamond_pbe_scf"
    out = stage(fid, tmp_path)
    sidecar(out, fid)
    db, _ = new_db(tmp_path, fid)
    with pytest.raises(extract.StoreRefused):
        extract.store(db, out, calc_id="no_such_calc")


# ------------------------------------------------------------------ (6) the backend methods, the refusal
def test_a_hybrid_stores_its_exx_loop(tmp_path):
    """PQ-B2's EXX facts reach the DB and the GUI's reader (W19 README §6.3); a PBE run stores none of them."""
    from mace.codes.qe import extract, read
    from mace.gui import db as gui_db
    fid = "F06a_diamond_hse06_k4"
    out = stage(fid, tmp_path)
    ex = read.extract(out, fid, "c")
    # F06a_diamond_hse06_k4.pwo:315, :358, :475 "est. exchange err (dexx) = 0.00019168 / 0.00000095 / 5.1E-09 Ry";
    # :479 "EXX self-consistency reached"
    assert ex["qe_exx_outer_iterations"] == 3
    assert ex["qe_exx_dexx"] == [0.00019168, 9.5e-07, 5.1e-09]
    assert ex["qe_exx_est_exchange_err"] == 5.1e-09 and ex["qe_exx_converged"] is True
    sidecar(out, fid)
    db, calc = new_db(tmp_path, fid)
    extract.store(db, out, calc_id=calc)
    got = rows(tmp_path / "materials.db", calc)
    for name in ("qe_exx_outer_iterations", "qe_exx_dexx", "qe_exx_est_exchange_err", "qe_exx_converged"):
        assert (got[name]["property_category"], got[name]["property_unit"]) == QE_KEYS[name][:2], name
        assert same(stored_value(got[name], QE_KEYS[name][2]), ex[name]), name
    shown = {p["property_name"] for p in gui_db.material(tmp_path / "materials.db", fid)["properties"]}
    assert {"qe_exx_outer_iterations", "qe_exx_converged"} <= shown
    pbe = stage("F03_diamond_pbe_scf", tmp_path / "pbe")
    assert not [k for k, v in read.extract(pbe, "F03", "c").items() if k.startswith("qe_exx_") and v is not None]


def test_extractor_script_and_find_sibling():
    from mace.codes.qe import extract
    from mace.codes.qe.backend import QEBackend
    assert extract.extractor_script() == QEBackend().extractor_script() == "qe_property_extractor.py"   # Q17
    # QE has no properties siblings in 1.1.7 (FREQ/BAND/DOSS are NOT_YET, contracts/QE.md X15)
    for kind in ("BAND", "DOSS", "FREQ", "d12", "d3", "xml", "pwi"):
        assert extract.find_sibling(Path("x.pwo"), kind) is None
        assert QEBackend().find_sibling(Path("x.pwo"), kind) is None


def test_submission_refusal_writes_nothing(tmp_path, monkeypatch):
    from mace import codes
    from mace.codes.qe import extract
    from mace.core.refusal import Refusal
    fid = "F03_diamond_pbe_scf"
    out = stage(fid, tmp_path)
    sidecar(out, fid)
    db, calc = new_db(tmp_path, fid)
    asked = []

    def refuse(name):
        asked.append(name)
        return Refusal("not stored in this test", axis="code", value=name, code=name, category="dev")
    monkeypatch.setattr(codes, "submission_refusal", refuse)
    with pytest.raises(extract.StoreRefused) as e:
        extract.store(db, out, calc_id=calc)
    assert asked == ["qe"] and "not stored in this test" in e.value.reason
    assert rows(tmp_path / "materials.db", calc) == {}
    assert db.get_calculation(calc)["code"] == "crystal"
    assert not out.with_suffix(".final.cif").exists() and not out.with_suffix(".final.extxyz").exists()


def test_extract_is_not_imported_by_mace_help(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(ROOT), PYTHONNOUSERSITE="1")
    r = subprocess.run([sys.executable, "-c", "import runpy, sys; sys.argv = ['mace', '--help']\n"
                        "try:\n    runpy.run_path(%r, run_name='__main__')\nexcept SystemExit:\n    pass\n"
                        "print('LOADED' if 'mace.codes.qe.extract' in sys.modules else 'CLEAN')"
                        % str(ROOT / "mace_cli")], cwd=str(tmp_path), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.stdout.strip().splitlines()[-1] == "CLEAN", r.stderr[-2000:]
