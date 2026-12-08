"""PL-G (W20): LAMMPS results into materials.db (contracts/LAMMPS.md L10 key/unit table, L13 LK34, LK35; PLX-6,
PLX-7, PLX-19, PLX-20): the keys, the ``thermo`` derived property, ``extract`` on PL-HP1's real outputs, ``store``
into a temporary materials.db, the rows the GUI reads back, and the real paths (the queue callback, ``mace run
--track``).

Run folders are assembled from ``tests/data/lammps/MANIFEST.json`` rows by PL-C's assembly rule
(``tests/test_codes_lammps_read.py`` ``assemble``). Expected numbers cite the fixture line LAMMPS printed (the
gunzipped text), a golden sidecar value, or a hand calculation (V2); the other values are differential against
PL-C's ``facts()`` (the one reader).
"""
import json
import math
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest

from helpers import REPO_ROOT, minimal_env
from test_codes_lammps_classify import EXPECTED
from test_codes_lammps_read import GOLDEN, ROWS, WITH_LOG, assemble
from test_local_run_qe import box  # noqa: F401  (a fixture)

from mace import codes
from mace.codes.lammps import extract, read
from mace.core.run import RunHandle
from mace.core.trajectory import FrameSummary, mser_cut
from mace.properties import registry
from mace.properties.registry import RunContext
from mace.utils import property_keys as PK

DONE = [r for r in WITH_LOG if EXPECTED[ROWS[r]["observed_class"]][0] == "completed"]
MD_ROWS = [r for r in DONE if r.startswith(("h5-", "h6-")) and "finalsp" not in r]
# the L10 key/unit table (contracts/LAMMPS.md :352-368), LC4's 2D stress (:551) and REV-W19's four keys
# (briefs/W19/REVIEW.md:297-298): (category, unit, type)
LAMMPS_KEYS = {
    "ff_total_energy_ev": ("energy", "eV", "float"), "ff_energy_per_atom_ev": ("energy", "eV/atom", "float"),
    "ff_bond_energy_ev": ("energy", "eV", "float"), "ff_angle_energy_ev": ("energy", "eV", "float"),
    "ff_torsion_energy_ev": ("energy", "eV", "float"), "ff_inversion_energy_ev": ("energy", "eV", "float"),
    "ff_vdw_energy_ev": ("energy", "eV", "float"), "ff_max_force_ev_per_a": ("optimization", "eV/Å", "float"),
    "ff_forces_ev_per_a": ("mechanical", "eV/Å", "json"),
    "ff_copy_force_spread_ev_per_a": ("computational", "eV/Å", "float"),
    "ff_fold_deviation_a": ("computational", "Å", "float"),
    "ff_box_relax_max_dev_bar": ("optimization", "bar", "float"),
    "ff_pressure_gpa": ("mechanical", "GPa", "float"), "ff_stress_gpa": ("mechanical", "GPa", "json"),
    "ff_stress_2d_gpa_a": ("mechanical", "GPa·Å", "json"), "ff_supercell": ("computational", "category", "text"),
    "ff_atom_types": ("computational", "JSON", "json"),
    "lammps_stop_criterion": ("optimization", "category", "text"),
    "md_thermo_series": ("dynamics", "JSON", "json"),
}
BLOBS = {"ff_forces_ev_per_a", "md_thermo_series"}
# CATEGORIES before PL-G (mace/utils/property_keys.py:35-40 at the W20 base)
OLD_CATEGORIES = ('lattice', 'structural', 'crystallographic', 'energy', 'electronic', 'band_structure',
                  'density_of_states', 'population_analysis', 'optimization', 'frequency', 'thermodynamics',
                  'transport', 'charge_potential', 'orbitals', 'scf_settings', 'computational', 'mechanical')
MD_OUT = ["md_equilibration_discarded_count", "md_equilibration_found", "md_etotal_drift_ev_per_atom",
          "md_etotal_drift_ev_per_atom_note", "md_frames_count", "md_mean_density_g_cm3", "md_mean_potential_energy_ev_per_atom",
          "md_mean_pressure_gpa", "md_mean_temperature_k", "md_mean_volume_a3", "md_simulated_time_ps",
          "md_std_temperature_k"]
THREE_D_ONLY = {"md_mean_pressure_gpa", "md_mean_volume_a3", "md_mean_density_g_cm3"}


def child_env(tmp_path):
    """A child that imports this checkout and nothing from the user's site (an isolated site file)."""
    return minimal_env(PYTHONPATH=str(REPO_ROOT), PYTHONNOUSERSITE="1", MACE_SITE_CONFIG=str(tmp_path / "site.toml"))


def rel(a, b, tol=1e-12):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol * 1e-3)


def side(out):
    return json.loads(Path(out).with_suffix(".mace.json").read_text(encoding="utf-8"))


def new_db(tmp_path, material_id, calc_type, out=None):
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(tmp_path / "materials.db"), str(tmp_path / "structures.db"))
    if db.get_material(material_id) is None:
        db.create_material(material_id, "X", dimensionality="CRYSTAL")
    cid = db.create_calculation(material_id, calc_type, input_file=str(out.with_suffix(".lmp")) if out else None,
                                work_dir=str(out.parent) if out else None)
    return db, cid


def stored(tmp_path, out, rid=None):
    """``out`` stored on a fresh calculation row of its sidecar's material: (db, calc_id, result)."""
    mid = side(out)["material_id"]
    db, cid = new_db(tmp_path, mid, read.Run(out).kind, out)
    return db, cid, extract.store(db, out, calc_id=cid)


def rows(db_path, calc_id):
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        got = {r["property_name"]: dict(r, blob=False) for r in conn.execute(
            "SELECT * FROM properties WHERE calc_id = ?", (calc_id,))}
        got.update({r["property_name"]: dict(r, blob=True) for r in conn.execute(
            "SELECT * FROM property_blobs WHERE calc_id = ?", (calc_id,))})
    return got


def value_of(row):
    k = PK.key(row["property_name"])
    if row.get("property_value") is not None:
        return row["property_value"]
    text = row["property_value_text"]
    return json.loads(text) if k.type == "json" else text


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


def files(db_path, calc_id):
    with sqlite3.connect(str(db_path)) as conn:
        return sorted(conn.execute("SELECT file_type, file_name, checksum FROM files WHERE calc_id = ?",
                                   (calc_id,)).fetchall())


def series(**kw):
    n = len(kw["temperature_k"])
    return FrameSummary(time_ps=tuple(0.001 * i for i in range(n)),
                        series={k: tuple(float(x) for x in v) for k, v in kw.items()})


def run_thermo(monkeypatch, tmp_path, summary=None, *, batch=5, min_batches=4, copies=1, atoms=1, raises=None):
    """The ``thermo`` definition through ``run_derived`` on a stubbed dynamics series: (values, report entry)."""
    def fake(handle):
        if raises:
            raise ValueError(raises)
        return summary
    monkeypatch.setattr(read, "thermo_series", fake)
    inputs = {"_md_cell_copies": copies, "_md_input_atoms": atoms, "_md_mser_batch": batch,
              "_md_mser_min_batches": min_batches}
    values, report = registry.run_derived(tmp_path / "job.log", "", inputs, calc_type="MD", code="lammps")
    return values, report["thermo"]


# --- (1) keys and the kind ---------------------------------------------------------------------------------------

def test_lammps_keys_are_registered_extras():
    for name, want in LAMMPS_KEYS.items():
        k = PK.key(name)
        assert PK.known(name) and (k.category, k.unit, k.type) == want, name
        assert PK.category(name) == want[0] and PK.unit(name) == want[1], name
        assert PK.is_blob(name) == (name in BLOBS), name
        assert name in PK.EXTRA and name not in PK.KEYS, name


def test_categories_gain_dynamics_at_the_end():
    # categories are only ever appended: the old ones stay the prefix, "dynamics" is the next one
    assert PK.CATEGORIES[:len(OLD_CATEGORIES)] == OLD_CATEGORIES and PK.CATEGORIES[len(OLD_CATEGORIES)] == "dynamics"
    from mace.properties import display
    assert display.GROUPS["dynamics"] == "Molecular dynamics"


def test_keys_are_known_after_property_keys_alone(tmp_path):
    code = ("import sys\nfrom mace.utils import property_keys as PK\n"
            "names = %r\n"
            "assert all(PK.known(n) for n in names), [n for n in names if not PK.known(n)]\n"
            "assert not [m for m in sys.modules if m.startswith('mace.codes')], sorted(sys.modules)\n"
            "print('ok')\n" % sorted(LAMMPS_KEYS))
    r = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=child_env(tmp_path),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-3000:]


def test_thermo_definition_and_the_md_kind():
    from mace.core import calc_types
    p = registry.get("thermo")
    assert p.codes == ("lammps",) and p.calc_types == ("MD",) and p.category == "dynamics"
    assert p.group == "Molecular dynamics" and p.version == "1" and p.description and p.source
    assert sorted(o.name for o in p.outputs) == MD_OUT
    assert p.requires == ("_md_cell_copies", "_md_input_atoms", "_md_mser_batch", "_md_mser_min_batches")
    for o in p.outputs:
        assert PK.known(o.name) and PK.category(o.name) == "dynamics", o.name
    assert "thermostat's energy exchange" in p.output("md_etotal_drift_ev_per_atom").description
    # LK25: the MD kind is P1-A's (core/calc_types.py), checked, not written
    md = calc_types.get_kind("MD")
    assert md.domain == "classical" and md.time_evolution is True
    assert set(md.produces) == {"trajectory", "thermo_series"}
    assert "MD" in codes.get("lammps").capabilities.calc_kinds
    assert [x.name for x in registry.properties_for("MD")] == ["energy_per_atom", "run_info"]
    assert [x.name for x in registry.properties_for("MD", code="lammps")] == ["thermo"]


def test_backend_extraction_members(tmp_path):
    lammps = codes.get("lammps")
    assert lammps.extractor_script() == "lammps_property_extractor.py"
    out = assemble("h2-diamond-sp", tmp_path / "d")
    for kind in ("BAND", "DOSS", "f25", "f9"):
        assert lammps.find_sibling(out, kind) is None
    got = lammps.extract(out, "diamond", "c")
    assert got["ff_total_energy_ev"] == read.facts(out).energy_ev
    assert callable(getattr(lammps, "store_run"))


# --- (2) extract on every completed row --------------------------------------------------------------------------

@pytest.mark.parametrize("rid", DONE)
def test_extract_equals_the_readers_facts(tmp_path, rid):
    out = assemble(rid, tmp_path / rid)
    f = read.facts(out)
    raw = f.raw
    ex = extract.extract(out, "m", "c")
    terms = raw["per_term_ev"] or {}
    pairs = {"ff_total_energy_ev": f.energy_ev, "ff_energy_per_atom_ev": raw["energy_per_atom_ev"],
             "ff_bond_energy_ev": terms.get("bond"), "ff_angle_energy_ev": terms.get("angle"),
             "ff_torsion_energy_ev": terms.get("torsion"), "ff_inversion_energy_ev": terms.get("inversion"),
             "ff_vdw_energy_ev": terms.get("vdw"), "ff_max_force_ev_per_a": raw["fmax_atom_ev_per_a"],
             "ff_forces_ev_per_a": raw["forces_ev_per_a"],
             "ff_copy_force_spread_ev_per_a": raw["copy_force_spread_ev_per_a"],
             "ff_fold_deviation_a": raw["fold_deviation_a"], "ff_box_relax_max_dev_bar": raw["box_relax_max_dev_bar"],
             "ff_pressure_gpa": raw["pressure_gpa"], "ff_stress_gpa": raw["stress_gpa"],
             "ff_stress_2d_gpa_a": raw["stress_2d_gpa_a"], "wall_time_s": raw["wall_time_s"],
             "ff_supercell": " ".join(str(x) for x in raw["supercell"]),
             "ff_atom_types": side(out)["lammps"]["typing"]["atom_types"]}
    for name, want in pairs.items():
        assert same(ex[name], want), (rid, name)
    assert ex["extraction_provenance"]["extractor"] == "lammps_property_extractor.py"
    periodicity = side(out).get("periodicity", 3)
    if periodicity != 3:
        assert ex["ff_pressure_gpa"] is None and ex["ff_stress_gpa"] is None, rid
    if periodicity != 2:
        assert ex["ff_stress_2d_gpa_a"] is None, rid
    if not rid.startswith("h7-"):
        assert ex["ff_box_relax_max_dev_bar"] is None, rid
    if f.calc_kind == "MD":
        assert ex.get("atoms_in_unit_cell") is None and ex.get("initial_atoms_count") is None, rid
        assert ex["md_frames_count"] > 0 and "md_thermo_series" in ex, rid
        want = set(MD_OUT) - (set() if periodicity == 3 else THREE_D_ONLY)
        assert {k for k in MD_OUT if ex.get(k) is not None} == want, rid
    else:
        assert not [k for k in ex if k.startswith("md_")], rid
        if (out.parent / "job.data").exists():          # a variant row without its data file has no input
            assert ex["initial_atoms_count"] == side(out)["lammps"]["n_input_atoms"], rid
        if f.final_structure is not None:
            assert ex["atoms_in_unit_cell"] == len(f.final_structure.numbers), rid
    if f.calc_kind == "OPT":
        assert ex["optimization_cycles"] == raw["iterations"] and ex["optimization_converged"] is True, rid
        assert ex["lammps_stop_criterion"] == raw["stop_criterion"], rid


def test_extract_diamond_sp_values(tmp_path):
    out = assemble("h2-diamond-sp", tmp_path / "d")
    ex = extract.extract(out, "diamond", "c")
    # golden_inputs/diamond-sp/job.mace.json: supercell [5, 5, 5], multiplicity 125, n_input_atoms 2
    # h2-diamond-sp/job.log:73: pe 58.2194295757589, ebond 7.04127976606944, press 256040.400203689 (bar)
    assert rel(ex["ff_total_energy_ev"], 58.2194295757589 / 125)            # 0.465755436606071 eV
    assert rel(ex["ff_energy_per_atom_ev"], 58.2194295757589 / 250)         # 0.232877718303036 eV
    assert rel(ex["ff_bond_energy_ev"], 7.04127976606944 / 125)             # 0.0563302381285555 eV
    assert rel(ex["ff_pressure_gpa"], 256040.400203689 / 1e4)               # bar_to_gpa: / 1e4 exactly
    assert ex["ff_supercell"] == "5 5 5" and ex["atoms_in_unit_cell"] == 2


def test_extract_ec_opt_values(tmp_path):
    out = assemble("h3-EC-opt", tmp_path / "o")
    ex = extract.extract(out, "EC", "c")
    # h3-EC-opt/job.log.gz (gunzipped) :118 "Iterations, force evaluations = 34 68", :112 "Stopping criterion =
    # force tolerance"
    assert ex["optimization_cycles"] == 34 and ex["lammps_stop_criterion"] == "force tolerance"
    assert ex["ff_atom_types"] == {"C_3": 2, "C_R": 1, "H_": 4, "O_R": 3}      # golden EC sidecar typing
    assert ex["ff_pressure_gpa"] is None                                       # 0D: no pressure (LC4)


def test_a_log_only_run_has_no_structure_keys(tmp_path):
    """M7: h1-EC-sp-kk keeps only job.log: no final structure, so no structural key, no forces and the note."""
    out = assemble("h1-EC-sp-kk", tmp_path / "kk")
    ex = extract.extract(out, "EC", "c")
    for k in ("atoms_in_unit_cell", "atomic_positions", "ff_max_force_ev_per_a", "ff_forces_ev_per_a"):
        assert ex.get(k) is None, k
    assert ex["ff_total_energy_ev"] is not None and ex["initial_atoms_count"] == 10
    db, cid, res = stored(tmp_path, out)
    assert "job wrote no final structure: job.final.extxyz is not written" in res["notes"]
    assert res["files"] == [] and not (out.parent / "job.final.extxyz").exists()


def test_2d_stress_is_stored_as_the_reader_gives_it(tmp_path):
    # FIX-W19 group B took REV-W19 nit 23 (read.py _per_cell: both stresses in MACE's frame), so the value is
    # stored as returned
    out = assemble("h3-hBN-opt", tmp_path / "h")
    ex = extract.extract(out, "hBN", "c")
    raw = read.facts(out).raw
    assert ex["ff_stress_2d_gpa_a"] == raw["stress_2d_gpa_a"] and len(ex["ff_stress_2d_gpa_a"]) == 2
    assert ex["ff_pressure_gpa"] is None and ex["primitive_cell_area"] is not None


@pytest.mark.parametrize("rid", ["h2-diamond-sp", "h3-hBN-opt", "h2-polyacetylene-sp", "h2-EC-sp"])
def test_structural_keys_equal_qes_formulas(tmp_path, rid):
    from mace.codes.qe import read as qe_read
    from mace.utils.formula import ELEMENTS
    out = assemble(rid, tmp_path / rid)
    s = read.facts(out).final_structure
    masses = {t["element"]: t["mass"] for t in side(out)["lammps"]["type_map"]}
    mine = extract.structural("", s, masses)
    labels = [ELEMENTS[z - 1] for z in s.numbers]
    cell = [list(v) if v is not None else [0.0, 0.0, 0.0] for v in s.lattice]
    for i in range(3):                       # a box vector for each non-periodic axis (QE's input cell)
        if s.lattice[i] is None:
            cell[i] = [30.0 if j == i else 0.0 for j in range(3)]
    theirs = qe_read._structural("", labels, [list(p) for p in s.positions], cell, s.pbc,
                                 {l: (masses[l], None) for l in labels})
    assert mine.keys() == theirs.keys()
    for k in mine:
        a, b = mine[k], theirs[k]
        if isinstance(a, float) and isinstance(b, float):
            assert rel(a, b, 1e-15), k
        else:
            assert same(a, b), k


# --- (3) the definition ------------------------------------------------------------------------------------------

def test_mean_and_population_spread_by_hand(monkeypatch, tmp_path):
    vals, entry = run_thermo(monkeypatch, tmp_path, series(temperature_k=(290, 300, 310), potential_energy_ev=(1, 1, 1),
                                                           energy_ev=(2.0, 2.5, 3.0)))
    assert entry["status"] == "stored"
    assert vals["md_mean_temperature_k"] == 300.0
    assert rel(vals["md_std_temperature_k"], math.sqrt(200 / 3))       # 8.16496580927726 = √(200/3)
    assert vals["md_etotal_drift_ev_per_atom"] == 1.0 and vals["md_frames_count"] == 3
    assert vals["md_equilibration_found"] is False and vals["md_equilibration_discarded_count"] == 0
    assert rel(vals["md_simulated_time_ps"], 0.002)
    assert not THREE_D_ONLY & set(vals)                             # a summary without the 3D series


def test_mser_cut_by_hand(monkeypatch, tmp_path):
    t = (300.0,) * 20
    pe = (10.0,) * 5 + (0.0,) * 15      # batch means (10, 0, 0, 0): MSER(1) = 0 < MSER(0) = 75/16, cut 5
    vals, _ = run_thermo(monkeypatch, tmp_path, series(temperature_k=t, potential_energy_ev=pe))
    assert vals["md_equilibration_found"] is True and vals["md_equilibration_discarded_count"] == 5
    assert vals["md_mean_potential_energy_ev_per_atom"] == 0.0
    vals, _ = run_thermo(monkeypatch, tmp_path, series(temperature_k=t, potential_energy_ev=pe), min_batches=5)
    assert vals["md_equilibration_found"] is False                  # nb 4 < 5
    t15, pe15 = (300.0,) * 15, (0.0,) * 10 + (10.0,) * 5
    # PLX-7: means (0, 0, 10); MSER(0) = (200/3)/9 < MSER(1) = 50/4: found, 0 discarded, with 3 batches allowed
    vals, _ = run_thermo(monkeypatch, tmp_path, series(temperature_k=t15, potential_energy_ev=pe15), min_batches=3)
    assert vals["md_equilibration_found"] is True and vals["md_equilibration_discarded_count"] == 0
    vals, _ = run_thermo(monkeypatch, tmp_path, series(temperature_k=t15, potential_energy_ev=pe15), min_batches=4)
    assert vals["md_equilibration_found"] is False
    assert mser_cut(pe15, batch=5) is None and mser_cut(pe15, batch=5, min_batches=3) == 0
    assert mser_cut(pe, batch=5) == mser_cut(pe, batch=5, min_batches=4) == 5   # the default is unchanged


def test_skips_with_their_reasons(monkeypatch, tmp_path):
    s = series(temperature_k=(300.0,), potential_energy_ev=(0.0,))
    vals, entry = run_thermo(monkeypatch, tmp_path, s, batch=0)
    assert vals == {} and entry["status"] == "skipped"
    assert entry["reason"] == "MSER batch size (md.analysis.mser_batch) must be at least 1 (it is 0)"
    vals, entry = run_thermo(monkeypatch, tmp_path, s, raises="LAMMPS run job has no MD thermo block")
    assert entry["status"] == "skipped" and entry["reason"] == "LAMMPS run job has no MD thermo block"


def test_md_inputs_take_the_defaults_when_the_record_has_none():
    sc = {"lammps": {"supercell": [5, 5, 5], "multiplicity": 125, "n_input_atoms": 2}}
    got, said = extract.md_inputs(sc, {})
    assert got == {"_md_cell_copies": 125, "_md_input_atoms": 2, "_md_thermostat": None, "_md_mser_batch": 5,
                   "_md_mser_min_batches": 4}
    assert said == ["md.analysis.mser_batch=5 (default)", "md.analysis.mser_min_batches=4 (default)"]
    got, said = extract.md_inputs(sc, {"md.analysis.mser_batch": {"value": 2, "origin": "user"},
                                       "md.analysis.mser_min_batches": {"value": 3, "origin": "user"}})
    assert (got["_md_mser_batch"], got["_md_mser_min_batches"]) == (2, 3)
    assert said == ["md.analysis.mser_batch=2", "md.analysis.mser_min_batches=3"]


def test_diamond_md_values(tmp_path):
    out = assemble("h5-diamond-md", tmp_path / "md")
    ex = extract.extract(out, "diamond", "c")
    # h5-diamond-md/job.log.gz :81-91: 11 rows (steps 0 ... 1000, time 0 ... 1); nb = 11 // 5 = 2 < 4: no cut
    assert ex["md_frames_count"] == 11 and ex["md_equilibration_found"] is False
    assert ex["md_equilibration_discarded_count"] == 0
    assert rel(ex["md_mean_temperature_k"], 291.073773450224)
    assert rel(ex["md_std_temperature_k"], 20.4939703110266)              # statistics.pstdev of the 11 temps
    assert rel(ex["md_mean_potential_energy_ev_per_atom"], 0.267210053996405)   # mean pe / (125 · 2)
    assert rel(ex["md_etotal_drift_ev_per_atom"], (77.7648406766327 - 67.8541576336964) / 250)
    assert rel(ex["md_mean_pressure_gpa"], 26.1003915353813)
    assert rel(ex["md_mean_volume_a3"], 1418.032862426 / 125)
    assert rel(ex["md_mean_density_g_cm3"], 3.51626776589573)
    assert rel(ex["md_simulated_time_ps"], 1.0)
    # each mean recomputed from the reader's series (differential)
    ts = read.thermo_series(RunHandle("diamond", code="lammps", work_dir=str(out.parent), job_name="job"))
    assert rel(ex["md_mean_temperature_k"], statistics.fmean(ts.series["temperature_k"]))


def test_whole_ec_md_block_cut_is_mser5(tmp_path):
    out = assemble("h5-EC-md-whole", tmp_path / "w")
    ts = read.thermo_series(RunHandle("EC", code="lammps", work_dir=str(out.parent), job_name="job"))
    pe = ts.series["potential_energy_ev"]
    ex = extract.extract(out, "EC", "c")
    cut = mser_cut(pe, batch=5)
    assert ex["md_equilibration_discarded_count"] == (cut or 0)
    assert ex["md_equilibration_found"] is (cut is not None)
    assert rel(ex["md_mean_temperature_k"], statistics.fmean(ts.series["temperature_k"][cut or 0:]))
    assert ex["md_frames_count"] == len(ts.time_ps)


# --- (4) store ---------------------------------------------------------------------------------------------------

def test_store_md_no_new_table_one_blob_and_the_definitions_values(tmp_path):
    from mace.core.identity import canonical_json
    from mace.database.materials import MaterialDatabase
    fresh = MaterialDatabase(str(tmp_path / "fresh.db"), str(tmp_path / "fresh_s.db"))

    def tables(path):
        with sqlite3.connect(str(path)) as conn:
            return (sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_master")),
                    conn.execute("PRAGMA user_version").fetchone()[0])
    fresh.get_material("x")
    out = assemble("h5-diamond-md", tmp_path / "md")
    db, cid, res = stored(tmp_path, out)
    assert tables(tmp_path / "materials.db") == tables(tmp_path / "fresh.db")
    got = rows(tmp_path / "materials.db", cid)
    handle = RunHandle("diamond", code="lammps", work_dir=str(out.parent), job_name="job")
    assert got["md_thermo_series"]["blob"] is True
    assert got["md_thermo_series"]["property_value_text"] == canonical_json(read.thermo_series(handle).to_dict())
    ctx = RunContext(out, "", extract.md_inputs(side(out), {})[0], "MD", code="lammps", material_id="diamond")
    want = registry.get("thermo").compute(ctx)
    for name, value in want.items():
        assert same(value_of(got[name]), value), name
    for row in got.values():
        assert row["extractor_script"] == "lammps_property_extractor.py"
    extract.store(db, out, calc_id=cid)
    with sqlite3.connect(str(tmp_path / "materials.db")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM property_blobs WHERE calc_id = ? AND property_name = "
                            "'md_thermo_series'", (cid,)).fetchone()[0] == 1
    prov = value_of(got["extraction_provenance"])
    assert prov["extractor"] == "lammps_property_extractor.py"
    assert prov["derived"]["thermo"]["status"] == "stored" and prov["derived"]["thermo"]["version"] == "1"
    assert "md.analysis.mser_batch=5" in prov["derived"]["thermo"]["inputs"]


def test_store_md_files_rows_and_trajectory(tmp_path):
    out = assemble("h5-diamond-md", tmp_path / "md")
    db, cid, res = stored(tmp_path, out)
    ref = read.trajectory_of(RunHandle("diamond", code="lammps", work_dir=str(out.parent), job_name="job"))
    want = [("input", "job.data", None), ("input", "job.lmp", None), ("input", "job.mace.json", None),
            ("output", "job.log", None), ("output", "job_final.lammpstrj", None),
            ("property", "job_traj.extxyz", None), ("trajectory", "job.lammpstrj", ref.sha256)]
    assert files(tmp_path / "materials.db", cid) == want
    assert [Path(p).name for p in res["files"]] == ["job_traj.extxyz"]
    extract.store(db, out, calc_id=cid)
    assert files(tmp_path / "materials.db", cid) == want                  # none twice
    text = (out.parent / "job_traj.extxyz").read_text()
    # h5-diamond-md/job.lammpstrj.gz: the second "ITEM: TIMESTEP" is 1000 (timestep 0.001 ps: 1.0 ps)
    assert "step=1000 time_ps=1 " in text and "forces" not in text
    ase_io = pytest.importorskip("ase.io")
    frames = ase_io.read(str(out.parent / "job_traj.extxyz"), index=":")
    assert len(frames) == ref.n_frames == 2 and all(frames[0].pbc)
    assert "forces" not in frames[0].arrays


def test_ec_md_frame_times_come_from_the_dump(tmp_path):
    out = assemble("h5-EC-md", tmp_path / "ec")
    stored(tmp_path, out)
    heads = [l for l in (out.parent / "job_traj.extxyz").read_text().splitlines() if "time_ps=" in l]
    assert len(heads) == 11 and "step=1000 time_ps=1 " in heads[10]       # timesteps 0, 100, ... 1000


def test_store_sp_columns_settings_flags_and_files(tmp_path):
    out = assemble("h2-diamond-sp", tmp_path / "sp")
    db, cid, res = stored(tmp_path, out)
    row = db.get_calculation(cid)
    sc = side(out)
    assert row["code"] == "lammps" and row["code_version"] == "2Aug2023_update2"   # job.log:1 banner
    assert row["method_json"] == sc["run"]["method_json"]
    assert json.loads(row["flags_json"]) == json.loads(json.dumps(dict(json.loads(sc["run"]["flags_json"]),
                                                                      **read.facts(out).raw["flags"])))
    settings = json.loads(row["settings_json"])
    assert settings["lammps"]["ranks"] == 4                         # h2-diamond-sp/job.log:74 "on 4 procs"
    assert settings["options"] == sc["run"]["options"]              # every L0 option with its origin
    names = [n for _, n, _ in files(tmp_path / "materials.db", cid)]
    assert "job.final.extxyz" in names and "job.lmp" in names and "job_final.lammpstrj" in names
    xyz = (out.parent / "job.final.extxyz").read_text().splitlines()
    assert xyz[0] == "2" and "forces:R:3" in xyz[1]
    got = rows(tmp_path / "materials.db", cid)
    assert "md_thermo_series" not in got and got["ff_forces_ev_per_a"]["blob"] is True
    try:
        import ase  # noqa: F401
    except ImportError:
        assert "ASE is not installed: job.final.cif is not written" in res["notes"]
    else:
        assert (out.parent / "job.final.cif").is_file() and "job.final.cif" in names


def test_store_0d_writes_no_cif(tmp_path):
    out = assemble("h2-EC-sp", tmp_path / "ec")
    db, cid, res = stored(tmp_path, out)
    assert [Path(p).name for p in res["files"]] == ["job.final.extxyz"]
    assert not (out.parent / "job.final.cif").exists()


def test_store_without_ase_notes_the_cif(tmp_path, monkeypatch):
    import builtins
    real = builtins.__import__

    def no_ase(name, *a, **k):
        if name == "ase" or name.startswith("ase."):
            raise ImportError("no ase")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_ase)
    out = assemble("h2-diamond-sp", tmp_path / "sp")
    _, _, res = stored(tmp_path, out)
    assert "ASE is not installed: job.final.cif is not written" in res["notes"]
    assert [Path(p).name for p in res["files"]] == ["job.final.extxyz"]


def test_nose_hoover_without_a_dump(tmp_path):
    out = assemble("h6-EC-md-nh", tmp_path / "nh")
    db, cid, res = stored(tmp_path, out)
    assert "no trajectory in the run: job_traj.extxyz is not written" in res["notes"]
    got = rows(tmp_path / "materials.db", cid)
    assert "md_mean_temperature_k" in got and "md_thermo_series" in got
    assert not (out.parent / "job_traj.extxyz").exists()


def test_refusals_write_nothing(tmp_path):
    out = assemble("h2-diamond-sp", tmp_path / "sp")
    mid = side(out)["material_id"]
    db, cid = new_db(tmp_path, mid, "SP", out)
    with pytest.raises(extract.StoreRefused, match="there is no calculation"):
        extract.store(db, out, calc_id="nope")
    with pytest.raises(extract.StoreRefused, match="belongs to material"):
        extract.store(db, out, material_id="other", calc_id=cid)
    from mace.core.run import RunRecord
    with pytest.raises(extract.StoreRefused, match="not a LAMMPS one"):
        extract.store(db, out, calc_id=cid, run_record=RunRecord(code="qe", calc_type="SP", material_id=mid))
    (out.parent / "job.mace.json").unlink()
    with pytest.raises(extract.StoreRefused, match="not written by MACE"):
        extract.store(db, out, calc_id=cid)
    assert rows(tmp_path / "materials.db", cid) == {} and files(tmp_path / "materials.db", cid) == []
    assert not (out.parent / "job.final.extxyz").exists()


def test_store_run_turns_a_refusal_into_refused_error(tmp_path):
    from mace.core.refusal import RefusedError
    out = assemble("h2-diamond-sp", tmp_path / "sp")
    db, cid = new_db(tmp_path, "diamond", "SP", out)
    with pytest.raises(RefusedError):
        codes.get("lammps").store_run(db, out, material_id="other", calc_id=cid)


# --- (5) DB <-> GUI ----------------------------------------------------------------------------------------------

def test_rows_read_back_through_the_gui_readers(tmp_path):
    from mace.gui import db as gui_db
    from mace.gui import properties_routes as PR
    from test_properties_edges import St
    out = assemble("h5-diamond-md", tmp_path / "md")
    db, cid, res = stored(tmp_path, out)
    mid = side(out)["material_id"]
    ex = {k: v for k, v in extract.extract(out, mid, cid).items() if v is not None}
    shown = {p["property_name"]: p for p in gui_db.material(tmp_path / "materials.db", mid)["properties"]}
    listed = {p["property_name"]: p for p in db.get_material_properties(mid)}
    assert set(shown) == set(listed) == set(ex) == set(res["stored"])
    for name in ("md_mean_temperature_k", "ff_total_energy_ev"):
        assert shown[name]["property_unit"] == listed[name]["property_unit"] == PK.unit(name)
    with sqlite3.connect(str(tmp_path / "materials.db")) as conn:
        conn.execute("UPDATE calculations SET output_file = ?, status = 'completed' WHERE calc_id = ?",
                     (str(out), cid))
    view = PR.run_view(St(tmp_path), out)
    # LAMMPS declares thermo_series (lammps/capabilities.py): the Thermo view too (PL-I)
    assert view["state"] == "db" and view["views"] == ["properties", "series", "thermo"], view.get("state")
    names = {r["property_name"] if "property_name" in r else r.get("name") for r in view["rows"]}
    assert set(ex) - {"extraction_provenance"} <= names | {"extraction_provenance"}
    thermo = [d for d in view["derived"] if d["name"] == "thermo"]
    assert thermo and thermo[0]["status"] == "stored"
    blob = json.loads(shown["md_thermo_series"]["property_value_text"])
    assert set(blob) == {"time_ps", "series"} and len(blob["time_ps"]) == 11


# --- (6) real paths ----------------------------------------------------------------------------------------------

def test_the_callback_stores_a_lammps_md_row(tmp_path):
    from test_queue_callback_codes import file_names, manager, property_names, row_of, run_callback
    work = tmp_path / "md"
    out = assemble("h5-EC-md", work)
    log = out.read_bytes()
    out.unlink()
    db = tmp_path / "materials.db"
    m = manager(db, work)
    calc_id = m.register_run(work / "job.lmp", work_dir=work, slurm_job_id="5001", status="submitted")
    out.write_bytes(log)
    t = time.time() + 2
    for p in work.iterdir():
        os.utime(p, (t, t))
    _, text = run_callback(tmp_path, db, work, sacct={"5001": "COMPLETED"})
    row = row_of(db, calc_id)
    assert row["status"] == "completed" and row["code"] == "lammps", text[-4000:]
    assert "stored " in text and "job_traj.extxyz" in text, text[-4000:]
    names = property_names(db, calc_id)
    assert "md_mean_temperature_k" in names and "md_thermo_series" in names
    assert "job_traj.extxyz" in file_names(db, calc_id) and "job.lammpstrj" in file_names(db, calc_id)


LMP_FINAL = REPO_ROOT / "tests" / "data" / "lammps" / "h2-EC-sp" / "job_final.lammpstrj"


@pytest.mark.parametrize("with_final", [True, False])
def test_track_stores_a_lammps_run(box, with_final):
    from test_local_run_lammps import HP1_LOG, LMP, _exe, _module_in_login_shell
    if _module_in_login_shell():
        pytest.skip("a login shell here has `module`: the job script would load the real LAMMPS")
    stub = LMP.replace("@HP1_LOG@", str(HP1_LOG))
    if with_final:                  # PL-G's variant: also PL-HP1's final dump of the same input
        stub += 'cp "%s" "${inp%%.lmp}_final.lammpstrj"\n' % LMP_FINAL
    _exe(box.root / "stubs" / "lmp", stub)
    for name in ("job.lmp", "job.data", "job.mace.json"):
        shutil.copyfile(GOLDEN / "EC-sp" / name, box.work / name)
    r = box.run("--track", "job.lmp", "--timeout", "10m", "-n", "2")
    assert r.returncode == 0, r.text
    from array_helpers import rows as db_rows
    (row,) = db_rows(box.work / "materials.db").values()
    assert row["status"] == "completed" and row["code"] == "lammps", r.text
    with sqlite3.connect(str(box.work / "materials.db")) as conn:
        names = {x[0] for x in conn.execute("SELECT property_name FROM properties WHERE calc_id = ?",
                                            (row["calc_id"],))}
    assert "ff_total_energy_ev" in names and "initial_atoms_count" in names
    if with_final:
        assert "atoms_in_unit_cell" in names and (box.work / "job.final.extxyz").is_file()
    else:
        assert "atoms_in_unit_cell" not in names and "wrote no final structure" in r.text, r.text[-3000:]


def test_mace_help_loads_no_extraction_module(tmp_path):
    code = ("import runpy, sys\nsys.argv = ['mace', '--help']\n"
            "try:\n    runpy.run_path(%r, run_name='__main__')\nexcept SystemExit:\n    pass\n"
            "bad = [m for m in ('mace.codes.lammps.extract', 'mace.properties.defs.thermo') if m in sys.modules]\n"
            "print('loaded', bad, file=sys.stderr)\nassert not bad\n" % str(REPO_ROOT / "mace_cli"))
    r = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=child_env(tmp_path),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-3000:]


# --- (7) imports -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("module", ["mace.codes.lammps.extract", "mace.properties.defs.thermo"])
def test_modules_import_no_numpy_or_ase(tmp_path, module):
    code = ("import sys, importlib\nimportlib.import_module(%r)\n"
            "bad = [m for m in ('numpy', 'ase') if m in sys.modules]\nassert not bad, bad\nprint('ok')\n" % module)
    r = subprocess.run([sys.executable, "-X", "importtime", "-c", code], cwd=str(tmp_path),
                       env=child_env(tmp_path), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-3000:]


def test_mser_fallbacks_equal_the_registered_defaults():
    # REV-W20a 12: mace.calculations.deviations holds the MSER defaults; extract._MSER's fallbacks repeat them
    from mace.calculations.deviations import deviation_for
    for _name, key, fallback in extract._MSER:
        dev = deviation_for(key, "MD")
        assert dev is not None and dev.value == fallback, (key, dev, fallback)


def test_code_keys_have_written_labels():
    # PL-G carry (FIX-W20 cG): the QE and LAMMPS keys and the MD series have Properties-tab labels with real
    # sub/superscripts, never the name-derived "Ff max force ev per a"
    from mace.properties import display
    names = sorted(set(PK._QE_KEYS) | set(PK._LAMMPS_KEYS) | {"md_thermo_series"})
    missing = [n for n in names if n not in display.LABELS]
    assert not missing, missing
    for n in names:
        d = display.describe(n)
        assert d["label"] == display.LABELS[n] and d["label"] != display.label_of_name(n), n
    assert display.describe("ff_vdw_energy_ev")["label_plain"] == "E_vdW"
