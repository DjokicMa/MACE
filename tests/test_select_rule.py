"""The rule which calculation gives a material's value (``mace.properties.select``; DBV-SPEC §4.2, FIX-P456d WO-1).

Independent sources (V2): every database here is written by the test, row by row, and each expected cell is read off
the rule by hand (DBV-SPEC §4.2 steps 1-6): the numbers asserted are the rows the test wrote, never a value the code
under test computed. Each case runs over every order of completion of its runs (the 5-run cases: all 120; the hBN-like
eleven runs: every rotation of two orders and 30 seeded shuffles) and must give one answer. The supercell numbers are
diamond's: the plain FREQ run (2 atoms, E0 0.256621 eV) and the 2x2x2 phonon-DOS run (16 atoms, E0 0.371162 eV/CELL,
EL -76.217623178393 Ha, the SCF energy with D3 -609.74098542714 Ha = 8 x EL), from the suite's
``2-dense-3d/diamond/PHONON_DOS/diamond_phonon_dos.out`` ("EXPANSION MATRIX OF PRIMITIVE CELL", the EV/CELL table)
and ``.../FREQ/diamond_freq.out``; CRYSTAL prints them per primitive cell (CRYSTAL23 manual, SCELPHONO p. 73,
section 9.1.1 p. 250).
"""
import itertools
import json
import random
import sqlite3
from pathlib import Path

import pytest

B3 = {"name": "B3LYP", "dispersion": "D3BJ", "method_class": "dft", "rung": "hybrid"}
PBE = {"name": "PBE", "method_class": "dft", "rung": "gga"}
UFF = {"name": "UFF4MOF", "method_class": "forcefield"}
EL_AU, E_SC_AU = -76.217623178393, -609.74098542714


def mkdb(tmp_path):
    """An empty materials.db with the 1.1.7 schema (MaterialDatabase writes it)."""
    from mace.database.materials import MaterialDatabase
    db = Path(tmp_path) / "materials.db"
    MaterialDatabase(str(db), ase_db_path=str(Path(tmp_path) / "structures.db"))
    return db


class Db:
    """Rows written by hand: a material, its runs and their stored values."""

    def __init__(self, path):
        self.path = path
        self.conn = sqlite3.connect(str(path))
        self.n = 0

    def material(self, mid, dim="CRYSTAL", formula="C2"):
        self.conn.execute("INSERT INTO materials (material_id, formula, dimensionality, created_at, updated_at) "
                          "VALUES (?, ?, ?, '2026-01-01', '2026-01-01')", (mid, formula, dim))

    def run(self, mid, cid, calc_type, values, *, method=B3, code="crystal", status="completed", subtype=None,
            done="2026-01-01T00:00:00", parent=None, geometry=None, settings=None):
        self.conn.execute(
            "INSERT INTO calculations (calc_id, material_id, calc_type, calc_subtype, status, created_at, "
            "completed_at, code, method_json, prerequisite_calc_id, geometry_source_calc_id, settings_json) "
            "VALUES (?, ?, ?, ?, ?, '2026-01-01', ?, ?, ?, ?, ?, ?)",
            (cid, mid, calc_type, subtype, status, done if status == "completed" else None, code,
             json.dumps(method) if method else None, parent, geometry, json.dumps(settings) if settings else None))
        for name, v in values.items():
            num, text = (None, v) if isinstance(v, str) else (v, None)
            self.conn.execute("INSERT INTO properties (material_id, calc_id, property_category, property_name, "
                              "property_value, property_value_text, extracted_at) VALUES (?, ?, 'x', ?, ?, ?, "
                              "'2026-01-01')", (mid, cid, name, num, text))

    def close(self):
        self.conn.commit()
        self.conn.close()


def times(order):
    """End dates for the runs in ``order`` (the first ends first)."""
    return {cid: f"2026-02-{k + 1:02d}T00:00:00" for k, cid in enumerate(order)}


def build(tmp_path, tag, runs, order, materials=(("m", "CRYSTAL"),)):
    """A database of ``runs`` [(mid, cid, type, values, kwargs)] finished in ``order``."""
    d = Path(tmp_path) / tag
    d.mkdir()
    db = Db(mkdb(d))
    for mid, dim in materials:
        db.material(mid, dim)
    t = times(order)
    for mid, cid, ctype, values, kw in runs:
        db.run(mid, cid, ctype, values, done=t.get(cid, "2026-01-01T00:00:00"), **kw)
    db.close()
    return db.path


def values(path, names, mids=None, **kw):
    from mace.properties import select
    with sqlite3.connect(str(path)) as conn:
        return select.material_values(conn, names, mids, **kw)


DIAMOND = [
    ("m", "opt", "OPT", {"total_energy_ev": -2073.3476, "atoms_in_unit_cell": 2}, {}),
    ("m", "sp", "SP", {"total_energy_ev": -2073.3480, "atoms_in_unit_cell": 2}, {"parent": "opt"}),
    ("m", "freq", "FREQ", {"total_energy_ev": -2073.3594, "atoms_in_unit_cell": 2, "zero_point_energy_ev": 0.256621,
                           "electronic_energy_au": -76.217623489698, "total_energy_corrected_au": -76.217623489698},
     {}),
    ("m", "dos", "FREQ", {"total_energy_ev": -16586.8753, "atoms_in_unit_cell": 16, "zero_point_energy_ev": 0.371162,
                          "gibbs_free_energy_ev": -2073.618, "electronic_energy_au": EL_AU,
                          "total_energy_corrected_au": E_SC_AU}, {"subtype": "PHONON_DOS"}),
    ("m", "bands", "FREQ", {"total_energy_ev": -16586.8753, "atoms_in_unit_cell": 16}, {"subtype": "PHONON_BAND"}),
]


def test_case1_scf_keys_are_the_opt_whatever_the_order(tmp_path):
    for k, order in enumerate(itertools.permutations([r[1] for r in DIAMOND])):
        v = values(build(tmp_path, f"o{k}", DIAMOND, order), ["total_energy_ev", "atoms_in_unit_cell"])["m"]
        assert (v["total_energy_ev"]["value"], v["total_energy_ev"]["calc_id"]) == (-2073.3476, "opt"), order
        assert v["atoms_in_unit_cell"]["value"] == 2 and v["atoms_in_unit_cell"]["cell"] == "own", order


def test_case8_thermodynamics_from_the_dispersion_run_in_the_primitive_cell(tmp_path):
    for k, order in enumerate(itertools.permutations([r[1] for r in DIAMOND])):
        path = build(tmp_path, f"o{k}", DIAMOND, order)
        v = values(path, ["zero_point_energy_ev", "zpe", "gibbs", "total_energy_ev", "atoms_in_unit_cell"])["m"]
        assert (v["zero_point_energy_ev"]["value"], v["zero_point_energy_ev"]["calc_id"]) == (0.371162, "dos"), order
        assert v["zpe"]["calc_id"] == "dos" and v["zpe"]["cell"] == "own" and v["gibbs"]["value"] == -2073.618
        assert v["total_energy_ev"]["calc_id"] == "opt" and v["atoms_in_unit_cell"]["value"] == 2


def test_case8_a_supercell_whose_el_is_not_the_cells_energy_is_another_cell(tmp_path):
    runs = [r if r[1] != "dos" else (*r[:3], {**r[3], "electronic_energy_au": EL_AU + 1e-4}, r[4]) for r in DIAMOND]
    for k, order in enumerate([[r[1] for r in DIAMOND], [r[1] for r in reversed(DIAMOND)]]):
        v = values(build(tmp_path, f"o{k}", runs, order), ["zpe"])["m"]["zpe"]
        # E_SCF/8 - EL = -1e-4 Ha = -2.7e-3 eV, beyond 1e-4 eV per cell: the plain run, in the material's cell
        assert (v["calc_id"], v["value"], v["cell"]) == ("freq", 0.256621, "own")


def test_case8_per_atom_divides_by_the_primitive_cell(tmp_path):
    from mace.properties import rows, units
    path = build(tmp_path, "a", DIAMOND, [r[1] for r in DIAMOND])
    with sqlite3.connect(str(path)) as conn:
        shown, _prov, basis = rows.read(conn, rows.calc_dict(conn, "dos"))
    units.annotate(shown, basis)
    by = {r["name"]: r for r in shown}
    assert by["zero_point_energy_ev"]["atoms"] == 2              # 0.371162 eV per cell = 0.185581 eV per atom
    assert by["zero_point_energy_ev"]["value"] / by["zero_point_energy_ev"]["atoms"] == pytest.approx(0.185581)
    assert by["total_energy_ev"]["atoms"] == 16                  # the supercell's SCF energy: its own 16 atoms
    with sqlite3.connect(str(path)) as conn:
        shown, _prov, basis = rows.read(conn, rows.calc_dict(conn, "freq"))
    units.annotate(shown, basis)
    assert {r["name"]: r for r in shown}["zero_point_energy_ev"]["atoms"] == 2


HBN_GAPS = [("opt", "OPT", 6.1238), ("sp", "SP", 6.1238), ("cphf", "CPHF", 6.1237), ("el", "ELASTIC", 6.1237),
            ("qha", "QHA", 6.1237), ("pb", "FREQ", 6.0144), ("fq", "FREQ", 6.1243), ("pd", "FREQ", 6.0144),
            ("tr", "TRANSPORT", 5.9863), ("ds", "DOSS", 6.1238), ("orb", "ORBITALS", 7.2833)]


def test_case2_eleven_band_gaps_of_one_method_give_the_opt(tmp_path):
    runs = []
    for cid, t, gap in HBN_GAPS:
        kw = {"subtype": {"pb": "PHONON_BAND", "pd": "PHONON_DOS"}.get(cid)}
        atoms = {"pb": 8, "pd": 8}.get(cid, 2 if t not in ("TRANSPORT", "DOSS", "ORBITALS") else None)
        vals = {"band_gap": gap, **({"atoms_in_unit_cell": atoms} if atoms else {})}
        if t in ("TRANSPORT", "DOSS", "ORBITALS"):
            kw["parent"] = "sp"
        runs.append(("m", cid, t, vals, kw))
    ids = [r[1] for r in runs]
    orders = [ids[k:] + ids[:k] for k in range(len(ids))] + [list(reversed(ids[k:] + ids[:k])) for k in range(len(ids))]
    rnd = random.Random(20261120)
    for _ in range(30):
        orders.append(rnd.sample(ids, len(ids)))
    for k, order in enumerate(orders):
        v = values(build(tmp_path, f"o{k}", runs, order), ["band_gap"])
        assert (v["m"]["band_gap"]["value"], v["m"]["band_gap"]["calc_id"]) == (6.1238, "opt"), order


def test_case3_a_key_only_a_supercell_run_stores_is_marked(tmp_path):
    runs = DIAMOND + [("m", "sc", "SP", {"atoms_in_unit_cell": 16, "vacancy_energy_ev": 7.1}, {})]
    v = values(build(tmp_path, "a", runs, [r[1] for r in runs]), ["vacancy_energy_ev"])["m"]["vacancy_energy_ev"]
    assert (v["value"], v["cell"]) == (7.1, "other")
    assert v["note"] == "from a 16-atom cell (the material's cell has 2)"


def test_case4_three_methods_never_mixed(tmp_path):
    runs = [("m", "c_opt", "OPT", {"total_energy_ev": -2073.3476, "atoms_in_unit_cell": 2, "density": 3.579}, {}),
            ("m", "q_sp", "SP", {"total_energy_ev": -322.99, "atoms_in_unit_cell": 2, "density": 3.51,
                                 "band_gap": 5.37}, {"method": PBE, "code": "qe"}),
            ("m", "l_opt", "OPT", {"total_energy_ev": -15.2, "atoms_in_unit_cell": 2, "density": 3.40},
             {"method": UFF, "code": "lammps"})]
    for k, order in enumerate(itertools.permutations([r[1] for r in runs])):
        path = build(tmp_path, f"o{k}", runs, order)
        v = values(path, ["total_energy_ev", "density", "band_gap"], with_method=True)["m"]
        assert v["\x00method"] == "B3LYP-D3BJ"          # the only OPT of the electronic-structure level
        assert v["total_energy_ev"]["value"] == -2073.3476 and v["density"]["value"] == 3.579
        assert "band_gap" not in v                       # only the QE run stores it: not mixed in
        q = values(path, ["band_gap", "density"], method="PBE")["m"]
        assert q["band_gap"]["value"] == 5.37 and q["density"]["value"] == 3.51


def test_case5_failed_runs_prescreens_and_reruns(tmp_path):
    from mace.core.screen_rows import SCREEN_CODE
    runs = [("m", "opt1", "OPT", {"band_gap": 5.0, "atoms_in_unit_cell": 2}, {}),
            ("m", "opt2", "OPT", {"band_gap": 5.1, "atoms_in_unit_cell": 2}, {}),
            ("m", "bad", "OPT", {"band_gap": 9.9, "atoms_in_unit_cell": 2}, {"status": "failed"}),
            ("m", "scr", "OPT", {"band_gap": 8.8, "atoms_in_unit_cell": 2}, {"code": SCREEN_CODE})]
    for k, order in enumerate(itertools.permutations(["opt1", "opt2", "scr"])):
        v = values(build(tmp_path, f"o{k}", runs, list(order)), ["band_gap"])["m"]["band_gap"]
        newest = [c for c in order if c != "scr"][-1]
        assert v["calc_id"] == newest and v["value"] == {"opt1": 5.0, "opt2": 5.1}[newest]


def test_case6_an_academic_model_is_a_method_of_its_own(tmp_path):
    tag = {"license_tag": "(academic license)", "acknowledged": {"model": "X", "date": "2026-11-16"}}
    runs = [("m", "a", "OPT", {"band_gap": 5.0, "atoms_in_unit_cell": 2}, {}),
            ("m", "b", "SP", {"band_gap": 4.0, "atoms_in_unit_cell": 2}, {"settings": tag})]
    for k, order in enumerate([["a", "b"], ["b", "a"]]):
        path = build(tmp_path, f"o{k}", runs, order)
        assert values(path, ["band_gap"])["m"]["band_gap"]["calc_id"] == "a"
        v = values(path, ["band_gap"], method="B3LYP-D3BJ (academic license)")["m"]["band_gap"]
        assert v["calc_id"] == "b"


def test_case7_a_family_not_defined_for_the_dimensionality(tmp_path):
    mats = (("bulk", "CRYSTAL"), ("slab", "SLAB"), ("rod", "POLYMER"), ("mol", "MOLECULE"))
    runs = [(m, f"{m}_opt", "OPT", {"primitive_a": 2.5, "primitive_b": 2.5, "primitive_c": 2.5,
                                    "atoms_in_unit_cell": 2}, {}) for m, _ in mats]
    runs += [(m, f"{m}_orb", "ORBITALS", {"orbitals_gap_ev": 7.0}, {"parent": f"{m}_opt"}) for m, _ in mats]
    path = build(tmp_path, "a", runs, [r[1] for r in runs], materials=mats)
    v = values(path, ["a", "b", "c", "homo_lumo_gap", "primitive_c"])
    assert set(v["bulk"]) == {"a", "b", "c", "primitive_c"}
    assert set(v["slab"]) == {"a", "b", "primitive_c"}
    assert set(v["rod"]) == {"a", "primitive_c"}
    assert set(v["mol"]) == {"homo_lumo_gap", "primitive_c"}       # a stored key is not filtered by dimension


def test_case10_a_run_without_an_atom_count_is_in_its_parents_cell(tmp_path):
    runs = [("m", "opt", "OPT", {"atoms_in_unit_cell": 2}, {}),
            ("m", "sp", "SP", {"atoms_in_unit_cell": 2}, {"parent": "opt"}),
            ("m", "scsp", "SP", {"atoms_in_unit_cell": 16}, {}),
            ("m", "band_sc", "BAND", {"band_fundamental_gap_ev": 4.1}, {"geometry": "scsp", "parent": "sp"}),
            ("m", "band", "BAND", {"band_fundamental_gap_ev": 5.99113}, {"parent": "sp"}),
            ("m", "orphan", "DOSS", {"band_gap": 5.5}, {})]
    for k, order in enumerate(itertools.permutations(["band_sc", "band", "orphan"])):
        v = values(build(tmp_path, f"o{k}", runs, ["opt", "sp", "scsp", *order]), ["gap", "band_gap"])["m"]
        assert (v["gap"]["calc_id"], v["gap"]["value"], v["gap"]["cell"]) == ("band", 5.99113, "own"), order
        assert (v["band_gap"]["calc_id"], v["band_gap"]["cell"]) == ("orphan", "unrecorded")
        assert v["band_gap"]["note"] == "cell not recorded for this run: taken as the material's"


def test_the_rule_reads_only_the_rows_of_the_names_asked(tmp_path):
    path = build(tmp_path, "a", DIAMOND, [r[1] for r in DIAMOND])
    seen = []
    with sqlite3.connect(str(path)) as conn:
        conn.set_trace_callback(seen.append)
        from mace.properties import select
        select.material_values(conn, ["total_energy_ev"])
    reads = [s for s in seen if "FROM properties" in s]
    assert reads and all("property_name IN" in s for s in reads), reads


def test_case11_a_value_stored_on_the_material_is_the_last_resort(tmp_path):
    """A row that names no calculation (``MaterialDatabase.store_material_property``, 1.1.6) keeps its export and
    filter value when no run stores the key; a run's value comes first; a pre-screen's row is never one."""
    from mace.core.screen_rows import SCREEN_CODE
    runs = [("m", "opt", "OPT", {"band_gap": 5.0, "atoms_in_unit_cell": 2}, {}),
            ("m", "scr", "OPT", {"bulk_modulus_hill_gpa": 99.0, "atoms_in_unit_cell": 2}, {"code": SCREEN_CODE})]
    path = build(tmp_path, "a", runs, ["opt", "scr"])
    with sqlite3.connect(str(path)) as conn:
        for name, v in (("band_gap", 7.6), ("total_energy", -275.1)):
            conn.execute("INSERT INTO properties (material_id, calc_id, property_category, property_name, "
                         "property_value, extracted_at) VALUES ('m', NULL, 'x', ?, ?, '2026-01-01')", (name, v))
    v = values(path, ["band_gap", "total_energy", "bulk_modulus_hill_gpa"])["m"]
    assert (v["band_gap"]["value"], v["band_gap"]["calc_id"]) == (5.0, "opt")
    assert (v["total_energy"]["value"], v["total_energy"]["cell"]) == (-275.1, "material")
    assert "bulk_modulus_hill_gpa" not in v


def test_case12_a_hybrid_with_fewer_runs_is_the_primary_method_of_every_route(tmp_path):
    """Rule step 2 takes the primary method as the Database view does (``rows.primary_method``, DBV-SPEC §4.2 step 2,
    F456-09): the method record's rung before the number of finished runs. The example suite's NiO is this case: three
    CRYSTAL HSESOL3C (hybrid) runs and four Quantum ESPRESSO PBE (GGA) runs; the view showed the hybrid's band gap
    (3.1791 eV, the CRYSTAL SP's) and the export, the filters and the analysis routes the PBE run's (V1-W1417-A-5).
    Here one hybrid SP and two GGA SPs, in every order of completion."""
    from mace.properties import rows, select
    pbe = {"name": "PBE", "method_class": "dft", "rung": "GGA"}
    runs = [("m", "h1", "SP", {"band_gap": 3.1791, "atoms_in_unit_cell": 4}, {}),
            ("m", "g1", "SP", {"band_gap": 0.0062, "atoms_in_unit_cell": 4}, {"method": pbe, "code": "qe"}),
            ("m", "g2", "SP", {"band_gap": 0.0071, "atoms_in_unit_cell": 4}, {"method": pbe, "code": "qe"})]
    for k, order in enumerate(itertools.permutations([r[1] for r in runs])):
        path = build(tmp_path, f"o{k}", runs, order)
        v = values(path, ["gap", "band_gap"], with_method=True)["m"]
        assert v["\x00method"] == "B3LYP-D3BJ", order
        assert (v["gap"]["value"], v["gap"]["calc_id"]) == (3.1791, "h1"), order
        assert (v["band_gap"]["value"], v["band_gap"]["calc_id"]) == (3.1791, "h1"), order
        with sqlite3.connect(str(path)) as conn:
            view = rows.key_results(conn, "m")
            got = {r["material_id"]: r["property_value"] for r in select.rows_for(conn, ["band_gap"])}
        assert view["method"] == "B3LYP-D3BJ", order
        assert [r["value"] for r in view["rows"] if r["primary"] and r["family"] == "gap"] == [3.1791], order
        assert got == {"m": 3.1791}, order
