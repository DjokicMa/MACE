"""The "Magnetic orderings" rows of a material (MAG-SPEC §7.4): ``mace.properties.rows.orderings``, the one row
builder of the Material page's card, ``mace database --action orderings`` and MCP's material answer.

The database is the example suite's: its four magnetic studies (NiO and the CrI3 monolayer, Quantum ESPRESSO and
CRYSTAL, real runs) built with the suite's own folder build (``mace.examples_suite.build_argv``: the GUI's Update
from Folder, ``mace analyze --extract-properties --register``). A copy of the studies is doctored, each change said
here and made in ``_doctor``:

(a) ``NiO/AFM-1b/``: Quantum ESPRESSO's AFM-1 run copied, the two Ni site moments of its last ``magn=`` block set to
    the same sign (and the two O moments, so no site of the result is down), its total moment to their sum and its
    dates a day later; a pointer file names it AFM-1 of the study (``mace.magnetic.study.point``): a re-run of AFM-1
    whose order changed and whose reached signs are ferromagnetic;
(b) ``NiO/AFM-2-60/`` and ``NiO/FM-60/``: the AFM-2 and FM runs copied with ``ecutwfc`` 60 Ry in the input, the
    output's "kinetic-energy cutoff" line and the run record (its input checksum written again), dates a day later:
    two runs at another cutoff, so they form a second table (a table needs two runs);
(c) ``NiO/FM-low/``: the FM run copied with its final energy ("!    total energy") lowered to 3 meV per formula unit
    above the AFM-2 run's, dates a day later: a near-degenerate FM.
OPT follow-ups are rows added to a copy of the database (``_with_opt``): the AFM-2 and FM runs' stored rows under an
OPT calculation each, whose ordering is what ``mace.magnetic.study.find`` reads for an input carried from the
parent by ``mace.magnetic.study.carry``.
"""
import json
import hashlib
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from mace import examples_suite as ES

SUITE = REPO_ROOT / "examples" / "suite"
MACE_CLI = REPO_ROOT / "mace_cli"
STUDIES = ("2-dense-3d/NiO/MAGNETIC", "3-slab-2d/CrI3/MAGNETIC", "qe/2-dense-3d/NiO/MAGNETIC",
           "qe/3-slab-2d/CrI3/MAGNETIC")
QE_NIO = "qe/2-dense-3d/NiO/MAGNETIC/NiO"
STEM = "NiO_dft_qe_sp_PBE_pdnc04_{}"


def _env(tmp):
    from test_examples_suite import _convert_env
    return _convert_env(tmp)


def _copy_studies(dest: Path, studies=STUDIES) -> Path:
    """The suite's magnetic studies (all four by default) and its manifest at their own paths under ``dest``,
    unpacked."""
    dest.mkdir(parents=True)
    shutil.copy2(SUITE / ES.MANIFEST, dest / ES.MANIFEST)
    for rel in studies:
        shutil.copytree(SUITE / rel, dest / rel)
    got = ES.hydrate(dest, only=tuple(studies))
    assert not got["errors"], got["errors"]
    return dest


def build(root: Path, tmp: Path) -> Path:
    """``root/materials.db`` by the suite's own folder build (relative paths, as the example database)."""
    db = root / "materials.db"
    argv = ES.build_argv(root, db)
    assert "--relative-paths" in argv
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *argv], cwd=str(tmp), env=_env(tmp),
                       capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return db


def _later(text: str) -> str:
    return text.replace("3Dec2026", "4Dec2026")


def _copy_run(nio: Path, oid: str, folder: str) -> Path:
    """The QE NiO run ``oid`` copied into ``nio/folder`` (its output unpacked, its XML left out: the moments and
    energies are read from the output)."""
    src, dst = nio / oid, nio / folder
    dst.mkdir()
    for f in src.iterdir():
        if f.name.endswith(".xml.xz") or f.name.endswith(".xml"):
            continue
        if f.name.endswith(".pwo.xz"):
            import lzma
            (dst / f.name[:-3]).write_bytes(lzma.decompress(f.read_bytes()))
        else:
            shutil.copy2(f, dst / f.name)
    out = dst / (STEM.format(oid) + ".pwo")
    out.write_text(_later(out.read_text(encoding="utf-8")), encoding="utf-8")
    return dst


def _point(nio: Path, folder: Path, oid: str):
    """A pointer file naming the copied input ordering ``oid`` of the study one folder up."""
    from mace.magnetic import study
    data = json.loads((nio / study.STUDY_FILE).read_text(encoding="utf-8"))
    entry = next(o for o in data["orderings"] if o["id"] == oid)
    study.point(folder, data, entry, inputs=[STEM.format(oid) + ".pwi"], study_file="../" + study.STUDY_FILE)


def _rerecord(folder: Path, oid: str, **options):
    """The run record of a copied run: its input checksum written again; ``options`` set in its record."""
    rec_path = folder / (STEM.format(oid) + ".mace.json")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    pwi = folder / (STEM.format(oid) + ".pwi")
    for i in rec["run"]["inputs"]:
        if i["file"] == pwi.name:
            i["sha256"] = hashlib.sha256(pwi.read_bytes()).hexdigest()
    for k, v in options.items():
        rec["run"]["options"][k]["value"] = v
    rec_path.write_text(json.dumps(rec, sort_keys=True, separators=(",", ":")), encoding="utf-8")


def _last_block(text: str, values):
    """The last ``magn=`` block of a pw.x output with its moments replaced by ``values`` (in order)."""
    lines = text.splitlines(keepends=True)
    idx = [i for i, ln in enumerate(lines) if "magn=" in ln]
    last = idx[-len(values):]
    for i, v in zip(last, values):
        head = lines[i].split("magn=")[0]
        lines[i] = f"{head}magn= {v:7.4f}\n"
    return "".join(lines)


def _doctor(root: Path, lowest_ry_per_fu: float, which: str = "abc"):
    from mace.core.units import RY_TO_EV
    nio = root / QE_NIO
    if "a" in which:
        _doctor_a(nio)
    if "b" in which:
        _doctor_b(nio)
    if "c" in which:
        _doctor_c(nio, lowest_ry_per_fu + 0.003 / RY_TO_EV)


def _doctor_a(nio: Path, energy_ry=None):
    """(a) AFM-1 re-run that ended ferromagnetic; ``energy_ry``: its final energy set to it (per cell)."""
    a = _copy_run(nio, "AFM-1", "AFM-1b")
    out = a / (STEM.format("AFM-1") + ".pwo")
    text = _last_block(out.read_text(encoding="utf-8"), [0.1027, 0.1027, 1.4791, 1.4792])
    text = text.replace("total magnetization       =    -0.00 Bohr mag/cell",
                        "total magnetization       =     3.16 Bohr mag/cell")
    if energy_ry is not None:
        text = _final_energy(text, energy_ry)
    out.write_text(text, encoding="utf-8")
    _point(nio, a, "AFM-1")


def _final_energy(text: str, ry: float) -> str:
    final = [ln for ln in text.splitlines() if ln.startswith("!    total energy")]
    assert len(final) == 1
    return text.replace(final[0], f"!    total energy              = {ry:16.8f} Ry")


def _doctor_b(nio: Path):
    """(b) AFM-2 and FM at ecutwfc 60 Ry."""
    for oid in ("AFM-2", "FM"):
        b = _copy_run(nio, oid, f"{oid}-60")
        pwi = b / (STEM.format(oid) + ".pwi")
        pwi.write_text(pwi.read_text(encoding="utf-8").replace("ecutwfc = 98", "ecutwfc = 60"), encoding="utf-8")
        out = b / (STEM.format(oid) + ".pwo")
        text = out.read_text(encoding="utf-8")
        assert "kinetic-energy cutoff     =      98.0000  Ry" in text
        out.write_text(text.replace("kinetic-energy cutoff     =      98.0000  Ry",
                                    "kinetic-energy cutoff     =      60.0000  Ry"), encoding="utf-8")
        _rerecord(b, oid, **{"qe.ecutwfc": 60.0})
        _point(nio, b, oid)


def _doctor_c(nio: Path, want_ry: float):
    """(c) FM at ``want_ry`` (3 meV per formula unit above the lowest; the FM cell holds one NiO)."""
    c = _copy_run(nio, "FM", "FM-low")
    out = c / (STEM.format("FM") + ".pwo")
    out.write_text(_final_energy(out.read_text(encoding="utf-8"), want_ry), encoding="utf-8")
    _point(nio, c, "FM")


def _ry_per_fu(root: Path, oid: str, fu: int) -> float:
    text = (root / QE_NIO / oid / (STEM.format(oid) + ".pwo")).read_text(encoding="utf-8")
    return float([ln for ln in text.splitlines() if ln.startswith("!    total energy")][0].split("=")[1].split()[0]) / fu


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    """{"real": the studies' database, "doctored": the doctored copy's, "root_*": their folders}."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    tmp = tmp_path_factory.mktemp("magh")
    real = _copy_studies(tmp / "real")
    doc = _copy_studies(tmp / "doctored")
    _doctor(doc, _ry_per_fu(doc, "AFM-2", 2))
    return {"real": build(real, tmp), "doctored": build(doc, tmp), "root_real": real, "root_doctored": doc}


def _orderings(db, mid):
    from mace.properties import rows
    with sqlite3.connect(str(db)) as conn:
        return rows.orderings(conn, mid)


def _group(doc, code, calc_type="SP"):
    return [g for g in doc["groups"] if g["code"] == code and g["calc_type"] == calc_type]


def test_nio_one_sp_group_per_code_sorted_with_nm(dbs):
    """Per code one SP table for NiO: Quantum ESPRESSO's four rows with the nonmagnetic run and its ΔE, CRYSTAL's
    three; by ΔE, the lowest reading "0 (lowest)"; the captions name code, method (and family) and type."""
    from mace.properties import rows
    doc = _orderings(dbs["real"], "NiO")
    qe, = _group(doc, "qe")
    cr, = _group(doc, "crystal")
    assert [r["ordering"] for r in qe["rows"]] == ["AFM-2", "FM", "AFM-1", "NM"]
    assert [r["ordering"] for r in cr["rows"]] == ["AFM-2", "FM", "AFM-1"]
    for g in (qe, cr):
        assert g["rows"][0]["de"] == "0 (lowest)" and g["rows"][0]["lowest"]
        assert [r["de_mev"] for r in g["rows"]] == sorted(r["de_mev"] for r in g["rows"])
        assert g["lines"][1] == rows.ORDERING_LINES[1]
        # the cells' k meshes differ by more than 10 % in density (FM 1x against AFM-1 2x): the first line warns
        assert g["warning"] and g["lines"][0].startswith("Warning: " + rows.ORDERING_LINES[0])
        assert "differ in k-point density by" in g["lines"][0]
    nm = qe["rows"][-1]
    assert nm["label"] == "Nonmagnetic" and nm["set"] == "nonmagnetic" and nm["de_mev"] > 0
    assert qe["caption"] == "Quantum ESPRESSO · PBE · PseudoDojo NC SR PBE v0.4.1 · SP"
    assert cr["caption"] == "CRYSTAL · HSESOL3C · SP"
    afm2 = qe["rows"][0]
    assert afm2["symmetry"] == "R-3m (166) · without moments: Fm-3m (225)" and afm2["cell"] == "2×"
    assert afm2["title"] == "ferromagnetic (111) planes, alternating (type II)"       # the study's description
    assert qe["rows"][1]["symmetry"] == "Fm-3m (225)"
    # what is not stored is said, never passed silently
    assert cr["not_checked"] == ["DFT grid", "smearing"] and "Not checked: DFT grid, smearing" in cr["lines"][-1]
    assert qe["not_checked"] == []


def test_energies_per_formula_unit_equal_a_hand_calculation(dbs):
    """ΔE = E/Z − E(lowest)/Z(lowest) in meV, Z the formula units of each run's own cell (NiO: atoms / 2), from the
    stored energies (the corrected one when stored)."""
    doc = _orderings(dbs["real"], "NiO")
    with sqlite3.connect(str(dbs["real"])) as conn:
        def per_fu(cid):
            got = dict(conn.execute("SELECT property_name, property_value FROM properties WHERE calc_id = ? AND "
                                    "property_name IN ('total_energy_corrected_ev', 'total_energy_ev', "
                                    "'atoms_in_unit_cell')", (cid,)).fetchall())
            e = got.get("total_energy_corrected_ev", got.get("total_energy_ev"))
            return e / (got["atoms_in_unit_cell"] / 2)
        for g in doc["groups"]:
            low = per_fu(g["rows"][0]["calc_id"])
            for r in g["rows"]:
                assert r["de_mev"] == pytest.approx((per_fu(r["calc_id"]) - low) * 1000.0, abs=1e-6)
                assert r["formula_units"] * 2 == conn.execute(
                    "SELECT property_value FROM properties WHERE calc_id = ? AND property_name = 'atoms_in_unit_cell'",
                    (r["calc_id"],)).fetchone()[0]


def test_the_changed_run_counts_as_fm_and_says_so(dbs):
    """(a): the newest AFM-1 run ended ferromagnetic: "Changed: 1 of 2 sites flipped, ended ferromagnetic; same
    state as FM", flagged, listed where its energy puts it."""
    qe, = [g for g in _group(_orderings(dbs["doctored"], "NiO"), "qe") if "60 Ry" not in g["caption"]]
    afm1 = next(r for r in qe["rows"] if r["ordering"] == "AFM-1")
    assert afm1["changed"] and afm1["kept"] is False and afm1["same_as"] == "FM"
    assert afm1["kept_text"] == "Changed: 1 of 2 sites flipped, ended ferromagnetic; same state as FM"
    assert afm1["state"] == "ferromagnetic"
    assert afm1["counts_as"]["kind"] == "duplicate" and afm1["counts_as"]["as"] == "FM"


def test_another_cutoff_is_another_table(dbs):
    """(b): the 60 Ry runs are in a second table headed with its cutoff, never in the first table's ΔE column."""
    qe = _group(_orderings(dbs["doctored"], "NiO"), "qe")
    assert len(qe) == 2
    first, second = sorted(qe, key=lambda g: "60 Ry" in g["caption"])
    assert first["caption"].endswith(" · SP · ecutwfc 98 Ry")
    assert second["caption"].endswith(" · SP · ecutwfc 60 Ry")
    assert sorted(r["ordering"] for r in second["rows"]) == ["AFM-2", "FM"]
    with sqlite3.connect(str(dbs["doctored"])) as conn:
        cut = {cid: v for cid, v in conn.execute(
            "SELECT calc_id, property_value FROM properties WHERE property_name = 'qe_ecutwfc_ry'")}
    assert {cut[r["calc_id"]] for r in first["rows"]} == {98.0}
    assert {cut[r["calc_id"]] for r in second["rows"]} == {60.0}


def test_a_near_degenerate_run_is_marked(dbs):
    """(c): FM 3 meV per formula unit above the lowest: "within 5 meV of the lowest"."""
    from mace.properties import rows
    qe, = [g for g in _group(_orderings(dbs["doctored"], "NiO"), "qe") if "98 Ry" in g["caption"]]
    fm = next(r for r in qe["rows"] if r["ordering"] == "FM")
    assert fm["de_mev"] == pytest.approx(3.0, abs=0.01)
    assert fm["near"] and fm["near_text"] == "within 5 meV of the lowest" and rows.NEAR_MEV == 5.0
    assert [r["ordering"] for r in qe["rows"]][:2] == ["AFM-2", "FM"]
    assert not [r for r in qe["rows"] if r["near"] and r["de_mev"] > rows.NEAR_MEV]


def _with_opt(dbs, tmp_path):
    """A copy of the real database with two OPT follow-ups of the QE AFM-2 and FM runs: each child's input folder
    carries its parent's study link (``study.carry``); its rows are the parent's stored rows, its ordering id what
    ``study.find`` reads for the child."""
    from mace.magnetic import study
    db = tmp_path / "opt.db"
    shutil.copy2(dbs["real"], db)
    nio = dbs["root_real"] / QE_NIO
    ids = {}
    with sqlite3.connect(str(db)) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(calculations)")]
        for oid in ("AFM-2", "FM"):
            child = tmp_path / f"opt-{oid}"
            name = STEM.format(oid).replace("_sp_", "_opt_") + ".pwi"
            assert study.carry(nio / oid / (STEM.format(oid) + ".pwi"), child, inputs=[name]) is not None
            found = study.find(child / name)
            pid = conn.execute("SELECT calc_id FROM calculations WHERE output_file LIKE ?",
                               (f"%/{oid}/{STEM.format(oid)}.pwo",)).fetchone()[0]
            row = dict(zip(cols, conn.execute("SELECT * FROM calculations WHERE calc_id = ?", (pid,)).fetchone()))
            cid = pid + "_opt"
            row.update(calc_id=cid, calc_type="OPT", prerequisite_calc_id=pid, input_file=str(child / name),
                       output_file=str(child / name.replace(".pwi", ".pwo")),
                       completed_at="2026-12-04T10:00:00")
            conn.execute(f"INSERT INTO calculations ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                         [row[c] for c in cols])
            for t in ("properties", "property_blobs"):
                pc = [r[1] for r in conn.execute(f"PRAGMA table_info({t})") if not r[5]]      # not the key
                sel = ", ".join("?" if c == "calc_id" else c for c in pc)
                conn.execute(f"INSERT INTO {t} ({', '.join(pc)}) SELECT {sel} FROM {t} WHERE calc_id = ?", (cid, pid))
            conn.execute("UPDATE properties SET property_value_text = ? WHERE calc_id = ? AND "
                         "property_name = 'magnetic_ordering_id'", (found[1]["id"], cid))
            ids[oid] = cid
    return db, ids


def test_opt_follow_ups_form_their_own_table_under_their_orderings(dbs, tmp_path):
    """Two OPT follow-ups of AFM-2 and FM (linked by ``study.carry``) form an OPT table whose rows read AFM-2 and FM
    (not "typed by hand"); the SP table keeps its own runs."""
    db, ids = _with_opt(dbs, tmp_path)
    doc = _orderings(db, "NiO")
    opt, = _group(doc, "qe", "OPT")
    assert [r["ordering"] for r in opt["rows"]] == ["AFM-2", "FM"]
    assert [r["label"] for r in opt["rows"]] == ["AFM-2", "FM"]
    assert {r["calc_id"] for r in opt["rows"]} == set(ids.values())
    sp, = _group(doc, "qe", "SP")
    assert not set(ids.values()) & {r["calc_id"] for r in sp["rows"]}
    assert opt["caption"].endswith(" · OPT")


def test_one_run_is_no_table_and_none_is_an_empty_answer(dbs, tmp_path):
    """A material with one spin-polarized run has no table; a material with none, an empty answer."""
    db = tmp_path / "one.db"
    shutil.copy2(dbs["real"], db)
    with sqlite3.connect(str(db)) as conn:
        keep = conn.execute("SELECT calc_id FROM calculations WHERE material_id = 'NiO' ORDER BY calc_id").fetchone()[0]
        conn.execute("DELETE FROM calculations WHERE material_id = 'NiO' AND calc_id != ?", (keep,))
        conn.execute("DELETE FROM properties WHERE material_id = 'NiO' AND calc_id != ?", (keep,))
        mcols = [r[1] for r in conn.execute("PRAGMA table_info(materials)")]
        m = dict(zip(mcols, conn.execute("SELECT * FROM materials WHERE material_id = 'CrI3'").fetchone()))
        m.update(material_id="Si", formula="Si")
        conn.execute(f"INSERT INTO materials ({', '.join(mcols)}) VALUES ({', '.join('?' * len(mcols))})",
                     [m[c] for c in mcols])
    one = _orderings(db, "NiO")
    assert one["groups"] == [] and one["material_id"] == "NiO"
    assert _orderings(db, "Si") == {"material_id": "Si", "near_mev": 5.0, "groups": [], "ended": []}


def test_cri3_rows_per_code_with_the_orderings_symmetry(dbs):
    """CrI3: Quantum ESPRESSO's two rows, FM lowest, AFM-1 "6 of 12 operations" (the ordering's symmetry, as the
    list printed it); a CRYSTAL table only when two of its runs finished (the manifest's real cells)."""
    doc = _orderings(dbs["real"], "CrI3")
    qe, = _group(doc, "qe")
    assert [(r["ordering"], r["symmetry"]) for r in qe["rows"]] == [("FM", "12 of 12 operations"),
                                                                    ("AFM-1", "6 of 12 operations")]
    assert not qe["warning"] and qe["rows"][1]["de_mev"] > 0
    real = {s["code"]: sum(1 for c in s["block"]["orderings"].values() if c["status"] == ES.REAL)
            for s in ES.magnetic_studies(ES.load_manifest(SUITE)) if s["entry"] == "CrI3"}
    cr = _group(doc, "crystal")
    assert len(cr) == (1 if real["crystal"] >= 2 else 0)
    if cr:
        assert [r["symmetry"] for r in cr[0]["rows"]].count("6 of 12 operations") == 1


@pytest.mark.xfail(reason="E - E(FM) is shown at six decimals until the key's definition gives two", strict=False)
def test_e_minus_e_fm_reads_two_decimals_in_mev(dbs):
    """The stored E − E(FM) as every surface shows it (``rows.row``, the key's precision): two decimals."""
    qe, = _group(_orderings(dbs["real"], "NiO"), "qe")
    by = {r["ordering"]: r for r in qe["rows"]}
    assert by["AFM-2"]["e_vs_fm"] == f"{by['AFM-2']['e_vs_fm_mev']:.2f}" == "-265.26"
