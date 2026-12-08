"""A reference energy never combines the total energies of two codes (FIX-P456d F456-157; PX-DOC R1; D-1.3 "never
compared"): ``reference.check`` refuses a CRYSTAL and a Quantum ESPRESSO part with one sentence, ``candidates(code=)``
offers one code's runs, and every route reads it from that one function (the CLI's ``--reference``, the GUI's Add
Reference… picker).

Independent sources (V2): PX-DOC's reproduction (``briefs/P5A/PX-DOC.handoff.md:17``: two parts that gave two warnings
and no refusal); the example suite's database built through ``mace_cli`` (``test_bld_screen.suite_db``), whose
``calculations.code`` says which runs are CRYSTAL's and which Quantum ESPRESSO's; the QE output's own banner
("Program PWSCF") read by ``mace.codes.for_output``.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"
QE_SP = "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo"
SENTENCE = "(total energies of two codes are not comparable)"


def test_px_doc_s_reproduction_is_refused():
    from mace.properties.reference import Part, check
    a = Part("cry.out", {"total_energy_au": -76.3, "dft_functional": "PBE", "basis_set": "POB-TZVP-REV2",
                         "crystal_version": "CRYSTAL23 v1.0.1", "spin_polarized": 0}, code="crystal")
    b = Part("qe.pwo", {"total_energy_au": -17.7, "dft_functional": "PBE", "spin_polarized": 0}, code="qe")
    refuse, _warn = check(a, b)
    assert refuse == [f"the code differs: cry.out CRYSTAL, qe.pwo QE {SENTENCE}"], refuse
    assert check(b, a)[0] == [f"the code differs: qe.pwo QE, cry.out CRYSTAL {SENTENCE}"]


def test_a_part_knows_its_code_from_its_file_and_its_row(suite_db):  # noqa: F811
    from mace.properties import reference as R
    from mace.properties.registry import RunRef
    pwo = next(Path(suite_db).parent.rglob(QE_SP))
    assert R.Part(pwo.name, {"total_energy_au": -11.0}, output_file=pwo).code == "qe"
    with sqlite3.connect(str(suite_db)) as conn:
        qe = conn.execute("SELECT calc_id FROM calculations WHERE code = 'qe' ORDER BY calc_id LIMIT 1").fetchone()[0]
        cry = conn.execute("SELECT calc_id FROM calculations WHERE code = 'crystal' ORDER BY calc_id "
                           "LIMIT 1").fetchone()[0]
        assert R.Part.of_ref(RunRef(calc_id=qe), "reactants", conn).code == "qe"
        assert R.Part.of_ref(RunRef(calc_id=cry), "reactants", conn).code == "crystal"


def test_candidates_of_one_code(suite_db):  # noqa: F811
    from mace.properties import reference as R
    with sqlite3.connect(str(suite_db)) as conn:
        by_code = dict(conn.execute("SELECT calc_id, code FROM calculations"))
        every = R.candidates(conn)
        assert {by_code[p.calc_id] for p in every} == {"crystal", "qe"}, {p.calc_id for p in every}
        for code in ("crystal", "qe"):
            got = R.candidates(conn, code=code)
            assert got and [p.calc_id for p in got] == [p.calc_id for p in every if by_code[p.calc_id] == code]
            assert {p.code for p in got} == {code}


def test_the_cli_reference_refuses_a_run_of_another_code(suite_db, tmp_path):  # noqa: F811
    """``mace analyze --extract-properties --output-file 4LG_AA_opt.out --reference reactants=<QE run of diamond>``:
    the reaction energy is skipped with the code's sentence (4LG_AA is CRYSTAL's, the reactant QE's)."""
    db = tmp_path / "materials.db"
    shutil.copyfile(suite_db, db)             # the runs' paths stay the suite's: the output is the one recorded
    root = Path(suite_db).parent
    with sqlite3.connect(str(db)) as conn:
        cid, out = conn.execute("SELECT calc_id, output_file FROM calculations WHERE material_id = '4LG_AA' AND "
                                "calc_type = 'OPT'").fetchone()
        qe = conn.execute("SELECT calc_id FROM calculations WHERE material_id = 'diamond' AND code = 'qe' AND "
                          "calc_type = 'SP'").fetchone()[0]
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(HOME=str(tmp_path), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", "analyze", "--extract-properties", "--output-file",
                        str(out), "--db-path", str(db), "--reference", f"reactants={qe}"], capture_output=True,
                       text=True, env=e, cwd=str(root), timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    with sqlite3.connect(str(db)) as conn:
        prov = json.loads(conn.execute("SELECT property_value_text FROM properties WHERE calc_id = ? AND "
                                       "property_name = 'extraction_provenance'", (cid,)).fetchone()[0])
    entry = prov["derived"]["reaction_energy"]
    assert entry["status"] == "skipped" and "the code differs" in entry["reason"] and SENTENCE in entry["reason"], \
        entry


def test_the_gui_picker_marks_another_code_s_runs_refused(suite_db, tmp_path):  # noqa: F811
    """The Add Reference… picker's data (``properties_routes.references_view``) for diamond's CRYSTAL OPT: every
    Quantum ESPRESSO run is refused with the code's sentence, no CRYSTAL run is refused for its code."""
    from mace.gui import properties_routes as PR
    from test_props_reference_real import St
    root = Path(suite_db).parent
    with sqlite3.connect(str(suite_db)) as conn:
        by_code = dict(conn.execute("SELECT calc_id, code FROM calculations"))
        out = conn.execute("SELECT output_file FROM calculations WHERE material_id = 'diamond' AND code = 'crystal' "
                           "AND calc_type = 'OPT'").fetchone()[0]
    v = PR.references_view(St(root), Path(out), hint=str(suite_db))
    assert v["state"] == "db", v
    cands = v["candidates"]
    qe = [c for c in cands if by_code.get(c["calc_id"]) == "qe"]
    assert qe and all(c["check"] == "refuse" and any("the code differs" in r for r in c["reasons"]) for c in qe), qe
    assert not [c for c in cands if by_code.get(c["calc_id"]) == "crystal"
                and any("the code differs" in r for r in c["reasons"])]
