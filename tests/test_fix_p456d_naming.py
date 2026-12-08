"""One calc-type word table for run names (FIX-P456d F456-43, R456-B-16; CRT-FIX-P456-bcde B2): the grammar's calc
token (``core.naming.CALC_RE``), the 1.1.6 name parser's stop words (``create_material_id_from_file``), the builder's
stop words (``builder.naming.TECH_SEGMENTS``), the file manager's material id and ``merge-materials``' run words all
come from ``mace.core.naming.CALC_WORDS``.

Independent sources (V2): the critic's measured ids at the tip (``diamond_dft_crys_coop_B3LYP-D3BJ_POB-TZVP-REV2`` gave
``diamond_dft_crys``, the same name with ``sp`` gives ``diamond``; ``x_phonopy.out`` gave ``x_phonopy``); the
materials and calculations v1.1.6 wrote for the suite's diamond SP, COOP, XFAC and SPOLBP folders (REVIEW-P456-B
R456-B-16, ``cl3/``; run again for this test with ``git archive v1.1.6``: the ids and types below), and the
suite's own outputs, built through ``mace_cli``.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
GRAMMAR_COOP = "diamond_dft_crys_coop_B3LYP-D3BJ_POB-TZVP-REV2"

#: v1.1.6's materials.db of cl3 (the suite's 2-dense-3d/diamond SP, COOP, XFAC and SPOLBP folders): material ->
#: (formula, space group, [(calc type, output file)])
V116 = {
    "diamond": ("C", 227, [("SP", "SP/diamond_sp.out")]),
    "diamond_coop": ("Unknown", 1, [("PROPERTIES", "COOP/diamond_coop.out")]),
    "diamond_disp": ("C", 1, [("SP", "SPOLBP/diamond_disp_sp.out")]),
    "diamond_disp_spolbp": ("Unknown", 1, [("PROPERTIES", "SPOLBP/diamond_disp_spolbp.out")]),
    "diamond_disp_spolbp_pol": ("Unknown", 1, [("PROPERTIES", "SPOLBP/diamond_disp_spolbp_pol.out")]),
    "diamond_disp_spolbp_ref": ("Unknown", 1, [("PROPERTIES", "SPOLBP/diamond_disp_spolbp_ref.out")]),
    "diamond_ref": ("C", 1, [("SP", "SPOLBP/diamond_ref_sp.out")]),
    "diamond_xfac": ("Unknown", 1, [("PROPERTIES", "XFAC/diamond_xfac.out")]),
}


def _env(tmp_path):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(HOME=str(tmp_path), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    return e


def cli(tmp_path, *args):
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", *map(str, args)], capture_output=True, text=True,
                       env=_env(tmp_path), cwd=str(tmp_path), timeout=900)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def test_the_four_lists_read_one_table():
    from mace.builder import naming as B
    from mace.core import naming as N
    from mace.database.materials import create_material_id_from_file
    from mace.utils.file_manager import CrystalFileManager
    words = N.CALC_WORDS
    assert {"coop", "xfac", "spolbp", "phonopy", "tau", "chgpot", "cphf", "eos", "qha", "elastic"} <= set(words)
    fm = CrystalFileManager.__new__(CrystalFileManager)
    for w in words:
        for tok in (w, w + "2"):
            assert N.CALC_RE.fullmatch(tok), tok
            assert create_material_id_from_file(f"x_{tok}.out") == "x", tok
            assert not B.token_passes(f"abc-{tok}"), tok
            assert fm._infer_material_id_from_filename(Path(f"x_{tok}_B3LYP.out")) == "x", tok
        assert w in B.TECH_SEGMENTS


def test_the_critics_names():
    from mace.core.naming import parse_name
    from mace.database.materials import create_material_id_from_file
    assert parse_name(GRAMMAR_COOP).material == "diamond"
    assert create_material_id_from_file(GRAMMAR_COOP + ".out") == "diamond"
    assert create_material_id_from_file(GRAMMAR_COOP.replace("_coop_", "_sp_") + ".out") == "diamond"
    assert create_material_id_from_file("x_phonopy.out") == "x"


def test_a_folder_build_files_a_grammar_coop_run_under_its_material(tmp_path):
    """The suite's diamond SP and COOP runs, the COOP run named in the grammar: one material, ``diamond``."""
    f = tmp_path / "f"
    shutil.copytree(SUITE / "2-dense-3d" / "diamond" / "SP", f / "SP")
    shutil.copytree(SUITE / "2-dense-3d" / "diamond" / "COOP", f / "COOP")
    _unxz(f)
    for p in (f / "COOP").iterdir():
        p.rename(p.with_name(p.name.replace("diamond_coop", GRAMMAR_COOP)))
    cli(tmp_path, "analyze", "--extract-properties", "f", "--db-path", "f/materials.db", "--register")
    with sqlite3.connect(str(f / "materials.db")) as conn:
        got = sorted(conn.execute("SELECT material_id, calc_type FROM calculations"))
    assert got == [("diamond", "COOP"), ("diamond", "SP")], got


def _unxz(folder):
    import lzma
    for p in list(Path(folder).rglob("*.xz")):
        p.with_suffix("").write_bytes(lzma.decompress(p.read_bytes()))
        p.unlink()


def _v116_db(tmp_path):
    """V116 written with MaterialDatabase (no file read), then re-extracted in place by this MACE (the update):
    the runs keep their 1.1.6 ids and take their 1.1.7 types."""
    from mace.database.materials import MaterialDatabase
    f = tmp_path / "f"
    for d in ("SP", "COOP", "XFAC", "SPOLBP"):
        shutil.copytree(SUITE / "2-dense-3d" / "diamond" / d, f / d)
    _unxz(f)
    db = MaterialDatabase(str(f / "materials.db"), ase_db_path=str(f / "structures.db"))
    for mid, (formula, sg, calcs) in V116.items():
        db.create_material(mid, formula, space_group=sg, dimensionality="CRYSTAL")
        for ct, out in calcs:
            cid = db.create_calculation(mid, ct, work_dir=str((f / out).parent))
            db.update_calculation_status(cid, "completed", output_file=str(f / out))
    cli(tmp_path, "analyze", "--extract-properties", "f", "--db-path", "f/materials.db")
    return f / "materials.db"


def test_merge_materials_joins_a_116_database_s_coop_xfac_and_spolbp_runs(tmp_path):
    db = _v116_db(tmp_path)
    with sqlite3.connect(str(db)) as conn:
        assert {r[0] for r in conn.execute("SELECT material_id FROM materials")} == set(V116)
    want = {"diamond_coop": "diamond", "diamond_xfac": "diamond", "diamond_disp_spolbp": "diamond_disp",
            "diamond_disp_spolbp_pol": "diamond_disp", "diamond_disp_spolbp_ref": "diamond_ref"}
    doc = json.loads(cli(tmp_path, "database", "--action", "merge-materials", "--dry-run", "--json", "--db-path",
                         str(db)).stdout)
    # the chain's reference run is filed under its reference structure, diamond_ref (the folder build's
    # spolbp_reference_material, FIX-P456c R456-B-9; RF456-R1-3, class A2-MERGE-REF): nothing is left skipped
    assert {m["from"]: m["to"] for m in doc["merges"]} == want, doc
    assert doc["skipped"] == [], doc
    p = cli(tmp_path, "database", "--action", "merge-materials", "--db-path", str(db))
    assert "5 materials merged" in p.stdout, p.stdout
    assert "  diamond_disp_spolbp_ref -> diamond_ref  (" in p.stdout, p.stdout
    assert "not merged" not in p.stdout + p.stderr, p.stdout + p.stderr
    with sqlite3.connect(str(db)) as conn:
        got = dict(conn.execute("SELECT output_file, material_id FROM calculations"))
    assert {Path(k).name: v for k, v in got.items()} == {
        "diamond_sp.out": "diamond", "diamond_coop.out": "diamond", "diamond_xfac.out": "diamond",
        "diamond_disp_sp.out": "diamond_disp", "diamond_disp_spolbp.out": "diamond_disp",
        "diamond_disp_spolbp_pol.out": "diamond_disp", "diamond_disp_spolbp_ref.out": "diamond_ref",
        "diamond_ref_sp.out": "diamond_ref"}, got
    again = json.loads(cli(tmp_path, "database", "--action", "merge-materials", "--dry-run", "--json", "--db-path",
                           str(db)).stdout)
    assert again["merges"] == [] and again["skipped"] == [], again


def test_a_name_ending_in_ref_or_pol_for_another_reason_is_not_merged(tmp_path):
    """Guard (class D2-MERGE-WORDS): the SPOLBP chain's tail "pol" joins only a chain's runs. Two unrelated
    materials named ``x_pol`` and ``x_ref`` (their own SP runs) beside a material ``x``, a material ``y_pol`` with no
    chain, and ``xpol``/``xref`` stay as they are; ``z_disp_spolbp_pol`` (a chain's run) joins ``z_disp``."""
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(tmp_path / "materials.db"), ase_db_path=str(tmp_path / "structures.db"))
    runs = {"x": "x_sp.out", "x_pol": "x_pol_sp.out", "x_ref": "x_ref_opt.out", "y_pol": "y_pol.out",
            "xpol": "xpol_sp.out", "xref": "xref_sp.out", "z_disp": "z_disp_sp.out",
            "z_disp_spolbp_pol": "z_disp_spolbp_pol.out"}
    for mid, out in runs.items():
        db.create_material(mid, "C", space_group=227 if mid.startswith("x") else 1, dimensionality="CRYSTAL")
        cid = db.create_calculation(mid, "SP", work_dir=str(tmp_path))
        db.update_calculation_status(cid, "completed", output_file=str(tmp_path / out))
    doc = json.loads(cli(tmp_path, "database", "--action", "merge-materials", "--dry-run", "--json", "--db-path",
                         str(tmp_path / "materials.db")).stdout)
    assert {m["from"]: m["to"] for m in doc["merges"]} == {"z_disp_spolbp_pol": "z_disp"}, doc
    p = cli(tmp_path, "database", "--action", "merge-materials", "--dry-run", "--db-path",
            str(tmp_path / "materials.db"))
    assert "z_disp_spolbp_pol -> z_disp" in p.stdout and "nothing was written" in p.stdout, p.stdout
