"""A SPOLBP chain's λ = 0 POLARI run is a run of the reference structure (FIX-P456c: R456-B-9).

``<base>_spolbp_ref.d3`` runs NEWK + POLARI on the reference structure's wavefunction (opt2d3 copies the reference's
``.f9``), but the folder build filed it under the polar structure's material (the id from its name), with no parent,
and its values (the λ = 0 SCF's Fermi energy) joined that material's rows. Now its material is the reference's and its
parent the reference's SP; the λ = 1 runs (``_pol``, the SPOLBP run) are unchanged. The example suite's five chains
(3D KNbO3 and diamond, 2D hBN, 1D polyacetylene, 0D EC), built through mace_cli; the expected reference is the SP
output each chain's folder names for λ = 0."""
import lzma
import os
import sqlite3
import subprocess
import sys

import pytest

from helpers import REPO_ROOT, mace_env

SUITE = REPO_ROOT / "examples" / "suite"
# chain folder: (the structure's SP output, the reference's SP output, the chain's base name)
CHAINS = {"2-dense-3d/KNbO3": ("KNbO3_l1_sp.out", "KNbO3_l0_sp.out", "KNbO3_l1"),
          "2-dense-3d/diamond": ("diamond_disp_sp.out", "diamond_ref_sp.out", "diamond_disp"),
          "3-slab-2d/hBN": ("hBN_disp_sp.out", "hBN_ref_sp.out", "hBN_disp"),
          "4-polymer-1d/polyacetylene": ("polyacetylene_disp_sp.out", "polyacetylene_ref_sp.out", "polyacetylene_disp"),
          "5-molecule-0d/EC": ("EC_disp_sp.out", "EC_ref_sp.out", "EC_disp")}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p456c_spolbp")
    root = tmp / "chains"
    for rel in CHAINS:
        dest = root / rel.split("/")[1]
        dest.mkdir(parents=True)
        for f in (SUITE / rel / "SPOLBP").iterdir():
            (dest / (f.stem if f.suffix == ".xz" else f.name)).write_bytes(
                lzma.decompress(f.read_bytes()) if f.suffix == ".xz" else f.read_bytes())
    env = mace_env(tmp, USER="tester", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        str(root), "--db-path", str(root / "materials.db"), "--register"], cwd=str(root), env=env,
                       capture_output=True, text=True, timeout=1800, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    with sqlite3.connect(root / "materials.db") as c:
        c.row_factory = sqlite3.Row
        rows = {os.path.basename(x["output_file"]): dict(x) for x in c.execute("SELECT * FROM calculations")}
        props = [tuple(x) for x in c.execute("SELECT p.material_id, k.output_file FROM properties p "
                                             "JOIN calculations k USING (calc_id)")]
    return rows, props


@pytest.mark.parametrize("chain", list(CHAINS))
def test_the_reference_run_is_the_references(built, chain):
    rows, props = built
    sp, ref_sp, base = CHAINS[chain]
    ref = rows[f"{base}_spolbp_ref.out"]
    assert ref["material_id"] == rows[ref_sp]["material_id"] != rows[sp]["material_id"], ref
    assert ref["prerequisite_calc_id"] == rows[ref_sp]["calc_id"], ref
    for part in ("_spolbp_pol.out", "_spolbp.out"):          # the λ = 1 runs: the structure's, as before
        assert rows[base + part]["material_id"] == rows[sp]["material_id"]
    # no value of the λ = 0 run is a row of the λ = 1 material
    assert not [m for m, out in props if out.endswith(f"{base}_spolbp_ref.out") and m == rows[sp]["material_id"]]


# ------------------------------------------------------------------ the workflow route (engine._submit_spolbp_parts)
def _engine_chain(tmp_path, record_reference=True):
    """A database with the KNbO3 chain's two SPs registered by the folder build (the suite's outputs), and the
    engine's SPOLBP step submitting the two POLARI decks of the suite's chain (the submission stubbed: one row per
    deck, as _create_and_submit_d3_calculation records it)."""
    from mace.database.materials import MaterialDatabase
    from mace.workflow.engine import WorkflowEngine
    src = SUITE / "2-dense-3d" / "KNbO3" / "SPOLBP"
    sp = tmp_path / "sp"
    sp.mkdir()
    for lam in ("l0", "l1") if record_reference else ("l1",):
        (sp / f"KNbO3_{lam}_sp.out").write_bytes(lzma.decompress((src / f"KNbO3_{lam}_sp.out.xz").read_bytes()))
        (sp / f"KNbO3_{lam}_sp.d12").write_bytes((src / f"KNbO3_{lam}_sp.d12").read_bytes())
    env = mace_env(tmp_path, USER="tester", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        str(sp), "--db-path", str(tmp_path / "materials.db"), "--register"], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    db = MaterialDatabase(str(tmp_path / "materials.db"))
    with db._get_connection() as conn:
        sps = {Path(o).name: c for c, o in conn.execute("SELECT calc_id, output_file FROM calculations")}
    decks = tmp_path / "decks"
    decks.mkdir()
    for part in ("", "_ref", "_pol"):
        (decks / f"KNbO3_l1_spolbp{part}.d3").write_bytes((src / f"KNbO3_l1_spolbp{part}.d3").read_bytes())
        (decks / f"KNbO3_l1_spolbp{part}.f9").write_text("wavefunction")
    eng = WorkflowEngine.__new__(WorkflowEngine)
    eng.db = db
    eng._restart = lambda *a: True

    def submit(material_id, calc_type, deck, work_dir, parent):
        return db.create_calculation(material_id=material_id, calc_type=calc_type, input_file=str(deck),
                                     work_dir=str(work_dir), prerequisite_calc_id=parent)
    eng._create_and_submit_d3_calculation = submit
    step = tmp_path / "step"
    l1 = sps["KNbO3_l1_sp.out"]
    first = eng._submit_spolbp_parts(db.get_calculation(l1)["material_id"], "SPOLBP", decks / "KNbO3_l1_spolbp.d3",
                                     step / "KNbO3_l1_spolbp.d3", step, l1, reference=sp / "KNbO3_l0_sp.out")
    return eng, db, sps, first, step


Path = __import__("pathlib").Path


def test_the_workflow_route_files_the_reference_run_as_the_folder_build_does(built, tmp_path):
    rows, _ = built
    eng, db, sps, first, step = _engine_chain(tmp_path)
    ref = db.get_calculation(first)
    assert Path(ref["input_file"]).name == "KNbO3_l1_spolbp_ref.d3"
    wf = (ref["material_id"], db.get_calculation(ref["prerequisite_calc_id"])["material_id"],
          Path(db.get_calculation(ref["prerequisite_calc_id"])["output_file"]).name)
    b = rows["KNbO3_l1_spolbp_ref.out"]
    by_id = {r["calc_id"]: r for r in rows.values()}
    build = (b["material_id"], by_id[b["prerequisite_calc_id"]]["material_id"],
             os.path.basename(by_id[b["prerequisite_calc_id"]]["output_file"]))
    assert wf == build == ("KNbO3_l0", "KNbO3_l0", "KNbO3_l0_sp.out"), (wf, build)


@pytest.mark.parametrize("last", ["pol", "ref"])
def test_the_spolbp_deck_is_the_structures_whichever_part_ends_last(tmp_path, last):
    import json
    eng, db, sps, first, step = _engine_chain(tmp_path)
    with db._get_connection() as conn:
        parts = {json.loads(s)["spolbp_part"]: c for c, s in conn.execute(
            "SELECT calc_id, settings_json FROM calculations WHERE settings_json LIKE '%spolbp_part%'")}
    for p in ("ref", "pol"):
        (step / f"KNbO3_l1_spolbp_{p}.f27").write_text(p)
    other = "ref" if last == "pol" else "pol"
    db.update_calculation_status(parts[other], "completed")
    row = db.get_calculation(parts[other])
    assert eng._spolbp_after_part(row, json.loads(row["settings_json"])) == []          # waits for the other
    db.update_calculation_status(parts[last], "completed")
    row = db.get_calculation(parts[last])
    (main,) = eng._spolbp_after_part(row, json.loads(row["settings_json"]))
    m = db.get_calculation(main)
    l1 = db.get_calculation(sps["KNbO3_l1_sp.out"])
    assert (m["material_id"], m["prerequisite_calc_id"], Path(m["input_file"]).name) == \
        (l1["material_id"], l1["calc_id"], "KNbO3_l1_spolbp.d3")


def test_a_chain_whose_reference_is_not_recorded_completes_as_before(tmp_path):
    import json
    eng, db, sps, first, step = _engine_chain(tmp_path, record_reference=False)
    l1 = db.get_calculation(sps["KNbO3_l1_sp.out"])
    ref = db.get_calculation(first)
    assert (ref["material_id"], ref["prerequisite_calc_id"]) == (l1["material_id"], l1["calc_id"])
    with db._get_connection() as conn:
        parts = [c for (c,) in conn.execute("SELECT calc_id FROM calculations WHERE settings_json LIKE '%spolbp_part%'")]
    for p in ("ref", "pol"):
        (step / f"KNbO3_l1_spolbp_{p}.f27").write_text(p)
    for c in parts:
        db.update_calculation_status(c, "completed")
    row = db.get_calculation(parts[-1])
    (main,) = eng._spolbp_after_part(row, json.loads(row["settings_json"]))
    assert db.get_calculation(main)["material_id"] == l1["material_id"]
