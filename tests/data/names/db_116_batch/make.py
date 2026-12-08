"""Write materials.db beside this file with MACE 1.1.6 (README.md says what it holds). Never part of a test run:

    python tests/data/names/db_116_batch/make.py --mace-116 <a v1.1.6 tree> --work <a new folder>

A Batch Setup of MACE 1.1.6 over slab/NiO.cif, bulk/NiO.cif, pbe/NiO.cif, pbe/MgO.cif, hse/NiO.cif and hse/MgO.cif:
each CIF converted by 1.1.6's ``mace convert --batch`` with the options of a 1.1.6 batch
(``tests/data/names/batch_old/options/g1_options.json``) and its deck moved into one decks folder under the prefix
1.1.6's Batch Setup gives a file whose name repeats (``mace.gui.batch.same_name_prefixes``: ``slab_NiO_...``);
each deck submitted with 1.1.6's ``mace submit --track`` against the fake SLURM of ``tests/fake_slurm.py``; then a
real CRYSTAL output of NiO or MgO from this repository copied beside each deck under the deck's name, and 1.1.6's
``mace analyze --extract-properties DIR --register`` run on the decks folder (the runs settled and their values
stored).
"""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
NIO_CIF = """data_NiO
_symmetry_space_group_name_H-M   'F m -3 m'
_symmetry_Int_Tables_number      225
_cell_length_a   4.1771
_cell_length_b   4.1771
_cell_length_c   4.1771
_cell_angle_alpha   90
_cell_angle_beta    90
_cell_angle_gamma   90
loop_
_symmetry_equiv_pos_as_xyz
  'x, y, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ni1 Ni 0.0 0.0 0.0
O1 O 0.5 0.5 0.5
"""
INPUTS = ("slab/NiO.cif", "bulk/NiO.cif", "pbe/NiO.cif", "pbe/MgO.cif", "hse/NiO.cif", "hse/MgO.cif")
OUTPUTS = {"NiO": REPO / "tests" / "data" / "handoff_structures" / "nio_afm_scf_start.out",
           "MgO": REPO / "tests" / "data" / "handoff_structures" / "mgo_doping.out"}
OPTIONS = REPO / "tests" / "data" / "names" / "batch_old" / "options" / "g1_options.json"


def run(argv, cwd, env, what):
    r = subprocess.run(argv, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       timeout=600)
    print(f"== {what}: exit {r.returncode}\n{r.stdout[-2500:]}\n{r.stderr[-2500:]}")
    if r.returncode != 0:
        raise SystemExit(f"{what} failed")
    return r


def main(mace116, work):
    mace116, work = Path(mace116).resolve(), Path(work).resolve()
    if work.exists() and any(work.iterdir()):
        raise SystemExit("--work must be a new or empty folder: %s" % work)
    proj = work / "proj"
    for rel in INPUTS:
        p = proj / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(NIO_CIF if p.stem == "NiO" else (REPO / "examples" / "gui" / "structures" / "MgO.cif").read_text())
    sys.path.insert(0, str(REPO / "tests"))
    from fake_slurm import FakeSlurm
    env = dict(FakeSlurm(work / "slurm").env)
    env.update(PYTHONPATH=str(mace116), PYTHONNOUSERSITE="1", MPLBACKEND="Agg", HOME=str(work / "home"))
    (work / "home").mkdir()
    cli = [sys.executable, str(mace116 / "mace_cli")]
    prefixes = json.loads(run([sys.executable, "-c",
                               "import json, sys\nfrom pathlib import Path\nfrom mace.gui.batch import same_name_prefixes\n"
                               "f = Path(sys.argv[1])\nprint(json.dumps(same_name_prefixes(f, f, "
                               "[{'rel': r} for r in sys.argv[2:]])))", str(proj), *INPUTS],
                              proj, env, "1.1.6 same_name_prefixes").stdout.strip().splitlines()[-1])
    decks = proj / "batch" / "decks"
    decks.mkdir(parents=True)
    for k, rel in enumerate(INPUTS, 1):
        stage = work / "stage" / f"g{k}"
        (stage / "cif").mkdir(parents=True)
        (stage / "out").mkdir()
        shutil.copyfile(proj / rel, stage / "cif" / Path(rel).name)
        run(cli + ["convert", "--batch", "--options_file", str(OPTIONS), "--cif_dir", str(stage / "cif"),
                   "--output_dir", str(stage / "out")], proj, env, f"1.1.6 convert {rel}")
        for made in sorted((stage / "out").iterdir()):
            os.replace(made, decks / (prefixes[rel] + made.name))
    shutil.rmtree(work / "stage")
    for deck in sorted(decks.glob("*.d12")):
        run(cli + ["submit", "--track", str(deck.relative_to(proj))], proj, env, f"1.1.6 submit --track {deck.name}")
    dbp = proj / "materials.db"
    with sqlite3.connect(str(dbp)) as conn:
        rows = conn.execute("SELECT calc_id, material_id, input_file, work_dir, output_file FROM calculations").fetchall()
    for calc_id, material, inp, folder, out in rows:
        print("recorded:", calc_id, material, inp, folder, out)
        stem = Path(inp).stem
        target = Path(out) if out else Path(folder or Path(inp).parent) / (stem + ".out")
        if not target.is_absolute():
            target = proj / target
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(OUTPUTS["MgO" if "_MgO_" in "_" + stem + "_" else "NiO"], target)
    run(cli + ["analyze", "--extract-properties", str(decks.relative_to(proj)), "--register"], proj, env,
        "1.1.6 analyze --extract-properties --register")
    conn = sqlite3.connect(str(dbp))
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for table in ("materials", "calculations", "properties"):
        for r in conn.execute(f"SELECT * FROM {table}"):
            print(table, r[:6])
    conn.close()
    shutil.copyfile(dbp, HERE / "materials.db")
    print("fixture:", HERE / "materials.db", (HERE / "materials.db").stat().st_size, "bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mace-116", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    main(a.mace_116, a.work)
