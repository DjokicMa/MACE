"""Stored arrays with no view, and an XFAC run's pattern from its stored factors (FIX-P456c: DBV-SPEC §12.1 WO-7;
R456-B-8 with R456-F-4's XFAC half).

With the output folder moved away, the Calculation page of an OPT run named the classes "Optimization history",
"SCF convergence" and "Final structure" under "Also stored" and could show none. Now ``db/x/calc`` lists the five
arrays (``geometry_cell``, ``geometry_cart``, ``geometry_numbers``, ``opt_history``, ``scf_history``) with their shapes
for the Results tab, ``db/x/plot?kind=array`` returns each, and ``name=structure`` the final structure; an XFAC
run's class has its label and ``db/x/plot?kind=xfac`` gives the powder pattern of the stored factors with the output
gone, the reflections `mace analyze pxrd <out> --factors computed` lists with it present. The example suite's
diamond OPT and XFAC runs, built through mace_cli; the final cell is checked against the output's own last
"LATTICE PARAMETERS" lines (V2)."""
import io
import json
import lzma
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT, mace_env

DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
FIVE = ["geometry_cart", "geometry_cell", "geometry_numbers", "opt_history", "scf_history"]


class _St:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel):
        return (self.root / rel).resolve()

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


def _cli(tmp_path, *args, cwd):
    env = mace_env(tmp_path, USER="tester", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *map(str, args)], cwd=str(cwd),
                       env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p456c_arrays")
    root = tmp / "root"
    for d in ("OPT", "XFAC"):
        (root / d).mkdir(parents=True)
        for f in (DIAMOND / d).iterdir():
            dest = root / d / (f.stem if f.suffix == ".xz" else f.name)
            dest.write_bytes(lzma.decompress(f.read_bytes()) if f.suffix == ".xz" else f.read_bytes())
    _cli(tmp, "analyze", "--extract-properties", root, "--db-path", root / "materials.db", "--register", cwd=root)
    try:
        import ase  # noqa: F401  (the powder pattern names its formula from ASE's element table)
        pxrd = _cli(tmp, "analyze", "pxrd", root / "XFAC" / "diamond_xfac.out", "--factors", "computed", cwd=root)
    except ImportError:
        pxrd = None
    text = (root / "OPT" / "diamond_opt.out").read_text()
    gone = tmp / "gone"
    for d in ("OPT", "XFAC"):
        shutil.move(str(root / d), str(gone / d))          # the output folders moved away
    with sqlite3.connect(root / "materials.db") as c:
        ids = dict(c.execute("SELECT calc_type, calc_id FROM calculations"))
    return {"root": root, "ids": ids, "out_text": text, "pxrd": pxrd}


def test_the_opt_run_lists_its_five_arrays_with_their_shapes(built):
    pytest.importorskip("ase", reason="the final geometry the extraction stores is read with ASE")
    from mace.gui import db_routes
    doc = db_routes.calc_doc(_St(built["root"]), built["root"] / "materials.db", built["ids"]["OPT"])
    assert doc["output_rel"] is None
    got = {a["name"]: a["shape"] for a in doc["stored_arrays"]}
    assert sorted(got) == FIVE, got
    assert got["geometry_cell"] == [3, 3] and got["geometry_numbers"] == [2] and got["geometry_cart"] == [2, 3]
    assert not {p["class"] for p in doc["plots"]} & {"geometry", "opt_history", "scf"}
    for name in FIVE:
        a = db_routes.array_doc(_St(built["root"]), built["root"] / "materials.db", built["ids"]["OPT"], name)
        assert a["name"] == name and a["shape"] == got[name] and len(a["values"]) == got[name][0]
        json.dumps(a, allow_nan=False)          # JSON a browser parses (opt_history's first ΔE is NaN: null)


def test_open_structure_gives_the_outputs_final_geometry(built):
    pytest.importorskip("ase")
    from ase.io import read
    from mace.gui import db_routes
    s = db_routes.array_doc(_St(built["root"]), built["root"] / "materials.db", built["ids"]["OPT"], "structure")
    atoms = read(io.StringIO(s["text"]), format="extxyz")
    # the output's last LATTICE PARAMETERS block (the primitive cell it ends with) and its atom count line
    abc = re.findall(r"LATTICE PARAMETERS \(ANGSTROMS AND DEGREES\).*\n.*\n.*\n\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+"
                     r"([\d.]+)\s+([\d.]+)\s+([\d.]+)", built["out_text"])[-1]
    n = int(re.findall(r"ATOMS IN THE UNIT CELL:\s+(\d+)", built["out_text"])[-1])
    assert len(atoms) == n == 2 and set(atoms.get_chemical_symbols()) == {"C"}
    assert atoms.cell.cellpar() == pytest.approx([float(x) for x in abc], abs=1e-4)
    # the fractional coordinates of the output's last atom table (X/A Y/B Z/C), the same atoms in the same order
    block = built["out_text"].rsplit("ATOMS IN THE ASYMMETRIC UNIT", 1)[1]
    frac = [[float(v) for v in m] for m in re.findall(r"^\s+\d+ [TF]\s+\d+ \w+\s+(\S+)\s+(\S+)\s+(\S+)\s*$",
                                                       block, re.M)[:n]]
    got = atoms.get_scaled_positions(wrap=False)
    assert len(frac) == n
    for a, b in zip(got, frac):
        assert [((x - y + 0.5) % 1.0) - 0.5 for x, y in zip(a, b)] == pytest.approx([0, 0, 0], abs=1e-5)


def test_an_xfac_run_has_its_label_and_its_pattern_from_the_stored_factors(built):
    pytest.importorskip("ase", reason="the powder pattern names its formula from ASE's element table")
    from mace.gui import db_routes
    root, cid = built["root"], built["ids"]["XFAC"]
    doc = db_routes.calc_doc(_St(root), root / "materials.db", cid)
    assert doc["output_rel"] is None
    assert {"class": "xfac", "label": "Structure factors (XFAC)"} in doc["plots"]
    d = db_routes.plot_doc(_St(root), root / "materials.db", cid, "xfac")
    assert d["factors"] == "computed" and d["peaks"] and len(d["two_theta"]) == len(d["intensity"])
    # the reflections the CLI lists with the output present: each 2θ it prints is one of the route's peaks
    cli = [float(x) for x in re.findall(r"^\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+\(", built["pxrd"], re.M)]
    route = [round(p["two_theta"], 2) for p in d["peaks"]]
    assert len(cli) == 2 and all(any(abs(c - r) < 0.01 for r in route) for c in cli), (cli, route[:5], built["pxrd"])
