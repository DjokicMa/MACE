"""The final structure materials.db stores for a slab, a chain or a molecule of Quantum ESPRESSO or LAMMPS opens with
a finite cell, the same structure its output opens as.

The database stores no vector along an open direction (NaN rows, ``arrays.structure_entries``: right, pw.x's vacuum
is not part of the structure). The Calculation page's Open Structure wrote those rows into the extended XYZ text it
opens, so its cell was "nan nan nan". ``arrays.final_atoms`` is the one reader now. Real runs, extracted by `mace
analyze --extract-properties --register`: the example suite's relaxed hBN slab and polyacetylene chain of pw.x, its
hBN slab of LAMMPS, and the pw.x ethylene carbonate molecule of tests/data. The periodic lengths are read from the
pw.x output's own "crystal axes" lines (V2); the CLI (`mace analyze symmetry`) and MCP (``structure_inspect``) read
the output and the opened text alike."""
import gzip
import json
import lzma
import math
import re
import shutil
import sqlite3

import pytest

from helpers import REPO_ROOT, mace_env, run_mace
from test_db_build_failed_runs import _build

pytest.importorskip("ase")
pytest.importorskip("spglib")

SUITE = REPO_ROOT / "examples" / "suite"
RUNS = {"slab": (SUITE / "qe/3-slab-2d/hBN/OPT-atoms-only", ".pwo", (True, True, False)),
        "chain": (SUITE / "qe/4-polymer-1d/polyacetylene/OPT-atoms-only", ".pwo", (True, False, False)),
        "molecule": (REPO_ROOT / "tests/data/qe/hpcc_dim/ec_mt_pbe", ".pwo", (False, False, False)),
        "lammps_slab": (SUITE / "lammps/3-slab-2d/hBN/OPT", ".log", (True, True, False))}
BOHR = 0.529177210903               # Å (CODATA 2018)


def unpack(src, dest):
    dest.mkdir(parents=True)
    for f in src.iterdir():
        opener = {".xz": lzma.open, ".gz": gzip.open}.get(f.suffix)
        if opener is None:
            shutil.copyfile(f, dest / f.name)
        else:
            with opener(f) as fh:
                (dest / f.stem).write_bytes(fh.read())


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """{case: (its output, the text Open Structure opens, its stored cell)}."""
    from mace.database import arrays
    from mace.gui import db_routes
    tmp = tmp_path_factory.mktemp("stored_lowdim")
    got = {}
    for case, (src, suffix, _) in RUNS.items():
        folder = tmp / case
        unpack(src, folder)
        _build(tmp, folder)
        db = folder / "materials.db"
        with sqlite3.connect(db) as c:
            (cid,), = c.execute("SELECT DISTINCT calc_id FROM property_arrays WHERE property_name = 'geometry_cell'")
            cell = arrays.load(c, cid, "geometry_cell")
        out, = [p for p in folder.iterdir() if p.suffix == suffix]
        doc = db_routes.array_doc(None, db, cid, "structure")
        text = folder / "opened.xyz"
        text.write_text(doc["text"], encoding="utf-8")
        got[case] = (out, text, cell)
    return got


@pytest.mark.parametrize("case", RUNS)
def test_open_structure_is_the_structure_of_the_output(built, case):
    from mace.gui import structures as S
    out, text, stored = built[case]
    pbc = RUNS[case][2]
    # stored as it was: a vector for each periodic direction, none for an open one
    assert [all(math.isfinite(x) for x in r) for r in stored.values.tolist()] == list(pbc) == stored.attrs["pbc"]
    assert "nan" not in text.read_text().lower()
    a = S.read_any(text, "extxyz")                                     # what the page draws from the database
    # what the output opens as (LAMMPS: the run's own final structure in the input cell; its dump holds a supercell)
    b = S.read_structure(out if out.suffix == ".pwo" else out.with_suffix(".final.extxyz"))
    json.dumps(a, allow_nan=False)
    assert tuple(a["pbc"]) == tuple(b["pbc"]) == pbc and a["numbers"] == b["numbers"]
    if case == "lammps_slab":                                          # that file has a zero open vector: no vacuum
        assert sum(a["cell"][:2], []) == pytest.approx(sum(b["cell"][:2], []), abs=2e-6)
        assert [x - y for x, y in zip(*a["cart"])] == pytest.approx([x - y for x, y in zip(*b["cart"])], abs=2e-6)
        return
    for key in ("cell", "cart", "frac"):
        assert sum(a[key], []) == pytest.approx(sum(b[key], []), abs=2e-6), key
    assert a["origin"] == pytest.approx(b["origin"], abs=2e-6)
    va, vb = a["vacuum_vectors"], b["vacuum_vectors"]
    assert [v is None for v in va] == [v is None for v in vb]
    assert sum(filter(None, va), []) == pytest.approx(sum(filter(None, vb), []), abs=2e-6)
    assert a["symmetry"].get("number") == b["symmetry"].get("number") and \
        a["symmetry"].get("international") == b["symmetry"].get("international")


@pytest.mark.parametrize("case", ["slab", "chain"])
def test_the_periodic_vectors_are_those_pw_x_printed(built, case):
    from ase.io import read
    out, text, _ = built[case]
    said = out.read_text(errors="replace")
    alat = float(re.search(r"lattice parameter \(alat\)\s+=\s+([\d.]+)\s+a\.u\.", said).group(1)) * BOHR
    axes = [[float(x) for x in m] for m in re.findall(r"a\(\d\) = \(\s*(\S+)\s+(\S+)\s+(\S+)\s*\)", said)[:3]]
    atoms = read(text, format="extxyz")
    n = int(re.search(r"number of atoms/cell\s+=\s+(\d+)", said).group(1))
    assert len(atoms) == n and tuple(atoms.pbc) == RUNS[case][2]
    for k, periodic in enumerate(atoms.pbc):
        if periodic:
            assert atoms.cell.lengths()[k] == pytest.approx(alat * math.hypot(*axes[k]), abs=1e-4)


def test_the_cli_and_mcp_read_the_output_and_the_opened_text_alike(built, tmp_path):
    from test_mcp_codes import _base_env
    from test_mcp_server import TRANSPORT, Client
    env = mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none")
    for case in ("slab", "chain"):
        out, text, _ = built[case]
        c = Client(out.parent, "--transport", TRANSPORT, env=_base_env(tmp_path))
        try:
            c.initialize()
            seen = []
            for f in (out, text):
                r = run_mace("analyze", "symmetry", f.name, "--json", cwd=f.parent, env=env, stdin=None)
                assert r.returncode == 0, r.stderr
                m = c.call("structure_inspect", {"path": f.name})
                assert not m["isError"], m
                assert "nan" not in json.dumps(m["structuredContent"]).lower().replace("nanometer", "")
                got = m["structuredContent"]
                seen.append((json.loads(r.stdout), got["dimensionality"], got["formula"], got["lattice"]))
        finally:
            assert c.close() == 0
        (cli_a, *mcp_a), (cli_b, *mcp_b) = seen
        assert {k: v for k, v in cli_a.items() if isinstance(v, (int, str)) and "file" not in k and v != out.name} == \
            {k: v for k, v in cli_b.items() if isinstance(v, (int, str)) and "file" not in k and v != text.name}, case
        assert mcp_a[:2] == mcp_b[:2]
        assert {k: float(v) for k, v in mcp_a[2].items() if isinstance(v, (int, float))} == \
            pytest.approx({k: float(v) for k, v in mcp_b[2].items() if isinstance(v, (int, float))}, abs=1e-4)
