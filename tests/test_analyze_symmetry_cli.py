"""`mace analyze symmetry FILE` (PB-SYM-b1, case 16): the setting of a structure, its origin choice, its axes and
what CRYSTAL reads the group number as; for a slab its layer group against CRYSTAL's axes; for a chain and a
molecule the rod or point group and what MACE writes in the deck. One shared payload
(``mace.gui.structures.symmetry``): the Inspector, the Transform Cell dialog, this command and MCP
``structure_inspect`` show the same values.

Sources of the expected values (V2):
- the settings' names: International Tables, Vol. A, Table 4.3.2.1 (No. 62: c a b = P b n m) and the
  monoclinic cell choices of No. 14 (cell choice 2 = P 1 21/n 1), No. 227's two origin choices, No. 167 on
  hexagonal or rhombohedral axes;
- what CRYSTAL reads a number as: the CRYSTAL23 manual, p. 24 note 11 (a number 3-74 is the conventional setting),
  p. 20 (IFHR 1 = rhombohedral axes, IFSO 1 = origin choice 1), and a1's step-0 runs (PB-SYM-a1.runs.md R-A);
  the flags are the deck's (tests/data/sym_settings/expected.json: spinel_o1_ops and calcite_R_ops are written
  as given, "standard" against the deck's own setting);
- the 1 x 1 x 2 P 4/m m m cell: 2 times the conventional cell (expected.json n3_supercell, S1);
- the layer group of lowdim/l11_shift.cif: p m 1 1 (No. 11), mirror at x = 1/4 (the file's README);
- polyacetylene: rod group 14 as CRYSTAL23 ran it (tests/data/lowdim_groups/chains/chains.json, c0's R-C);
  methane: point group 44, T_d, 2 unique atoms (molecules.json, c0's R-M). What MACE writes: the converter's
  own lines (NewCifToD12.chain_rod_group, molecule_point_group), read live: chains default to no symmetry
  (lowdim_groups.LOW_DIM_SYMMETRY_DEFAULT), molecules to the group.
"""
import json
import subprocess
import sys
import warnings

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

np = pytest.importorskip("numpy")
pytest.importorskip("ase")
pytest.importorskip("spglib")

DATA = REPO_ROOT / "tests" / "data" / "sym_settings"
LOWDIM = REPO_ROOT / "tests" / "data" / "lowdim_groups"


def _env(tmp_path):
    return mace_env(tmp_path, MACE_CONFIG_DIR=str(tmp_path / "cfg"), XDG_CONFIG_HOME=str(tmp_path / "xdgc"),
                    XDG_DATA_HOME=str(tmp_path / "xdgd"), XDG_CACHE_HOME=str(tmp_path / "xdgk"),
                    MACE_QE_PSEUDO_ROOT=str(tmp_path / "pseudo"))


def analyze(tmp_path, path, *extra, json_out=True):
    cmd = [sys.executable, str(MACE_CLI), "--no-banner", "analyze", "symmetry", str(path), *extra]
    if json_out:
        cmd.append("--json")
    r = subprocess.run(cmd, cwd=str(tmp_path), env=_env(tmp_path), text=True, capture_output=True, timeout=600,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    return json.loads(r.stdout) if json_out else r.stdout


def _write(path, numbers, positions, cell, pbc):
    import ase.io
    from ase import Atoms
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ase.io.write(str(path), Atoms(numbers=numbers, positions=positions, cell=cell, pbc=pbc), format="extxyz")
    return path


def chain_file(tmp_path):
    c = json.loads((LOWDIM / "chains" / "chains.json").read_text())["chains"]["polyacetylene"]
    return _write(tmp_path / "polyacetylene.xyz", c["numbers"], c["positions"], [[c["a"], 0, 0], [0, 15, 0], [0, 0, 15]],
                  (True, False, False))


def molecule_file(tmp_path):
    m = json.loads((LOWDIM / "molecules" / "molecules.json").read_text())["molecules"]["methane"]
    return _write(tmp_path / "methane.xyz", m["numbers"], np.asarray(m["positions"]) + 5.0, [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
                  (False, False, False))


def slab_file(tmp_path):
    import ase.io
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = ase.io.read(str(DATA / "lowdim" / "l11_shift.cif"))
    return _write(tmp_path / "l11_shift.xyz", a.numbers, a.positions, a.cell.array, (True, True, False))


CASES = {
    "pbnm_ops.cif": {"number": 62, "setting": "P b n m (cab)", "value": "cab", "reads": "No. 62 as P n m a",
                     "flags": "0 0 0", "origin_choice": None, "axes": None},
    "p21n_ops.cif": {"number": 14, "setting": "P 1 21/n 1 (b2)", "value": "b2", "reads": "No. 14 as P 21/c",
                     "flags": "0 0 0", "origin_choice": None, "axes": None},
    "calcite_R_ops.cif": {"number": 167, "setting": "R -3 c, rhombohedral axes", "value": "rhombohedral",
                          "reads": "No. 167 as R -3 c, rhombohedral axes", "flags": "0 1 0", "origin_choice": None,
                          "axes": "rhombohedral"},
    "spinel_o1_ops.cif": {"number": 227, "setting": "F d -3 m, origin choice 1", "value": "origin1",
                          "reads": "No. 227 as F d -3 m, origin choice 1", "flags": "0 0 1", "origin_choice": 1,
                          "axes": None},
    "pnma_std_ops.cif": {"number": 62, "setting": "standard", "value": "standard", "reads": "No. 62 as P n m a",
                         "flags": "0 0 0", "origin_choice": None, "axes": None},
    "n3_supercell.cif": {"number": 123, "setting": "standard; 2 times the conventional cell", "value": "standard",
                         "reads": "No. 123 as P 4/m m m", "flags": "0 0 0", "origin_choice": None, "axes": None},
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_json_rows(tmp_path, name):
    want = CASES[name]
    r = analyze(tmp_path, DATA / name)
    assert r["number"] == want["number"]
    assert r["setting"]["label"] == want["setting"], r["setting"]
    assert r["setting"]["value"] == want["value"]
    assert r["origin_choice"] == want["origin_choice"] and r["axes"] == want["axes"]
    reads = r["crystal_reads_as"]
    assert reads["label"] == want["reads"] and reads["flags"] == want["flags"], reads
    assert reads["symprec"] == 1e-3                       # symmetry() at 0.001 Å, the converter at 1e-5 Å: named
    assert any(row["current"] for row in r["settings"]) or want["setting"].startswith("origin shifted")


def test_table_form_names_the_tolerance(tmp_path):
    out = analyze(tmp_path, DATA / "pbnm_ops.cif", json_out=False)
    assert "Setting: P b n m (cab)" in out, out
    assert "CRYSTAL reads: No. 62 as P n m a (at 0.001 Å)" in out, out
    assert "P n m a (standard)" in out          # the list of the group's settings, as the dialog lists them


def test_symprec_is_passed(tmp_path):
    r = analyze(tmp_path, DATA / "pbnm_ops.cif", "--symprec", "1e-5")
    assert r["crystal_reads_as"]["symprec"] == 1e-5 and r["setting"]["value"] == "cab"


def test_slab_row(tmp_path):
    r = analyze(tmp_path, slab_file(tmp_path))
    lg = r["layer_group"]
    assert lg["number"] == 11 and lg["standard"] is False, lg
    assert "origin moved by (3/4, 0, 0)" in lg["label"], lg


def test_chain_row(tmp_path):
    from mace.codes.crystal.d12 import NewCifToD12 as C
    r = analyze(tmp_path, chain_file(tmp_path))
    rod = r["rod_group"]
    assert rod["found"] == 14 and rod["written"] == 1, rod             # found; chains: no symmetry by default
    assert rod["lines"] and rod["lines"][0].startswith(C.ROD_FOUND.split("{")[0]), rod
    assert "set `low_dim_symmetry: AUTO` to use it" in rod["lines"][0], rod


def test_molecule_row(tmp_path):
    r = analyze(tmp_path, molecule_file(tmp_path))
    pg = r["point_group"]
    assert pg["found"] == 44 and pg["written"] == 44 and pg["schoenflies"] == "T_d", pg
    assert pg["lines"][0].startswith("Point group 44 (T_d) found: 2 unique atoms of 5"), pg


# ---------------------------------------------------------------- MCP: the same payload
def test_mcp_structure_inspect_agrees(tmp_path):
    from test_mcp_server import Client
    root = tmp_path / "root"
    root.mkdir()
    for name in ("pbnm_ops.cif", "spinel_o1_ops.cif"):
        (root / name).write_text((DATA / name).read_text())
    chain_file(root)
    c = Client(root, "--transport", "builtin", env=_env(tmp_path))
    c.initialize()
    try:
        for name in ("pbnm_ops.cif", "spinel_o1_ops.cif", "polyacetylene.xyz"):
            res = c.call("structure_inspect", {"path": name})
            assert not res.get("isError"), res
            sym = res["structuredContent"]["symmetry"]
            cli = analyze(tmp_path, root / name)
            for key in ("setting", "origin_choice", "axes", "crystal_reads_as", "rod_group"):
                assert sym.get(key) == cli.get(key), (name, key, sym.get(key), cli.get(key))
    finally:
        assert c.close() == 0


def test_a_big_supercell_says_its_rows_were_not_computed():
    """3 x 3 x 3 rock salt: 27 x 192 = 5,184 operations in the cell (Fm-3m's 192 per conventional cell, Vol. A
    No. 225), above SETTING_OPS_MAX: the rows say so instead of taking seconds; 2 x 2 x 2 (1,536) is computed."""
    import ase.io
    from mace.gui import structures as S
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = ase.io.read(str(REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"))
    b = a.repeat((3, 3, 3))
    y = S.symmetry(b.cell.array, b.get_scaled_positions(), b.numbers)
    assert y["setting"]["label"].startswith("not computed for a cell with 5,184 symmetry operations"), y["setting"]
    c = a.repeat((2, 2, 2))
    assert S.symmetry(c.cell.array, c.get_scaled_positions(), c.numbers)["setting"]["label"] == \
        "standard; 8 times the conventional cell"


def test_a_primitive_cell_is_named_as_one():
    """Rock salt's primitive cell, the cell CRYSTAL prints for an F-centered crystal: a quarter of the conventional
    cell (F has four lattice points per conventional cell, Vol. A), named as such, not as another setting."""
    import ase.io
    from mace.gui import structures as S
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = ase.io.read(str(REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"))
    import spglib
    lat, pos, nums = spglib.standardize_cell((a.cell.array, a.get_scaled_positions(), a.numbers), to_primitive=True)
    y = S.symmetry(lat, pos, nums)
    assert y["setting"]["label"] == "primitive cell, 1/4 of the conventional cell", y["setting"]
    assert y["crystal_reads_as"]["moved"] == ""
