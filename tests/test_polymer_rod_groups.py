"""POLYMER decks in the rod group MACE finds, through ``mace convert`` as a subprocess.

By default (``low_dim_symmetry: NONE`` for POLYMER) a chain's deck is the deck MACE wrote before and the log
names the rod group found. With ``low_dim_symmetry: AUTO`` a closed-shell chain whose symmetry is exact is
written in CRYSTAL's rod group for it: the deck lists only the symmetry-unique atoms, on CRYSTAL's axes for that
group (the chain's axis on y = z = 0, x along it), and the log names the group and the move; a named
``rod_group`` keeps its own rules. A frequency deck (FREQ, QHA) is never written in a rod group above 1: CRYSTAL23
gave wrong modes there (``tests/data/lowdim_groups/freq_chains/``), so it lists every atom in rod group 1. Open-shell chains, chains that are only nearly symmetric, a cell of two
repeat units, a helix outside CRYSTAL's table and decks with settings on single atoms are written as before,
each with one line that says why.

The chains: ``tests/data/lowdim_groups/chains/NAME.cif``, each a P1 cell (a along the chain, b = c = 15 Å)
with the chain turned about x and moved; ``chains.json`` holds the coordinates before that. The suite's own
polyacetylene CIF (``examples/suite/4-polymer-1d/polyacetylene/structure/polyacetylene.cif``) is used as it is.

Sources of the expected values:

* S3: what CRYSTAL23 printed. ``tests/data/lowdim_groups/crystal/rc_NAME.txt`` (c0's runs of (SN)x,
  polyacetylene, polyethylene and the threefold-screw chain entered by hand in their rod groups:
  "POLYMER GROUP N.  4", "ATOMS IN THE ASYMMETRIC UNIT    2 - ATOMS IN THE UNIT CELL:    4", ...) and
  ``tests/data/lowdim_groups/c2/NAME_C.txt`` (the decks MACE writes here, run by CRYSTAL23: the group, the
  atom counts and the atoms it built; selenium's helix "POLYMER GROUP N. 60", "ATOMS IN THE ASYMMETRIC UNIT
  1 - ATOMS IN THE UNIT CELL: 3").
* The move of the suite's polyacetylene: c0's run log (``PB-SYM-c0.runs.md`` R-C: "a quarter turn about x and
  -0.592236 Å along x; the axis from y = z = 5 Å to 0").
* Electron counts by hand: (SN)x 2 x (16 + 7) = 46, polyacetylene 2 x (6 + 1) = 14, polyethylene 2 x 6 + 4 = 16,
  selenium's helix 3 x 34 = 102, the zigzag chain of solid HF 2 x (9 + 1) = 20 (even: closed shell); the
  threefold-screw chain 3 x (34 + 1) = 105 (odd).
* The decks MACE wrote before: ``chains/base/NAME.deck``, written from the same CIFs and options by the commit
  before rod groups were found (5a469e819).
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase", reason="CIF reading needs ase")
pytest.importorskip("spglib", reason="the converter's symmetry step needs spglib")

from helpers import REPO_ROOT, mace_env, run_mace  # noqa: E402
from mace.utils import lowdim_groups as lg  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "lowdim_groups"
CHAINS = json.loads((DATA / "chains" / "chains.json").read_text())["chains"]
SUITE_CIF = REPO_ROOT / "examples" / "suite" / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif"
CONFIG = REPO_ROOT / "mace" / "codes" / "crystal" / "d12" / "example_configs" / "3c_composite.json"
#: the closed-shell chains with exact symmetry: name -> (CRYSTAL's rod group, its symbol, unique atoms, atoms
#: of the cell). S3: crystal/rc_NAME.txt; selenium's helix and hydrogen fluoride's zigzag chain:
#: c2/se_helix_C.txt, c2/hf_zigzag_C.txt.
SYMMETRIC = {
    "snx": (4, "P 21 1 1", 2, 4), "polyacetylene": (14, "P 1 2/m 1", 2, 4),
    "polyethylene": (30, "P 21/m 2/m 2/a", 2, 6), "se_helix": (60, "P 31 1 2", 1, 3),
    "hf_zigzag": (21, "P 21 a m", 2, 4),
    "suite": (14, "P 1 2/m 1", 2, 4),
}
AXES_NOTE = "Coordinates and tensor components in the output refer to these axes."
NONE_TAIL = "written without symmetry; set `low_dim_symmetry: AUTO` to use it"
OPEN_SHELL = "open-shell: written without symmetry so the state may lower it"


def env(tmp):
    """Nothing is written outside ``tmp``."""
    return mace_env(tmp, XDG_DATA_HOME=str(tmp / "data"), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"),
                    MACE_CONFIG_DIR=str(tmp / "config"))


def cif_of(name):
    return SUITE_CIF if name == "suite" else DATA / "chains" / f"{name}.cif"


def convert(tmp, name, *flags, default=False, **changes):
    """Convert the chain ``name`` as a POLYMER with ``low_dim_symmetry: AUTO`` (unless the changes or the flags
    set it, or ``default``: the options as a user leaves them); (process, output on one line, deck path or
    None)."""
    folder = tmp / "work"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(cif_of(name), folder / f"{name}.cif")
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality="POLYMER")
    if not default and "--low-dim-symmetry" not in flags:
        data["configuration"]["low_dim_symmetry"] = "AUTO"
    data["configuration"].update(changes)
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", *flags, cwd=folder, env=env(tmp),
                    stdin=None)
    decks = sorted(folder.glob("*.d12"))
    return proc, " ".join((proc.stdout + proc.stderr).split()), (decks[0] if decks else None)


def geometry(path):
    """(rod group, period, [(Z, x as a fraction, y, z)], the records as text) of a POLYMER deck."""
    lines = Path(path).read_text().splitlines()
    assert lines[1].strip() == "POLYMER", lines[1]
    count = int(lines[4])
    text = lines[5:5 + count]
    return int(lines[2]), float(lines[3]), [(int(w[0]) % 100, float(w[1]), float(w[2]), float(w[3]))
                                            for w in (line.split() for line in text)], text


def whole(path):
    """Every atom of the deck's cell (Cartesian Å, x along the chain): its records expanded by the operations of
    its rod group (mace.utils.lowdim_groups, each group's operations checked against a CRYSTAL23 run)."""
    group, a, rows, _ = geometry(path)
    z, xyz = lg.expand("rod", group, [r[0] for r in rows], [[r[1] * a, r[2], r[3]] for r in rows], period=a)
    return group, a, rows, list(z), np.asarray(xyz)


def fingerprint(numbers, positions, period):
    """Per pair of elements, the sorted distances below 1.5 periods from each atom of one cell to the atoms of
    the chain: the same for two copies of one chain however each is turned about its axis and shifted (the
    atoms of one cell span less than a period along x, so five cells hold every such neighbor)."""
    numbers, positions = np.asarray(numbers), np.asarray(positions, float)
    out = {}
    for i in range(len(numbers)):
        for j in range(len(numbers)):
            for k in (-2, -1, 0, 1, 2):
                d = float(np.linalg.norm(positions[j] + [k * period, 0.0, 0.0] - positions[i]))
                if 1e-9 < d < 1.5 * period:
                    out.setdefault(tuple(sorted((int(numbers[i]), int(numbers[j])))), []).append(d)
    return {key: np.sort(v) for key, v in out.items()}


def same_chain(numbers, positions, period, name, tol=5e-6):
    """The atoms are the source chain (5e-6 Å: the CIF holds 12 decimals of a 15 Å cell, the deck 10)."""
    if name == "suite":
        from ase.io import read
        at = read(SUITE_CIF)
        want = fingerprint(at.numbers, at.get_scaled_positions() * at.cell.lengths(), at.cell.lengths()[0])
        src_numbers = at.numbers.tolist()
    else:
        src = CHAINS[name]
        want = fingerprint(src["numbers"], src["positions"], src["a"])
        src_numbers = src["numbers"]
    got = fingerprint(numbers, positions, period)
    assert sorted(np.asarray(numbers).tolist()) == sorted(src_numbers)
    assert set(got) == set(want)
    for key in want:
        assert len(got[key]) == len(want[key]) and np.abs(got[key] - want[key]).max() < tol, (name, key)


def base_deck(name):
    return (DATA / "chains" / "base" / f"{name}.deck").read_text()


# --- the default: the deck written before, and the line naming the group found -----------------------------
@pytest.mark.parametrize("name", sorted(CHAINS))
def test_the_default_writes_the_deck_written_before(tmp_path, name):
    proc, out, deck = convert(tmp_path, name, default=True)
    assert proc.returncode == 0 and deck is not None, out
    assert deck.read_text() == base_deck(name)
    if name in SYMMETRIC:
        number, symbol, unique, atoms = SYMMETRIC[name]
        assert (f"Rod group {number} ({symbol}) found: {unique} unique atom{'s' if unique > 1 else ''} of {atoms}; "
                + NONE_TAIL) in out


def test_the_default_is_none_for_chains_and_auto_for_molecules():
    """Two sound chains gave wrong modes in CRYSTAL23's frequency calculation in their rod groups
    (tests/data/lowdim_groups/freq_chains/README.md): chains are written in a rod group only when asked."""
    assert lg.LOW_DIM_SYMMETRY_DEFAULT == {"MOLECULE": "AUTO", "POLYMER": "NONE"}


# --- AUTO: the rod group MACE finds ------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(SYMMETRIC))
def test_a_closed_shell_chain_is_written_in_its_rod_group(tmp_path, name):
    number, symbol, unique, atoms = SYMMETRIC[name]
    proc, out, deck = convert(tmp_path, name)
    assert proc.returncode == 0 and deck is not None, out
    group, a, rows, z, xyz = whole(deck)
    assert group == number and len(rows) == unique
    assert len(z) == atoms
    same_chain(z, xyz, a, name)
    assert f"Rod group {number} ({symbol}) found: {unique} unique atom{'s' if unique > 1 else ''} of {atoms}. " \
           f"The chain was moved to CRYSTAL's axes: " in out
    assert AXES_NOTE in out
    # the chain's axis is y = z = 0
    assert np.abs(xyz[:, 1:].mean(axis=0)).max() < 1e-6
    assert "POLYMER group 1 from space group" not in out


def test_the_line_names_the_group_and_the_move_in_words(tmp_path):
    _, out, _ = convert(tmp_path, "suite")
    assert ("Rod group 14 (P 1 2/m 1) found: 2 unique atoms of 4. The chain was moved to CRYSTAL's axes: its axis "
            "on y = z = 0, turned 90.0° about x, -0.5922 Å along x, a twofold axis on y, a mirror plane on xz. "
            + AXES_NOTE) in out
    _, out, _ = convert(tmp_path / "s", "snx")
    assert ("Rod group 4 (P 21 1 1) found: 2 unique atoms of 4. The chain was moved to CRYSTAL's axes: its axis on "
            "y = z = 0, the 2_1 screw axis on x. " + AXES_NOTE) in out


def test_the_listed_atoms_lie_on_the_mirror_plane(tmp_path):
    """Polyacetylene is planar: in rod group 14 the plane of the chain is the mirror plane xz, and both records
    (C and H) are written on it, y exactly 0 (note 9 of the manual's p. 23); ten decimals."""
    _, _, deck = convert(tmp_path, "suite")
    _, _, rows, text = geometry(deck)
    assert [r[2] for r in rows] == [0.0, 0.0]
    assert all(len(w.split(".")[1].split()[0]) == 10 for line in text for w in line.split()[1:4])


def test_the_deck_is_read_back_as_the_whole_cell(tmp_path):
    """The deck MACE writes is the deck MACE reads (mace.preopt.structure_util.d12_atoms, the one reader of the
    GUI, mace preopt, the formula and the resource estimate): the four atoms of polyacetylene's cell."""
    from mace.preopt.structure_util import d12_atoms
    _, _, deck = convert(tmp_path, "suite")
    atoms = d12_atoms(deck)[0]
    assert len(atoms) == 4 and atoms.get_chemical_formula() == "C2H2"
    assert atoms.pbc.tolist() == [True, False, False]


# --- NONE, the flags, and every case written as before -----------------------------------------------------
@pytest.mark.parametrize("name", sorted(CHAINS))
def test_none_writes_the_deck_written_before(tmp_path, name):
    proc, out, deck = convert(tmp_path, name, low_dim_symmetry="NONE")
    assert proc.returncode == 0 and deck is not None, out
    assert deck.read_text() == base_deck(name)
    if name in SYMMETRIC:
        assert out.count("Rod group ") == 1 and NONE_TAIL in out


@pytest.mark.parametrize("flags, changes", [(("--low-dim-symmetry", "none"), {}),
                                            (("--low-dim-symmetry", "auto"), {"low_dim_symmetry": "NONE"})],
                         ids=["flag-none", "flag-auto-over-the-options"])
def test_the_flag(tmp_path, flags, changes):
    proc, out, deck = convert(tmp_path, "polyethylene", *flags, **changes)
    assert proc.returncode == 0, out
    assert geometry(deck)[0] == (1 if flags[1] == "none" else 30)


def test_a_wrong_value_is_refused(tmp_path):
    proc, out, deck = convert(tmp_path, "polyethylene", low_dim_symmetry="SOME")
    assert deck is None
    assert "low_dim_symmetry must be one of AUTO, NONE (got 'SOME')" in out


@pytest.mark.parametrize("name, line", [
    ("screw3", "Rod group 56 (P 31) found: 2 unique atoms of 6; " + OPEN_SHELL),
    ("helix5", "Rod group: the chain's 10 operations (D_5) are no row of CRYSTAL's table of rod groups (a helix or "
               "an axis of order 5 or above 6); written without symmetry"),
    ("polyacetylene_x2", "Rod group: the cell holds 2 repeat units of the chain: no rod group is written for a cell "
                         "that is not the shortest one; written without symmetry"),
    ("polyacetylene_near", "Rod group: no symmetry within 1e-05 Å; nearest: P 1 2/m 1, off by 0.0003 Å: written "
                           "without symmetry (symmetrize the structure to use the group)"),
], ids=["open-shell", "fivefold-helix", "two-repeat-units", "nearly-symmetric"])
def test_a_chain_written_as_before_says_why(tmp_path, name, line):
    """The threefold-screw chain of c0's R-C (Se3H3: 105 electrons per cell) is open shell; a fivefold helix has
    no row in CRYSTAL's table (A.3 holds axes of order 2, 3, 4 and 6); a cell of two repeat units is not
    written in a group; polyacetylene with 2e-4 Å of noise has no symmetry at 1e-5 Å and names the group it
    nearly has (its misfit printed to four decimals)."""
    proc, out, deck = convert(tmp_path, name)
    assert proc.returncode == 0, out
    assert line in out
    assert deck.read_text() == base_deck(name)


def test_a_larger_symmetry_tolerance_does_not_widen_what_is_written(tmp_path):
    """CRYSTAL merges images of one atom only up to 7.5e-5 Å (c0's runs): a tolerance of 1e-3 Å does not put
    the nearly symmetric chain (2.9e-4 Å off) into its group."""
    proc, out, deck = convert(tmp_path, "polyacetylene_near", symmetry_tolerance=1e-3)
    assert proc.returncode == 0, out
    assert geometry(deck)[0] == 1 and "nearest: P 1 2/m 1" in out


@pytest.mark.parametrize("changes, why", [
    ({"spinlock": 2}, OPEN_SHELL),
    ({"net_charge": 0}, "charge options are set on single atoms: written without symmetry"),
    ({"site_states": [{"atom": 1, "shell_charges": [2.0, 2.0, 2.0]}], "net_charge": 0},
     "site states are set on single atoms: written without symmetry"),
    ({"optimization_settings": {"fixed_atoms": [1]}}, "fixed atoms are set on single atoms: written without symmetry"),
    ({"symmetry_handling": "P1"}, "symmetry handling is P1: written without symmetry"),
], ids=["spinlock", "charge", "site-states", "fixed-atoms", "P1"])
def test_settings_that_keep_rod_group_1(tmp_path, changes, why):
    proc, out, deck = convert(tmp_path, "polyethylene", **changes)
    assert f"Rod group 30 (P 21/m 2/m 2/a) found: 2 unique atoms of 6; {why}" in out, out
    if deck is not None:
        assert geometry(deck)[0] == 1


def test_a_named_rod_group_keeps_its_rules(tmp_path):
    """A named ``rod_group`` is written by its own rules (approved sentence 4): 1 is every atom, as before, and
    MACE's finder says nothing."""
    proc, out, deck = convert(tmp_path, "polyethylene", rod_group=1)
    assert proc.returncode == 0 and "found:" not in out and "Rod group: " not in out
    assert deck.read_text() == base_deck("polyethylene")


@pytest.mark.parametrize("code, pattern", [("qe", "*.pwi"), ("lammps", "*.data")])
def test_the_other_codes_get_every_atom_where_the_file_has_it(tmp_path, code, pattern):
    """QE and LAMMPS inputs are not written in a rod group and the chain is not moved."""
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(SUITE_CIF, folder)
    proc = run_mace("convert", "--code", code, "--batch", "polyacetylene.cif", cwd=folder, env=env(tmp_path),
                    stdin=None)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "Rod group" not in out
    from ase.io import read
    file = read(SUITE_CIF)
    lines = next(folder.glob(pattern)).read_text().splitlines()
    if code == "qe":
        at = lines.index("CELL_PARAMETERS angstrom")
        cell = np.array([[float(v) for v in ln.split()] for ln in lines[at + 1:at + 4]])
        at = lines.index("ATOMIC_POSITIONS crystal")
        xyz = np.array([[float(v) for v in ln.split()[1:4]] for ln in lines[at + 1:at + 5]]) @ cell
    else:
        at = next(i for i, ln in enumerate(lines) if ln.startswith("Atoms"))
        xyz = np.array([[float(v) for v in ln.split()[4:7]] for ln in lines[at + 2:at + 6]])
    assert len(xyz) == 4
    assert np.abs((xyz[1:] - xyz[0]) - (file.positions[1:] - file.positions[0])).max() < 1e-6


# --- the other routes --------------------------------------------------------------------------------------
def test_setup_shows_the_rod_group_lines():
    from mace.gui import setup
    used = ("Rod group 4 (P 21 1 1) found: 2 unique atoms of 4. The chain was moved to CRYSTAL's axes: its axis on "
            "y = z = 0, the 2_1 screw axis on x.")
    log = "\n".join(["Rod group (Appendix A.3): 4", "Processing ./snx.cif...", used, AXES_NOTE,
                     "[OK] Created ./snx.d12"])          # the summary's line about a named group is no message
    assert setup.problems_from(log) == [
        {"severity": "info", "source": "Setup", "message": used},
        {"severity": "info", "source": "Setup", "message": AXES_NOTE}]


def _setup(tmp_path, answers, calc="OPT"):
    """One Setup run on the suite's polyacetylene CIF (mace/gui/setup.py run_setup): the result and the rows."""
    from mace.gui import setup as S
    d = tmp_path / "src"
    d.mkdir(parents=True)
    shutil.copy(SUITE_CIF, d)
    store = {}
    get = lambda k: store.get(json.dumps(k, default=str))                     # noqa: E731
    put = lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v)    # noqa: E731
    body = {"answers": answers, "patches": {}, "preview": True, "json_text": None}
    r = S.run_setup(S.Request(body), "cif2d12", calc, tmp_path / "w", d / "polyacetylene.cif", "polyacetylene.cif",
                    S.source_key("cif2d12", d / "polyacetylene.cif"), get, put, None, schema_info=S.schema())
    return r, {f["id"]: f for f in r["form"]}


def _record(deck):
    lines = deck.splitlines()
    i = lines.index("POLYMER")
    return lines[i + 1], lines[i + 3]


def test_setup_has_the_row_for_a_chain_and_shows_the_group_found(tmp_path):
    r, form = _setup(tmp_path / "a", {"dimensionality": "POLYMER"})
    row = form["low_dim_symmetry"]
    assert (row["label"], row["section"], row["kind"]) == ("Symmetry of the molecule or chain", "Structure", "menu")
    assert not row["changed"] and "rod_group" not in form
    assert _record(r["deck"]) == ("1", "4")                         # the default: the deck written before
    said = [p["message"] for p in r["problems"] if p["severity"] == "info"]
    # Setup names its row where the command line names the key (setup.in_row_words, R456-F-6)
    from mace.gui.setup import in_row_words
    assert in_row_words("Rod group 14 (P 1 2/m 1) found: 2 unique atoms of 4; " + NONE_TAIL) in said, r["problems"]


AUTO_ANSWER = ("AUTO - Use the rod group MACE finds: a closed-shell chain with exact symmetry is written with its "
               "unique atoms, on CRYSTAL's axes for that group")


def test_setup_auto_and_a_named_group(tmp_path):
    r, form = _setup(tmp_path / "a", {"dimensionality": "POLYMER", "low_dim_symmetry": AUTO_ANSWER})
    assert json.loads(r["json_text"])["low_dim_symmetry"] == "AUTO" and form["low_dim_symmetry"]["changed"]
    assert _record(r["deck"]) == ("14", "2")
    said = [p["message"] for p in r["problems"] if p["severity"] == "info"]
    assert any(m.startswith("Rod group 14 (P 1 2/m 1) found: 2 unique atoms of 4.") for m in said), r["problems"]
    r, form = _setup(tmp_path / "b", {"dimensionality": "POLYMER", "low_dim_symmetry":
                                         "Name a rod group (1-99, CRYSTAL23 manual Appendix A.3)"})
    assert [p for p in r["problems"] if p["severity"] == "error"] == []
    assert form["rod_group"]["label"] == "Rod group" and form["rod_group"]["kind"] == "value"
    assert json.loads(r["json_text"])["rod_group"] == 1 and _record(r["deck"]) == ("1", "4")


def test_the_interactive_question_for_the_number_takes_enter_as_group_1(monkeypatch, capsys):
    import io
    from mace.codes.crystal.d12 import d12_interactive as di
    monkeypatch.setattr("sys.stdin", io.StringIO("3\n\n"))          # "Name a rod group", then Enter
    assert di.ask_chain_symmetry() == {"rod_group": 1}
    assert "Rod group number (1-99) [1]: " in capsys.readouterr().out
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    assert di.ask_chain_symmetry() == {"low_dim_symmetry": "NONE"}          # Enter: the default, NONE for chains


def test_the_mcp_write_tool(tmp_path):
    """``setup_d12_write`` through the MCP server: the deck in the rod group with the line in ``notes``; the
    option in its ``options`` argument writes the earlier deck."""
    from test_mcp_server import TRANSPORT, Client
    root = tmp_path / "root"
    root.mkdir()
    shutil.copy(SUITE_CIF, root)
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality="POLYMER", low_dim_symmetry="AUTO")
    client = Client(root, "--transport", TRANSPORT)
    client.initialize()
    try:
        got = client.call("setup_d12_write", {"structure": "polyacetylene.cif", "options": data, "output_dir": "auto"})
        assert not got["isError"], got["content"][0]["text"]
        lines = got["structuredContent"]["decks"][0]["text"].splitlines()
        assert lines[1:3] == ["POLYMER", "14"] and lines[4] == "2"
        assert any(n.startswith("Rod group 14 (P 1 2/m 1) found: 2 unique atoms of 4.")
                   for n in got["structuredContent"]["notes"])
        data["configuration"]["low_dim_symmetry"] = "NONE"
        got = client.call("setup_d12_write", {"structure": "polyacetylene.cif", "options": data, "output_dir": "none"})
        assert not got["isError"], got["content"][0]["text"]
        lines = got["structuredContent"]["decks"][0]["text"].splitlines()
        assert lines[1:3] == ["POLYMER", "1"] and lines[4] == "4"
        assert any(n.endswith(NONE_TAIL) for n in got["structuredContent"]["notes"])
    finally:
        assert client.close() == 0


def test_the_hand_off_notes_are_the_converter_s_lines_and_starting_spins_keep_rod_group_1(tmp_path):
    """A chain handed to a CRYSTAL step: by default its deck is the earlier one and the note names the group
    found; with the step's override `low_dim_symmetry: AUTO` the deck is in the rod group and the step notes
    are the converter's lines, and a FREQ step's deck is in rod group 1 with the converter's line. With starting
    spins ATOMSPIN is numbered on every atom: rod group 1, the P1 sentence with its reason."""
    import dataclasses
    import test_handoff_structures as h
    h._needs_deck_stack()
    from ase.io import read
    from mace.codes.crystal import handoff_in
    from mace.core.handoff import structure_for_child
    from mace.core.structure import Structure
    at = read(SUITE_CIF)
    a = float(at.cell.lengths()[0])
    xyz = at.get_scaled_positions() * at.cell.lengths()
    bare = Structure.from_cell(at.numbers.tolist(), xyz.tolist(), [[a, 0.0, 0.0], None, None],
                               pbc=(True, False, False))
    chain = structure_for_child(bare, child_code="crystal", parent_code="qe")
    p = handoff_in.prepare(h.crystal_calc(), chain, tmp_path / "plain")
    assert p.notes == ("Rod group 14 (P 1 2/m 1) found: 2 unique atoms of 4; " + NONE_TAIL,)
    lines = h.write_crystal(chain, tmp_path / "plain-job").read_text().splitlines()
    i = lines.index("POLYMER")
    assert (lines[i + 1], lines[i + 3]) == ("1", "4")
    auto = h.crystal_calc(overrides={"low_dim_symmetry": "AUTO"})
    p = handoff_in.prepare(auto, chain, tmp_path / "auto")
    assert len(p.notes) == 2 and p.notes[1] == AXES_NOTE
    assert p.notes[0].startswith("Rod group 14 (P 1 2/m 1) found: 2 unique atoms of 4. The chain was moved to "
                                 "CRYSTAL's axes: its axis on y = z = 0, turned 90.0° about x, ")
    lines = h.write_crystal(chain, tmp_path / "auto-job", calc=auto).read_text().splitlines()
    i = lines.index("POLYMER")
    assert (lines[i + 1], lines[i + 3]) == ("14", "2")
    freq = h.crystal_calc(calc_type="FREQ", overrides={"low_dim_symmetry": "AUTO"})
    p = handoff_in.prepare(freq, chain, tmp_path / "freq")
    assert p.notes[-1] == FREQ_LINE.format(n=14, unique="2 unique atoms", atoms=4)
    lines = h.write_crystal(chain, tmp_path / "freq-job", calc=freq).read_text().splitlines()
    i = lines.index("POLYMER")
    assert (lines[i + 1], lines[i + 3]) == ("1", "4") and "NUMDERIV" not in lines
    spun = structure_for_child(dataclasses.replace(bare, magmoms=(1.0, -1.0, 0.0, 0.0)), child_code="crystal",
                               parent_code="qe", magmom_source="site_moments")
    p = handoff_in.prepare(auto, spun, tmp_path / "spin")
    assert p.atomspin
    assert ("the CRYSTAL deck is written in P1: a chain with starting spins is written in rod group 1, as mace "
            "convert does") in p.notes
    assert any(n.endswith("starting spins are set on single atoms: written without symmetry") for n in p.notes)
    lines = h.write_crystal(spun, tmp_path / "spin-job", calc=auto).read_text().splitlines()
    i = lines.index("POLYMER")
    assert lines[i + 1] == "1"


# --- a chain's frequency deck is never in a rod group above 1 ----------------------------------------------
# CRYSTAL23 1.0.1 gave wrong modes for polyethylene in rod group 30 and the HF chain in rod group 21 against the
# same chains in rod group 1 (tests/data/lowdim_groups/freq_chains/README.md): every FREQ and QHA deck of a chain
# lists every atom in rod group 1, and round 181's NUMDERIV 2 does not apply to it.
FREQ_LINE = ("Frequencies: written in rod group 1 with every atom (rod group {n}'s {unique} expanded by its "
             "operations to {atoms}): CRYSTAL23's frequency calculation in a rod group was found to give wrong modes "
             "(tests/data/lowdim_groups/freq_chains); `freq_rod_group: KEEP` keeps the group")


def block(lines):
    i = lines.index("FREQCALC")
    return lines[i:lines.index("ENDFREQ", i) + 1]


@pytest.mark.parametrize("name", sorted(SYMMETRIC))
def test_a_chain_s_frequency_deck_lists_every_atom_in_rod_group_1(tmp_path, name):
    number, symbol, unique, atoms = SYMMETRIC[name]
    proc, said, deck = convert(tmp_path, name, calculation_type="FREQ")
    assert proc.returncode == 0 and deck is not None, said
    group, a, rows, z, xyz = whole(deck)
    assert group == 1 and len(rows) == atoms
    same_chain(z, xyz, a, name)
    # the chain is on CRYSTAL's axes for its group (the move is the one an SP deck gets)
    assert np.abs(xyz[:, 1:].mean(axis=0)).max() < 1e-6
    assert FREQ_LINE.format(n=number, unique=f"{unique} unique atom{'s' if unique > 1 else ''}", atoms=atoms) in said
    assert "NUMDERIV" not in block(deck.read_text().splitlines())


def test_a_named_rod_group_s_frequency_deck_lists_every_atom_in_rod_group_1(tmp_path):
    """a2's case 12 chain (tests/data/sym_settings/lowdim/rod3.cif: C, N, O at y, z measured from the cell
    origin) named in rod group 3 (a twofold axis on x: (x, y, z) -> (x, -y, -z)): the SP deck lists the three
    records; the FREQ deck lists them and their images, by hand: (0.1, 0.45, -0.30), (0.3, -1.20, -0.75),
    (0.62, -0.60, 1.05)."""
    src = REPO_ROOT / "tests" / "data" / "sym_settings" / "lowdim" / "rod3.cif"
    folder = tmp_path / "w"
    folder.mkdir()
    shutil.copy(src, folder)
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality="POLYMER", rod_group=3, calculation_type="FREQ")
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", cwd=folder, env=env(tmp_path), stdin=None)
    out = " ".join((proc.stdout + proc.stderr).split())
    assert proc.returncode == 0, out
    group, a, rows, text = geometry(next(folder.glob("*.d12")))
    assert group == 1 and a == 3.1
    got = sorted((r[0], round(r[1], 6), round(r[2], 6), round(r[3], 6)) for r in rows)
    want = sorted([(6, 0.1, -0.45, 0.30), (7, 0.3, 1.20, 0.75), (8, 0.62, 0.60, -1.05),
                   (6, 0.1, 0.45, -0.30), (7, 0.3, -1.20, -0.75), (8, 0.62, -0.60, 1.05)])
    assert got == want
    assert FREQ_LINE.format(n=3, unique="3 unique atoms", atoms=6) in out


@pytest.mark.parametrize("value, records", [(1, ["NUMDERIV", "1"]), (2, ["NUMDERIV", "2"]), (None, [])],
                         ids=["one-sided", "central", "no-keyword"])
def test_the_user_s_derivative_is_kept(tmp_path, value, records):
    proc, said, deck = convert(tmp_path, "suite", calculation_type="FREQ", freq_settings={"numderiv": value})
    lines = deck.read_text().splitlines()
    assert geometry(deck)[0] == 1
    assert [r for r in block(lines) if r in ("NUMDERIV", "1", "2")] == records


@pytest.mark.parametrize("default", [True, False], ids=["default", "auto"])
def test_no_chain_frequency_deck_gains_numderiv_2(tmp_path, default):
    """Round 181's central differences are for a molecule in its point group: a chain's frequency deck keeps
    CRYSTAL's default, as in 1.1.6 (the default route and AUTO)."""
    proc, said, deck = convert(tmp_path, "suite", calculation_type="FREQ", default=default)
    lines = deck.read_text().splitlines()
    assert geometry(deck)[0] == 1 and "NUMDERIV" not in block(lines)
    assert "NUMDERIV 2" not in said


def test_the_rule_for_chains():
    from mace.codes.crystal.d12.d12_calc_freq import point_group_derivative
    for settings, n in (({}, 14), ({}, 1), ({}, None), ({"numderiv": None}, 14), ({"numderiv": 1}, 14)):
        assert point_group_derivative(settings, "POLYMER", n) == (settings, None)


def test_setup_writes_a_chain_s_frequency_deck_in_rod_group_1(tmp_path):
    r, _ = _setup(tmp_path / "a", {"dimensionality": "POLYMER", "low_dim_symmetry": AUTO_ANSWER}, calc="FREQ")
    assert _record(r["deck"]) == ("1", "4")
    said = [p["message"] for p in r["problems"] if p["severity"] == "info"]
    from mace.gui.setup import in_row_words           # Setup's words for the row (R456-F-6)
    assert in_row_words(FREQ_LINE.format(n=14, unique="2 unique atoms", atoms=4)) in said, r["problems"]


# --- the axes in words -------------------------------------------------------------------------------------
@pytest.mark.parametrize("number, words", [
    (1, ""), (3, "the twofold axis on x"), (4, "the 2_1 screw axis on x"),
    (14, "a twofold axis on y, a mirror plane on xz"), (56, "the 3_1 screw axis on x"),
    (57, "the 3_2 screw axis on x"), (75, "the 6_5 screw axis on x"),
    (30, "the 2_1 screw axis on x, a twofold axis on y, a mirror plane on xz"),
])
def test_the_axes_in_words(number, words):
    """By hand from the rod groups' symbols along x, y, z (A.3; CRYSTAL's frame: the chain on x, the second
    symmetry direction y): P 21 1 1 a 2_1 axis on x; P 1 2/m 1 a twofold axis on y and the mirror normal to y;
    P 65 a sixfold screw of 5/6 per turn; P 21/m 2/m 2/a a 2_1 axis on x, twofold axes on y, a mirror normal to
    y (the glide normal to z is not a mirror)."""
    assert lg.rod_axes_in_words(number) == words


# --- the default route of the chain cases other tests pin as every-atom decks ------------------------------
# tests/test_fix_p3b_held_whole.py (through tests/test_fix_p3b_whole.py's options) and the listed-change pin
# FP3-whole-structure (tests/listed_fix_p3b.py) ask for `low_dim_symmetry: NONE` for their POLYMER cases (the
# every-atom deck is their subject). Each case is converted here twice
# with the same options, once with NONE (chain_sym: with rod group 1 named, NONE refuses it as before) and once
# with `low_dim_symmetry: AUTO` (the route of SP and OPT decks when the group is asked for): that deck's records, expanded over the period by the operations of its rod group,
# must be the every-atom deck's chain atom for atom (species, and position within 2e-5 Å, x modulo the cell)
# after the rigid move found again from that deck, and the chain must be in one piece: its bonds are the CIF's.
WHOLE = REPO_ROOT / "tests" / "data" / "whole"
#: case: (CIF, the every-atom route's options). All three are one planar zigzag (C-C 1.4152 Å, C-H 1.09 Å; each
#: H straight out from its C, at the C's x): the chain's plane is a mirror, so is the plane through each atom
#: normal to x, and the zigzag carries a 2_1 screw axis along x: D_2h, rod group 30 (P 21/m 2/m 2/a), the row of
#: c0's polyethylene zigzag (crystal/rc_polyethylene.txt), with one C and one H listed. chain_wrapped crosses
#: the cell boundary in z, chain_mid does not, chain_sym is the chain in a Pm cell. CRYSTAL23 built each default
#: deck's cell (c2/twin_NAME.txt: 4 atoms, the chain of the CIF).
TWINS = {"chain_wrapped": ("chain_wrapped", {"low_dim_symmetry": "NONE"}),
         "chain_mid": ("chain_mid", {"low_dim_symmetry": "NONE"}),
         "chain_sym": ("chain_sym", {"low_dim_symmetry": "NONE", "rod_group": 1})}


def _handoff_deck(tmp, cif, **extra):
    """The POLYMER deck mace convert writes for ``cif`` with the hand-off's SP options (as the FP3 tests)."""
    from test_fix_p3b_whole import _env
    from mace.codes.crystal import handoff_in
    from mace.codes.crystal.d12.basis_library import portable_options
    from mace.core.calculation import CalculationSpec
    from mace.methods import dft
    import subprocess
    import sys
    calc = CalculationSpec(method=dft.descriptor("HSE06-D3"), calc_type="SP", code="crystal", settings={})
    work = tmp / "run"
    work.mkdir(parents=True)
    shutil.copy(WHOLE / f"{cif}.cif", work)
    extra = dict({"low_dim_symmetry": "AUTO"}, **extra)
    (tmp / "opts.json").write_text(json.dumps(portable_options(dict(handoff_in.options_for(calc, "POLYMER"), **extra))))
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "convert", "--batch", "--cif-dir", str(work),
                        "--output-dir", str(work), "--options-file", str(tmp / "opts.json")], cwd=str(work),
                       env=_env(tmp), capture_output=True, text=True, timeout=600)
    decks = sorted(work.glob("*.d12"))
    return p, (decks[0] if len(decks) == 1 else None)


def _bonds(z, xyz, period, cut=1.6):
    out = []
    for i in range(len(z)):
        for j in range(i + 1, len(z)):
            d = xyz[j] - xyz[i]
            d[0] -= period * round(d[0] / period)
            if np.linalg.norm(d) < cut:
                out.append(round(float(np.linalg.norm(d)), 4))
    return sorted(out)


@pytest.mark.parametrize("case", sorted(TWINS))
def test_the_default_deck_is_the_every_atom_deck_s_chain(tmp_path, case):
    cif, every_options = TWINS[case]
    p1, every = _handoff_deck(tmp_path / "every", cif, **every_options)
    p2, default = _handoff_deck(tmp_path / "default", cif)
    assert p1.returncode == 0 and every is not None, p1.stdout + p1.stderr
    assert p2.returncode == 0 and default is not None, p2.stdout + p2.stderr
    g1, a1, rows1, _ = geometry(every)
    assert g1 == 1
    full_z = [r[0] for r in rows1]
    full = np.array([[r[1] * a1, r[2], r[3]] for r in rows1])
    group, a, rows, z, xyz = whole(default)
    assert group == 30 and len(rows) == 2 and len(rows1) == 4 and a == a1
    found = lg.find(full, full_z, pbc=(True, False, False), cell=a1, tolerance=7.5e-5)
    assert found.number == group
    moved = lg.moved_positions(found, full)
    assert sorted(z) == sorted(full_z)
    left = list(range(len(full_z)))
    for k, q in zip(z, xyz):
        d = []
        for i in left:
            v = moved[i] - q
            v[0] -= a * round(v[0] / a)
            d.append(np.linalg.norm(v) if full_z[i] == k else 1e9)
        j = int(np.argmin(d))
        assert d[j] < 2e-5, (case, k, q)
        left.pop(j)
    # one piece: the bonds are the CIF's (tests/test_fix_p3b_held_whole.py: C-H 1.09 x 2, C-C 1.4152)
    assert _bonds(z, xyz, a) == _bonds(full_z, full, a1) == [1.09, 1.09, 1.4152]      # minimum image along x


@pytest.mark.parametrize("case", sorted(TWINS))
def test_crystal_built_the_cif_s_chain_from_the_default_deck(case):
    """S3: CRYSTAL23 read each default deck of the twins above (its geometry with TESTGEOM, c2/twin_NAME.txt) and
    built 4 atoms whose bonds are the CIF's own (tests/test_fix_p3b_held_whole.py computes them from the CIF's
    lines: C-H 1.09 x 2, C-C 1.4152)."""
    import re
    text = (DATA / "c2" / f"twin_{case}.txt").read_text()
    assert re.search(r"POLYMER GROUP N\. 30\s", text)
    assert re.search(r"ATOMS IN THE ASYMMETRIC UNIT\s+2 - ATOMS IN THE UNIT CELL:\s+4", text)
    a = float(re.search(r"^\s+(\d+\.\d+)\s+500\.00000000", text, re.M).group(1))
    rows = re.findall(r"^\s+\d+\s+[TF]\s+(\d+)\s+\S+\s+(\S+)\s+(\S+)\s+(\S+)\s*$", text, re.M)
    z = [int(r[0]) for r in rows]
    xyz = np.array([[float(r[1]) * a, float(r[2]), float(r[3])] for r in rows])
    assert sorted(z) == [1, 1, 6, 6]
    assert _bonds(z, xyz, a) == [1.09, 1.09, 1.4152]


def test_setup_does_not_say_cif2d12_keeps_p1_for_a_chain_in_its_rod_group(tmp_path):
    """The suite's CIF declares P 1 and spglib finds P2/m (10) at 1e-3 Å: Setup says cif2d12 keeps P1, which holds
    for a 3D deck and for a chain's default deck; with AUTO the chain's deck is in the rod group the converter
    finds, so that note is not shown (the converter's line is)."""
    r, _ = _setup(tmp_path / "a", {"dimensionality": "POLYMER", "low_dim_symmetry": AUTO_ANSWER})
    said = [p["message"] for p in r["problems"]]
    assert not any("keeps P1" in m for m in said), said
    assert any(m.startswith("Rod group 14 (P 1 2/m 1) found:") for m in said)
    r, _ = _setup(tmp_path / "b", {"dimensionality": "POLYMER"})
    assert any("cif2d12 keeps P1" in p["message"] for p in r["problems"])
    r, _ = _setup(tmp_path / "c", {})
    assert any("cif2d12 keeps P1" in p["message"] for p in r["problems"])


# --- a named group on a P1 CIF that lists every atom ---------------------------------------------------------
# polyacetylene_on_axis.cif: the suite's chain already on CRYSTAL's axes for rod group 14 (its axis on y = z = 0),
# every atom listed in P 1. Named rod group 14 wrote the four records before PB-SYM-c2; CRYSTAL23 built the same
# four atoms from them (c2/named_rod_p1.txt: "ATOMS IN THE ASYMMETRIC UNIT 2 - ATOMS IN THE UNIT CELL: 4": records
# that are exact images of each other are one atom), and the same holds for graphene in layer group 80
# (c2/named_layer_p1.txt: 1 of 2) and methane in point group 44 (c2/named_point_p1.txt: 2 of 5). Now the deck
# lists one atom per orbit of the named group.
def test_a_named_rod_group_on_a_p1_cif_and_its_frequency_deck(tmp_path):
    src = DATA / "chains" / "polyacetylene_on_axis.cif"
    out = {}
    for calc in ("SP", "FREQ"):
        folder = tmp_path / calc
        folder.mkdir()
        shutil.copy(src, folder)
        data = json.loads(CONFIG.read_text())
        data["configuration"].update(dimensionality="POLYMER", rod_group=14, calculation_type=calc)
        (folder / "options.json").write_text(json.dumps(data))
        proc = run_mace("convert", "--batch", "--options-file", "options.json", cwd=folder, env=env(tmp_path),
                        stdin=None)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        out[calc] = geometry(next(folder.glob("*.d12")))
    assert out["SP"][0] == 14 and len(out["SP"][2]) == 2          # one atom per orbit (the rule below)
    # the frequency deck holds the chain CRYSTAL builds from those records: 4 atoms, none twice
    group, a, rows, _ = out["FREQ"]
    assert group == 1 and len(rows) == 4
    assert len({(r[0], round(r[1] % 1.0, 6), round(r[2], 6), round(r[3], 6)) for r in rows}) == 4


# polyacetylene_on_axis_noisy.cif: the same P1 chain with C2 and H2 moved by 1.0e-4 Å along x and 2.0e-4 Å along z,
# so they are images of C1 and H1 only within 2.2e-4 Å. Named rod group 14 (a2's route) checks that the chain's
# axis is on the cell origin, not that the records are one atom per orbit: the deck lists the 4 records, and
# CRYSTAL23 keeps an image and a record 2.2e-4 Å apart (it merges them only within about 7.1e-5 Å: c0's runs),
# so it builds 8 atoms (c2/named_rod_noisy.txt: "ATOMS IN THE ASYMMETRIC UNIT 2 - ATOMS IN THE UNIT CELL: 8").
def test_crystal_doubles_a_noisy_named_rod_group_deck():
    import re
    text = (DATA / "c2" / "named_rod_noisy.txt").read_text()
    assert re.search(r"ATOMS IN THE ASYMMETRIC UNIT\s+2 - ATOMS IN THE UNIT CELL:\s+8", text)


NAMED_REFUSAL = ("rod group 14 (P 1 2/m 1) was named, but the chain's atoms are its images only within {dev} Å, "
                 "more than `symmetry_tolerance` (1e-05 Å), so CRYSTAL would build atoms the file does not have: "
                 "symmetrize the structure, or raise `symmetry_tolerance` to at least {dev} Å if that is meant")


def _named(tmp_path, cif, group, key="rod_group", dim="POLYMER", **changes):
    folder = tmp_path / "w"
    folder.mkdir(parents=True)
    shutil.copy(cif, folder)
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality=dim, **{key: group}, **changes)
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", cwd=folder, env=env(tmp_path), stdin=None)
    decks = list(folder.glob("*.d12"))
    return proc, " ".join((proc.stdout + proc.stderr).split()), (decks[0] if decks else None)


def test_a_named_rod_group_whose_records_are_near_images_is_refused(tmp_path):
    """The largest misfit, by hand: C2 sits 1.0e-4 Å along x and 2.0e-4 Å along z from C1's image, so 2.2e-4 Å
    (sqrt(1.0e-4² + 2.0e-4²) = 2.24e-4); H2 the same."""
    proc, out, deck = _named(tmp_path, DATA / "chains" / "polyacetylene_on_axis_noisy.cif", 14)
    assert proc.returncode == 1 and deck is None, out
    assert NAMED_REFUSAL.format(dev="2.2e-04") in out


def test_a_named_rod_group_with_the_tolerance_raised_is_written_with_its_unique_atoms(tmp_path):
    proc, out, deck = _named(tmp_path, DATA / "chains" / "polyacetylene_on_axis_noisy.cif", 14,
                             symmetry_tolerance=1e-3)
    assert proc.returncode == 0 and deck is not None, out
    group, a, rows, _ = geometry(deck)
    assert group == 14 and len(rows) == 2


def test_a_named_rod_group_on_an_exact_p1_cif_lists_its_unique_atoms(tmp_path):
    """The exact P1 chain named in rod group 14: one C and one H, which CRYSTAL23 expands to the CIF's four atoms
    (c2/named_rod_unique.txt: "ATOMS IN THE ASYMMETRIC UNIT 2 - ATOMS IN THE UNIT CELL: 4")."""
    import re
    proc, out, deck = _named(tmp_path, DATA / "chains" / "polyacetylene_on_axis.cif", 14)
    assert proc.returncode == 0 and deck is not None, out
    group, a, rows, _ = geometry(deck)
    assert group == 14 and sorted(r[0] for r in rows) == [1, 6]
    text = (DATA / "c2" / "named_rod_unique.txt").read_text()
    assert re.search(r"ATOMS IN THE ASYMMETRIC UNIT\s+2 - ATOMS IN THE UNIT CELL:\s+4", text)


def test_a_named_layer_group_on_a_noisy_p1_slab_is_refused(tmp_path):
    """a2's layer route refuses it already: graphene in P 1 with one C moved 1.0e-4 Å in the plane and 2.0e-4 Å
    along z, named in layer group 80; the exact slab is written (CRYSTAL23 builds its 2 atoms from the 2 records,
    c2/named_layer_p1.txt)."""
    proc, out, deck = _named(tmp_path, DATA / "slabs" / "graphene_p1_noisy.cif", 80, key="layer_group", dim="SLAB")
    assert proc.returncode == 1 and deck is None, out
    assert ("layer group 80 was named, but this slab is layer group 2 (p-1) at a tolerance of 1e-05 Å: name that "
            "group, raise `symmetry_tolerance`, or write layer group 1") in out
    proc, out, deck = _named(tmp_path / "x", DATA / "slabs" / "graphene_p1.cif", 80, key="layer_group", dim="SLAB")
    assert proc.returncode == 0 and deck is not None, out


# --- F456-214: a deck refused at the default says nothing about how it was written --------------------------
def test_a_refused_chain_deck_is_not_said_to_be_written(tmp_path):
    """chain_sym is the zigzag chain in a Pm cell (space group 6), which manual Appendix A.3 maps to three
    POLYMER groups: at the default (``low_dim_symmetry: NONE``) the deck is refused as in 1.1.6, and the line
    naming the rod group found, which ends "written without symmetry", is not printed for a deck that is not
    written."""
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(WHOLE / "chain_sym.cif", folder / "chain_sym.cif")
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality="POLYMER")
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", cwd=folder, env=env(tmp_path), stdin=None)
    out = " ".join((proc.stdout + proc.stderr).split())
    assert not list(folder.glob("*.d12")), out
    assert "space group 6 has no unambiguous POLYMER group in manual Appendix A.3" in out
    assert "Rod group 30" not in out and NONE_TAIL not in out
