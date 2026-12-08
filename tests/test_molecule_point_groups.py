"""MOLECULE decks in the point group MACE finds, through ``mace convert`` as a subprocess.

A closed-shell molecule whose symmetry is exact is written in CRYSTAL's point group for it: the deck lists
only the symmetry-unique atoms, on CRYSTAL's axes for that group, and the log names the group and the
move. ``low_dim_symmetry: NONE`` writes the deck MACE wrote before (every atom, point group 1); a named
``point_group`` wins. Open-shell molecules, single atoms, nearly symmetric molecules and decks with
settings on single atoms are written without symmetry, each with one line that says why.

The molecules: ``tests/data/lowdim_groups/molecules/NAME.cif``, each a P1 box of 15 Å with the molecule
turned by a fixed rotation and moved off the origin; ``molecules.json`` holds the coordinates before that.

Sources of the expected values:

* S3: what CRYSTAL23 printed. ``tests/data/lowdim_groups/crystal/rm_NAME.txt`` (the group number and the
  atom counts of 15 molecules entered by hand in that group, geometry-test runs) and
  ``tests/data/lowdim_groups/c12/NAME_C.txt`` (the decks MACE writes here, run by CRYSTAL23: the group,
  "ATOMS IN THE ASYMMETRIC UNIT u - ATOMS IN THE UNIT CELL: n" and the atoms it built).
* S7: orders of the point groups by hand from the International Tables' point-group tables (T_d 24, O_h 48,
  D_6h 24, D_3h 12, D_3d 12, D_2d 8, D_2h 8, C_3v 6, C_2v 4, C_2h 4, C_2 2, I_h 120), and the unique-atom
  counts by hand from each molecule's shape (methane: C and one H; benzene: one C and one H; ...).
* The decks MACE wrote before: ``molecules/base/NAME.deck``, written from the same CIFs and options by the
  commit before point groups were used (1f2039b84).
"""
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase", reason="CIF reading needs ase")
pytest.importorskip("spglib", reason="the converter's symmetry step needs spglib")

from helpers import REPO_ROOT, mace_env, run_mace  # noqa: E402
from mace.utils import lowdim_groups as lg  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "lowdim_groups"
MOLS = json.loads((DATA / "molecules" / "molecules.json").read_text())["molecules"]
CONFIG = REPO_ROOT / "mace" / "codes" / "crystal" / "d12" / "example_configs" / "3c_composite.json"
#: the closed-shell molecules with exact symmetry: name -> (CRYSTAL's group, Schoenflies as printed, unique
#: atoms, atoms). Groups and counts: S3, crystal/rm_NAME.txt ("POINT  GROUP  N. 44", "ATOMS IN THE ASYMMETRIC
#: UNIT    2 - ATOMS IN THE UNIT CELL:    5", ...); the linear ones are written in the subgroup on z.
SYMMETRIC = {
    "water": (15, "C_2v", 2, 3), "ammonia": (29, "C_3v", 2, 4), "methane": (44, "T_d", 2, 5),
    "urea": (15, "C_2v", 5, 8), "ethylene": (16, "D_2h", 2, 6), "allene": (22, "D_2d", 3, 7),
    "ethane": (31, "D_3d", 2, 8), "bf3": (38, "D_3h", 2, 4), "benzene_x": (40, "D_6h", 2, 12),
    "benzene_60": (40, "D_6h", 2, 12), "sf6": (45, "O_h", 2, 7), "dce": (11, "C_2h", 3, 6),
    "h2o2": (5, "C_2", 2, 4), "co2": (16, "D_2h, a subgroup of the linear molecule's D_∞h", 2, 3),
    "co": (15, "C_2v, a subgroup of the linear molecule's C_∞v", 2, 2),
}
AXES_NOTE = "Coordinates and tensor components in the output refer to these axes."
NONE_TAIL = "written without symmetry; set `low_dim_symmetry: AUTO` to use it"
OPEN_SHELL = "open-shell: written without symmetry so the state may lower it; name `point_group` to force it"


def env(tmp):
    """Nothing is written outside ``tmp``."""
    return mace_env(tmp, XDG_DATA_HOME=str(tmp / "data"), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"),
                    MACE_CONFIG_DIR=str(tmp / "config"))


def convert(tmp, name, *flags, **changes):
    """Convert ``molecules/<name>.cif`` as a MOLECULE; (process, output on one line, deck path or None)."""
    folder = tmp / "work"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(DATA / "molecules" / f"{name}.cif", folder)
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality="MOLECULE")
    data["configuration"].update(changes)
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", *flags, cwd=folder, env=env(tmp),
                    stdin=None)
    decks = sorted(folder.glob("*.d12"))
    return proc, " ".join((proc.stdout + proc.stderr).split()), (decks[0] if decks else None)


def geometry(path):
    """(group, [(Z, x, y, z)], the records as text) of a MOLECULE deck."""
    lines = Path(path).read_text().splitlines()
    assert lines[1].strip() == "MOLECULE", lines[1]
    count = int(lines[3])
    text = lines[4:4 + count]
    return int(lines[2]), [(int(w[0]) % 100, float(w[1]), float(w[2]), float(w[3]))
                           for w in (line.split() for line in text)], text


def distances(numbers, positions):
    """The sorted interatomic distances per pair of elements: the same for two copies of one molecule
    however each is turned and placed."""
    numbers, positions = np.asarray(numbers), np.asarray(positions, float)
    out = {}
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            key = tuple(sorted((int(numbers[i]), int(numbers[j]))))
            out.setdefault(key, []).append(float(np.linalg.norm(positions[i] - positions[j])))
    return {k: np.sort(v) for k, v in out.items()}


def same_molecule(numbers, positions, name, tol=5e-6):
    """The atoms are the source molecule (5e-6 Å: the CIF holds 12 decimals of a 15 Å box, the deck 10)."""
    want = distances(MOLS[name]["numbers"], MOLS[name]["positions"])
    got = distances(numbers, positions)
    assert sorted(np.asarray(numbers).tolist()) == sorted(MOLS[name]["numbers"])
    assert set(got) == set(want)
    for key in want:
        assert len(got[key]) == len(want[key]) and np.abs(got[key] - want[key]).max() < tol, (name, key)


def whole(path):
    """Every atom of the deck: its records expanded by the operations of its group (mace.utils.lowdim_groups,
    each group's operations checked against a CRYSTAL23 run: tests/test_lowdim_finder.py)."""
    group, rows, _ = geometry(path)
    z, xyz = lg.expand("point", group, [r[0] for r in rows], [r[1:] for r in rows])
    return group, rows, list(z), np.asarray(xyz)


# --- the default: the group MACE finds ------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(SYMMETRIC))
def test_a_closed_shell_molecule_is_written_in_its_point_group(tmp_path, name):
    number, symbol, unique, atoms = SYMMETRIC[name]
    proc, out, deck = convert(tmp_path, name)
    assert proc.returncode == 0 and deck is not None, out
    group, rows, z, xyz = whole(deck)
    assert group == number and len(rows) == unique
    assert len(z) == atoms
    same_molecule(z, xyz, name)
    assert (f"Point group {number} ({symbol}) found: {unique} unique atoms of {atoms}. The molecule was moved "
            f"to CRYSTAL's axes: center at the origin") in out
    assert AXES_NOTE in out
    # the center of the molecule (the mean of its atoms) is at the origin
    assert np.abs(xyz.mean(axis=0)).max() < 1e-6


def test_the_line_names_the_group_and_the_move_in_words(tmp_path):
    _, out, _ = convert(tmp_path, "methane")
    assert ("Point group 44 (T_d) found: 2 unique atoms of 5. The molecule was moved to CRYSTAL's axes: center "
            "at the origin, the three S4 axes on x, y and z. " + AXES_NOTE) in out
    _, out, _ = convert(tmp_path / "w", "water")
    assert ("Point group 15 (C_2v) found: 2 unique atoms of 3. The molecule was moved to CRYSTAL's axes: center "
            "at the origin, the twofold axis on z, a mirror plane on xz. " + AXES_NOTE) in out
    _, out, _ = convert(tmp_path / "b", "benzene_x")
    assert ("center at the origin, the sixfold axis on z, a twofold axis on x. " + AXES_NOTE) in out
    _, out, _ = convert(tmp_path / "c", "co2")
    assert "center at the origin, the molecule's axis on z. " + AXES_NOTE in out


def test_the_manual_s_methane_and_urea_decks_from_their_full_molecules(tmp_path):
    """CRYSTAL23 manual, the molecule decks of its test cases: methane in point group 44 with "6 0. 0. 0." and
    "1 0.629 0.629 0.629" (2 records), urea in point group 15 with 5 records. molecules/methane.cif and
    urea.cif hold the full molecules those decks build (crystal/rm_methane.txt, rm_urea.txt: 5 and 8 atoms)."""
    _, out, deck = convert(tmp_path, "methane")
    group, rows, text = geometry(deck)
    assert group == 44 and [r[0] for r in rows] == [6, 1]
    assert rows[0][1:] == (0.0, 0.0, 0.0)
    assert [abs(v) for v in rows[1][1:]] == pytest.approx([0.629] * 3, abs=1e-9)
    assert text[0] == "6 0.0000000000 0.0000000000 0.0000000000 Biso 1.000000 C"      # ten decimals, no -0
    _, out, deck = convert(tmp_path / "u", "urea")
    group, rows, _ = geometry(deck)
    assert group == 15 and sorted(r[0] for r in rows) == [1, 1, 6, 7, 8]
    # the atoms on the twofold axis (C and O) are written exactly on it
    assert all(r[1] == 0.0 and r[2] == 0.0 for r in rows if r[0] in (6, 8))


def test_an_atom_on_a_symmetry_element_is_written_exactly_on_it(tmp_path):
    """Benzene, point group 40: its unique C and H lie on a twofold axis in the plane z = 0. CRYSTAL builds
    extra atoms from a record that is off its element by more than 7.1e-5 Å (crystal/rx_*.txt)."""
    _, _, deck = convert(tmp_path, "benzene_60")
    group, rows, z, xyz = whole(deck)
    assert group == 40 and len(z) == 12
    assert all(r[3] == 0.0 for r in rows)
    ops = lg.point_group_operations(40)
    for r in rows:      # each record is kept by 4 of the 24 operations (site symmetry mm2), to the ten decimals written
        images = ops @ np.array(r[1:])
        assert int((np.abs(images - np.array(r[1:])).max(axis=1) < 1e-9).sum()) == 4


def test_a_spin_polarized_even_electron_molecule_gets_the_group(tmp_path):
    """Spin-polarized is MACE's default; without SPINLOCK or ATOMSPIN the deck is closed shell in this sense."""
    proc, out, deck = convert(tmp_path, "methane", spin_polarized=True)
    assert proc.returncode == 0, out
    assert geometry(deck)[0] == 44 and "Point group 44 (T_d) found: 2 unique atoms of 5." in out


# --- low_dim_symmetry: NONE -----------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(MOLS))
def test_none_writes_the_deck_written_before(tmp_path, name):
    proc, out, deck = convert(tmp_path, name, low_dim_symmetry="NONE")
    assert proc.returncode == 0 and deck is not None, out
    assert deck.read_bytes() == (DATA / "molecules" / "base" / f"{name}.deck").read_bytes()
    if name in SYMMETRIC:
        number, symbol, unique, atoms = SYMMETRIC[name]
        assert f"Point group {number} ({symbol}) found: {unique} unique atoms of {atoms}; {NONE_TAIL}" in out
        assert AXES_NOTE not in out


@pytest.mark.parametrize("flags, changes", [(("--low-dim-symmetry", "none"), {}),
                                            (("--low-dim-symmetry", "none"), {"low_dim_symmetry": "AUTO"}),
                                            (("--low_dim_symmetry", "none"), {})])
def test_the_flag_none(tmp_path, flags, changes):
    """The flag wins over the options file; both spellings of a flag are read."""
    proc, out, deck = convert(tmp_path, "methane", *flags, **changes)
    assert proc.returncode == 0, out
    assert deck.read_bytes() == (DATA / "molecules" / "base" / "methane.deck").read_bytes()
    assert NONE_TAIL in out


def test_the_flag_auto_wins_over_the_options_file(tmp_path):
    proc, out, deck = convert(tmp_path, "methane", "--low-dim-symmetry", "auto", low_dim_symmetry="NONE")
    assert proc.returncode == 0, out
    assert geometry(deck)[0] == 44


def test_a_wrong_value_is_refused(tmp_path):
    proc, out, deck = convert(tmp_path, "methane", low_dim_symmetry="SOMETIMES")
    assert deck is None
    assert "low_dim_symmetry must be one of AUTO, NONE (got 'SOMETIMES')" in out
    proc, out, deck = convert(tmp_path / "p", "methane", point_group=48)
    assert deck is None
    assert "options['point_group'] = 48 is not a MOLECULE group number (1-47, manual Appendix A.4)" in out


def test_a_molecule_without_symmetry_is_written_as_before_and_nothing_is_said(tmp_path):
    """Hydrogen peroxide with one hydrogen 0.3 Å off (its last fraction moved by 0.02 of the 15 Å box): no
    operation and no group within 1e-3 Å, so the log has no new line and the deck is point group 1."""
    folder = tmp_path / "work"
    folder.mkdir()
    lines = (DATA / "molecules" / "h2o2.cif").read_text().splitlines()
    last = lines[-1].split()
    last[-1] = f"{float(last[-1]) + 0.02:.12f}"
    (folder / "bent.cif").write_text("\n".join(lines[:-1] + [" ".join(last)]) + "\n")
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality="MOLECULE")
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", cwd=folder, env=env(tmp_path),
                    stdin=None)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "Point group" not in out and "point group" not in out
    group, rows, _ = geometry(next(folder.glob("*.d12")))
    assert group == 1 and len(rows) == 4


# --- written without symmetry, each with its line -------------------------------------------------------
def group1_with_every_atom(deck, name):
    assert deck.read_bytes() == (DATA / "molecules" / "base" / f"{name}.deck").read_bytes()


def test_an_open_shell_molecule(tmp_path):
    """CH3: 9 electrons (6 + 3 x 1)."""
    proc, out, deck = convert(tmp_path, "ch3")
    assert proc.returncode == 0, out
    group1_with_every_atom(deck, "ch3")
    assert f"Point group 38 (D_3h) found: 2 unique atoms of 4; {OPEN_SHELL}" in out


def test_spinlock_makes_a_deck_open_shell(tmp_path):
    """O2 with SPINLOCK 2 (the triplet): 16 electrons, but the state is open shell."""
    proc, out, deck = convert(tmp_path, "o2", spin_polarized=True, spinlock=2)
    assert proc.returncode == 0, out
    assert geometry(deck)[0] == 1 and len(geometry(deck)[1]) == 2
    assert f"found: 1 unique atom of 2; {OPEN_SHELL}" in out
    proc, out, deck = convert(tmp_path / "s", "o2", spin_polarized=True)
    assert geometry(deck)[0] == 16 and len(geometry(deck)[1]) == 1       # without SPINLOCK: the group


def test_a_charged_molecule(tmp_path):
    """A net charge is planned on the atoms of the molecule (ion_charges): no group, whatever the count."""
    proc, out, deck = convert(tmp_path, "methane", "--net-charge", "1", "--spinlock", "1")
    assert proc.returncode == 0, out
    assert geometry(deck)[0] == 1 and len(geometry(deck)[1]) == 5
    assert ("Point group 44 (T_d) found: 2 unique atoms of 5; charge options are set on single atoms: written "
            "without symmetry") in out


def test_a_single_atom(tmp_path):
    proc, out, deck = convert(tmp_path, "ne")
    assert proc.returncode == 0, out
    group1_with_every_atom(deck, "ne")
    assert "Point group: a single atom is always written without symmetry" in out


def test_a_nearly_symmetric_molecule_names_the_nearest_group(tmp_path):
    """Ammonia with one hydrogen moved by (2, 2, 2)e-4 Å (3.5e-4 Å): no operation at 1e-5 Å. The misfit of
    C_3v is the largest distance of an atom from its image: between 1e-4 and 5e-4 Å by construction."""
    proc, out, deck = convert(tmp_path, "nh3_near")
    assert proc.returncode == 0, out
    group1_with_every_atom(deck, "nh3_near")
    found = re.search(r"Point group: no symmetry within 1e-05 Å; nearest: C_3v, off by (0\.\d{4}) Å: written "
                      r"without symmetry \(symmetrize the structure to use the group\)", out)
    assert found, out
    assert 1e-4 <= float(found.group(1)) <= 5e-4


def test_a_larger_symmetry_tolerance_does_not_widen_what_is_written(tmp_path):
    """CRYSTAL builds extra atoms from records whose images are more than 7.1e-5 Å apart
    (crystal/rx_*.txt), so the finder works at min(symmetry_tolerance, 7.5e-5 Å): with
    `symmetry_tolerance: 0.01` the ammonia that is off C_3v by 2.2e-4 Å is not written in C_3v (group 29).
    It has one mirror plane within 7.5e-5 Å and is written in that group, every atom within 7.5e-5 Å of
    where the file has it (so no distance changes by more than 1.5e-4 Å)."""
    proc, out, deck = convert(tmp_path, "nh3_near", symmetry_tolerance=0.01)
    assert proc.returncode == 0, out
    group, rows, z, xyz = whole(deck)
    assert group != 29 and len(z) == 4
    assert lg.group_symbols("point", group)[1] == "C_s" and len(rows) == 3
    same_molecule(z, xyz, "nh3_near", tol=1.5e-4)
    assert f"Point group {group} (C_s) found: 3 unique atoms of 4." in out


def test_a_fivefold_axis_has_no_row(tmp_path):
    proc, out, deck = convert(tmp_path, "c5h5li")
    assert proc.returncode == 0, out
    group1_with_every_atom(deck, "c5h5li")
    assert ("Point group C_5v found: it has no row in CRYSTAL's table of point groups (an axis of order 5 or "
            "above 6): written without symmetry") in out


def test_the_icosahedral_groups_only_when_named(tmp_path):
    """I_h: 120 operations (S7); 12 atoms on the fivefold axes are one orbit."""
    proc, out, deck = convert(tmp_path, "he12")
    assert proc.returncode == 0, out
    group1_with_every_atom(deck, "he12")
    assert ("Point group 47 (I_h) found: 1 unique atom of 12; CRYSTAL's icosahedral groups are used only when "
            "named: written without symmetry; set `point_group: 47` to use it") in out
    proc, out, deck = convert(tmp_path / "n", "he12", point_group=47)
    assert proc.returncode == 0, out
    group, rows, z, xyz = whole(deck)
    assert group == 47 and len(rows) == 1 and len(z) == 12
    same_molecule(z, xyz, "he12")


def test_fixed_atoms_and_site_states(tmp_path):
    proc, out, deck = convert(tmp_path, "methane", optimization_settings={"fixed_atoms": [1]})
    assert proc.returncode == 0, out
    assert geometry(deck)[0] == 1 and len(geometry(deck)[1]) == 5
    assert ("Point group 44 (T_d) found: 2 unique atoms of 5; fixed atoms are set on single atoms: written "
            "without symmetry") in out


def test_symmetry_handling_p1(tmp_path):
    proc, out, deck = convert(tmp_path, "methane", symmetry_handling="P1")
    assert proc.returncode == 0, out
    # the deck's name and title say P1; its geometry block is the one written before
    assert deck.read_text().splitlines()[1:9] == \
        (DATA / "molecules" / "base" / "methane.deck").read_text().splitlines()[1:9]
    assert ("Point group 44 (T_d) found: 2 unique atoms of 5; symmetry handling is P1: written without "
            "symmetry") in out


def test_starting_spins_keep_group_1(tmp_path):
    proc, out, deck = convert(tmp_path, "o2", "--atomspin", "O1=1", "--atomspin", "O2=-1", spin_polarized=True)
    assert proc.returncode == 0, out
    assert geometry(deck)[0] == 1 and len(geometry(deck)[1]) == 2
    assert "starting spins are set on single atoms: written without symmetry" in out


def test_an_unproved_group_is_not_written(monkeypatch):
    """A group whose operations no CRYSTAL run confirmed is never written (in process: the set of proved
    groups is emptied)."""
    from ase.io import read
    from mace.codes.crystal.d12 import NewCifToD12 as n2d
    atoms = read(DATA / "molecules" / "methane.cif")
    monkeypatch.setattr(lg, "POINT_GROUP_PROVED", frozenset({1}))
    choice = n2d.molecule_point_group(atoms.numbers.tolist(), list(atoms.get_chemical_symbols()),
                                      atoms.positions.tolist(), {"dimensionality": "MOLECULE"})
    assert choice.number == 1 and choice.refusal is None
    assert choice.lines == ["Point group 44 (T_d) found: 2 unique atoms of 5; CRYSTAL's operations for this "
                            "group are not checked (" + lg.PROVED_WITH + "): written without symmetry"]


# --- a named group ---------------------------------------------------------------------------------------
def test_a_named_group_is_honored_for_an_open_shell(tmp_path):
    proc, out, deck = convert(tmp_path, "ch3", point_group=38)
    assert proc.returncode == 0, out
    group, rows, z, xyz = whole(deck)
    assert group == 38 and len(rows) == 2 and len(z) == 4
    same_molecule(z, xyz, "ch3")
    assert "Point group 38 (D_3h) found: 2 unique atoms of 4. The molecule was moved" in out


def test_the_flag_names_a_group(tmp_path):
    proc, out, deck = convert(tmp_path, "ch3", "--point-group", "38")
    assert proc.returncode == 0, out
    assert geometry(deck)[0] == 38


def test_a_named_subgroup_on_crystal_s_axes(tmp_path):
    """Point group 5 (a twofold axis on z) is a subgroup of methane's T_d on the same axes: 3 unique atoms (C,
    and one H of each pair the axis exchanges), 2 operations (S7)."""
    proc, out, deck = convert(tmp_path, "methane", point_group=5)
    assert proc.returncode == 0, out
    group, rows, z, xyz = whole(deck)
    assert group == 5 and len(rows) == 3 and len(z) == 5
    same_molecule(z, xyz, "methane")
    assert "Point group 5 (C_2) found: 3 unique atoms of 5. The molecule was moved to CRYSTAL's axes" in out


def test_a_named_group_with_settings_on_single_atoms_is_refused(tmp_path):
    proc, out, deck = convert(tmp_path, "methane", "--net-charge", "1", "--spinlock", "1", point_group=44)
    assert deck is None
    assert ("point group 44 (T_d) was named, but charge options are set on single atoms: leave `point_group` "
            "unset (the deck is then written without symmetry)") in out


def test_group_1_named_is_the_deck_written_before(tmp_path):
    proc, out, deck = convert(tmp_path, "methane", point_group=1)
    assert proc.returncode == 0, out
    group1_with_every_atom(deck, "methane")


def test_a_named_group_the_molecule_lacks_is_refused(tmp_path):
    proc, out, deck = convert(tmp_path, "water", point_group=44)
    assert deck is None
    assert ("point group 44 (T_d) was named, but it is not this molecule's symmetry at a tolerance of 1e-05 Å; "
            "MACE found point group 15 (C_2v): name that group, or leave `point_group` unset") in out


# --- the other routes and the other codes ----------------------------------------------------------------
def test_setup_shows_the_point_group_lines():
    """Setup lists the converter's lines about the point group among its messages, as information; so does
    the MCP tool's ``notes`` (it reads them with the same function)."""
    from mace.gui import setup
    used = ("Point group 44 (T_d) found: 2 unique atoms of 5. The molecule was moved to CRYSTAL's axes: center "
            "at the origin, the three S4 axes on x, y and z.")
    log = "\n".join(["Processing ./methane.cif...", used, AXES_NOTE, "[OK] Created ./methane.d12",
                     "Point group: a single atom is always written without symmetry"])
    assert setup.problems_from(log) == [
        {"severity": "info", "source": "Setup", "message": used},
        {"severity": "info", "source": "Setup", "message": AXES_NOTE},
        {"severity": "info", "source": "Setup",
         "message": "Point group: a single atom is always written without symmetry"}]


def test_the_mcp_write_tool(tmp_path):
    """``setup_d12_write`` through the MCP server: the deck in the group with the line in ``notes``; the
    option in its ``options`` argument writes the earlier deck."""
    from test_mcp_server import TRANSPORT, Client
    root = tmp_path / "root"
    root.mkdir()
    shutil.copy(DATA / "molecules" / "methane.cif", root)
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality="MOLECULE")
    client = Client(root, "--transport", TRANSPORT)
    client.initialize()
    try:
        got = client.call("setup_d12_write", {"structure": "methane.cif", "options": data, "output_dir": "auto"})
        assert not got["isError"], got["content"][0]["text"]
        lines = got["structuredContent"]["decks"][0]["text"].splitlines()
        assert lines[1:4] == ["MOLECULE", "44", "2"]
        assert any(n.startswith("Point group 44 (T_d) found: 2 unique atoms of 5.")
                   for n in got["structuredContent"]["notes"])
        data["configuration"]["low_dim_symmetry"] = "NONE"
        got = client.call("setup_d12_write", {"structure": "methane.cif", "options": data, "output_dir": "none"})
        assert not got["isError"], got["content"][0]["text"]
        assert got["structuredContent"]["decks"][0]["text"].splitlines()[1:4] == ["MOLECULE", "1", "5"]
        assert any(n.endswith(NONE_TAIL) for n in got["structuredContent"]["notes"])
    finally:
        assert client.close() == 0


@pytest.mark.parametrize("code, pattern", [("qe", "*.pwi"), ("lammps", "*.data")])
def test_the_other_codes_get_every_atom_where_the_file_has_it(tmp_path, code, pattern):
    """QE and LAMMPS inputs are not written in a point group and the molecule is not turned: methane's five
    atoms, each H as far from C and in the same direction as in the file."""
    from ase.io import read
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(DATA / "molecules" / "methane.cif", folder)
    proc = run_mace("convert", "--code", code, "--batch", "methane.cif", cwd=folder, env=env(tmp_path), stdin=None)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "Point group" not in out
    lines = next(folder.glob(pattern)).read_text().splitlines()
    if code == "qe":
        at = lines.index("CELL_PARAMETERS angstrom")
        cell = np.array([[float(v) for v in ln.split()] for ln in lines[at + 1:at + 4]])
        at = lines.index("ATOMIC_POSITIONS crystal")
        xyz = np.array([[float(v) for v in ln.split()[1:4]] for ln in lines[at + 1:at + 6]]) @ cell
    else:
        at = next(i for i, ln in enumerate(lines) if ln.startswith("Atoms"))
        xyz = np.array([[float(v) for v in ln.split()[4:7]] for ln in lines[at + 2:at + 7]])
    assert len(xyz) == 5
    file = read(folder / "methane.cif").positions
    assert np.abs((xyz[1:] - xyz[0]) - (file[1:] - file[0])).max() < 1e-6


# --- the default route of the cases other tests pin as every-atom decks -----------------------------------
# tests/test_fix_p3b_held_whole.py, tests/test_low_dim_symmetry.py and the listed-change pins
# FP3-whole-structure and PB-SYM-group1 ask for `low_dim_symmetry: NONE` (the every-atom deck is their
# subject). Each of their MOLECULE cases is converted here twice with the same settings, once with NONE and
# once with default options: the default deck's records, expanded by its group's operations, must be the
# every-atom deck's molecule atom for atom (species and position) after the rigid move onto CRYSTAL's axes,
# and the lines about atoms joined across the cell boundary must be the same.
WHOLE = REPO_ROOT / "tests" / "data" / "whole"
LOWDIM = REPO_ROOT / "tests" / "data" / "sym_settings" / "lowdim"
#: id: (CIF, options added, environment, flags, the default deck's group: its number, or its Schoenflies symbol)
#: Groups by hand: water C_2v (15); O2 linear with a center (16); two parallel N2 molecules side by side
#: D_2h (16); two waters joined by a hydrogen bond, every atom in one plane of the file: C_s (the plane is
#: the mirror); water_neg with rejoin off is three atoms far apart in the plane x = 0: C_s; the H-O-H of
#: mol_oh2 and mol_p1 is linear (H at 0.56 and 0.44 of a beside O at 0.5): its subgroup 16; the 24-atom
#: orbit of P m m m: D_2h (16)
TWINS = {
    "water_neg": (WHOLE / "water_neg.cif", {}, {}, (), 15),
    "water_mid": (WHOLE / "water_mid.cif", {}, {}, (), 15),
    "O2_far2": (WHOLE / "O2_far2.cif", {}, {}, (), 16),
    "water_sym": (WHOLE / "water_sym.cif", {}, {}, (), 15),
    "pair_far": (WHOLE / "pair_far.cif", {}, {}, (), 16),
    "pair_far-nearest-options": (WHOLE / "pair_far.cif", {"rejoin": "nearest"}, {}, (), 16),
    "pair_far-nearest-environment": (WHOLE / "pair_far.cif", {}, {"MACE_REJOIN": "nearest"}, (), 16),
    "pair_far-touching-over-environment": (WHOLE / "pair_far.cif", {"rejoin": "touching"},
                                           {"MACE_REJOIN": "nearest"}, (), 16),
    "pair_far-margin": (WHOLE / "pair_far.cif", {"rejoin_margin": 8.7}, {}, (), 16),
    "pair_far-flags": (WHOLE / "pair_far.cif", {"rejoin": "touching"}, {"MACE_REJOIN": "touching"},
                       ("--rejoin", "nearest"), 16),
    "water_pair_hbond": (WHOLE / "water_pair_hbond.cif", {}, {}, (), "C_s"),
    "water_neg-off-options": (WHOLE / "water_neg.cif", {"rejoin": "off"}, {}, (), "C_s"),
    "water_neg-off-environment": (WHOLE / "water_neg.cif", {}, {"MACE_REJOIN": "off"}, (), "C_s"),
    "mol_oh2": (LOWDIM / "mol_oh2.cif", {}, {}, (), 16),
    "mol_cno": (LOWDIM / "mol_cno.cif", {}, {}, (), 16),
    "mol_p1": (LOWDIM / "mol_p1.cif", {}, {}, (), 16),
}


def _twin_run(tmp, cif, options, setting, flags, name):
    from mace.codes.crystal import handoff_in
    from mace.codes.crystal.d12.basis_library import portable_options
    from mace.core.calculation import CalculationSpec
    from mace.methods import dft
    calc = CalculationSpec(method=dft.descriptor("HSE06-D3"), calc_type="SP", code="crystal", settings={})
    work = tmp / name
    work.mkdir()
    shutil.copyfile(cif, work / cif.name)
    (work / "options.json").write_text(json.dumps(dict(portable_options(handoff_in.options_for(calc, "MOLECULE")),
                                                       **options)))
    e = env(tmp)
    for key in ("MACE_REJOIN", "MACE_REJOIN_MARGIN"):
        e.pop(key, None)
    e.update(setting)
    proc = run_mace("convert", "--batch", "--options-file", "options.json", *flags, cwd=work, env=e, stdin=None)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    (deck,) = sorted(work.glob("*.d12"))
    return deck, [" ".join(line.split()) for line in out.splitlines() if "cell boundary" in line]


@pytest.mark.parametrize("case", sorted(TWINS))
def test_the_default_deck_is_the_every_atom_deck_s_molecule(tmp_path, case):
    cif, options, setting, flags, group = TWINS[case]
    plain, said_plain = _twin_run(tmp_path, cif, dict(options, low_dim_symmetry="NONE"), setting, flags, "none")
    auto, said_auto = _twin_run(tmp_path, cif, options, setting, flags, "auto")
    assert said_auto == said_plain
    g1, rows, _ = geometry(plain)
    assert g1 == 1
    got_group, got_rows, z, xyz = whole(auto)
    if isinstance(group, str):          # a group the table has in three orientations (x, y, z)
        assert lg.group_symbols("point", got_group)[1] == group
        group = got_group
    assert got_group == group and len(got_rows) <= len(rows) and len(z) == len(rows)
    numbers = [r[0] for r in rows]
    positions = np.array([r[1:] for r in rows])
    # the rigid move onto CRYSTAL's axes, found again from the every-atom deck (six decimals: 2e-5 Å)
    found = lg.find(positions, numbers, tolerance=2e-5)
    assert found.number == group
    moved = lg.moved_positions(found, positions)
    left = list(range(len(moved)))
    for zi, p in zip(z, xyz):
        d = [float(np.linalg.norm(moved[j] - p)) if numbers[j] == zi else 1e9 for j in left]
        k = int(np.argmin(d))
        assert d[k] < 2e-5, (case, zi, p.tolist(), d[k])
        left.pop(k)
    assert not left


# --- the engine and workflow route (handoff_in) -----------------------------------------------------------
def test_the_hand_off_notes_are_the_converter_s_lines_and_starting_spins_keep_point_group_1(tmp_path):
    """A molecule handed to a CRYSTAL step: without moments its deck is in the point group and the step notes
    are the converter's lines (O2, linear with a center: point group 16, one unique atom of two). With
    starting spins (+1, -1 on the two atoms) ATOMSPIN is numbered on every atom, so the deck stays in point
    group 1: the notes keep the P1 sentence with its reason and say why the group found is not used."""
    import dataclasses
    import test_handoff_structures as h
    h._needs_deck_stack()
    from mace.codes.crystal import handoff_in
    from mace.core.handoff import structure_for_child
    from mace.core.structure import Structure
    bare = Structure.from_cell([8, 8], [[0.0, 0.0, 0.0], [1.2075, 0.0, 0.0]], None, pbc=(False, False, False))
    o2 = structure_for_child(bare, child_code="crystal", parent_code="qe")
    p = handoff_in.prepare(h.crystal_calc(), o2, tmp_path / "plain")
    assert p.notes == ("Point group 16 (D_2h, a subgroup of the linear molecule's D_∞h) found: 1 unique atom of 2. "
                       "The molecule was moved to CRYSTAL's axes: center at the origin, the molecule's axis on z.",
                       AXES_NOTE)
    lines = h.write_crystal(o2, tmp_path / "plain-job").read_text().splitlines()
    assert lines[lines.index("MOLECULE") + 1:lines.index("MOLECULE") + 3] == ["16", "1"]
    spun = structure_for_child(dataclasses.replace(bare, magmoms=(1.0, -1.0)), child_code="crystal",
                               parent_code="qe", magmom_source="site_moments")
    p = handoff_in.prepare(h.crystal_calc(), spun, tmp_path / "spin")
    assert p.atomspin == ((1, 1), (2, -1))
    assert p.notes == ("the CRYSTAL deck is written in P1: a molecule with starting spins is written in point "
                       "group 1, as mace convert does",
                       "Point group 16 (D_2h, a subgroup of the linear molecule's D_∞h) found: 1 unique atom of 2; "
                       "starting spins are set on single atoms: written without symmetry")
    lines = h.write_crystal(spun, tmp_path / "spin-job").read_text().splitlines()
    assert lines[lines.index("MOLECULE") + 1:lines.index("MOLECULE") + 3] == ["1", "2"]
    i = lines.index("ATOMSPIN")
    assert [ln.split() for ln in lines[i + 1:i + 3]] == [["2"], ["1", "1", "2", "-1"]]


# --- GUI Setup (the same CLI questions) -------------------------------------------------------------------
def _setup(tmp_path, answers):
    """One Setup run on methane.cif (mace/gui/setup.py run_setup, as POST /api/setup/run): the result and the
    form rows by id."""
    from mace.gui import setup as S
    d = tmp_path / "src"
    d.mkdir(parents=True)
    shutil.copy(DATA / "molecules" / "methane.cif", d)
    store = {}
    get = lambda k: store.get(json.dumps(k, default=str))                     # noqa: E731
    put = lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v)    # noqa: E731
    body = {"answers": answers, "patches": {}, "preview": True, "json_text": None}
    r = S.run_setup(S.Request(body), "cif2d12", "OPT", tmp_path / "w", d / "methane.cif", "methane.cif",
                    S.source_key("cif2d12", d / "methane.cif"), get, put, None, schema_info=S.schema())
    return r, {f["id"]: f for f in r["form"]}


def test_setup_has_the_row_for_a_molecule_and_shows_the_group_found(tmp_path):
    r, form = _setup(tmp_path / "a", {"dimensionality": "MOLECULE"})
    row = form["low_dim_symmetry"]
    assert (row["label"], row["section"], row["kind"]) == ("Symmetry of the molecule or chain", "Structure", "menu")
    assert not row["changed"] and "point_group" not in form
    lines = r["deck"].splitlines()
    assert lines[lines.index("MOLECULE") + 1:lines.index("MOLECULE") + 3] == ["44", "2"]
    said = [p["message"] for p in r["problems"] if p["severity"] == "info"]
    assert any(m.startswith("Point group 44 (T_d) found: 2 unique atoms of 5.") for m in said), r["problems"]
    # the file starts as the molecule it is (its detected kind), so the row is on the form from the start, not
    # changed; answering 3D writes a 3D deck
    r3, form3 = _setup(tmp_path / "b", {"dimensionality": "CRYSTAL"})
    assert "low_dim_symmetry" in form3 and not form3["low_dim_symmetry"]["changed"]
    assert "CRYSTAL" in r3["deck"].splitlines()[:3]


def test_setup_none_and_a_named_group(tmp_path):
    r, form = _setup(tmp_path / "a", {"dimensionality": "MOLECULE", "low_dim_symmetry":
                                         "NONE - Write every atom where the file has it (point group 1)"})
    assert json.loads(r["json_text"])["low_dim_symmetry"] == "NONE" and form["low_dim_symmetry"]["changed"]
    lines = r["deck"].splitlines()
    assert lines[lines.index("MOLECULE") + 1:lines.index("MOLECULE") + 3] == ["1", "5"]
    r, form = _setup(tmp_path / "b", {"dimensionality": "MOLECULE", "point_group": "5", "low_dim_symmetry":
                                         "Name a point group (1-47, CRYSTAL23 manual Appendix A.4)"})
    assert json.loads(r["json_text"])["point_group"] == 5 and "point_group" in form
    lines = r["deck"].splitlines()
    assert lines[lines.index("MOLECULE") + 1:lines.index("MOLECULE") + 3] == ["5", "3"]


def test_setup_choosing_to_name_a_group_shows_the_row_for_its_number(tmp_path):
    """The first thing a user does is choose "Name a point group": no number is typed yet. The form must
    then hold the row to type it into, and the row the choice was made in. The number's question takes Enter
    as 1 (point group 1: every atom, the deck `NONE` writes), as every value question takes Enter."""
    r, form = _setup(tmp_path / "a", {"dimensionality": "MOLECULE", "low_dim_symmetry":
                                         "Name a point group (1-47, CRYSTAL23 manual Appendix A.4)"})
    assert [p for p in r["problems"] if p["severity"] == "error"] == []
    assert form["point_group"]["label"] == "Point group" and form["point_group"]["kind"] == "value"
    assert form["low_dim_symmetry"]["changed"] and "dimensionality" in form
    lines = r["deck"].splitlines()
    assert lines[lines.index("MOLECULE") + 1:lines.index("MOLECULE") + 3] == ["1", "5"]     # methane: 5 atoms


def test_setup_says_why_a_named_group_is_refused(tmp_path):
    """Methane (T_d) has no C_2v on CRYSTAL's axes for group 15 (its mirror planes are the diagonal ones): the
    converter refuses, and Setup's error is the converter's reason, not its closing line "No D12 file was
    written"."""
    r, form = _setup(tmp_path / "a", {"dimensionality": "MOLECULE", "point_group": "15", "low_dim_symmetry":
                                         "Name a point group (1-47, CRYSTAL23 manual Appendix A.4)"})
    errors = [p["message"] for p in r["problems"] if p["severity"] == "error"]
    assert r["deck"] is None and len(errors) == 1
    assert errors[0].startswith("The CLI wrote no deck: ")
    assert ("Point group 15 (C_2v) was named, but it is not this molecule's symmetry at a tolerance of 1e-05 Å; "
            "MACE found point group 44 (T_d): name that group, or leave `point_group` unset") in errors[0]
    assert "point_group" in form and "low_dim_symmetry" in form


def test_the_interactive_question_for_the_number_takes_enter_as_group_1(monkeypatch, capsys):
    import io
    from mace.codes.crystal.d12 import d12_interactive as di
    monkeypatch.setattr("sys.stdin", io.StringIO("3\n\n"))          # "Name a point group", then Enter
    assert di.ask_molecule_symmetry() == {"point_group": 1}
    assert "Point group number (1-47) [1]: " in capsys.readouterr().out


def test_the_symmetry_hint_takes_crystal_s_rod_and_point_group_numbers():
    """The hint's ranges are CRYSTAL's tables: 99 rod groups (CRYSTAL23 manual Appendix A.3) and 47 point
    groups (Appendix A.4). Both edges of both ranges."""
    from mace.core.structure import StructureError, SymmetryHint
    assert SymmetryHint(point_group=47).point_group == 47 and SymmetryHint(point_group=1).point_group == 1
    assert SymmetryHint(rod_group=99).rod_group == 99 and SymmetryHint(rod_group=1).rod_group == 1
    for kw in ({"point_group": 48}, {"point_group": 0}, {"rod_group": 100}, {"rod_group": 0}):
        with pytest.raises(StructureError, match="^I5: "):
            SymmetryHint(**kw)


# --- which atom of an orbit is listed -----------------------------------------------------------------------
@pytest.mark.parametrize("name, on", [("ammonia", "xz"), ("bf3", "x"), ("benzene_60", "x"), ("water", "yz")])
def test_the_listed_atom_is_on_a_coordinate_plane_or_axis_when_the_orbit_has_one(tmp_path, name, on):
    """Of each orbit the deck lists the atom on a coordinate plane or axis: ammonia's H on the mirror plane xz
    (row 29: the plane holds x), BF3's F and benzene's C and H on the twofold axis x, water's H in the plane
    of the molecule. CRYSTAL23 gave a wrong frequency list for ammonia with another image listed
    (tests/data/lowdim_groups/freq/README.md)."""
    _, _, deck = convert(tmp_path, name)
    _, rows, _ = geometry(deck)
    off_axis = [r for r in rows if abs(r[1]) + abs(r[2]) > 1e-9]            # not on z
    assert off_axis
    for r in off_axis:
        zero = {"x": (2, 3), "xz": (2,), "yz": (1,)}[on]
        assert all(r[k] == 0.0 for k in zero), (name, r)


def test_on_axes_keeps_the_first_atom_of_an_orbit_without_such_an_atom():
    """Hydrogen peroxide (C_2): no atom on the axis or on a coordinate plane, so the first atom of each
    orbit in the file's order stays; methane (T_d): H is on no coordinate plane, C stays at the origin."""
    from ase.io import read
    for name in ("h2o2", "methane"):
        atoms = read(DATA / "molecules" / f"{name}.cif")
        found = lg.find(atoms.positions, atoms.numbers.tolist())
        assert lg.on_axes(found, atoms.positions, atoms.numbers.tolist()).unique == found.unique
    atoms = read(DATA / "molecules" / "ammonia.cif")
    found = lg.find(atoms.positions, atoms.numbers.tolist())
    moved = lg.moved_positions(found, atoms.positions)
    better = lg.on_axes(found, atoms.positions, atoms.numbers.tolist())
    assert len(better.unique) == len(found.unique) == 2
    assert abs(moved[better.unique[1]][1]) < 1e-9                          # the H with y = 0
