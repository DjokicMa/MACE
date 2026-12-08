"""SLAB, POLYMER and MOLECULE decks of CIFs that have symmetry, through ``mace convert`` as a subprocess.

A deck without symmetry (MOLECULE always; SLAB or POLYMER with group 1 named) must list every atom of the
cell. A SLAB deck in a layer group is written only when the slab has that group's operators as CRYSTAL
reads them (its axes and in-plane origin; a z-reversing group's plane on z = 0 or 1/2 of the cell). A
POLYMER deck in a named rod group above 1 gives y and z as distances from the cell origin, and is written
only when the chain's axis runs through it.

Sources of the expected values:

* S1: Wyckoff multiplicities by hand. P m m m: a general position has 8 images, (1/2, 1/2, 1/2) is a
  one-fold site and (x, 1/2, 1/2) a two-fold one. A group with one operation besides the identity doubles
  a general position.
* S3: what CRYSTAL23 built (``tests/data/sym_settings/lowdim/crystal/<run>.testgeom``, 47 TESTGEOM runs;
  ``runs.json`` says for each whether CRYSTAL's atoms are the CIF's). The runs named ``*_116`` and
  ``*_std``, ``l11_turned``, ``l11_shift``, ``l61_z03`` are the decks written before this change: CRYSTAL
  built another structure from each.
* S6: a CIF's own listed operators, applied here by ``orbit`` (independent of MACE, ase and spglib);
  ``expected.json`` holds the slabs' atoms made that way when the CIFs were written.
"""
import itertools
import json
import re
import shutil
from pathlib import Path

import pytest

pytest.importorskip("ase", reason="CIF reading needs ase")
spglib = pytest.importorskip("spglib", reason="layer groups are read with spglib")

from helpers import REPO_ROOT, mace_env, run_mace  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "sym_settings" / "lowdim"
CONFIG = REPO_ROOT / "mace" / "codes" / "crystal" / "d12" / "example_configs" / "3c_composite.json"
EXPECTED = json.loads((DATA / "expected.json").read_text())
RUNS = json.loads((DATA / "crystal" / "runs.json").read_text())
HAS_LAYER = bool(getattr(spglib, "get_symmetry_layerdataset", None) or getattr(spglib, "get_layergroup", None))
needs_layer = pytest.mark.skipif(not HAS_LAYER, reason="this spglib has no layer groups")
#: the layer groups whose axes or origin in CRYSTAL are not those of spglib's standard layer setting
TURNED = (20, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36)
SHIFTED = (52, 54, 62, 64)
EVERY_ATOM = "{kind} deck: every atom of the cell is written ({group} group 1)"
PREFLIGHT = "`mace preflight` shows what CRYSTAL builds"
OFF_AXIS = "the chain's axis is not on the cell origin"
MMM = [s for s in itertools.product((1, -1), repeat=3)]


def env(tmp):
    """Nothing is written outside ``tmp``."""
    return mace_env(tmp, XDG_DATA_HOME=str(tmp / "data"), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"),
                    MACE_CONFIG_DIR=str(tmp / "config"))


def convert(tmp, name, text=None, **changes):
    """Convert one data CIF (or ``text`` as ``<name>.cif``); (process, output, deck path or None)."""
    folder = tmp / "work"
    folder.mkdir(parents=True, exist_ok=True)
    if text is None:
        shutil.copy(DATA / f"{name}.cif", folder)
    else:
        (folder / f"{name}.cif").write_text(text)
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(changes)
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", cwd=folder, env=env(tmp), stdin=None)
    decks = sorted(folder.glob("*.d12"))
    return proc, " ".join((proc.stdout + proc.stderr).split()), (decks[0] if decks else None)


def geometry(path):
    """(keyword, group, cell numbers, [(Z, u, v, w)]) of a low-dimensional deck's geometry block."""
    lines = Path(path).read_text().splitlines()
    kind = lines[1].strip()
    assert kind in ("SLAB", "POLYMER", "MOLECULE"), kind
    at = 3 if kind == "MOLECULE" else 4
    cell = [] if kind == "MOLECULE" else [float(v) for v in lines[3].split()]
    count = int(lines[at])
    rows = [(int(w[0]) % 100, float(w[1]), float(w[2]), float(w[3]))
            for w in (line.split() for line in lines[at + 1:at + 1 + count])]
    return kind, int(lines[2]), cell, rows


def crystal_atoms(run, folder=DATA / "crystal"):
    """(Z, u, v, w) of every atom CRYSTAL built: the cell's table, or for a centered slab the table in
    the crystallographic cell with its centering copies."""
    lines = (Path(folder) / f"{run}.testgeom").read_text().splitlines()
    tables = {}
    for i, line in enumerate(lines):
        key = ("cell" if "ATOMS IN THE ASYMMETRIC UNIT" in line else
               "centered" if "COORDINATES IN THE CRYSTALLOGRAPHIC CELL" in line else None)
        if key:
            rows, j = [], i + 3
            while j < len(lines) and re.match(r"\s+\d+ [TF]\s+\d+", lines[j]):
                w = lines[j].split()
                rows.append((int(w[2]) % 100, float(w[4]), float(w[5]), float(w[6])))
                j += 1
            tables[key] = rows
    if "centered" in tables:
        return tables["centered"] + [(z, x + 0.5, y + 0.5, h) for z, x, y, h in tables["centered"]]
    return tables["cell"]


def same(a, b, periodic, tol=1e-4):
    """Two atom lists as sets: elements equal, coordinates equal (modulo 1 where ``periodic``)."""
    if len(a) != len(b):
        return False
    left = list(b)
    for atom in a:
        hit = [i for i, other in enumerate(left) if atom[0] == other[0] and all(
            (abs((atom[k] - other[k] + 0.5) % 1 - 0.5) if periodic[k - 1] else abs(atom[k] - other[k])) < tol
            for k in (1, 2, 3))]
        if not hit:
            return False
        left.pop(hit[0])
    return True


def same_up_to_a_shift(a, b, periodic):
    """Equal after one common translation along the directions that are not periodic (a free origin)."""
    if same(a, b, periodic):
        return True
    free = [k for k in (1, 2, 3) if not periodic[k - 1]]
    for other in b:
        if other[0] != a[0][0] or len(a) != len(b):
            continue
        moved = [tuple(v + (other[k] - a[0][k] if k in free else 0.0) if k else v for k, v in enumerate(atom))
                 for atom in a]
        if same(moved, b, periodic):
            return True
    return False


def orbit(seeds, operations):
    """S6: every image of the seeds (Z, u, v, w) under ``operations`` (functions of u, v, w), each once."""
    out = []
    for z, *p in seeds:
        for f in operations:
            q = (z,) + tuple(f(*p))
            if not any(same([q], [o], (False, False, False), 1e-9) for o in out):
                out.append(q)
    return out


# the sources, by their own operators (S6); Angstrom where a direction is not periodic
MOL_OH2 = orbit([(8, 0.0, 0.0, 0.0), (1, 0.06 * 15, 0.0, 0.0)], [lambda x, y, z, s=s: (s[0] * x, s[1] * y, s[2] * z) for s in MMM])
MOL_CNO = orbit([(6, 0.03 * 15, 0.06 * 15, 0.08 * 15), (7, -0.06 * 15, 0.02 * 15, 0.11 * 15), (8, 0.07 * 15, -0.09 * 15, 0.05 * 15)],
                [lambda x, y, z, s=s: (s[0] * x, s[1] * y, s[2] * z) for s in MMM])
# rod3.cif: C (0.1, 0.97, 0.02), N (0.3, 0.08, 0.05), O (0.62, 0.04, 0.93) in a 3.1 x 15 x 15 cell with x,y,z and
# x,-y,-z: about the axis C is at y = -0.03 x 15 = -0.45, z = 0.30; O at y = 0.60, z = -0.07 x 15 = -1.05
CHAIN = orbit([(6, 0.1, -0.45, 0.30), (7, 0.3, 1.20, 0.75), (8, 0.62, 0.60, -1.05)],
              [lambda x, y, z: (x, y, z), lambda x, y, z: (x, -y, -z)])
# l11_ok.cif: three atoms and the mirror perpendicular to a
SLAB11 = [tuple(a) for a in EXPECTED["l11_ok"]["atoms"]]


def source(name):
    return [tuple(a) for a in EXPECTED[name]["atoms"]]


# ---- case 10: decks without symmetry list every atom ---------------------------------------------------------

def test_a_molecule_deck_of_a_symmetric_cif_lists_every_atom(tmp_path):
    proc, out, deck = convert(tmp_path, "mol_oh2", dimensionality="MOLECULE", low_dim_symmetry="NONE")
    assert proc.returncode == 0 and deck is not None, out
    kind, group, _cell, rows = geometry(deck)
    assert (kind, group) == ("MOLECULE", 1)
    assert len(rows) == 3, "S1: O on the one-fold site and H on a two-fold one of P m m m"
    oxygen = next(r for r in rows if r[0] == 8)
    lengths = sorted(sum((r[k] - oxygen[k]) ** 2 for k in (1, 2, 3)) ** 0.5 for r in rows if r[0] == 1)
    assert lengths == pytest.approx([0.9, 0.9], abs=1e-6), "0.06 x 15 A on both sides of the oxygen"
    assert same_up_to_a_shift(rows, MOL_OH2, (False, False, False))
    assert EVERY_ATOM.format(kind="MOLECULE", group="point") in out


def test_a_molecule_on_general_positions(tmp_path):
    proc, out, deck = convert(tmp_path, "mol_cno", dimensionality="MOLECULE", low_dim_symmetry="NONE")
    assert proc.returncode == 0 and deck is not None, out
    rows = geometry(deck)[3]
    assert len(rows) == 24, "S1: three sites x the 8 images of a general position of P m m m"
    assert same_up_to_a_shift(rows, MOL_CNO, (False, False, False))


@pytest.mark.parametrize("name, changes, kind, group, want, periodic", [
    ("l11_ok", dict(dimensionality="SLAB", layer_group=1), "SLAB", "layer", SLAB11, (True, True, False)),
    ("rod3", dict(dimensionality="POLYMER", rod_group=1), "POLYMER", "rod", CHAIN, (True, False, False)),
])
def test_a_group_1_deck_named_on_a_symmetric_cif_lists_every_atom(tmp_path, name, changes, kind, group, want, periodic):
    proc, out, deck = convert(tmp_path, name, **changes)
    assert proc.returncode == 0 and deck is not None, out
    got = geometry(deck)
    assert got[:2] == (kind, 1)
    assert len(got[3]) == 6, "S1: three sites x two operations"
    assert same_up_to_a_shift(got[3], want, periodic)
    assert EVERY_ATOM.format(kind=kind, group=group) in out


def test_a_molecule_without_symmetry_gets_the_deck_it_always_got(tmp_path):
    proc, out, deck = convert(tmp_path, "mol_p1", dimensionality="MOLECULE", low_dim_symmetry="NONE")
    assert proc.returncode == 0 and deck is not None, out
    assert deck.read_text() == (DATA / "base" / "mol_p1.d12").read_text()
    assert "every atom of the cell is written" not in out


# ---- case 11: SLAB in a layer group ------------------------------------------------------------------------

WRITTEN = [("l11_ok", 11), ("l11_higher", 11), ("l61_half", 61)] + [(f"l{n}_cry", n) for n in TURNED + SHIFTED]


@needs_layer
@pytest.mark.parametrize("name, group", WRITTEN)
def test_a_slab_on_its_groups_axes_gets_the_deck_it_always_got(tmp_path, name, group):
    """Among them the p4/mmm slab centered on z = 1/2 (a z-reversing group measures z from 0 or 1/2), a slab
    of higher symmetry (p m m 2) whose file lists the two operators of the named group 11 (run l11_higher), and
    the fifteen groups whose axes in CRYSTAL are not spglib's standard ones, each on CRYSTAL's axes."""
    proc, out, deck = convert(tmp_path, name, dimensionality="SLAB", layer_group=group)
    assert proc.returncode == 0 and deck is not None, out
    assert deck.read_text() == (DATA / "base" / f"{name}.d12").read_text()
    assert "did not check" not in out


@needs_layer
def test_a_turned_slab_is_refused(tmp_path):
    """The mirror perpendicular to b under layer group 11 (p m 1 1, mirror perpendicular to a): CRYSTAL
    built another slab from the deck written before (run l11_turned)."""
    assert not RUNS["l11_turned"]["is_source"]
    proc, out, deck = convert(tmp_path, "l11_turned", dimensionality="SLAB", layer_group=11)
    assert proc.returncode != 0 and deck is None, out
    assert "is turned against the axes of layer group 11" in out
    assert re.search(r"a' = -?b, b' = -?a", out), out
    assert "or write layer group 1" in out


@needs_layer
def test_a_shifted_slab_is_refused(tmp_path):
    """The mirror at x = 1/4 under layer group 11 (run l11_shift): the group's mirrors are at 0 and 1/2."""
    assert not RUNS["l11_shift"]["is_source"]
    proc, out, deck = convert(tmp_path, "l11_shift", dimensionality="SLAB", layer_group=11)
    assert proc.returncode != 0 and deck is None, out
    assert "is shifted against the origin of layer group 11" in out
    assert re.search(r"origin moved by \((1/4|3/4), 0, 0\)", out), out


@needs_layer
@pytest.mark.parametrize("group", TURNED + SHIFTED)
def test_spglibs_standard_setting_of_the_fifteen_groups_is_refused(tmp_path, group):
    """CRYSTAL built another slab from each of these decks (runs l<n>_std); the same structure on CRYSTAL's
    axes is written (the case above, runs l<n>_cry)."""
    assert not RUNS[f"l{group}_std"]["is_source"] and RUNS[f"l{group}_cry"]["is_source"]
    proc, out, deck = convert(tmp_path, f"l{group}_std", dimensionality="SLAB", layer_group=group)
    assert proc.returncode != 0 and deck is None, out
    word = "is turned against the axes" if group in TURNED else "is shifted against the origin"
    assert f"{word} of layer group {group}" in out, out
    assert ("a' = " in out) if group in TURNED else ("origin moved by (" in out)


@needs_layer
def test_another_group_than_the_named_one_is_refused(tmp_path):
    proc, out, deck = convert(tmp_path, "l11_ok", dimensionality="SLAB", layer_group=27)
    assert proc.returncode != 0 and deck is None, out
    assert "layer group 27 was named, but this slab is layer group 11 (pm11)" in out


@needs_layer
def test_a_subgroup_named_on_a_file_that_lists_the_higher_group(tmp_path):
    """Layer group 11 named on a p m m 2 slab whose file lists all four operators: the records are the unit
    of p m m 2. On general positions they are 3 of the 6 atoms group 11 needs (12 atoms in the slab, S1:
    3 sites x 4 operations): refused. With every atom on the mirrors perpendicular to b the same records are
    group 11's unit as well: written, the deck CRYSTAL built the slab from (run l11_higher)."""
    more = "'-x,y,z'\n'x,-y,z'\n'-x,-y,z'"
    text = (DATA / "l11_ok.cif").read_text().replace("'-x,y,z'", more)
    assert "'-x,-y,z'" in text
    proc, out, deck = convert(tmp_path, "l23_general", text=text, dimensionality="SLAB", layer_group=11)
    assert proc.returncode != 0 and deck is None, out
    assert "layer group 11 was named, but this slab is layer group 23 (pmm2)" in out
    text = (DATA / "l11_higher.cif").read_text().replace("'-x,y,z'", more)
    proc, out, deck = convert(tmp_path / "special", "l23_special", text=text, dimensionality="SLAB", layer_group=11)
    assert proc.returncode == 0 and deck is not None, out
    assert geometry(deck) == geometry(DATA / "crystal" / "l11_higher.deck")


@needs_layer
def test_a_z_reversing_slab_off_its_plane_is_refused(tmp_path):
    """p4/mmm centered on z = 0.3 (run l61_z03: CRYSTAL built another slab); on z = 1/2 it is written."""
    assert not RUNS["l61_z03"]["is_source"] and RUNS["l61_half"]["is_source"]
    proc, out, deck = convert(tmp_path, "l61_z03", dimensionality="SLAB", layer_group=61)
    assert proc.returncode != 0 and deck is None, out
    assert "the layer is not centered on z = 0 or 1/2 of the cell" in out


def slab_distances(rows, a, b):
    """Every pair of atoms (Z, u, v, z in Angstrom) of a slab with a square cell: the two elements and the
    shortest distance in Angstrom, the slab periodic along a and b."""
    out = []
    for (z1, *p), (z2, *q) in itertools.combinations(rows, 2):
        dx = ((p[0] - q[0] + 0.5) % 1 - 0.5) * a
        dy = ((p[1] - q[1] + 0.5) % 1 - 0.5) * b
        out.append((min(z1, z2), max(z1, z2), round((dx * dx + dy * dy + (p[2] - q[2]) ** 2) ** 0.5, 4)))
    return sorted(out)


# p4mm_shifted.cif (a = b = 6.1, c = 20): three atoms and its eight listed operators, p4mm about (1/4, 1/4)
P4MM_SHIFTED = orbit([(6, 0.421, 0.543, 0.50 * 20), (7, 0.662, 0.317, 0.52 * 20), (8, 0.983, 0.121, 0.55 * 20)],
                     [lambda x, y, z: (x, y, z), lambda x, y, z: (0.5 - x, 0.5 - y, z),
                      lambda x, y, z: (0.5 - y, x, z), lambda x, y, z: (y, 0.5 - x, z),
                      lambda x, y, z: (x, 0.5 - y, z), lambda x, y, z: (0.5 - x, y, z),
                      lambda x, y, z: (y, x, z), lambda x, y, z: (0.5 - y, 0.5 - x, z)])


@needs_layer
def test_the_automatic_maps_shifted_slab_is_written_in_layer_group_1(tmp_path):
    """Space group 99 maps to layer group 55 (p4mm), which keeps z free; this slab is p4mm about (1/4, 1/4),
    off the group's in-plane origin, so it is written in layer group 1 with every atom and the note."""
    proc, out, deck = convert(tmp_path, "p4mm_shifted", dimensionality="SLAB")
    assert proc.returncode == 0 and deck is not None, out
    assert (f"Note: {deck.name}: written in layer group 1 (its atoms are off layer group 55's origin); "
            "--layer-group N sets the group.") in out
    assert "this structure sits" not in out and "Aborting" not in out
    kind, group, cell, rows = geometry(deck)
    assert (kind, group) == ("SLAB", 1) and cell == pytest.approx([6.1, 6.1, 90.0])
    assert len(rows) == len(P4MM_SHIFTED) == 24, "S1: three general positions x the 8 operations of p4mm"
    assert slab_distances(rows, 6.1, 6.1) == slab_distances(P4MM_SHIFTED, 6.1, 6.1)


def test_the_automatic_maps_shifted_slab_without_layer_groups_keeps_its_refusal(tmp_path):
    """With no layer groups in spglib the origin cannot be checked against CRYSTAL's: the refusal stays."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(
        "import spglib\n"
        "for name in ('get_symmetry_layerdataset', 'get_layergroup'):\n"
        "    if hasattr(spglib, name):\n"
        "        delattr(spglib, name)\n")
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(DATA / "p4mm_shifted.cif", folder)
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality="SLAB")
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", cwd=folder,
                    env=dict(env(tmp_path), PYTHONPATH=str(site)), stdin=None)
    out = " ".join((proc.stdout + proc.stderr).split())
    assert proc.returncode != 0 and not list(folder.glob("*.d12")), out
    assert "maps to SLAB group 55" in out and "this structure sits 0.2500 (fractional) away from it" in out


@needs_layer
def test_a_group_outside_the_proved_table_is_written_with_a_warning(tmp_path, monkeypatch, capsys):
    """No refusal for a group whose axes CRYSTAL has not shown: the deck is written as before, with one line."""
    from mace.codes.crystal.d12 import NewCifToD12 as converter
    from mace.utils import setting
    monkeypatch.setattr(setting, "LAYER_SETTING_PROVED", {})
    data = converter.parse_cif(str(DATA / "l11_turned.cif"))
    refusal, warning = converter.layer_deck_check(dict(data, cell_atoms=(list(data["atomic_numbers"]),
                                                  [list(p) for p in data["positions"]])), 11, 1e-5)
    assert refusal is None
    assert warning == ("layer group 11 as named: MACE did not check its axes (CRYSTAL's axes for this group are "
                       "not in MACE's table); `mace preflight` shows what CRYSTAL builds")


def test_without_layer_groups_in_spglib_the_deck_is_written_with_a_warning(tmp_path, monkeypatch):
    from mace.codes.crystal.d12 import NewCifToD12 as converter
    monkeypatch.delattr(spglib, "get_layergroup", raising=False)
    monkeypatch.delattr(spglib, "get_symmetry_layerdataset", raising=False)
    data = converter.parse_cif(str(DATA / "l11_turned.cif"))
    refusal, warning = converter.layer_deck_check(dict(data, cell_atoms=(list(data["atomic_numbers"]),
                                                  [list(p) for p in data["positions"]])), 11, 1e-5)
    assert refusal is None and "MACE did not check its axes (this spglib has no layer groups)" in warning


# ---- case 12: POLYMER in a named rod group above 1 ---------------------------------------------------------

def test_a_rod_group_deck_measures_y_and_z_from_the_origin(tmp_path):
    proc, out, deck = convert(tmp_path, "rod3", dimensionality="POLYMER", rod_group=3)
    assert proc.returncode == 0 and deck is not None, out
    kind, group, cell, rows = geometry(deck)
    assert (kind, group, cell) == ("POLYMER", 3, [3.1])
    # hand: y = -0.03 b = -0.45 (written 14.55 before), z = -0.07 c = -1.05 (written 13.95 before)
    assert rows == [(6, 0.1, -0.45, 0.30), (7, 0.3, 1.20, 0.75), (8, 0.62, 0.60, -1.05)]
    assert PREFLIGHT in out


def test_a_chain_on_the_origin_gets_the_deck_it_always_got(tmp_path):
    proc, out, deck = convert(tmp_path, "rod3_pos", dimensionality="POLYMER", rod_group=3)
    assert proc.returncode == 0 and deck is not None, out
    assert deck.read_text() == (DATA / "base" / "rod3_pos.d12").read_text()


def test_a_chain_on_the_cell_center_is_refused(tmp_path):
    """The same chain on y = z = 1/2: its twofold axis maps the origin onto a lattice point, yet CRYSTAL
    built another chain from the deck written before (run rod3_half_116)."""
    assert not RUNS["rod3_half_116"]["is_source"]
    proc, out, deck = convert(tmp_path, "rod3_half", dimensionality="POLYMER", rod_group=3)
    assert proc.returncode != 0 and deck is None, out
    assert OFF_AXIS in out and "or write rod group 1" in out


def test_a_chain_whose_axis_is_a_quarter_cell_off_is_refused(tmp_path):
    text = (DATA / "rod3.cif").read_text().replace("'x,-y,-z'", "'x,-y+1/2,-z'")
    assert "-y+1/2" in text
    proc, out, deck = convert(tmp_path, "rod3_quarter", text=text, dimensionality="POLYMER", rod_group=3)
    assert proc.returncode != 0 and deck is None, out
    assert OFF_AXIS in out


# ---- case 13: against CRYSTAL (S3) -------------------------------------------------------------------------

FIX_RUNS = {"mol_oh2_fix": ("mol_oh2", dict(dimensionality="MOLECULE", low_dim_symmetry="NONE"), MOL_OH2,
                            (False, False, False), True),
            "mol_cno_fix": ("mol_cno", dict(dimensionality="MOLECULE", low_dim_symmetry="NONE"), MOL_CNO,
                            (False, False, False), True),
            "rod3_fix": ("rod3", dict(dimensionality="POLYMER", rod_group=3), CHAIN, (True, False, False), False),
            "rod1_fix": ("rod3", dict(dimensionality="POLYMER", rod_group=1), CHAIN, (True, False, False), True),
            "slab1_fix": ("l11_ok", dict(dimensionality="SLAB", layer_group=1), SLAB11, (True, True, False), True),
            "l11_ok": ("l11_ok", dict(dimensionality="SLAB", layer_group=11), SLAB11, (True, True, False), True),
            "l11_higher": ("l11_higher", dict(dimensionality="SLAB", layer_group=11), None, (True, True, False), True),
            "l61_half": ("l61_half", dict(dimensionality="SLAB", layer_group=61), None, (True, True, False), False)}
FIX_RUNS.update({f"l{n}_cry": (f"l{n}_cry", dict(dimensionality="SLAB", layer_group=n), None, (True, True, False), False)
                 for n in TURNED + SHIFTED})
OLD_RUNS = {"mol_oh2_116": MOL_OH2, "mol_cno_116": MOL_CNO, "rod3_116": CHAIN, "rod3_half_116": CHAIN,
            "rod1_116": CHAIN, "slab1_116": SLAB11, "l11_turned": None, "l11_shift": None, "l61_z03": None}
OLD_RUNS.update({f"l{n}_std": None for n in TURNED + SHIFTED})


def test_every_recorded_run_is_named():
    assert set(RUNS) == set(FIX_RUNS) | set(OLD_RUNS) and len(RUNS) == 47


@needs_layer
@pytest.mark.parametrize("run", sorted(FIX_RUNS))
def test_the_deck_written_now_is_the_deck_crystal_built_the_structure_from(tmp_path, run):
    name, changes, want, periodic, free = FIX_RUNS[run]
    want = want if want is not None else source(RUNS[run]["cif"])
    built = crystal_atoms(run)
    assert RUNS[run]["is_source"] and len(built) == RUNS[run]["built"] == len(want)
    assert same_up_to_a_shift(built, want, periodic) if free else same(built, want, periodic)
    proc, out, deck = convert(tmp_path, name, **changes)
    assert proc.returncode == 0 and deck is not None, out
    ran = geometry(DATA / "crystal" / f"{run}.deck")
    got = geometry(deck)
    assert got[:3] == ran[:3]
    assert len(got[3]) == len(ran[3]) and all(a[0] == b[0] and a[1:] == pytest.approx(b[1:], abs=1e-6)
                                              for a, b in zip(got[3], ran[3]))


@pytest.mark.parametrize("run", sorted(OLD_RUNS))
def test_the_decks_written_before_gave_crystal_another_structure(run):
    want = OLD_RUNS[run] if OLD_RUNS[run] is not None else source(RUNS[run]["cif"])
    built = crystal_atoms(run)
    periodic = (False, False, False) if run.startswith("mol") else (True, False, False) if run.startswith("rod") \
        else (True, True, False)
    assert not RUNS[run]["is_source"] and len(built) == RUNS[run]["built"]
    assert not same_up_to_a_shift(built, want, periodic)
