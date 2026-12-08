"""The code-neutral ``scf_density`` rule (``mace.core.kmesh``) against the existing deck writer's rule.

``scf_density(lengths, pbc, space_group, layer_group)`` must equal ``generate_k_points`` (then
``slab_k_points`` for two periodic axes, the call order of ``NewCifToD12.py``) on every cell checked
here: a sweep of lengths and groups, the repository's suite CIFs, one built cell per lattice the
suite lacks, and every corpus deck read with the CRYSTAL reader. The expected values come from those
two existing functions (V2: parity against the existing functions on real cells), plus a few hand
calculations shown in the comments.

The O4 table checks the counting convention PQ-B's writer relies on: spglib's irreducible count of
the deck's mesh, mapped onto the primitive cell (factor i on primitive vector i), against the
``NUMBER OF K POINTS IN THE IBZ`` CRYSTAL printed in the same run, on every corpus output of a
centered non-cubic lattice and on three P-lattice controls.

``d12_constants`` is imported bare, as ``tests/test_slab_kmesh.py`` does (``tests/conftest.py`` puts
``Crystal_d12/`` on ``sys.path``): a move of that module must update this file.
"""
import ast
import itertools
import math
import re
import sys
import time
from pathlib import Path

import pytest

from conftest import REPO_ROOT, TEST_DATA
from mace.codes.crystal.d12.d12_constants import generate_k_points, slab_k_points
from mace.core.kmesh import POLICIES, scf_density

KMESH_PY = REPO_ROOT / "mace" / "core" / "kmesh.py"
_DIM = {3: "CRYSTAL", 2: "SLAB", 1: "POLYMER", 0: "MOLECULE"}
_PBC = {3: (True, True, True), 2: (True, True, False), 1: (True, False, False), 0: (False, False, False)}

# The step-0 count (2026-11-03, py312 with ase 3.25): the read-only corpus holds 401 .d12 decks and
# CrystalBackend.input_structure reads all 401 (264 0D, 27 2D, 110 3D; no 1D deck). The corpus pass
# must compare at least that many, and at least 95 % of 401 (CRT-D(W15) m5).
CORPUS_DECKS = 401
CORPUS_FLOOR = max(401, math.ceil(0.95 * CORPUS_DECKS))


def _legacy(lengths, n_periodic, space_group, layer_group):
    """The existing rule as NewCifToD12.py calls it (generate_k_points, then slab_k_points for a slab).

    generate_k_points needs an int group; None (no symmetry step in scf_density) is group 1 there."""
    a, b, c = (1.0 if x is None else x for x in lengths)
    k = generate_k_points(a, b, c, _DIM[n_periodic], 1 if space_group is None else space_group)
    if n_periodic == 2:
        k = slab_k_points(k, layer_group, [a, b])
    return tuple(k)


# ------------------------------------------------------------------------------------------ sweep
# Lengths that hit every branch of the window: too short for any factor (0.3, 0.5: 12 in 3D/2D, 1 on
# a chain), each factor's band, the 40 Å edge and beyond; 12.0 and 9.5 give factors 4 and 5, whose
# mean 4.5 rounds to 4 (Python's round, halves to even), not 5.
_SWEEP = (0.3, 0.5, 0.67, 1.0, 2.46, 3.544811, 4.26, 5.0, 7.9, 9.5, 12.0, 19.9, 39.9, 40.0, 61.0)
_SPACE_GROUPS = (None, 1, 2, 15, 16, 47, 74, 75, 123, 142, 143, 166, 168, 194, 195, 225, 230)


@pytest.mark.parametrize("space_group", _SPACE_GROUPS)
def test_sweep_3d_matches_generate_k_points(space_group):
    for lengths in itertools.product(_SWEEP, repeat=3):
        assert scf_density(lengths, _PBC[3], space_group) == _legacy(lengths, 3, space_group, None), \
            (lengths, space_group)


def test_sweep_2d_matches_slab_k_points_for_every_layer_group():
    for lg in (None,) + tuple(range(1, 81)):
        for a, b in itertools.product(_SWEEP, repeat=2):
            got = scf_density((a, b, None), _PBC[2], None, lg)
            assert got == _legacy((a, b, 20.0), 2, None, lg), (a, b, lg)
            # a space group never changes a slab's mesh
            assert scf_density((a, b, 7.0), _PBC[2], 225, lg) == got


def test_sweep_1d_and_0d():
    for a in _SWEEP:
        assert scf_density((a, None, None), _PBC[1]) == _legacy((a, 1.0, 1.0), 1, None, None), a
        assert scf_density((a, a, a), _PBC[0], 225, 47) == (1, 1, 1) == _legacy((a, a, a), 0, 225, None)


def test_hand_calculated_cases():
    # graphene in layer group 47 (a = 2.46, b = 4.26 Å, slab_k_points' docstring): the window gives
    # 18 (18 * 2.46 = 44.3) and 10 (10 * 4.26 = 42.6); the primitive vector |(2.46, 4.26)| / 2 = 2.460 Å
    # also gives 18, so both in-plane axes take 18.
    assert scf_density((2.46, 4.26, None), _PBC[2], None, 47) == (18, 18, 1)
    # the same cell in the primitive rectangular group 37 keeps its own factors
    assert scf_density((2.46, 4.26, None), _PBC[2], None, 37) == (18, 10, 1)
    # tetragonal (123), a = 12.0 -> 4 (48 Å), b = 9.5 -> 5 (47.5 Å), c = 61 Å -> 1: mean of the factors
    # above 1 is 4.5, round() gives 4, so a and b take 4 and c keeps 1
    assert scf_density((12.0, 9.5, 61.0), _PBC[3], 123) == (4, 4, 1)
    # a 0.5 Å axis fits no factor (60 * 0.5 = 30 < 40): 12 in 3D, 1 on a chain
    assert scf_density((0.5, 0.5, 0.5), _PBC[3], 1) == (12, 12, 12)
    assert scf_density((0.5, None, None), _PBC[1]) == (1, 1, 1)
    # diamond, a = 3.544811 Å (examples/suite/2-dense-3d/diamond/OPT/diamond_opt.cif): 12 * 3.545 = 42.5
    assert scf_density((3.544811,) * 3, _PBC[3], 227) == (12, 12, 12)


def test_non_periodic_axes_are_one_and_ignored():
    # periodicity from pbc only: the lengths of non-periodic axes never matter (None allowed)
    assert scf_density((5.0, None, None), (True, False, False)) == (9, 1, 1)
    assert scf_density((None, 5.0, None), (False, True, False)) == (1, 9, 1)
    assert scf_density((None, None, None), (False, False, False)) == (1, 1, 1)
    assert scf_density((5.0, 5.0, 0.001), (True, True, False), None, 61) == (9, 9, 1)
    # a slab whose periodic axes are a and c gets the layer rule on those two axes
    assert scf_density((2.46, None, 4.26), (True, False, True), None, 47) == (18, 1, 18)


@pytest.mark.parametrize("args", [
    ((5.0, 5.0), (True, True, True), None, None),
    ((5.0, 0.0, 5.0), (True, True, True), None, None),
    ((5.0, -1.0, 5.0), (True, True, True), None, None),
    ((5.0, float("nan"), 5.0), (True, True, True), None, None),
    ((5.0, None, 5.0), (True, True, True), None, None),
    ((5.0, "5", 5.0), (True, True, True), None, None),
    ((5.0, 5.0, 5.0), (True, True, True), 231, None),
    ((5.0, 5.0, 5.0), (True, True, True), "47", None),
    ((5.0, 5.0, 5.0), (True, True, True), True, None),
    ((5.0, 5.0, None), (True, True, False), None, 81),
    ((5.0, 5.0, None), (True, True, False), None, 47.0),
    ((5.0, 5.0, 5.0), (1, 1, 1), None, None),
])
def test_bad_input_is_a_value_error(args):
    with pytest.raises(ValueError):
        scf_density(*args)


def test_kmesh_stays_stdlib_only_and_code_neutral():
    src = KMESH_PY.read_text()
    tree = ast.parse(src)
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert name.split(".")[0] in stdlib or name.startswith("mace.core."), name
    # no code's words (tests/test_no_cross_contamination.py C2_STRINGS, plus the code's own name)
    for word in ("SLAB", "POLYMER", "MOLECULE", "SHRINK", "GUESSP", ".d12", ".f9", "d12_", "generate_k_points",
                 "slab_k_points"):
        assert word not in src, word
    assert not re.search(r"crystal(?!l)", src, re.IGNORECASE)
    assert "scf_density" in POLICIES


# ------------------------------------------------------------------------------- real cells (a)
# PQ-B §0 row 6: the suite CIFs and their space groups (spglib, symprec 1e-5).
SUITE_CIFS = (
    ("examples/suite/2-dense-3d/diamond/OPT/diamond_opt.cif", 227, "cF"),
    ("examples/suite/1-porous/SOD/structure/SOD.cif", 217, "cI"),
    # cP and tP: JARVIS structures that list every atom; hR: calcite on rhombohedral axes with its operators
    # (tests/data/sym_settings). The SOC files that stood here name a group and list only x,y,z, so plain ase
    # read their listed atoms alone; MACE reads them as the named group (tests/test_cif_setting_reader.py).
    ("tests/fixtures/jarvis/JVASP-106626.cif", 221, "cP"),
    ("tests/fixtures/jarvis/JVASP-100318.cif", 123, "tP"),
    ("tests/data/sym_settings/calcite_R_ops.cif", 167, "hR"),
    ("tests/fixtures/jarvis/JVASP-76747.cif", 8, "mC"),
    ("examples/gui/structures/hBN.cif", 194, "hP"),
)

# One built cell per lattice the suite lacks (PQ-B §0 row 6): lattice parameters (Å, degrees), the
# fractional sites, and the space group those sites make (hand: the listed translations are the
# lattice's centering vectors, the single site sits on every symmetry element of the holohedry).
_C, _I, _F, _A = ((0.5, 0.5, 0.0),), ((0.5, 0.5, 0.5),), ((0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)), \
    ((0.0, 0.5, 0.5),)
BUILT_CELLS = (
    ("tI", (3.9, 3.9, 12.7, 90, 90, 90), _I, 139),           # I4/mmm
    ("oP", (3.1, 4.3, 5.6, 90, 90, 90), (), 47),             # Pmmm
    ("oC", (3.0, 5.2, 4.1, 90, 90, 90), _C, 65),             # Cmmm
    ("oA", (3.0, 5.2, 4.1, 90, 90, 90), _A, 65),             # Ammm, standard setting Cmmm
    ("oI", (3.0, 4.4, 5.7, 90, 90, 90), _I, 71),             # Immm
    ("oF", (3.3, 4.6, 6.1, 90, 90, 90), _F, 69),             # Fmmm
    ("mP", (3.2, 4.5, 5.8, 90, 101.5, 90), (), 10),          # P2/m
    ("aP", (3.4, 4.7, 6.2, 81.0, 97.0, 104.0), (), 2),       # P-1
)


def _cell_rows(a, b, c, alpha, beta, gamma):
    ca, cb, cg = (math.cos(math.radians(x)) for x in (alpha, beta, gamma))
    sg = math.sin(math.radians(gamma))
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    return ((a, 0.0, 0.0), (b * cg, b * sg, 0.0), (cx, cy, math.sqrt(c * c - cx * cx - cy * cy)))


def _spglib_number(rows, frac, numbers, symprec=1e-5):
    spglib = pytest.importorskip("spglib")
    return spglib.get_symmetry_dataset((rows, frac, numbers), symprec=symprec).number


@pytest.mark.parametrize("lattice,params,centering,number", BUILT_CELLS, ids=[c[0] for c in BUILT_CELLS])
def test_built_cells_match(lattice, params, centering, number):
    rows = _cell_rows(*params)
    frac = [(0.0, 0.0, 0.0)] + list(centering)
    lengths = tuple(math.sqrt(sum(x * x for x in r)) for r in rows)
    assert scf_density(lengths, _PBC[3], number) == _legacy(lengths, 3, number, None)
    assert _spglib_number(rows, frac, [6] * len(frac)) == number


@pytest.mark.parametrize("rel,number,lattice", SUITE_CIFS, ids=[c[2] for c in SUITE_CIFS])
def test_suite_cifs_match(rel, number, lattice):
    ase_io = pytest.importorskip("ase.io")
    atoms = ase_io.read(str(REPO_ROOT / rel))
    lengths = tuple(float(x) for x in atoms.cell.lengths())
    rows = [tuple(float(x) for x in r) for r in atoms.cell.array]
    frac = [tuple(float(x) for x in p) for p in atoms.get_scaled_positions(wrap=True)]
    assert _spglib_number(rows, frac, [int(z) for z in atoms.numbers]) == number
    assert scf_density(lengths, _PBC[3], number) == _legacy(lengths, 3, number, None)


# ------------------------------------------------------------------------------- real cells (b)
def _corpus_decks():
    if not TEST_DATA.is_dir():
        pytest.skip("the read-only test/ corpus is not linked")
    decks = sorted(TEST_DATA.rglob("*.d12"))
    if not decks:
        pytest.skip("the test/ corpus holds no .d12 deck")
    return decks


def _lengths(structure):
    return tuple(None if v is None else math.sqrt(sum(x * x for x in v)) for v in structure.lattice)


def test_corpus_decks_match():
    pytest.importorskip("ase")          # CrystalBackend.input_structure needs ase (codes/crystal/read.py)
    decks = _corpus_decks()
    from mace.codes.crystal.backend import CrystalBackend
    from mace.gui.structures import read_d12
    backend = CrystalBackend()
    t0 = time.monotonic()
    compared, unreadable, by_dim, spglib_used = 0, [], {0: 0, 1: 0, 2: 0, 3: 0}, 0
    for deck in decks:
        s = backend.input_structure(deck)
        if s is None:
            unreadable.append(deck.relative_to(TEST_DATA))
            continue
        n = sum(s.pbc)
        assert tuple(s.pbc) == _PBC[n], deck      # the canonical frame puts periodic axes first
        group = (read_d12(deck).get("source") or {}).get("deck_spacegroup")
        if group is None and n == 3:
            import numpy as np
            spglib = pytest.importorskip("spglib")
            lat = np.array(s.lattice, float)
            frac = np.array(s.positions, float) @ np.linalg.inv(lat)
            group = spglib.get_symmetry_dataset((lat, frac, list(s.numbers)), symprec=1e-5).number
            spglib_used += 1
        sg = group if n == 3 else None
        lg = group if n == 2 else None
        lengths = _lengths(s)
        assert scf_density(lengths, s.pbc, sg, lg) == _legacy(lengths, n, sg, lg), deck
        compared += 1
        by_dim[n] += 1
    elapsed = time.monotonic() - t0
    print("\ncorpus scf_density parity: %d decks, %d compared (0D %d, 1D %d, 2D %d, 3D %d), %d unreadable, "
          "%d groups from spglib, %.1f s" % (len(decks), compared, by_dim[0], by_dim[1], by_dim[2], by_dim[3],
                                            len(unreadable), spglib_used, elapsed))
    for rel in unreadable:
        print("  unreadable:", rel)
    assert compared >= CORPUS_FLOOR, (compared, CORPUS_FLOOR, unreadable)


# --------------------------------------------------------------------------------------- O4 table
# The P-lattice controls (the mapping is undisputed there: the deck's cell is the primitive cell).
P_CONTROLS = (
    "OPT/3,4^2T1-CA_BULK_OPTGEOM_TZ.out",                                       # tP, 30 30 10
    "OPT/Ti11O18_mp-760747_sg1_sym_CRYSTAL_OPT_symm_PBE-D3_full.basis.triplezeta_opt_B3LYP-D3-D3_optimized.out",
    "SP/Ag2Br2_sym_CRYSTAL_OPT_symm_PBE-D3_full.basis.triplezeta_opt_B3LYP-D3-D3_optimized_sp_B3LYP-D3-D3"
    "_optimized.out",                                                            # hP
)
# The centered non-cubic outputs by lattice (FIX-BRF-W15c's scan of the first SPACE GROUP line in the
# first 3000 lines of every corpus .out): hR 11, tI 9, mC 7, oF 3, oC 2.
CENTERED_BY_LATTICE = {"hR": 11, "tI": 9, "mC": 7, "oF": 3, "oC": 2}
_SYMPRECS = (1e-5, 1e-4, 1e-3)


def _head(path, n=3000):
    with open(path, errors="replace") as fh:
        return [line.rstrip("\n") for _, line in zip(range(n), fh)]


def _printed(path):
    """(space group symbol tokens, SHRINK factors, (line number, IBZ line, count)) CRYSTAL printed."""
    symbol = factors = ibz = None
    for i, line in enumerate(_head(path), 1):
        if symbol is None and "SPACE GROUP (" in line:
            symbol = line.split(":", 1)[1].split()
        if factors is None and "SHRINK. FACT.(MONKH.)" in line:
            factors = tuple(int(x) for x in re.search(r"MONKH\.\)\s+(\d+)\s+(\d+)\s+(\d+)", line).groups())
        if ibz is None and "NUMBER OF K POINTS IN THE IBZ" in line:
            # an I4 field: "IBZ1313" when the count has four digits (test/TRANSPORT/C1-RCSR-ato_*.out:125)
            ibz = (i, line.strip(), int(re.search(r"IBZ\s*(\d+)", line).group(1)))
    return symbol, factors, ibz


def _lattice_symbol(number, international):
    system = ("a" if number <= 2 else "m" if number <= 15 else "o" if number <= 74 else "t" if number <= 142
              else "h" if number <= 194 else "c")
    letter = international[0]
    return system + ("C" if system == "m" and letter in "ABC" else letter)


def _o4_row(backend, out, centered):
    """Count the IBZ points of the run's mesh with spglib and return the row of the table."""
    import numpy as np
    spglib = pytest.importorskip("spglib")
    symbol, printed_factors, ibz = _printed(out)
    deck = out.with_suffix(".d12")
    if deck.is_file():
        from mace.gui.structures import read_d12
        s = backend.input_structure(deck)
        assert s is not None, "O4: unreadable deck %s" % deck
        mesh = backend.kmesh_of(deck).grid
        # the deck beside the output is the one that ran: CRYSTAL printed the same factors
        assert tuple(mesh) == printed_factors, (deck, mesh, printed_factors)
        gate = int(read_d12(deck)["source"]["deck_spacegroup"])
        source = "d12"
    else:
        # no deck beside the output (one FREQ run): its geometry and factors as CRYSTAL printed them
        s = backend.final_structure(out)
        assert s is not None, "O4: no deck and no readable geometry for %s" % out
        mesh = printed_factors
        gate = "".join(symbol).upper()
        source = "out"
    lat = np.array(s.lattice, float)
    cell = (lat, np.array(s.positions, float) @ np.linalg.inv(lat), list(s.numbers))
    # the group CRYSTAL used is the deck's; a deck written with 5-digit coordinates (0.33333) needs a
    # looser tolerance than 1e-5 Å for spglib to find it again; the first tolerance that does is used
    for symprec in _SYMPRECS:
        ds = spglib.get_symmetry_dataset(cell, symprec=symprec)
        if gate in (ds.number, ds.international.upper()):
            break
    else:
        pytest.fail("O4: spglib never finds the deck's group %r for %s" % (gate, out))
    if centered:
        # factor i on primitive vector i (O4's rule, as PQ-B's writer writes the primitive cell)
        cell = spglib.standardize_cell(cell, to_primitive=True, no_idealize=True, symprec=symprec)
    mapping, _ = spglib.get_ir_reciprocal_mesh(list(mesh), cell, is_shift=[0, 0, 0], is_time_reversal=True,
                                               symprec=symprec)
    n_irr = len(np.unique(mapping))
    return {"out": out.relative_to(TEST_DATA), "line": ibz[0], "printed_line": ibz[1], "printed": ibz[2],
            "spglib": n_irr, "mesh": tuple(mesh), "lattice": _lattice_symbol(ds.number, ds.international),
            "group": ds.number, "symprec": symprec, "source": source}


def _fmt(row):
    return "  %-3s %-3s sg %-3d mesh %-12s symprec %-6g spglib %4d printed %4d  %s:%d %r" % (
        row["lattice"], row["source"], row["group"], "%d %d %d" % row["mesh"], row["symprec"], row["spglib"],
        row["printed"], row["out"], row["line"], row["printed_line"])


def test_o4_table():
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    if not TEST_DATA.is_dir() or not any(TEST_DATA.rglob("*.out")):
        pytest.skip("the read-only test/ corpus is not linked")
    from mace.codes.crystal.backend import CrystalBackend
    backend = CrystalBackend()
    # 1. P-lattice controls: a disagreement here is the counting convention, not O4
    controls = [_o4_row(backend, TEST_DATA / rel, centered=False) for rel in P_CONTROLS]
    print("\nO4 P-lattice controls:")
    for row in controls:
        print(_fmt(row))
    assert all(r["lattice"][1] == "P" for r in controls)
    assert [r["spglib"] for r in controls] == [r["printed"] for r in controls], "counting convention"
    # 2. every centered non-cubic output
    centered = []
    for out in sorted(TEST_DATA.rglob("*.out")):
        symbol, _, ibz = _printed(out)
        if symbol is None or ibz is None or symbol[0] not in "ABCFIR":
            continue
        if len(symbol) >= 3 and symbol[2] in ("3", "-3"):      # cubic: 3 on the body diagonal
            continue
        centered.append(_o4_row(backend, out, centered=True))
    print("O4 centered non-cubic outputs (%d; %d with unequal factors):"
          % (len(centered), sum(len(set(r["mesh"])) > 1 for r in centered)))
    for row in centered:
        print(_fmt(row))
    tally = {}
    for row in centered:
        tally[row["lattice"]] = tally.get(row["lattice"], 0) + 1
    assert tally == CENTERED_BY_LATTICE
    bad = [_fmt(r) for r in centered if r["spglib"] != r["printed"]]
    assert not bad, "O4 mismatch:\n" + "\n".join(bad)
