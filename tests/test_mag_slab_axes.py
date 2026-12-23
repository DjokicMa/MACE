"""``mace convert --magnetic-order`` on a slab, chain or molecule CIF: the deck holds the CIF's structure wherever the
file has its vacuum.

CRYSTAL23 takes a and b of a SLAB and a of a POLYMER as periodic (manual p. 20: 2D is "fraction, fraction, Angstrom",
1D "fraction, Angstrom, Angstrom"; p. 24, note 18: "Polymers are oriented along the x axis. Slabs are parallel to the
xy plane."). MACE 1.2.0's preview took the file's first vectors without looking for the vacuum.

Nothing expected here comes from MACE. The structure is typed in as a CIF (cell and fractions), the same one with its
axes renamed so that the vacuum is along a, b or c; the expected cell is the CIF's own lengths and angle, and the
expected atoms are the CIF's distances, computed here from the cell parameters. ``Deck`` reads a deck by the manual's
units and is checked against what CRYSTAL23 printed for two decks.
"""
import itertools
import json
import math
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from test_cli_code_qe import child_env, mace

np = pytest.importorskip("numpy")
pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")

OPTIONS = {"method": "DFT", "dft_functional": "PBE0", "use_dispersion": False, "basis_set_type": "EXTERNAL",
           "basis_set": "full.basis.triplezeta", "calculation_type": "SP", "is_spin_polarized": True,
           "dft_grid": "XLGRID", "tolerances": {"TOLINTEG": "7 7 7 7 14", "TOLDEE": 7}, "scf_method": "DIIS",
           "scf_maxcycle": 200, "fmixing": 30, "symmetry_handling": "CIF", "write_only_unique": True}
Z = {"O": 8, "Cr": 24, "I": 53}

# a layer without symmetry (its vacuum along c), a chain along a, a molecule in a box: (cell, atoms). No two atoms of
# an element are alike, so a moment on the wrong atom changes the distances between up and down atoms
SLAB = ((5.2, 6.3, 22.0, 90.0, 90.0, 98.0),
        (("Cr", (0.10, 0.15, 0.45)), ("Cr", (0.55, 0.40, 0.50)), ("Cr", (0.25, 0.65, 0.53)), ("I", (0.70, 0.85, 0.57)),
         ("O", (0.40, 0.05, 0.41))))
CHAIN = ((7.1, 20.0, 24.0, 90.0, 90.0, 90.0),
         (("Cr", (0.10, 0.45, 0.50)), ("Cr", (0.57, 0.52, 0.47)), ("Cr", (0.35, 0.40, 0.42)), ("I", (0.35, 0.60, 0.55)),
          ("O", (0.80, 0.41, 0.60))))
MOLECULE = ((20.0, 22.0, 24.0, 90.0, 90.0, 90.0),
            (("Cr", (0.42, 0.43, 0.49)), ("Cr", (0.51, 0.48, 0.50)), ("I", (0.46, 0.56, 0.514)),
             ("O", (0.44, 0.40, 0.55))))
#: the file's a, b, c are these vectors of the structures above (cyclic, so the cell stays right-handed)
VACUUM = {"c": (0, 1, 2), "a": (2, 0, 1), "b": (1, 2, 0)}
ALONG = {"a": (0, 1, 2), "b": (2, 0, 1), "c": (1, 2, 0)}
ORDERS = {"as typed": (0, 1, 2, 3, 4), "mixed": (3, 2, 4, 0, 1)}
SIGN = {0: 1, 1: -1, 2: 1}                                      # the Cr atoms of SLAB and CHAIN as typed: up, down, up


def renamed(structure, axes, order=None):
    """(cell, atoms) of the same crystal with its axes named anew and its atoms listed in ``order``."""
    cell, atoms = structure
    angle = {frozenset((1, 2)): cell[3], frozenset((0, 2)): cell[4], frozenset((0, 1)): cell[5]}
    a, b, c = axes
    new = tuple(cell[i] for i in axes) + (angle[frozenset((b, c))], angle[frozenset((a, c))], angle[frozenset((a, b))])
    atoms = [atoms[i] for i in order or range(len(atoms))]
    return new, [(el, tuple(f[i] for i in axes)) for el, f in atoms]


def write_cif(path, cell, atoms):
    names = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
    lines = ["data_x"] + ["_cell_%s %.6f" % x for x in zip(names, cell)]
    lines += ["_symmetry_space_group_name_H-M 'P 1'", "loop_", "_symmetry_equiv_pos_as_xyz", "x,y,z", "loop_",
              "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y",
              "_atom_site_fract_z"]
    lines += ["%s%d %s %.8f %.8f %.8f" % ((el, i + 1, el) + tuple(f)) for i, (el, f) in enumerate(atoms)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def rows(cell):
    """The vectors of a cell (a, b, c, alpha, beta, gamma)."""
    a, b, c = cell[:3]
    ca, cb, cg = (math.cos(math.radians(x)) for x in cell[3:])
    sg = math.sin(math.radians(cell[5]))
    y = (ca - cb * cg) / sg
    return np.array([(a, 0, 0), (b * cg, b * sg, 0), (c * cb, c * y, c * math.sqrt(1 - cb * cb - y * y))])


class Deck:
    """A P1 deck's cell, atoms (Cartesian, by the manual's units) and starting spins."""

    def __init__(self, text):
        lines = text.splitlines()
        self.kind = lines[1].strip()
        assert lines[2].split()[0] == "1"
        at = 3 if self.kind == "MOLECULE" else 4
        self.cell = [] if self.kind == "MOLECULE" else [float(x) for x in lines[3].split()]
        n = int(lines[at])
        read = [ln.split() for ln in lines[at + 1:at + 1 + n]]
        self.numbers = [int(r[0]) % 100 if int(r[0]) != 253 else 53 for r in read]
        self.typed = np.array([[float(x) for x in r[1:4]] for r in read])
        unit = np.eye(3)
        if self.kind == "SLAB":
            g = math.radians(self.cell[2])
            unit[0] = (self.cell[0], 0, 0)
            unit[1] = (self.cell[1] * math.cos(g), self.cell[1] * math.sin(g), 0)
        elif self.kind == "POLYMER":
            unit[0, 0] = self.cell[0]
        self.periodic = unit[:{"SLAB": 2, "POLYMER": 1, "MOLECULE": 0}[self.kind]]
        self.positions = self.typed @ unit
        self.spins = [0] * n
        if "ATOMSPIN" in lines:
            k = lines.index("ATOMSPIN")
            values = [int(x) for x in " ".join(lines[k + 2:lines.index("END", k)]).split()]
            assert len(values) == 2 * int(lines[k + 1])
            for label, spin in zip(values[::2], values[1::2]):
                self.spins[label - 1] = spin


def images(vectors, reach):
    if not len(vectors):
        return [np.zeros(3)]
    return [np.array(n) @ vectors for n in itertools.product(range(-reach, reach + 1), repeat=len(vectors))]


def distances(numbers, spins, positions, periodic, cutoff=9.0):
    """Every distance up to ``cutoff`` from each atom, with the element and spin at both ends."""
    out = []
    shifts = images(periodic, 3)
    for i, j in itertools.product(range(len(numbers)), repeat=2):
        for t in shifts:
            d = float(np.linalg.norm(positions[j] + t - positions[i]))
            if 1e-6 < d < cutoff:
                out.append((numbers[i], spins[i], numbers[j], spins[j], d))
    return sorted(out, key=lambda x: (x[:4], x[4]))


def hand(numbers, positions, periodic):
    """The signed volume of the steps from the Cr nearest to I to its nearest I, O and Cr: a mirror image has the other
    sign."""
    shifts = images(periodic, 2)

    def near(k, i):
        return min((positions[k] + t - positions[i] for t in shifts), key=np.linalg.norm)
    first = min((k for k, z in enumerate(numbers) if z == 24),
                key=lambda k: np.linalg.norm(near(numbers.index(53), k)))
    other = min((k for k, z in enumerate(numbers) if z == 24 and k != first), key=lambda k: np.linalg.norm(near(k, first)))
    return float(np.linalg.det([near(numbers.index(53), first), near(numbers.index(8), first), near(other, first)]))


def holds(deck, cell, atoms, spins, periodic):
    """The deck is the CIF's structure (its ``periodic`` vectors, by number) with ``spins`` on the CIF's atoms."""
    lattice = rows(cell)
    positions = np.array([f for _, f in atoms]) @ lattice
    numbers = [Z[el] for el, _ in atoms]
    vectors = lattice[list(periodic)]
    want = distances(numbers, spins, positions, vectors)
    got = distances(deck.numbers, deck.spins, deck.positions, deck.periodic)
    assert len(want) > 10 and [x[:4] for x in got] == [x[:4] for x in want]
    assert max(abs(x[4] - y[4]) for x, y in zip(got, want)) < 1e-4
    assert hand(deck.numbers, deck.positions, deck.periodic) == pytest.approx(hand(numbers, positions, vectors), abs=1e-3)


def convert(tmp_path, files, *flags, **options):
    """The decks ``mace convert --batch`` writes for ``files`` ({stem: (cell, atoms)}): ({path: text}, process)."""
    work = tmp_path / "w"
    work.mkdir()
    for stem, (cell, atoms) in files.items():
        write_cif(work / (stem + ".cif"), cell, atoms)
    (work / "cif2d12_options.json").write_text(json.dumps(dict(OPTIONS, **options)), encoding="utf-8")
    p = mace(child_env(tmp_path), "convert", "--batch", *flags, cwd=work)
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-2500:]
    return {d.relative_to(work).as_posix(): d.read_text(encoding="utf-8") for d in sorted(work.rglob("*.d12"))}, p


def custom(order):
    """(the flags of Custom with ``SIGN`` on the atoms as listed in ``order``, the spin of each listed atom). The first
    magnetic atom listed is up in both orders."""
    spins = [SIGN.get(i, 0) for i in order]
    moments = ",".join("%d=%d" % (k + 1, 3 * s) for k, s in enumerate(spins) if s)
    return ("--magnetic-order", "custom", "--magnetic-moment", moments), spins


# --- the reader of these tests against CRYSTAL ----------------------------------------------------------------------

@pytest.mark.parametrize("name,columns", [("rod1_116", "X/A Y(ANGSTROM) Z(ANGSTROM)"),
                                          ("slab1_116", "X/A Y/B Z(ANGSTROM)")])
def test_crystal_reads_these_units(name, columns):
    """CRYSTAL23's own print of a POLYMER and a SLAB deck: which columns are fractions, and the numbers typed."""
    folder = REPO_ROOT / "tests" / "data" / "sym_settings" / "lowdim" / "crystal"
    printed = (folder / (name + ".testgeom")).read_text(encoding="utf-8").splitlines()
    head = next(i for i, ln in enumerate(printed) if ln.split()[:1] == ["ATOM"])
    assert " ".join(printed[head].split()[1:]) == columns
    lines = (folder / (name + ".deck")).read_text(encoding="utf-8").splitlines()
    deck = Deck("\n".join(lines))
    for ln, typed in zip(printed[head + 2:], deck.typed):
        off = np.array([float(x) for x in ln.split()[-3:]]) - typed
        for k in range(3):
            assert abs(off[k] - (round(off[k]) if k < len(deck.periodic) else 0.0)) < 1e-6


# --- one structure, every cell --------------------------------------------------------------------------------------

@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("vacuum", VACUUM)
def test_a_slab_with_its_vacuum_along_any_vector(tmp_path, vacuum, order):
    cell, atoms = renamed(SLAB, VACUUM[vacuum], ORDERS[order])
    flags, spins = custom(ORDERS[order])
    decks, p = convert(tmp_path, {"s": (cell, atoms)}, *flags)
    (name, text), = decks.items()
    deck = Deck(text)
    periodic = ["abc".index(x) for x in "abc" if x != vacuum]
    assert name.startswith("s/CUSTOM/s_SLAB_") and deck.kind == "SLAB"
    assert deck.cell == [cell[i] for i in periodic] + [98.0]
    holds(deck, cell, atoms, spins, periodic)
    said = "Note: s.cif: turned so the vacuum is along c (every distance kept) for its 2D slab deck." in p.stdout
    assert said == (vacuum != "c")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("along", ALONG)
def test_a_chain_along_any_vector(tmp_path, along, order):
    cell, atoms = renamed(CHAIN, ALONG[along], ORDERS[order])
    flags, spins = custom(ORDERS[order])
    decks, p = convert(tmp_path, {"s": (cell, atoms)}, *flags)
    (name, text), = decks.items()
    deck = Deck(text)
    assert name.startswith("s/CUSTOM/s_POLYMER_") and deck.kind == "POLYMER" and deck.cell == [7.1]
    holds(deck, cell, atoms, spins, ["abc".index(along)])
    said = "Note: s.cif: turned so the chain is along a (every distance kept) for its 1D polymer deck." in p.stdout
    assert said == (along != "a")


@pytest.mark.parametrize("axes", VACUUM.values(), ids=lambda x: "".join("abc"[i] for i in x))
def test_a_molecule_in_any_box(tmp_path, axes):
    """No vector of a molecule's box is periodic: these decks were right before, and stay so."""
    cell, atoms = renamed(MOLECULE, axes)
    decks, p = convert(tmp_path, {"s": (cell, atoms)}, "--magnetic-order", "antiferromagnetic", "--magnetic-pick",
                       "first:1")
    (name, text), = decks.items()
    deck = Deck(text)
    assert name.startswith("s/AFM-1/s_MOLECULE_") and deck.kind == "MOLECULE"
    holds(deck, cell, atoms, [1, -1, 0, 0], [])
    assert "turned so" not in p.stdout


@pytest.mark.parametrize("vacuum", VACUUM)
def test_the_kind_typed_and_the_nonmagnetic_deck(tmp_path, vacuum):
    """``--dimensionality 2``: the vacuum still says which vectors are periodic; the ordering and the nonmagnetic
    calculation beside it hold one structure."""
    cell, atoms = renamed(SLAB, VACUUM[vacuum])
    decks, _ = convert(tmp_path, {"s": (cell, atoms)}, "--dimensionality", "2", "--magnetic-order", "ferromagnetic",
                       "--magnetic-with-nm")
    assert [n.split("/")[1] for n in decks] == ["FM", "NM"]
    periodic = ["abc".index(x) for x in "abc" if x != vacuum]
    for text, up in zip(decks.values(), (1, 0)):
        holds(Deck(text), cell, atoms, [up, up, up, 0, 0], periodic)


def test_a_folder(tmp_path):
    files = {"layer": renamed(SLAB, VACUUM["a"]), "rod": renamed(CHAIN, ALONG["c"]), "sheet": renamed(SLAB, VACUUM["c"])}
    decks, p = convert(tmp_path, files, "--magnetic-order", "ferromagnetic")
    read = {name.split("/")[0]: Deck(text) for name, text in decks.items()}
    assert sorted(read) == ["layer", "rod", "sheet"]
    for stem, periodic in (("layer", (1, 2)), ("rod", (2,)), ("sheet", (0, 1))):
        holds(read[stem], *files[stem], [1, 1, 1, 0, 0], periodic)
    assert [ln.split(":")[1].strip() for ln in p.stdout.splitlines() if "turned so" in ln] == ["layer.cif", "rod.cif"]


# --- a supercell is named in the file's vectors ---------------------------------------------------------------------

@pytest.mark.parametrize("vacuum,given,want", [("c", "2,1,1", (10.4, 6.3)), ("a", "1,2,1", (10.4, 6.3)),
                                               ("a", "1,1,2", (5.2, 12.6)), ("b", "2,1,1", (12.6, 5.2)),
                                               ("b", "1,0,0,0,1,0,0,0,2", (6.3, 10.4))])
def test_a_supercell_counts_along_the_files_vectors(tmp_path, vacuum, given, want):
    cell, atoms = renamed(SLAB, VACUUM[vacuum])
    decks, _ = convert(tmp_path, {"s": (cell, atoms)}, "--magnetic-order", "antiferromagnetic", "--magnetic-supercell",
                       given, "--magnetic-pick", "first:1", symmetry_handling="P1")
    (_, text), = decks.items()
    deck = Deck(text)
    assert deck.cell == [pytest.approx(want[0]), pytest.approx(want[1]), 98.0] and len(deck.numbers) == 10
    lattice = rows(cell)
    positions = np.array([f for _, f in atoms]) @ lattice
    periodic = lattice[["abc".index(x) for x in "abc" if x != vacuum]]
    want = distances([Z[el] for el, _ in atoms], [0] * 5, positions, periodic, 6.0)
    got = distances(deck.numbers, [0] * 10, deck.positions, deck.periodic, 6.0)
    assert len(got) == 2 * len(want)
    assert max(abs(x[4] - y[4]) for x, y in zip(got[::2], want)) < 1e-4


@pytest.mark.parametrize("vacuum,given,want", [("a", "1,2,1", (10.4, 6.3)), ("b", "1,1,2", (6.3, 10.4))])
def test_the_supercell_of_a_quantum_espresso_list(tmp_path, vacuum, given, want):
    """The same words in the list of the other code, which searches with the same function."""
    from mace.magnetic import study
    from mace.mcp_server.tools import magnetic as mcp
    write_cif(tmp_path / "s.cif", *renamed(SLAB, VACUUM[vacuum]))
    found = study.plan(mcp._structure(tmp_path / "s.cif", "qe"), study.Request(
        order="antiferromagnetic", supercell=given), code="qe", source=tmp_path / "s.cif")
    a, b, _ = found.orderings[0]["structure"].lattice
    assert (np.linalg.norm(a), np.linalg.norm(b)) == pytest.approx(want)


# --- the lists of the other routes ----------------------------------------------------------------------------------

@pytest.mark.parametrize("structure,axes", [(SLAB, x) for x in VACUUM.values()] + [(CHAIN, x) for x in ALONG.values()])
def test_the_lists_name_the_orderings_that_are_written(tmp_path, structure, axes):
    """An ordering's id counts within the searched cell, so the list of MCP and of the GUI must search the cell that
    ``mace convert`` writes from: the CIF's periodic vectors, in the file's order."""
    from mace.gui import magnetic_routes
    from mace.magnetic import crystal
    from mace.mcp_server.tools import magnetic as mcp
    cell, atoms = renamed(structure, axes)
    path = tmp_path / "s.cif"
    write_cif(path, cell, atoms)

    class State:
        def resolve(self, rel, must_exist=False):
            return tmp_path / rel
    periodic = 2 if structure is SLAB else 1
    want = [cell[i] for i in range(3) if axes[i] < periodic]
    found = [crystal._structure(path, "SLAB" if periodic == 2 else "POLYMER"), mcp._structure(path, "crystal"),
             magnetic_routes._structure(State(), {"path": "s.cif"})[0]]
    for st in found:
        assert [float(np.linalg.norm(v)) for v in st.lattice if v] == pytest.approx(want)
        assert np.allclose(st.positions, found[0].positions, atol=1e-6)
