"""Cells for the QE writer tests, built from lattice parameters with the standard library (not collected).

Every number below names its source (VERIFY_RULES V2): the PQ-H0 fixture input whose geometry pw.x 7.4.1 ran
(``tests/data/qe/<F..>/<F..>.pwi``), or the textbook structure whose parameters are given here. Factories return a
new ``mace.core.structure.Structure`` (canonical frame) on every call.
"""
import math
from typing import Optional, Sequence, Tuple

from mace.core.structure import Structure

#: diamond at PQ-H0 F03's lattice: a = 2 × 1.7834 Å (``F03_diamond_pbe_scf.pwi`` CELL_PARAMETERS, CRT-E E8)
DIAMOND_A = 3.5668
#: hBN in-plane lattice of PQ-H0 F08a (``F08a_hbn_relax_2d.pwi``: 2.504 0 0)
HBN_A = 2.504
#: hBN interlayer spacing for the bulk P6_3/mmc cell (c = 2 × 3.33 Å, the textbook h-BN layer spacing)
HBN_C = 6.66
#: Si at PQ-H0 F12's lattice: a = 2 × 2.7155 Å (``F12_si_pbesol_d3bj.pwi``)
SI_A = 5.431
#: bcc Fe at PQ-H0 F10's lattice: a = 2 × 1.43325 Å (``F10_fe_bcc_fm.pwi``); moment 2.2 μB (F10 writes
#: starting_magnetization 0.1375 = 2.2 / 16, the Fe UPF's z_valence 16)
FE_A = 2.8665
FE_MOMENT = 2.2
#: NiO AFM-II at PQ-H0 F11's cell (``F11_nio_afm_741.pwi``): rock salt a = 4.17 Å, the rhombohedral cell
#: (a/2)(1,1,2)-type vectors; Ni moments ±1.7 μB (F11: 0.0944444444 = 1.7 / 18, the Ni z_valence 18)
NIO_A = 4.17
NI_MOMENT = 1.7
#: trans-polyacetylene of PQ-H0 F24 (``F24_polyacetylene_v20.pwi``): repeat a, the box and fractions there
PA_A = 2.45932205
PA_BOX = (2.45932205, 22.84059, 20.000073)
PA_FRACTIONS = ((6, (-0.002801186843956, 0.514237635717816, 0.499998175006661)),
                (6, (0.4842936961276, 0.485762364282184, 0.500001824993339)),
                (1, (-0.002808976196399, 0.562182938356671, 0.500000674997536)),
                (1, (0.4843014627128, 0.437817061643329, 0.499999825000639)))

Vec = Tuple[float, float, float]


def cell_from_parameters(a: float, b: float, c: float, alpha: float = 90.0, beta: float = 90.0,
                         gamma: float = 90.0) -> Tuple[Vec, Vec, Vec]:
    """Lattice rows (Å) from a, b, c and the angles (degrees): a along x, b in the xy plane."""
    ca, cb, cg = (math.cos(math.radians(x)) for x in (alpha, beta, gamma))
    sg = math.sin(math.radians(gamma))
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz = math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return ((a, 0.0, 0.0), (b * cg, b * sg, 0.0), (cx, cy, cz))


def cartesian(frac: Sequence[float], cell) -> Vec:
    return tuple(sum(frac[i] * cell[i][k] for i in range(3) if cell[i] is not None) for k in range(3))


def from_fractions(numbers: Sequence[int], fractions, cell, *, pbc=(True, True, True),
                   magmoms: Sequence[float] = ()) -> Structure:
    """A ``Structure`` from fractional positions on ``cell`` (rows on non-periodic axes give the position only)."""
    positions = tuple(cartesian(f, cell) for f in fractions)
    return Structure.from_cell(tuple(numbers), positions, cell, pbc=tuple(pbc), magmoms=tuple(float(m) for m in magmoms))


# --- diamond ------------------------------------------------------------------------------------------------

def diamond_primitive(a: float = DIAMOND_A) -> Structure:
    """The fcc primitive diamond cell of F03: rows (0, a/2, a/2), (a/2, 0, a/2), (a/2, a/2, 0); C at 0 and ¼."""
    h = a / 2.0
    cell = ((0.0, h, h), (h, 0.0, h), (h, h, 0.0))
    return from_fractions((6, 6), ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25)), cell)


def diamond_f04(a: float = DIAMOND_A) -> Structure:
    """F04's relax start: the primitive cell with atom 2 at (0.244392732981945, 0.255607267018055, 0.255607267018055)
    (``F04_diamond_relax.pwi`` ATOMIC_POSITIONS)."""
    h = a / 2.0
    cell = ((0.0, h, h), (h, 0.0, h), (h, h, 0.0))
    return from_fractions((6, 6), ((0.0, 0.0, 0.0), (0.244392732981945, 0.255607267018055, 0.255607267018055)), cell)


DIAMOND_SITES = ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0),
                 (0.25, 0.75, 0.75), (0.75, 0.25, 0.75), (0.75, 0.75, 0.25))


def diamond_conventional(a: float = DIAMOND_A) -> Structure:
    """The conventional cubic diamond cell (8 sites, PQ-B brief §5 order)."""
    cell = cell_from_parameters(a, a, a)
    return from_fractions((6,) * 8, DIAMOND_SITES, cell)


def diamond_c8_displaced(a: float = DIAMOND_A, shift: float = 0.05) -> Structure:
    """The conventional cell with atom 3 (1-based; site (0, ½, ½)) moved ``shift`` Å along +x (PQ-B §5)."""
    s = diamond_conventional(a)
    pos = list(s.positions)
    x, y, z = pos[2]
    pos[2] = (x + shift, y, z)
    return Structure.from_cell(s.numbers, tuple(pos), s.lattice, pbc=(True, True, True))


def diamond_symprec_probe(a: float = DIAMOND_A, shift: float = 0.003) -> Structure:
    """The primitive cell with atom 2 moved ``shift`` Å along x: below Fd-3m at 1e-5 Å, Fd-3m at 0.01 Å."""
    s = diamond_primitive(a)
    (x, y, z) = s.positions[1]
    return Structure.from_cell(s.numbers, (s.positions[0], (x + shift, y, z)), s.lattice, pbc=(True, True, True))


# --- hBN ----------------------------------------------------------------------------------------------------

def hbn_monolayer(a: float = HBN_A) -> Structure:
    """Flat hBN (2D, layer in xy): B at (1/3, 2/3), N at (2/3, 1/3), as F08a's fractions."""
    cell = cell_from_parameters(a, a, 15.0, gamma=120.0)
    return from_fractions((5, 7), ((1 / 3, 2 / 3, 0.0), (2 / 3, 1 / 3, 0.0)), cell, pbc=(True, True, False))


def hbn_bulk(a: float = HBN_A, c: float = HBN_C) -> Structure:
    """Bulk hBN, P6_3/mmc (194): B 2c (1/3, 2/3, 1/4), N 2d (1/3, 2/3, 3/4)."""
    cell = cell_from_parameters(a, a, c, gamma=120.0)
    frac = ((1 / 3, 2 / 3, 0.25), (2 / 3, 1 / 3, 0.75), (1 / 3, 2 / 3, 0.75), (2 / 3, 1 / 3, 0.25))
    return from_fractions((5, 5, 7, 7), frac, cell)


# --- the other golden systems ----------------------------------------------------------------------------------

def silicon_primitive(a: float = SI_A) -> Structure:
    h = a / 2.0
    cell = ((0.0, h, h), (h, 0.0, h), (h, h, 0.0))
    return from_fractions((14, 14), ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25)), cell)


def iron_bcc(a: float = FE_A, moment: float = FE_MOMENT) -> Structure:
    """bcc Fe as F10 writes it: rows (-a/2, a/2, a/2), (a/2, -a/2, a/2), (a/2, a/2, -a/2)."""
    h = a / 2.0
    cell = ((-h, h, h), (h, -h, h), (h, h, -h))
    return from_fractions((26,), ((0.0, 0.0, 0.0),), cell, magmoms=(moment,))


def nio_afm(a: float = NIO_A, moment: float = NI_MOMENT) -> Structure:
    """NiO AFM-II on F11's rhombohedral cell: Ni(+m) at 0, Ni(-m) at ½, O at ¼ and ¾ (F11's fractions)."""
    h = a / 2.0
    cell = ((h, h, 2 * h), (h, 2 * h, h), (2 * h, h, h))
    frac = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), (0.75, 0.75, 0.75))
    return from_fractions((28, 28, 8, 8), frac, cell, magmoms=(moment, -moment, 0.0, 0.0))


def polyacetylene() -> Structure:
    """trans-polyacetylene (1D, chain along x) at F24's positions (F24's fractions × its box)."""
    numbers = tuple(z for z, _ in PA_FRACTIONS)
    positions = tuple(tuple(f[k] * PA_BOX[k] for k in range(3)) for _, f in PA_FRACTIONS)
    return Structure.from_cell(numbers, positions, ((PA_A, 0.0, 0.0), None, None), pbc=(True, False, False))


def molecule(numbers: Sequence[int], positions, *, magmoms: Optional[Sequence[float]] = None) -> Structure:
    """A 0D structure (no lattice)."""
    return Structure.from_cell(tuple(numbers), tuple(tuple(p) for p in positions), None, pbc=(False, False, False),
                               magmoms=tuple(magmoms or ()))
