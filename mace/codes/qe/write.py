"""The pw.x input writer (QE.md Q1-Q10, D41-D47; PQ-B §1.2-§1.3).

``write_input`` writes ``<job>.pwi``, ``<job>.mace.json`` and ``<job>.pseudo.sha256`` and returns their paths in
that order, or raises ``RefusedError`` with every refusal before any file exists (CODES §4 B3). It checks
``offer()`` first, then resolves every spec once more with the structure it writes (``validate_with_origins``
with ``OfferContext(structure=...)``: the caller validated without one, so R35, R41 and the structure checks of
``atoms``/``element_map`` values refuse here), then applies the rules that need origins or the written cell
(R21, R22, R37, R40) and the derived values (the cutoff, the k mesh, the box).

The functional and the dispersion come from ``calc.method`` (the method axis), never from ``settings``. The
``.mace.json`` options map is the caller's ``settings["options"]`` with each value the writer computed for a
``None`` entry filled in with origin ``policy``; user entries are kept as given. Every ``qe.*`` spec without a
rule of its own is written by W1 under its key-table row (``schema.KEY_TABLE``: a curated G row or a generated
O row, PQ-B2), an ``element_map`` per species as ``key(i)``.

Hybrids (PQ-B2): ``input_dft`` from ``QE_INPUT_DFT`` and no EXX key unless the user sets one (W1; ``nqx1-3``
stay pw.x's k mesh, ruling 6); HSE06 (pw.x's native HSE) records QE's ω (``NOTE_OMEGA``, QC8); a pseudopotential
whose functional is not the hybrid's family is recorded (``pseudo_mismatch``, Q8); a reduced ``ecutfock`` with
an ultrasoft or PAW file is refused before any file (``ECUTFOCK_US_PAW``, QE_PARITY E9).

Seams: ``_user_pseudo_folder`` and ``_cutoff_hints`` (PQ-D: thin calls into ``pseudo.py`` for QE's site table
and the family manifests), ``_method_keys`` (PQ-B2c: D2/TS/MBD/XDM), ``_n_electrons`` (the charge applied,
PQ-CHG), ``choose_pools`` (PQ-E) and ``box_0d`` with ``BOX_0D_PAD_BOHR`` (gate Q0).

Charged cells (PQ-CHG): the run's net charge is ``qe.tot_charge`` as given, else the calculation's intent or the
structure's (``core.intent.effective_charge``); a nonzero charge is written as ``tot_charge`` on a 3D structure or
a molecule (``caps.CHARGED_CELLS``; a charged slab or chain is refused before any file), with the jellium note
``caps.N5`` (a molecule under Martyna-Tuckerman, its default, gets ``caps.N5_MT`` instead, under Makov-Payne no
note; under 'none' or '2D' N5 and ``caps.N5_IMAGES``; a 3D cell under Makov-Payne N5 and ``caps.N_MP_3D``), and
CRYSTAL's odd-electron rule
(``ion_charges.plan_charge_setup``): an odd electron count without a spin lock stays spin-polarized with smearing
(noted); closed shell it needs smearing, because pw.x stops on an odd count with fixed occupations
(``PW/src/electrons.f90`` 7.4.1: "charge is wrong: smearing is needed"), and so does a fractional count with
fixed occupations. A spin lock needs a spin-polarized run on every run, charged or not (CRYSTAL's
``set_spinlock``), and on a charged run the electron count's parity.

Imports: the standard library, ``mace.core``, ``mace.codes`` and ``mace.methods.dft`` at module level; spglib and
ase inside the functions that use them.
"""
import dataclasses
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from mace.codes import schema as _schema
from mace.codes.base import offer
from mace.codes.qe import capabilities as caps
from mace.codes.qe import pseudo_files
from mace.codes.qe import schema as qschema
from mace.core.calc_types import base_kind
from mace.core.calculation import intent_of
from mace.core.identity import canonical_json, short_hash, structure_fingerprint
from mace.core.intent import effective_charge
from mace.core.kmesh import KMesh, scf_density
from mace.core.refusal import Refusal, RefusedError
from mace.core.run import RunRecord
from mace.core.selection import OfferContext, PartialSelection
from mace.core.structure import Structure
from mace.core.units import BOHR_TO_ANGSTROM, RY_TO_EV
from mace.methods import dft as _dft

CODE = "qe"
SYMPREC = 1e-5                       # Å; QE.md Q3 item 2 (spglib's default), the qe.symprec default
ANGLE_TOL = 1e-6                     # rad; R40's "orthogonal" test (PQ-B §1.2)
TWENTY_BOHR_A = 20.0 * BOHR_TO_ANGSTROM          # 10.583544 Å: the 2D box floor (QE.md Q4, PQ.md:31)
THICKNESS_PAD_BOHR = 10.0            # INPUT_PW assume_isolated='2D': "the atomic thickness + 10 bohr"
#: QE.md E6's proposal for the 0D box, L = max(extent + vacuum, 2 × (extent + 10 bohr)); gate Q0 decides it
BOX_0D_PAD_BOHR = 10.0
from mace.core.structure import MOMENT_KNOWN_MUB as MOMENT_KNOWN  # noqa: E402  (μB: QE.md Q6 "moments known")
MAX_LABEL = 6                        # Modules/ions_base.f90:47 CHARACTER(LEN=6) atm (QE.md Q6)
MAX_SPECIES = 10                     # Modules/parameters.f90:18 ntypx = 10
#: a fixed atom's own species label (FIX-W15): INPUT_PW 7.4.1 ATOMIC_SPECIES, label X: "chemical symbol plus a
#: number or a letter, as in "Xn" (e.g. Fe1) ... max total length cannot exceed 3 characters" (INPUT_PW.def:3601-3605)
MAX_FIXED_LABEL = 3

CUTOFF_NEEDED = "Quantum ESPRESSO wavefunction cutoff needs a value"
NO_STRUCTURE = "Quantum ESPRESSO needs a structure to write an input"
#: (PQ-H0 F7: measured; the user reads the reason in MACE's QE guide)
NOTE_HYBRID_ATOMS_ONLY = ("atoms only: Quantum ESPRESSO's hybrid stress does not match the energy (docs/QE.md, What "
                          "MACE runs)")
#: QE's HSE screening parameter (INPUT_PW screening_parameter default 0.106; qe_dft_list.f90:186-196@qe-7.4.1:
#: "The range separation in Gaussian is precisely 0.11 bohr^-1, instead of 0.106 bohr^-1 in this implementation";
#: dft_setting_routines.f90:536-552 sets it for the native HSE only). A libxc hybrid takes libxc's own ω when pw.x
#: has none (dft_setting_routines.f90:599-601): a dev-node pw.x 7.4.1 HSEsol run (libxc 430) printed
#: <screening_parameter>1.1e-1 in its XML, its `!!` total energy equal to an explicit 0.11 run's to 1e-8 Ry and
#: 8.7 mRy from 0.106's, which is CRYSTAL's HSEsol ω (CRYSTAL23 manual p. 137)
OMEGA_QE = 0.106
NOTE_OMEGA = "ω = 0.106 bohr⁻¹ (Quantum ESPRESSO's default; CRYSTAL's HSE06 uses 0.11)"
OMEGA_LIBXC = {"HSEsol": 0.11}
NOTE_OMEGA_LIBXC = "ω = 0.11 bohr⁻¹ (libxc's default for {name}, as CRYSTAL's {name})"
#: INPUT_PW.def@qe-7.4.1:871-883 ecutfock: "Not implemented for stress calculation and for US-PP and PAW
#: pseudopotentials" (QE_PARITY.md E9 :678, quoted at :541)
ECUTFOCK_US_PAW = ("Quantum ESPRESSO does not implement a reduced exact-exchange cutoff for ultrasoft or PAW "
                   "pseudopotentials: leave ecutfock at ecutrho")
#: an LDA functional (SVWN) on a bundled family: every bundled PseudoDojo table is PBE or PBEsol (pseudo.DEFAULTS,
#: the PBE one derived for any name outside PBESOL_NAMES), so the run records the mismatch and says why (REV-W17)
NOTE_LDA_TABLE = ("{name} is an LDA functional and MACE bundles no LDA pseudopotentials: the {label} table is used "
                  "(give LDA files as your own folder, qe.pseudo_family user)")
NOTE_0D_ATOMS_ONLY = "a molecule's box is not relaxed"
NOTE_PERIODIC = ("the {d}D structure is written as a periodic cell (qe.periodicity 3): the box is a lattice "
                 "vector and no Coulomb truncation is applied")
NOTE_BOX_RAISED = ("the 2D box was raised to c = {c} Å so that assume_isolated='2D' holds (c > 2 × (thickness "
                   "+ 10 bohr) and c ≥ 20 bohr)")
#: the E6 rule's 2 × (extent + 10 bohr) term set a side of a molecule's box although a vacuum was given
NOTE_BOX_0D_RAISED = "the 0D box was raised to {sides} Å so that every side is at least 2 × (extent + 10 bohr)"
#: INPUT_PW esm_bc: its default 'pbc' is "regular periodic calculation (no ESM)"; bc1 is vacuum-slab-vacuum
NOTE_ESM_BC = "esm_bc = 'bc1' (vacuum on both sides of the slab: ESM's boundary without electrodes)"
NOTE_NO_CELL_FORM = "qe.cell applies to 3D cells only: the {d}D structure is written in its canonical frame"
NOTE_FIXED_INPUT = "fixed atoms are numbered on your structure: the input cell is written"
# CRYSTAL's spin-lock rules on every run (mace/codes/crystal/d12/ion_charges.py, plan_charge_setup :692-693 and
# set_spinlock :785-787, :796-798); pw.x 7.4.1 stops on both (setup.f90:364 + electrons.f90:1062-1066, and
# input.f90:768-769 "tot_magnetization requires nspin=2")
LOCK_PARITY = "spin lock {v} does not fit {n} electrons (nα−nβ must have the parity of the electron count)"
LOCK_CLOSED_SHELL = ("the spin lock fixes nα−nβ of a spin-polarized run, but this run is closed shell; make it "
                     "spin-polarized first")
# a fractional count with fixed occupations: pw.x 7.4.1 stops (input.f90:771-780 with a lock, electrons.f90:1062-1066
# closed shell)
FRACTIONAL_FIXED = ("a fractional electron count ({n}) needs smeared occupations: pw.x stops with fixed occupations "
                    "(it runs: smearing on)")
# tot_charge is per written cell: a charged run whose qe.cell changes the atom count is refused (REV-W18 finding 11,
# option (b)) until the convention is set against CRYSTAL's CHARGED, which applies to CRYSTAL's primitive cell
CHARGE_CELL_SIZE = ("the net charge is per written cell, and the {form} cell has {w} atoms where your structure has "
                    "{n}: pass --qe-cell input to charge the cell as given")
# CRYSTAL's odd-electron rule on a charged cell (mace/codes/crystal/d12/ion_charges.py, plan_charge_setup)
ODD_CLOSED_FIXED = ("{n} electrons per cell is odd, which pw.x does not run closed shell with fixed occupations "
                    "(it stops: charge is wrong): turn spin polarization or smearing on")
NOTE_ODD_SPIN = ("{n} electrons per cell is odd and no spin lock was given: the run is spin-polarized with smeared "
                 "occupations; set a spin lock for a localized open-shell state")
NOTE_ODD_CLOSED = ("{n} electrons per cell is odd and the run is not spin-polarized, so it stays closed shell (a "
                   "half-filled band); turn spin polarization on and set a spin lock for a localized open-shell state")
NOTE_FRACTIONAL = "a fractional electron count ({n}): no spin rule is applied"
NOTE_MESH_SYMMETRIC = ("k mesh {now} on the written cell's vectors (the density rule gave {was} on the "
                       "conventional axes) so that the mesh keeps the cell's symmetry")
#: the same for a grid the rule did not compute: the parent's grid mapped to this cell, or the user's k-point spacing
NOTE_MESH_SYMMETRIC_FROM = {
    "mapped": ("k mesh {now} on the written cell's vectors (the parent's grid, mapped to this cell, was {was}) so "
               "that the mesh keeps the cell's symmetry"),
    "spacing": ("k mesh {now} on the written cell's vectors (your k-point spacing gave {was}) so that the mesh keeps "
                "the cell's symmetry")}

# Key order (QE.md Q1 with E15/E20's line); keys not listed follow in INPUT_PW.def order within their namelist
# (the order below after the Q1 keys is INPUT_PW.def@qe-7.4.1's, for the keys MACE writes).
_ORDER = {
    "&CONTROL": ("calculation", "prefix", "outdir", "pseudo_dir", "disk_io", "tprnfor", "tstress", "etot_conv_thr",
                 "forc_conv_thr", "nstep", "max_seconds"),
    "&SYSTEM": ("ibrav", "nat", "ntyp", "ecutwfc", "ecutrho", "ecutfock", "nosym", "input_dft", "nqx1", "nqx2",
                "nqx3", "exxdiv_treatment", "vdw_corr", "dftd3_version", "dftd3_threebody", "tot_charge",
                "nspin",
                "starting_magnetization", "tot_magnetization", "occupations", "smearing", "degauss",
                "assume_isolated",
                "nbnd", "nr1", "nr2", "nr3", "nr1s", "nr2s", "nr3s", "noinv", "use_all_frac", "exx_fraction",
                "screening_parameter", "x_gamma_extrapolation", "ecutvcut"),
    "&ELECTRONS": ("conv_thr", "electron_maxstep", "mixing_beta", "mixing_mode", "diagonalization",
                   "exx_maxstep", "scf_must_converge", "mixing_ndim", "startingpot", "startingwfc"),
    "&IONS": ("trust_radius_max", "ion_dynamics", "pot_extrapolation", "wfc_extrapolation", "upscale", "bfgs_ndim",
              "trust_radius_min", "trust_radius_ini"),
    "&CELL": ("cell_dofree", "press", "press_conv_thr", "cell_dynamics", "wmass", "cell_factor"),
}
_NAMELISTS = ("&CONTROL", "&SYSTEM", "&ELECTRONS", "&IONS", "&CELL")

#: qe.* specs with a rule of their own below; every other qe.* spec is written by W1 under its KEYS row
_OWN_RULE = frozenset({
    "qe.periodicity", "qe.vacuum", "qe.symmetry", "qe.cell", "qe.symprec", "qe.cell_only", "qe.cell_dofree",
    "qe.fixed_atoms", "qe.dftd3_threebody", "qe.pseudo_family", "qe.cutoff_hint", "qe.ecutwfc", "qe.ecutrho",
    "qe.smearing_temperature", "qe.starting_magnetization", "qe.smearing", "qe.float_smearing",
    "qe.assume_isolated", "qe.disk_io", "qe.press_conv_thr", "qe.tot_charge"})
_GIVEN = ("user", "parent", "parent-mapped")


# --- small helpers -------------------------------------------------------------------------------------------

def _refusal(reason: str, axis: str = "", category: str = "setting") -> Refusal:
    return Refusal(reason, axis=axis, code=CODE, category=category)


def _fmt_float(x: float, spec: str = ".10g") -> str:
    text = format(float(x), spec)
    return "0" if text in ("-0", "0") else text


def _coord(x: float) -> str:
    """A cell component or coordinate (QE.md Q1: ``.15g``); noise below 1e-12 is written 0."""
    x = 0.0 if abs(x) < 1e-12 else x
    return _fmt_float(x, ".15g")


#: the text of an input MACE wrote and nobody changed while ``mace convert`` writes it again as a new calculation of
#: its structure (``carried``), else None
_OWN_TEXT: List[Optional[str]] = [None]


def carried(path):
    """A context in which the cell rows and positions written are the input ``path``'s own text wherever the written
    value equals the printed one (no last digit moved by a second standardization); every other value is formatted.
    ``mace convert`` opens it for an input MACE wrote and nobody changed (``cli._carried``)."""
    import contextlib

    @contextlib.contextmanager
    def held():
        _OWN_TEXT[0] = Path(path).read_text(encoding="utf-8")
        try:
            yield
        finally:
            _OWN_TEXT[0] = None
    return held()


def _own_cards() -> Tuple[List[List[str]], List[Tuple[str, List[str]]]]:
    """The carried input's cell rows and position lines as printed: ([[three texts]] per row, [(label, [three
    texts])] per atom); empty lists when no input is carried or its cards are not in the form this writer prints."""
    text = _OWN_TEXT[0]
    if not text:
        return [], []
    lines = text.splitlines()
    try:
        i, j = lines.index("CELL_PARAMETERS angstrom"), lines.index("ATOMIC_POSITIONS crystal")
    except ValueError:
        return [], []
    positions = []
    for line in lines[j + 1:]:
        words = line.split()
        if not line.startswith("  ") or len(words) < 4:
            break
        positions.append((words[0], words[1:4]))
    return [line.split() for line in lines[i + 1:i + 4]], positions


def _kept(text: Optional[str], x: float) -> str:
    """``text`` (the carried input's own) when it prints ``x`` to its last digit, else ``_coord(x)``."""
    if text is not None:
        try:
            if abs(float(text) - x) <= 1e-12 * max(1.0, abs(x)):
                return text
        except ValueError:
            pass
    return _coord(x)


def _value_text(value: Any, spec: str = ".10g") -> str:
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _fmt_float(value, spec)
    # a Fortran character constant: an apostrophe inside is doubled (REV-W17 finding 10; schema.check_text refuses a
    # line break or control character before this, so one value stays one key of its namelist)
    return "'%s'" % str(value).replace("'", "''")


def _det(m) -> float:
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _inverse(m):
    d = _det(m)
    if abs(d) < 1e-12:
        raise ValueError("a singular cell")
    c = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            a = [[m[r][s] for s in range(3) if s != j] for r in range(3) if r != i]
            c[j][i] = ((-1) ** (i + j)) * (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / d
    return c


def _fractional(positions, lattice) -> List[List[float]]:
    """Fractional coordinates of Cartesian ``positions`` on three lattice rows (r = f · L)."""
    inv = _inverse(lattice)
    return [[sum(p[k] * inv[k][i] for k in range(3)) for i in range(3)] for p in positions]


def _norm(v) -> float:
    return math.sqrt(sum(x * x for x in v))


def _angle(u, v) -> float:
    c = sum(a * b for a, b in zip(u, v)) / (_norm(u) * _norm(v))
    return math.acos(max(-1.0, min(1.0, c)))


def _symbol(z: int) -> str:
    return _schema._SYMBOLS[z - 1]


def _parse_default(text: Optional[str]) -> Any:
    """INPUT_PW's default as ``KEYS`` states it (``"0.7D0"``, ``".FALSE."``, ``"'plain'"``); ``None`` when it is
    not a plain value (``"4 * ecutwfc"``, ``"the k mesh"``)."""
    if text is None:
        return None
    t = text.strip()
    if t.startswith("'"):
        return t[1:].split("'", 1)[0]
    word = t.split()[0].strip(",")
    if word.upper() in (".TRUE.", "TRUE", ".T."):
        return True
    if word.upper() in (".FALSE.", "FALSE", ".F."):
        return False
    try:
        return float(word.replace("D", "E").replace("d", "e"))
    except ValueError:
        return None


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-15)
    return a == b


# --- pseudopotential seams (PQ-D: mace/codes/qe/pseudo.py) ----------------------------------------------------

def _user_pseudo_folder(calc) -> Optional[Path]:
    """The user's pseudopotential folder: ``[qe] pseudo_dir`` of the site file (``~`` expanded), else ``None``
    (QE.md Q15, Q16; read through the site loader by ``pseudo.user_folder``). A site value MACE cannot use gives
    ``None`` here and its refusal from ``pseudo.resolve``."""
    from mace.codes.qe import pseudo
    try:
        return pseudo.user_folder()
    except RefusedError:
        return None


def _family_manifests() -> Tuple[Path, ...]:
    """The family manifests MACE knows: the bundled ones, then those of families installed from a tarball."""
    from mace.codes.qe import pseudo
    return pseudo.manifest_paths()


def _cutoff_hints(calc, files: Mapping[str, "pseudo_files.PseudoFile"],
                  manifests: Optional[Sequence[Path]] = None) -> Optional[Dict[str, Dict[str, float]]]:
    """Element -> ``{"low", "normal", "high"}`` (Ha) from the manifest every file matches by sha256, else ``None``
    (QE.md Q9: a folder whose files match no manifest has no hints). A manifest is QC16's
    ``{"family", "elements": {El: {"file", "sha256", "z_valence", "hints": {...}}}}``."""
    import json
    for path in (_family_manifests() if manifests is None else manifests):
        try:
            table = json.loads(Path(path).read_text(encoding="utf-8"))["elements"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        hints: Dict[str, Dict[str, float]] = {}
        for el, pf in files.items():
            entry = table.get(el) if isinstance(table, dict) else None
            if not isinstance(entry, dict) or str(entry.get("sha256", "")).lower() != pf.sha256:
                break
            h = entry.get("hints")
            if not isinstance(h, dict) or not all(isinstance(h.get(k), (int, float)) for k in ("low", "normal", "high")):
                break
            hints[el] = {k: float(h[k]) for k in ("low", "normal", "high")}
        else:
            if hints:
                return hints
    return None


def _n_electrons(structure: Structure, files: Mapping[str, "pseudo_files.PseudoFile"], charge: float = 0.0) -> float:
    """The valence-electron count: Σ ``z_valence`` over the sites − ``charge`` (the PQ-CHG seam)."""
    return sum(files[_symbol(z)].z_valence for z in structure.numbers) - float(charge)


def _net_charge(calc, structure: Structure) -> Tuple[float, bool]:
    """(the run's net charge, whether ``qe.tot_charge`` gave it): the option as given (user, else parent), else
    the intent's or the structure's (``effective_charge``), else 0."""
    _, user, parent = _options_by_origin(calc)
    for given in (user, parent):
        if given.get("qe.tot_charge") is not None:
            return float(given["qe.tot_charge"]), True
    return float(effective_charge(intent_of(calc), structure)[0]), False


def _charge_text(q: float) -> str:
    """``tot_charge`` as a Fortran REAL: 2.0, 0.5, -1.0."""
    text = _fmt_float(q)
    return text + ".0" if text.lstrip("-").isdigit() else text


def choose_pools(n_irr: int, nspin: int, ntasks: int, *, hybrid: bool, stress: bool) -> int:
    """``-nk`` (QE.md X5, QC4): the largest divisor ``nk`` of ``ntasks`` with ``ntasks / nk ≥ 4`` and
    ``nk ≤ n_irr × (2 if nspin == 2 else 1)``; 1 for a hybrid functional whenever stress is computed."""
    if hybrid and stress:
        return 1
    top = max(1, int(n_irr)) * (2 if nspin == 2 else 1)
    best = 1
    for nk in range(1, max(1, int(ntasks)) + 1):
        if ntasks % nk == 0 and ntasks // nk >= 4 and nk <= top:
            best = nk
    return best


def box_0d(extents: Sequence[float], vacuum: float) -> Tuple[float, float, float]:
    """The 0D box per axis (Å): ``max(extent + vacuum, 2 × (extent + BOX_0D_PAD_BOHR bohr))`` (QE.md E6)."""
    pad = BOX_0D_PAD_BOHR * BOHR_TO_ANGSTROM
    return tuple(max(e + vacuum, 2.0 * (e + pad)) for e in extents)


# --- symmetry and the written cell ----------------------------------------------------------------------------

def _types(numbers, magmoms, fixed=frozenset()) -> Tuple[List[int], List[Tuple[int, float]]]:
    """spglib types from ``(Z, round(magmom, 2))`` pairs (QE.md Q3 item 2) and the pair of each type; a site in
    ``fixed`` (the fixed atoms written as their own species) is a type of its own."""
    keys: List[Tuple[int, float]] = []
    out = []
    for i, z in enumerate(numbers):
        m = round(magmoms[i], 2) if magmoms else 0.0
        key = (z, m + 0.0) + ((True,) if i in fixed else ())
        if key not in keys:
            keys.append(key)
        out.append(keys.index(key) + 1)
    return out, keys


def _dataset_value(ds: Any, name: str) -> Any:
    try:
        return getattr(ds, name)
    except AttributeError:
        return ds[name]


def _spglib_cell(lattice, fractions, types):
    return ([list(map(float, v)) for v in lattice], [list(map(float, f)) for f in fractions], list(types))


def _standardize(structure: Structure, to_primitive: bool, symprec: float):
    """spglib ``standardize_cell`` with moment-aware types: (lattice rows, fractions, numbers, magmoms, record)."""
    import spglib
    types, keys = _types(structure.numbers, structure.magmoms)
    cell = _spglib_cell(structure.lattice, _fractional(structure.positions, structure.lattice), types)
    out = spglib.standardize_cell(cell, to_primitive=to_primitive, no_idealize=False, symprec=symprec)
    ds = spglib.get_symmetry_dataset(cell, symprec=symprec)
    if out is None or ds is None:
        return None
    lat, pos, t = out
    def rounded(rows):                  # 12 decimals: the record stays byte-stable across spglib versions
        return [[round(float(x), 12) + 0.0 for x in row] for row in rows]
    record = {"space_group": int(_dataset_value(ds, "number")),
              "transformation_matrix": rounded(_dataset_value(ds, "transformation_matrix")),
              "origin_shift": rounded([_dataset_value(ds, "origin_shift")])[0],
              "std_rotation_matrix": rounded(_dataset_value(ds, "std_rotation_matrix"))}
    fractions = []
    for f in pos:
        g = [float(x) % 1.0 for x in f]
        fractions.append([0.0 if (abs(x) < 1e-12 or abs(x - 1.0) < 1e-12) else x for x in g])
    numbers = [keys[int(i) - 1][0] for i in t]
    magmoms = [keys[int(i) - 1][1] for i in t]
    return [tuple(float(x) for x in row) for row in lat], fractions, numbers, magmoms, record


def irreducible_count(lattice, fractions, types, grid, *, symmetry: bool = True, time_reversal: bool = True,
                      symprec: float = SYMPREC) -> int:
    """The spin-free number of irreducible k points of a Γ-centered ``grid`` (QE.md X5, PQ-B §0 row 7):
    spglib's reduction with the crystal symmetry; with ``symmetry`` off (``nosym``) time reversal only, and with
    ``time_reversal`` off too (``noinv``) the full mesh."""
    n1, n2, n3 = (int(x) for x in grid)
    total = n1 * n2 * n3
    if not symmetry:
        if not time_reversal:
            return total
        selfs = 1
        for n in (n1, n2, n3):
            selfs *= 2 if n % 2 == 0 else 1
        return (total + selfs) // 2
    import spglib
    mapping, _ = spglib.get_ir_reciprocal_mesh([n1, n2, n3], _spglib_cell(lattice, fractions, types),
                                               is_shift=[0, 0, 0], is_time_reversal=time_reversal, symprec=symprec)
    return len(set(int(x) for x in mapping))


def _rotations(lattice, fractions, types, symprec: float) -> List[List[List[int]]]:
    """spglib's rotations of the cell in the basis of its own vectors (fractional coordinates)."""
    import spglib
    sym = spglib.get_symmetry(_spglib_cell(lattice, fractions, types), symprec=symprec)
    return [[[int(x) for x in row] for row in r] for r in (sym["rotations"] if sym is not None else ())]


def mesh_breaks(grid: Sequence[int], rotations) -> List[Tuple[int, int]]:
    """The pairs (i, j) of written vectors a Γ-centered ``grid`` (factor i on reciprocal vector i) makes
    inequivalent although an operation mixes them: empty when every operation maps the mesh onto itself.
    A rotation W (direct fractional basis) acts on reciprocal fractional coordinates as (W^T)^-1; the group
    holds W^-1 with W, so the mesh {m_i / n_i} is invariant exactly when n_i * W[j][i] is a multiple of n_j for
    every W, i, j (the image of the step e_j / n_j has component W^T[i][j] / n_j along b_i)."""
    bad = set()
    for w in rotations:
        for i in range(3):
            for j in range(3):
                if i != j and w[j][i] and (grid[i] * w[j][i]) % grid[j]:
                    bad.add((min(i, j), max(i, j)))
    return sorted(bad)


def _gram(rows) -> List[List[float]]:
    return [[sum(a * b for a, b in zip(u, v)) for v in rows] for u in rows]


def _is_conventional_basis(lattice, structure: Structure, symprec: float) -> bool:
    """Whether the written vectors are spglib's conventional vectors (same metric, same order), the axes
    ``scf_density``'s factors belong to; True when spglib finds no standard cell (nothing to map)."""
    got = _standardize(structure, False, symprec)
    if got is None:
        return True
    g, h = _gram(lattice), _gram(got[0])
    scale = max(abs(x) for row in h for x in row)
    return all(abs(a - b) <= 1e-3 * scale for r, s in zip(g, h) for a, b in zip(r, s))


def symmetric_scf_grid(grid: Sequence[int], conventional_basis: bool, rotations,
                       rule: str = "scf_density") -> Tuple[Tuple[int, int, int], str]:
    """``scf_density``'s factors (on the conventional axes) as factors on the written 3D cell's vectors (O4),
    with the note of any change. On the conventional vectors they stay (raised to the larger of two vectors
    the symmetry mixes, should it do so). On any other basis (the primitive cell of a centered lattice, an
    input cell given in another basis) the three vectors get one factor, the largest: the rule MACE's CRYSTAL
    decks follow (``d12_constants.symmetric_k_points``: "a centered lattice (the factors are along its
    primitive vectors) gets one factor for all three"; CRYSTAL itself stops on SHRINK BREAKS SYMMETRY), which
    every operation maps onto itself. ``rule`` (the record's k-mesh rule) names the grid the note started from: the
    density rule's, the parent's grid mapped to this cell, or the user's k-point spacing."""
    g = [int(x) for x in grid]
    if not conventional_basis:
        k = max(g)
        out = (k, k, k)
    else:
        out = tuple(g)
        while True:
            bad = mesh_breaks(out, rotations)
            if not bad:
                break
            i, j = bad[0]
            k = max(out[i], out[j])
            out = tuple(k if n in (i, j) else out[n] for n in range(3))
    text = NOTE_MESH_SYMMETRIC_FROM.get(str(rule).split(":", 1)[0], NOTE_MESH_SYMMETRIC)
    note = "" if out == tuple(g) else text.format(was=" ".join(map(str, g)), now=" ".join(map(str, out)))
    return out, note


class _Cell:
    """The cell about to be written: rows (Å), fractions, numbers, magmoms; and what the write records."""

    def __init__(self, lattice, fractions, numbers, magmoms, periodicity, *, vacuum_A=None, record=None):
        self.lattice = [tuple(v) for v in lattice]
        self.fractions = [list(f) for f in fractions]
        self.numbers = list(numbers)
        self.magmoms = list(magmoms) if magmoms else [0.0] * len(numbers)
        self.periodicity = periodicity          # the periodicity written (3: no truncation)
        self.vacuum_A = vacuum_A
        self.record = dict(record or {})
        self.notes: List[str] = []

    def structure(self, pbc, symmetry=None) -> Structure:
        """The written cell as a ``Structure`` with ``pbc`` (the validation and k-mesh context)."""
        lattice = tuple(tuple(v) if p else None for v, p in zip(self.lattice, pbc))
        positions = tuple(tuple(sum(f[i] * self.lattice[i][k] for i in range(3)) for k in range(3))
                          for f in self.fractions)
        extra = {} if symmetry is None else {"symmetry": symmetry}
        return Structure.from_cell(tuple(self.numbers), positions, lattice, pbc=tuple(pbc),
                                   magmoms=tuple(float(m) for m in self.magmoms), **extra)


def _cell_3d(structure: Structure, form: Optional[str], symprec: float) -> _Cell:
    lattice = [tuple(v) for v in structure.lattice]
    fractions = _fractional(structure.positions, lattice)
    magmoms = list(structure.magmoms) or [0.0] * len(structure.numbers)
    if form == "input":
        return _Cell(lattice, fractions, structure.numbers, magmoms, 3, record={"form": "input"})
    to_primitive = form != "conventional"
    got = _standardize(structure, to_primitive, symprec)
    if got is None:
        cell = _Cell(lattice, fractions, structure.numbers, magmoms, 3, record={"form": "input"})
        cell.notes.append("spglib found no standard cell: the input cell is written")
        return cell
    lat, frac, numbers, mags, record = got
    record.update({"form": "primitive" if to_primitive else "conventional", "symprec": symprec,
                   "n_atoms_in": len(structure.numbers), "n_atoms_written": len(numbers)})
    return _Cell(lat, frac, numbers, mags, 3, record=record)


def _extent(values: Sequence[float]) -> float:
    return (max(values) - min(values)) if values else 0.0


def _cell_low_dim(structure: Structure, d: int, vacuum: float, vacuum_given: bool, periodic: bool,
                  isolated: Optional[str] = None) -> Tuple[Optional[_Cell], List[Refusal]]:
    """2D (QE.md Q4), 1D (QC12) and 0D (E6) boxes in the canonical frame (X20: no spglib transform). ``isolated``
    (the canonical ``qe.assume_isolated``, None for the default) shapes two of them: ESM's slab is centered at z = 0
    (INPUT_PW: the slab "centered around z=0"; its fractional z stay unwrapped, negative below the mid-plane), and
    Makov-Payne's molecule gets a cubic box (PW/src/input.f90:1698-1703: pw.x reads an ibrav=0 cell's lattice through
    at2ibrav and stops unless it is cubic)."""
    pos = [tuple(p) for p in structure.positions]
    xs, ys, zs = ([p[k] for p in pos] for k in range(3))
    magmoms = list(structure.magmoms) or [0.0] * len(pos)
    record = {"form": "canonical"}
    if d == 2:
        a, b = structure.lattice[0], structure.lattice[1]
        thickness = _extent(zs)
        c = thickness + vacuum
        need = max(2.0 * (thickness + THICKNESS_PAD_BOHR * BOHR_TO_ANGSTROM), TWENTY_BOHR_A)
        notes = []
        if c < need and not periodic:
            if vacuum_given:
                return None, [_refusal(caps.R15.format(n=round(need, 3), t=round(thickness, 3)), "qe.vacuum")]
            c = need
            notes.append(NOTE_BOX_RAISED.format(c=_fmt_float(c, ".6g")))
        mid = 0.0 if isolated == "esm" and not periodic else c / 2.0
        shift = mid - (max(zs) + min(zs)) / 2.0
        lattice = [tuple(a), tuple(b), (0.0, 0.0, c)]
        moved = [(p[0], p[1], p[2] + shift) for p in pos]
        cell = _Cell(lattice, _fractional(moved, lattice), structure.numbers, magmoms, 3 if periodic else 2,
                     vacuum_A=c - thickness, record=record)
        cell.notes.extend(notes)
        return cell, []
    if d == 1:
        a = structure.lattice[0]
        ly, lz = _extent(ys) + vacuum, _extent(zs) + vacuum
        dy, dz = ly / 2.0 - (max(ys) + min(ys)) / 2.0, lz / 2.0 - (max(zs) + min(zs)) / 2.0
        lattice = [tuple(a), (0.0, ly, 0.0), (0.0, 0.0, lz)]
        moved = [(p[0], p[1] + dy, p[2] + dz) for p in pos]
        cell = _Cell(lattice, _fractional(moved, lattice), structure.numbers, magmoms, 3 if periodic else 1,
                     vacuum_A=min(ly - _extent(ys), lz - _extent(zs)), record=record)
        if not periodic:
            cell.notes.append(caps.N2.format(v=_fmt_float(cell.vacuum_A, ".6g")))
        return cell, []
    extents = [_extent(v) for v in (xs, ys, zs)]
    box = box_0d(extents, vacuum)
    raised = any(box[k] > extents[k] + vacuum for k in range(3))
    if isolated == "makov-payne":
        box = (max(box),) * 3
    centers = [(max(v) + min(v)) / 2.0 for v in (xs, ys, zs)]
    lattice = [(box[0], 0.0, 0.0), (0.0, box[1], 0.0), (0.0, 0.0, box[2])]
    moved = [tuple(p[k] - centers[k] + box[k] / 2.0 for k in range(3)) for p in pos]
    cell = _Cell(lattice, _fractional(moved, lattice), structure.numbers, magmoms, 3 if periodic else 0,
                 vacuum_A=min(box[k] - extents[k] for k in range(3)), record=record)
    if periodic:
        return cell, []
    sides = dict(zip("abc", (_fmt_float(x, ".6g") for x in box)))
    v = _fmt_float(cell.vacuum_A, ".6g")
    note = {"makov-payne": caps.N1_MP.format(a=sides["a"]), "none": caps.N1_NONE.format(v=v, **sides),
            "2D": caps.N1_2D.format(v=v)}.get(isolated, caps.N1.format(**sides))
    cell.notes.append(note)
    if raised and vacuum_given:
        cell.notes.append(NOTE_BOX_0D_RAISED.format(sides=" × ".join(sides.values())))
    return cell, []


def _r40(cell: _Cell, dofree: Optional[str]) -> List[Refusal]:
    """R40 on the written cell (QE.md E21, E28; INPUT_PW.def:2957-2959, Modules/cell_base.f90:762-830)."""
    if dofree is None or cell.periodicity != 3:
        return []
    a, b, c = cell.lattice
    right = math.pi / 2.0
    axis3 = abs(_angle(a, c) - right) <= ANGLE_TOL and abs(_angle(b, c) - right) <= ANGLE_TOL
    if dofree in caps.R40_AXIS3_ONLY and not axis3:
        return [_refusal(caps.R40.format(value=dofree, need=caps.R40_PERPENDICULAR), "qe.cell_dofree")]
    if dofree in caps.R40_ALL_AXES and not (axis3 and abs(_angle(a, b) - right) <= ANGLE_TOL):
        return [_refusal(caps.R40.format(value=dofree, need=caps.R40_ORTHOGONAL), "qe.cell_dofree")]
    return []


# --- the k-mesh policy (registered by backend.py as scf_density) ------------------------------------------------

def _conventional(structure: Structure, symprec: float = SYMPREC) -> Tuple[Tuple[float, float, float], Optional[int]]:
    got = _standardize(structure, False, symprec)
    if got is None:
        return tuple(_norm(v) for v in structure.lattice), None
    lat, _, _, _, record = got
    return tuple(_norm(v) for v in lat), record["space_group"]


def scf_density_policy(structure: Structure, parent_kmesh: Optional[KMesh] = None) -> KMesh:
    """The ``scf_density`` k mesh of ``structure`` (QE.md Q5): 3D from the lengths and space group of spglib's
    standardized conventional cell (moment-aware types), 2D from ``|a|``, ``|b|`` and
    ``SymmetryHint.layer_group`` (MACE's layer-group numbering, CRYSTAL's: mace.core.layer_groups), 1D from
    ``|a|``; factor i on the written vector i. A parent's mesh is returned as given."""
    pbc = structure.pbc
    if parent_kmesh is not None:
        return KMesh(grid=tuple(parent_kmesh.grid), shift=(0, 0, 0), pbc=pbc, rule="qe:parent")
    d = structure.periodicity
    if d == 3:
        lengths, sg = _conventional(structure)
        grid = scf_density(lengths, pbc, space_group=sg)
    elif d in (1, 2):
        lengths = tuple(_norm(v) if v is not None else None for v in structure.lattice)
        grid = scf_density(lengths, pbc, layer_group=structure.symmetry.layer_group if d == 2 else None)
    else:
        grid = (1, 1, 1)
    return KMesh(grid=tuple(grid), shift=(0, 0, 0), cell=structure.lattice, pbc=pbc, rule="qe:scf_density")


# --- species and spin -----------------------------------------------------------------------------------------

def species_labels(numbers: Sequence[int], magmoms: Sequence[float], *, collapse=frozenset(), fixed=frozenset()
                   ) -> Tuple[List[str], List[Tuple[str, str, float]]]:
    """(label per site, species in order of first appearance as (label, element, moment)); QE.md Q6's split:
    one species per (element, rounded moment), groups ordered positive, zero, negative then by |m| descending,
    labeled ``Fe`` for one group, else ``Fe1``, ``Fe2``, ...; an element in ``collapse`` keeps one species.

    The sites in ``fixed`` (fixed atoms, FIX-W15) are groups of their own, numbered after the free groups of
    their element (``C1`` free, ``C2`` fixed), with the same pseudopotential: pw.x then keeps only the symmetry
    operations that map fixed atoms onto fixed atoms, as the constraint allows (a fixed atom sharing an orbit
    with free ones stopped pw.x 7.4.1 in checkallsym, PQ-B run 8). An element whose atoms are all fixed keeps
    its plain label."""
    moments = [round(m, 2) + 0.0 for m in magmoms] if magmoms else [0.0] * len(numbers)
    keys = [(_symbol(z), None if _symbol(z) in collapse else m, i in fixed)
            for i, (z, m) in enumerate(zip(numbers, moments))]
    groups: Dict[str, List[Tuple[Optional[float], bool]]] = {}
    for el, m, f in keys:
        groups.setdefault(el, [])
        if (m, f) not in groups[el]:
            groups[el].append((m, f))
    names: Dict[Tuple[str, Optional[float], bool], str] = {}
    for el, gs in groups.items():
        if len(gs) == 1:
            names[(el,) + gs[0]] = el
            continue
        ordered = sorted(gs, key=lambda g: (g[1], 0 if g[0] is None or g[0] > 0 else 1 if g[0] == 0 else 2,
                                            -abs(g[0] or 0.0)))
        for i, g in enumerate(ordered):
            names[(el,) + g] = "%s%d" % (el, i + 1)
    labels, species, seen = [], [], set()
    for key, m in zip(keys, moments):
        lab = names[key]
        labels.append(lab)
        if lab not in seen:
            seen.add(lab)
            species.append((lab, key[0], m if key[1] is not None or len(set(moments[j] for j, k in enumerate(keys)
                                                                            if k[0] == key[0])) == 1 else 0.0))
    return labels, species


def label_refusals(species: Sequence[Tuple[str, str, float]]) -> List[Refusal]:
    """R16: a label over 6 characters or more than 10 species (QE.md Q6, E2)."""
    for lab, el, _ in species:
        if len(lab) > MAX_LABEL:
            return [_refusal(caps.R16.format(El=el), "qe.starting_magnetization", "unsupported")]
    if len(species) > MAX_SPECIES:
        counts: Dict[str, int] = {}
        for _, el, _ in species:
            counts[el] = counts.get(el, 0) + 1
        el = max(counts, key=lambda e: counts[e])
        return [_refusal(caps.R16.format(El=el), "qe.starting_magnetization", "unsupported")]
    return []


def _clip(x: float) -> float:
    return max(-0.99, min(0.99, x))


# --- site-keyed starting magnetization (a CIF's site labels in qe.starting_magnetization) -----------------------

#: a site-keyed value rides in the typed copy's magmoms as ``SITE_VALUE + value`` (``_site_typed``), so spglib's
#: types and the species split keep it apart from every moment of the same element (no site moment nears 500 μB)
SITE_VALUE = 1000.0
NOTE_SITE_SPECIES = "the species names are MACE's, not your site labels: {pairs}"
#: the treatment a written 2D or 0D cell gets when none is given (QE.md D7; QE-DIM D1) and its note in ``run.options``
DIMENSION_ISOLATED = {2: "2D", 0: "martyna-tuckerman"}
NOTE_DIMENSION_DEFAULT = "the dimensionality's default"
#: two site values of one element that round to the same 0.01 are one species (``species_labels``): one is written
NOTE_SITE_ROUNDED = "your starting magnetizations {values} round to one species: {kept} is written for each"
#: INPUT_PW 7.4.1 (the pinned reference, qe/versions.json; the same sentence in 7.2 to 7.5) starting_magnetization,
#: NOTE 2: "If you fix the magnetization with tot_magnetization, do not specify starting_magnetization" (a spin lock
#: writes tot_magnetization)
LOCK_STARTING = ("a spin lock writes tot_magnetization, and INPUT_PW says: if you fix the magnetization with "
                 "tot_magnetization, do not specify starting_magnetization; drop one")
NOTE_LOCK_STARTING = ("the parent's starting magnetization is not written: a spin lock writes tot_magnetization "
                      "(INPUT_PW starting_magnetization, NOTE 2)")
NOTE_SITE_PARENT = "the parent's starting magnetization for {sites} is not used: this structure has no such site"


def _site_value(m: float) -> Optional[float]:
    """The site-keyed value a typed moment carries (``_site_typed``), else None."""
    return m - SITE_VALUE if m > SITE_VALUE / 2 else None


def site_keyed(structure: Structure, mag: Optional[Mapping[str, Any]]) -> Tuple[Dict[int, float], List[str]]:
    """``({site index: value}, keys the structure does not label)`` of the site keys of the moment map ``mag``
    (its keys that are not element symbols name ``Structure.labels``); element keys are left to the species rule."""
    keys = {k: float(v) for k, v in (mag or {}).items() if k not in _schema._SYMBOLS}
    labels = structure.labels
    sites = {i: keys[lab] for i, lab in enumerate(labels) if lab in keys}
    return sites, [k for k in keys if k not in labels]


def _site_typed(structure: Structure, sites: Mapping[int, float]) -> Structure:
    """``structure`` with each site-keyed site's value in its magmoms as ``SITE_VALUE + value``: the copy whose
    types spglib standardizes (``_types``, ``_standardize``) and the species split reads (QE.md Q6)."""
    mags = list(structure.magmoms) or [0.0] * len(structure.numbers)
    for i, v in sites.items():
        mags[i] = SITE_VALUE + v
    return dataclasses.replace(structure, magmoms=tuple(mags))


def _species_label(label: str, element: str) -> bool:
    """A site label pw.x and MACE's reader take as a species label of ``element``: at most six characters (R16), the
    symbol then digits, letters, ``_`` or ``-`` (INPUT_PW ATOMIC_SPECIES), read back as ``element``."""
    from mace.codes.qe.read import element_of
    return (len(label) <= MAX_LABEL and label.startswith(element)
            and all(c.isalnum() or c in "_-" for c in label) and element_of(label) == element)


def _site_species(labels: List[str], species: List[Tuple[str, str, float]], names: Mapping[Tuple[str, float], List[str]],
                  fixed: frozenset) -> Tuple[List[str], List[Tuple[str, str, float]], str]:
    """The species of the site-keyed sites named by their CIF labels when each takes one label that is a valid
    species label (A4); else MACE's labels and a note that names each species' sites. ``names``: (element, typed
    value rounded as ``species_labels`` rounds it) -> the labels of those sites."""
    keyed = [(lab, el, names[(el, m)]) for lab, el, m in species if (el, m) in names]
    rename = {lab: got[0] for lab, el, got in keyed if len(got) == 1 and _species_label(got[0], el)}
    others = {lab for lab, _, _ in species if lab not in rename}
    if not fixed and len(rename) == len(keyed) and not (set(rename.values()) & others):
        return ([rename.get(x, x) for x in labels], [(rename.get(lab, lab), el, m) for lab, el, m in species], "")
    pairs = ["species %s = your sites %s" % (lab, ", ".join(got)) for lab, _, got in sorted(keyed) if got != [lab]]
    return labels, species, NOTE_SITE_SPECIES.format(pairs="; ".join(pairs)) if pairs else ""


# --- the method keys (one function; PQ-B2c adds branches) -------------------------------------------------------

def _dispersion(method) -> Optional[str]:
    d = getattr(method, "dispersion", None)
    return "D3BJ" if d == "D3" else d


#: the pseudopotential family (Q16) of a hybrid whose ``input_dft`` is not its family's name (QE.md Q8's table:
#: HSE06, PBE0 on PBE; HSEsol, PBESOL0 on PBEsol); any other name's family is its own ``input_dft`` (B3LYP, BLYP,
#: PW91 and the SCAN family run on PBE files with the mismatch recorded)
_HYBRID_FAMILY = {"HSE06": "PBE", "PBE0": "PBE", "HSEsol": "PBESOL", "PBESOL0": "PBESOL"}


#: every expert-override key a row of ``caps.override_limits`` asks for (D2's london_s6)
_OVERRIDE_KEYS = tuple(k for _, ks in caps.OVERRIDE_PARAMETERS.values() for k in ks)


def _method_keys(functional: str, dispersion: Optional[str], family_xc: Optional[str], threebody: Optional[bool],
                 given: frozenset = frozenset()) -> Tuple[Dict[str, Any], List[str], Optional[str]]:
    """``&SYSTEM`` method keys from the record's dispersion name and ``QE_INPUT_DFT``'s entry (QE.md Q8):
    (keys, notes, the pseudo_mismatch flag). ``given``: the expert-override keys the caller set (D2's s6,
    ``caps.override_limits``)."""
    keys: Dict[str, Any] = {}
    notes: List[str] = []
    dft = _dft.QE_INPUT_DFT[functional]
    mismatch = None
    if family_xc is None or family_xc.upper() != dft.upper():
        keys["input_dft"] = dft
        if family_xc is not None and family_xc.upper() != _HYBRID_FAMILY.get(functional, dft).upper():
            mismatch = "%s on %s" % (functional, family_xc)
    if dispersion in caps.VDW_CORR:
        # D2, TS, MBD: vdw_corr only; every companion key keeps pw.x's default unless set as an override
        limit = caps.dispersion_limits().get((dispersion, functional))
        need = caps.override_limits().get((dispersion, functional))
        if limit is not None:
            raise RefusedError([_refusal(limit, "method.dispersion", "unsupported")])
        if need is not None and not set(caps.OVERRIDE_PARAMETERS[dispersion][1]) <= given:
            raise RefusedError([_refusal(need, "method.dispersion")])
        keys["vdw_corr"] = caps.VDW_CORR[dispersion]
    elif dispersion is not None and dispersion != "none":
        limits = caps.dispersion_limits()
        if functional in caps.NONLOCAL_VDW:
            notes.append(caps.N_NONLOCAL.format(name=functional, dispersion=dispersion))
        elif (dispersion, functional) in limits:
            notes.append(caps.N3.format(name=functional))
        elif dispersion in caps.DISPERSION:
            keys["vdw_corr"] = "dft-d3"
            keys["dftd3_version"] = 4 if dispersion.startswith("D3BJ") else 3
            keys["dftd3_threebody"] = dispersion.endswith("-3B") if threebody is None else bool(threebody)
    return keys, notes, mismatch


def _hybrid(method) -> bool:
    return getattr(method, "rung", None) == "hybrid" or method.name in qschema.HYBRIDS


# --- write_input -----------------------------------------------------------------------------------------------

def _options_by_origin(calc) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    options = dict(_schema._thaw(calc.settings.get("options") or {}))
    user = {k: e["value"] for k, e in options.items() if isinstance(e, Mapping) and e.get("origin") == "user"}
    parent = {k: e["value"] for k, e in options.items()
              if isinstance(e, Mapping) and e.get("origin") in ("parent", "parent-mapped")}
    return options, user, parent


def _mirror_values(specs, method) -> Dict[str, Any]:
    """The method axis as the mirror specs see it (``calc.method``; PQ-A §1.3), when the mirror lists it."""
    by_key = {s.key: s for s in specs}
    out: Dict[str, Any] = {}
    f = by_key.get("method.functional")
    if f is not None and method.name in f.choices:
        out["method.functional"] = method.name
    d = by_key.get("method.dispersion")
    disp = _dispersion(method) or "none"
    if d is not None and disp in d.choices:
        out["method.dispersion"] = disp
    return out


def _resolve(specs, sel, values, parent, structure, charge=0.0):
    """Every spec with ``structure``; an integral net ``charge`` goes in the offer context, where the Makov-Payne
    check reads a charge that ``qe.tot_charge`` does not give (the intent's or the structure's)."""
    q = int(charge) if float(charge).is_integer() else 0
    return _schema.validate_with_origins(specs, values, sel, ctx=OfferContext(structure=structure, charge=q),
                                         parent_values=parent or None, draw_seed=True)


def _w1(resolved, key: str, default: Any) -> bool:
    r = resolved.get(key)
    if r is None or r.value is None:
        return False
    return r.origin in _GIVEN or not _same(r.value, default)


#: the endings of the files ``write_input`` writes on the run name, in its order (the input, the sidecar, the
#: pseudopotential record): ``mace convert`` checks each before writing
WRITTEN = (".pwi", ".mace.json", ".pseudo.sha256")


def write_input(backend, calc, work_dir, *, structure: Optional[Structure], parent=None,
                job_name: Optional[str] = None) -> List[Path]:
    """Write the pw.x input of ``calc`` on ``structure`` into ``work_dir`` (PQ-B §1.2); see the module docstring."""
    job = job_name or "pwscf"
    if structure is None:
        raise RefusedError([_refusal(NO_STRUCTURE, "structure", "unsupported")])
    # the net charge (PQ-CHG): refused on a slab or chain before any file (caps.CHARGED_CELLS); an integral value
    # given as qe.tot_charge is the intent's charge offer() reads
    charge, charge_given = _net_charge(calc, structure)
    intent = intent_of(calc)
    if charge_given and charge.is_integer():
        intent = dataclasses.replace(intent, charge=int(charge))
    charge_ok, charge_reason = caps.charged_cell(structure.periodicity)
    early = [] if charge == 0 or charge_ok else [_refusal(charge_reason, "qe.tot_charge", "unsupported")]
    verdict = offer(CODE, calc.calc_type, structure, intent)
    if isinstance(verdict, Refusal):
        early.append(verdict)
    if early:
        raise RefusedError(_unique(early))
    kind = base_kind(calc.calc_type)
    sel = PartialSelection(code=CODE, calc_type=calc.calc_type, extra={"method_class": calc.method.method_class})
    specs = _schema.specs_for(sel)
    stored, user, parent_vals = _options_by_origin(calc)
    values = {**user, **_mirror_values(specs, calc.method)}

    # pass 1: the values that shape the written cell (refusals come from pass 2)
    first, first_refs = _resolve(specs, sel, values, parent_vals, structure)

    def v1(key, default=None):
        r = first.get(key)
        return default if r is None or r.value is None else r.value

    refusals: List[Refusal] = []
    # the moment map's site keys name the structure's own site labels (a CIF's): pass 1 checks them on the structure
    # as given; their values type the cell spglib standardizes and split the species (A4); the written cell has no
    # labels, so pass 2 takes the element keys alone
    mag = first.get("qe.starting_magnetization")
    sites, gone = site_keyed(structure, mag.value if mag is not None and v1("spin.polarized", True) else None)
    typed = _site_typed(structure, sites) if sites else structure
    user_map = values.get("qe.starting_magnetization")
    if isinstance(user_map, Mapping) and any(k not in _schema._SYMBOLS for k in user_map):
        refusals.extend(r for r in first_refs if r.axis == "qe.starting_magnetization")
        values = {**values, "qe.starting_magnetization": {k: v for k, v in user_map.items() if k in _schema._SYMBOLS}}
    detected = structure.periodicity
    written_d = v1("qe.periodicity", detected)
    symprec = float(v1("qe.symprec", SYMPREC))
    if detected == 3:
        form = v1("qe.cell")
        # fixed-atom numbers refer to the user's structure (REV-W15 finding 1): its cell is written as given,
        # and an explicit primitive or conventional cell, which spglib would reorder or reduce, is refused
        if kind == "OPT" and v1("qe.fixed_atoms") and form != "input":
            cell_rv = first.get("qe.cell")
            if form is not None and cell_rv.origin in _GIVEN:
                raise RefusedError([_refusal(caps.R36b, "qe.cell")])
            form = "input"
        cell = _cell_3d(typed, form, symprec)
        if form == "input" and v1("qe.cell") != "input":
            cell.notes.append(NOTE_FIXED_INPUT)
        if charge != 0 and len(cell.numbers) != len(structure.numbers):
            refusals.append(_refusal(CHARGE_CELL_SIZE.format(form=cell.record.get("form"), w=len(cell.numbers),
                                                             n=len(structure.numbers)), "qe.cell"))
        ctx_structure = cell.structure((True, True, True))
    else:
        vac = first.get("qe.vacuum")
        vacuum = float(vac.value) if vac is not None and vac.value is not None else 20.0
        periodic = written_d == 3
        iso = v1("qe.assume_isolated")
        cell, refs = _cell_low_dim(structure, detected, vacuum, vac is not None and vac.origin in _GIVEN, periodic,
                                   None if iso is None else qschema.canonical("qe.assume_isolated", iso))
        if cell is None:
            raise RefusedError(refs)
        if periodic:
            cell.notes.append(NOTE_PERIODIC.format(d=detected))
        if v1("qe.cell") is not None:
            cell.notes.append(NOTE_NO_CELL_FORM.format(d=detected))
        ctx_structure = cell.structure((True, True, True) if periodic else structure.pbc, structure.symmetry)

    # pass 2: every spec with the written cell
    resolved, refs = _resolve(specs, sel, values, parent_vals, ctx_structure, charge)
    refusals.extend(refs)

    def val(key, default=None):
        r = resolved.get(key)
        return default if r is None or r.value is None else r.value

    def origin(key):
        r = resolved.get(key)
        return None if r is None else r.origin

    notes = list(cell.notes)
    flags: Dict[str, Any] = {}
    policy: Dict[str, Tuple[Any, str]] = {}           # key -> (value, note) the writer fixed with origin policy

    # OPT: what is optimized (D28, QC17) and the origin-based refusals R21, R22
    calculation = "scf"
    # a spin-polarized meta functional (caps.META_GGA, REV-W17 finding 2): pw.x stops in its stress, so no stress
    # is asked for and a cell relaxation is refused; spin-polarized stays the default
    meta_sp = calc.method.name in caps.META_GGA and bool(val("spin.polarized", True))
    if kind == "OPT":
        cell_relax = bool(val("opt.cell_relax", True))
        for reason, note, refusal in ((_hybrid(calc.method), NOTE_HYBRID_ATOMS_ONLY, caps.R21),
                                      (meta_sp and not _hybrid(calc.method), caps.N_META_ATOMS_ONLY,
                                       caps.R45.format(name=calc.method.name)),
                                      (cell.periodicity == 0, NOTE_0D_ATOMS_ONLY, caps.R22)):
            if reason and cell_relax:
                if origin("opt.cell_relax") in _GIVEN:
                    refusals.append(_refusal(refusal, "opt.cell_relax", "unsupported"))
                else:
                    cell_relax = False
                    policy["opt.cell_relax"] = (False, note)
                    notes.append(note)
        calculation = "vc-relax" if cell_relax else "relax"
    vc = calculation == "vc-relax"
    if origin("scf.smearing_width") == "user" and origin("qe.smearing_temperature") == "user":
        refusals.append(_refusal(caps.R37, "qe.smearing_temperature"))
    dofree = val("qe.cell_dofree") if vc else None
    if vc:
        refusals.extend(_r40(cell, dofree))

    # pseudopotentials (QE.md Q16, QC16): the run's family, the site default, the bundled default by functional
    # or the user folder (pseudo.resolve; a bundled family is unpacked on its first use)
    from mace.codes.qe import pseudo
    elements = []
    for z in cell.numbers:
        if _symbol(z) not in elements:
            elements.append(_symbol(z))
    files: Dict[str, pseudo_files.PseudoFile]
    files, refs, pseudo_record, pseudo_notes = pseudo.resolve(
        calc, family=val("qe.pseudo_family"), functional=calc.method.name, elements=elements,
        user_folder=_user_pseudo_folder(calc))
    refusals.extend(refs)
    notes.extend(pseudo_notes)

    # cutoffs (Q9, QC9; the US/PAW dual, QE_PARITY E9)
    ecutwfc = val("qe.ecutwfc")
    hints = _cutoff_hints(calc, files) if files and ecutwfc is None else None
    if ecutwfc is None and hints:
        level = str(val("qe.cutoff_hint", "hint:normal")).split(":", 1)[-1]
        ecutwfc = 2.0 * max(hints[el][level] for el in elements)
        policy["qe.ecutwfc"] = (ecutwfc, "the %s cutoff hint × 2 (Ha -> Ry)" % level)
        if pseudo_record.get("source") == "manifest":
            pseudo_record["hint_level"] = level
    if pseudo_record.get("source") == "manifest":
        family_hints = hints if hints else _cutoff_hints(calc, files)
        pseudo_record["hints"] = {el: family_hints[el] for el in elements} if family_hints else None
    if ecutwfc is None and files:
        refusals.append(_refusal(CUTOFF_NEEDED, "qe.ecutwfc"))
    ecutrho = val("qe.ecutrho")
    if ecutwfc is not None:
        dense = any(str(pf.pseudo_type or "").upper() in ("US", "PAW") for pf in files.values())
        rho = ecutrho if ecutrho is not None else (8.0 if dense else 4.0) * ecutwfc
        if ecutrho is None and dense:
            policy["qe.ecutrho"] = (rho, pseudo.NOTE_DUAL_US_PAW)
            notes.append(pseudo.NOTE_DUAL_US_PAW)
        current = {k: r.value for k, r in resolved.items()}
        current.update({"qe.ecutwfc": ecutwfc, "qe.ecutrho": rho, "opt.cell_relax": vc})
        for check in (qschema.check_ecutrho, qschema.check_ecutfock):
            for r in check(current, ctx_structure, None):
                if r.reason not in [x.reason for x in refusals]:
                    refusals.append(r)
        if rho < 4.0 * ecutwfc and rho > ecutwfc:
            flags["ecutrho_below_4x"] = True
            notes.append(caps.W1)
        ecutrho = rho

    # species and spin (Q6, Q7)
    nspin = 2 if val("spin.polarized", True) else 1
    lock = val("spin.lock")
    user_mag = {k: v for k, v in (val("qe.starting_magnetization") or {}).items()
                if k in _schema._SYMBOLS} if nspin == 2 else {}
    if sites and detected != 3:
        cell.magmoms = list(typed.magmoms)       # a slab, chain or molecule is written site for site
    # moments known: the structure's own (a site key's value replaces its site's moment, not the knowing)
    known = nspin == 2 and any(abs(m) >= MOMENT_KNOWN for m in (structure.magmoms if sites else cell.magmoms))
    spins = [m if known or _site_value(m) is not None else 0.0 for m in cell.magmoms] if known or sites else ()
    # fixed atoms as their own species (FIX-W15), unless every atom is fixed (cell only) or symmetry is off
    own_species = frozenset(val("qe.fixed_atoms") or ()) if kind == "OPT" and val("qe.symmetry") != "off" \
        and not (vc and val("qe.cell_only", False)) else frozenset()
    labels, species = species_labels(cell.numbers, spins, collapse=frozenset(user_mag), fixed=own_species)
    exact: Dict[Tuple[str, float], float] = {}
    if sites:
        names: Dict[Tuple[str, float], List[str]] = {}
        given: Dict[Tuple[str, float], List[Tuple[str, float]]] = {}
        for i, v in sites.items():
            key = (_symbol(structure.numbers[i]), round(SITE_VALUE + v, 2) + 0.0)
            exact.setdefault(key, v)
            if structure.labels[i] not in names.setdefault(key, []):
                names[key].append(structure.labels[i])
                given.setdefault(key, []).append((structure.labels[i], v))
        labels, species, note = _site_species(labels, species, names, own_species)
        if note:
            notes.append(note)
        for key, got in given.items():                  # values that round to one species: one is written (C-14)
            if len({v for _, v in got}) > 1:
                notes.append(NOTE_SITE_ROUNDED.format(values=" and ".join(
                    "%s (%s)" % (_fmt_float(v), lab) for lab, v in got), kept=_fmt_float(exact[key])))
    if gone and mag.origin != "user":
        notes.append(NOTE_SITE_PARENT.format(sites=", ".join(gone)))
    # the spin lock (as CRYSTAL's set_spinlock): a spin-polarized run only, of the count's parity (every run)
    counted = bool(files) and all(_symbol(z) in files for z in cell.numbers)
    n = _n_electrons(cell.structure((True, True, True)), files, charge) if counted else None
    integral = n is not None and abs(n - round(n)) <= 1e-9
    if lock is not None and nspin == 1:
        refusals.append(_refusal(LOCK_CLOSED_SHELL, "spin.lock"))
    elif lock is not None and integral and (int(round(n)) - int(lock)) % 2:
        refusals.append(_refusal(LOCK_PARITY.format(v=int(lock), n=_fmt_float(n)), "spin.lock"))
    if lock is not None and nspin == 2 and (user_mag or sites):      # INPUT_PW NOTE 2: never both (C-19)
        if origin("qe.starting_magnetization") == "user":
            refusals.append(_refusal(LOCK_STARTING, "qe.starting_magnetization"))
        else:
            notes.append(NOTE_LOCK_STARTING)
    # the net charge: the jellium note and CRYSTAL's odd-electron rule (charged cells only; a neutral run unchanged);
    # a molecule under Martyna-Tuckerman (its default) or Makov-Payne has no compensating background to note
    if charge != 0 and counted:
        given = qschema.canonical("qe.assume_isolated", val("qe.assume_isolated")) \
            if origin("qe.assume_isolated") in _GIVEN else None
        if cell.periodicity == 0 and given in (None, "martyna-tuckerman"):
            notes.append(caps.N5_MT)
        elif cell.periodicity == 0:
            if given != "makov-payne":
                notes.extend((caps.N5, caps.N5_IMAGES))
        else:
            notes.append(caps.N5)
            if given == "makov-payne":
                notes.append(caps.N_MP_3D)
        if not integral:
            notes.append(NOTE_FRACTIONAL.format(n=_fmt_float(n)))
            if not bool(val("scf.smearing", False)) and (lock is not None or nspin == 1):
                refusals.append(_refusal(FRACTIONAL_FIXED.format(n=_fmt_float(n)), "scf.smearing"))
        elif int(round(n)) % 2 == 1 and lock is None:  # an odd count with a lock: the lock rules above
            if nspin == 2:
                notes.append(NOTE_ODD_SPIN.format(n=_fmt_float(n)))
            elif bool(val("scf.smearing", False)):
                notes.append(NOTE_ODD_CLOSED.format(n=_fmt_float(n)))
            else:
                refusals.append(_refusal(ODD_CLOSED_FIXED.format(n=_fmt_float(n)), "spin.polarized"))
    if not own_species:
        refusals.extend(label_refusals(species))
    else:
        plain = species_labels(cell.numbers, spins, collapse=frozenset(user_mag))[1]
        fixed_sites = [i for i in sorted(own_species) if 0 <= i < len(labels)]
        long = [_symbol(cell.numbers[i]) for i in fixed_sites if len(labels[i]) > MAX_FIXED_LABEL]
        if label_refusals(plain):
            refusals.extend(label_refusals(plain))
        elif long or len(species) > MAX_SPECIES:
            el = long[0] if long else _symbol(cell.numbers[fixed_sites[0]])
            refusals.append(_refusal(caps.R16F.format(El=el), "qe.fixed_atoms", "unsupported"))
        elif len(species) > len(plain):
            notes.append(caps.N_FIXED.format(labels=", ".join(sorted({labels[i] for i in fixed_sites}))))

    if refusals:
        raise RefusedError(_unique(refusals))

    # --- compose --------------------------------------------------------------------------------------------
    nl: Dict[str, Dict[str, str]] = {n: {} for n in _NAMELISTS}
    c, s, e = nl["&CONTROL"], nl["&SYSTEM"], nl["&ELECTRONS"]
    c["calculation"] = "'%s'" % calculation
    c["prefix"], c["outdir"], c["pseudo_dir"] = "'pwscf'", "'./out'", "'./pseudo'"
    c["disk_io"] = "'%s'" % val("qe.disk_io", "low")
    c["tprnfor"] = ".true."
    c["tstress"] = ".false." if meta_sp else ".true."
    if meta_sp:
        notes.append(caps.N_META_NO_STRESS)
    if kind == "OPT":
        c["etot_conv_thr"] = _fmt_float(val("opt.energy_tol") / RY_TO_EV)
        c["forc_conv_thr"] = _fmt_float(val("opt.grad_rms_tol") / RY_TO_EV * BOHR_TO_ANGSTROM)
        c["nstep"] = str(int(val("opt.max_steps")))
    s["ibrav"] = "0"
    s["nat"] = str(len(cell.numbers))
    s["ntyp"] = str(len(species))
    s["ecutwfc"] = _fmt_float(ecutwfc)
    s["ecutrho"] = _fmt_float(ecutrho)
    if val("qe.symmetry") == "off":
        s["nosym"] = ".true."
    if (val("qe.ecutfock") is not None and val("qe.ecutfock") < ecutrho
            and any(str(pf.pseudo_type or "").upper() in ("US", "USPP", "PAW") for pf in files.values())):
        raise RefusedError([_refusal(ECUTFOCK_US_PAW, "qe.ecutfock")])
    family_xc = _family_xc(files)
    mkeys, mnotes, mismatch = _method_keys(calc.method.name, _dispersion(calc.method), family_xc,
                                           val("qe.dftd3_threebody"),
                                           frozenset(k for k in _OVERRIDE_KEYS if origin(k) in _GIVEN))
    notes.extend(mnotes)
    if mismatch:
        flags["pseudo_mismatch"] = mismatch
        notes.append("pseudopotential mismatch: %s" % mismatch)
    if qschema.RUNGS.get(calc.method.name) == "LDA" and pseudo_record.get("source") == "manifest":
        notes.append(NOTE_LDA_TABLE.format(name=calc.method.name, label=pseudo_record.get("label")))
    if _dft.QE_INPUT_DFT.get(calc.method.name) == "HSE" and origin("qe.screening_parameter") not in _GIVEN:
        notes.append(NOTE_OMEGA)
        policy["qe.screening_parameter"] = (OMEGA_QE, NOTE_OMEGA)
    elif calc.method.name in OMEGA_LIBXC and origin("qe.screening_parameter") not in _GIVEN:
        note = NOTE_OMEGA_LIBXC.format(name=calc.method.name)
        notes.append(note)
        policy["qe.screening_parameter"] = (OMEGA_LIBXC[calc.method.name], note)
    for k, v in mkeys.items():
        s[k] = _value_text(v)
    if charge != 0:
        s["tot_charge"] = _charge_text(charge)
    s["nspin"] = str(nspin)
    if nspin == 2 and lock is None:
        for i, (lab, el, m) in enumerate(species, 1):
            if _site_value(m) is not None:
                frac = _clip(exact.get((el, m), _site_value(m)))
            elif el in user_mag:
                frac = _clip(float(user_mag[el]))
            elif known:
                frac = _clip(m / files[el].z_valence)
            else:
                frac = float(val("spin.initial_moment", 0.1))
            s["starting_magnetization(%d)" % i] = _fmt_float(frac)
    if lock is not None:
        s["tot_magnetization"] = str(int(lock))
    smearing_on = bool(val("scf.smearing", False))
    if smearing_on:
        s["occupations"] = "'smearing'"
        s["smearing"] = "'%s'" % qschema.canonical("qe.smearing", val("qe.smearing", "fermi-dirac"))
        temp = val("qe.smearing_temperature")
        width = qschema.degauss_from_temperature(temp) if temp is not None else val("scf.smearing_width") / RY_TO_EV
        s["degauss"] = _fmt_float(width, ".5g")
    elif lock is not None:
        s["occupations"] = "'fixed'"
    elif nspin == 2:
        s["occupations"] = "'smearing'"
        s["smearing"] = "'gaussian'"
        s["degauss"] = _fmt_float(val("qe.float_smearing") / RY_TO_EV, ".5g")
    isolated = val("qe.assume_isolated")
    if isolated is not None and origin("qe.assume_isolated") in _GIVEN:
        iso = qschema.canonical("qe.assume_isolated", isolated)
        if iso != "none" or cell.periodicity != 0:          # 'none' on a molecule: pw.x's default, a periodic box
            s["assume_isolated"] = "'%s'" % iso
        if iso == "esm" and origin("qe.esm_bc") not in _GIVEN:
            s["esm_bc"] = "'bc1'"                            # without it pw.x runs plain PBC (INPUT_PW esm_bc)
            policy["qe.esm_bc"] = ("bc1", NOTE_ESM_BC)
    elif cell.periodicity in DIMENSION_ISOLATED:   # the dimensionality's default, recorded with origin policy
        s["assume_isolated"] = "'%s'" % DIMENSION_ISOLATED[cell.periodicity]
        policy["qe.assume_isolated"] = (DIMENSION_ISOLATED[cell.periodicity], NOTE_DIMENSION_DEFAULT)
    e["conv_thr"] = _fmt_float(val("scf.energy_tol") / RY_TO_EV)
    e["electron_maxstep"] = str(int(val("scf.max_cycles")))
    if kind == "OPT" and _w1(resolved, "opt.trust_radius_max", 0.8 * BOHR_TO_ANGSTROM):
        nl["&IONS"]["trust_radius_max"] = _fmt_float(val("opt.trust_radius_max") / BOHR_TO_ANGSTROM)
    if vc:
        if dofree is not None and (cell.periodicity in (1, 2) or _w1(resolved, "qe.cell_dofree", "all")):
            nl["&CELL"]["cell_dofree"] = "'%s'" % dofree
        nl["&CELL"]["press_conv_thr"] = _fmt_float(val("qe.press_conv_thr"))
    _generic_keys(nl, resolved, kind, vc, species)

    # positions
    cell_only = vc and bool(val("qe.cell_only", False))
    fixed = set(val("qe.fixed_atoms") or ()) if kind == "OPT" else set()
    if cell_only:
        flags["cell_only"] = True
    lines: List[str] = []
    for n in _NAMELISTS:
        if n == "&IONS" and kind != "OPT" or n == "&CELL" and not vc:
            continue
        lines.append(n)
        for k in _ordered(n, nl[n]):
            lines.append("  %s = %s" % (k, nl[n][k]))
        lines.append("/")
    masses = _masses()
    lines.append("ATOMIC_SPECIES")
    for lab, el, _ in species:
        lines.append("  %s %s %s" % (lab, format(masses[el], ".6f"), files[el].file))
    own_cell, own_positions = _own_cards()         # an unchanged input written again: its own text (``carried``)
    if len(own_cell) != 3 or any(len(row) != 3 for row in own_cell):
        own_cell = [[None] * 3] * 3
    if len(own_positions) != len(labels) or any(own[0] != lab for own, lab in zip(own_positions, labels)):
        own_positions = [(None, [None] * 3)] * len(labels)
    lines.append("CELL_PARAMETERS angstrom")
    for own, row in zip(own_cell, cell.lattice):
        lines.append("  " + " ".join(_kept(t, x) for t, x in zip(own, row)))
    lines.append("ATOMIC_POSITIONS crystal")
    for i, (lab, f) in enumerate(zip(labels, cell.fractions)):
        text = "  %s %s" % (lab, " ".join(_kept(t, x) for t, x in zip(own_positions[i][1], f)))
        if cell_only or i in fixed:
            text += " 0 0 0"
        elif fixed:
            text += " 1 1 1"
        lines.append(text)
    grid = val("kmesh.grid")
    if grid is None:                 # no scf_density implementation registered (a reset registry): the same rule
        grid = scf_density_policy(ctx_structure).grid
    grid = tuple(int(x) for x in grid)
    rule = _kmesh_rule(resolved, stored)
    mapped_notes: List[str] = []
    handed = (calc.settings.get("handoff") or {}).get("kmesh") if rule == "mapped" else None
    if handed and cell.periodicity > 0:
        # a mesh carried from another code's parent is re-mapped onto the cell written here (MIXED §2.4 item 3, X-M10):
        # copied when it is the same cell, else recomputed at the handed mesh's spacing (CORE K4)
        from mace.core.kmesh import map_kmesh
        mesh = KMesh.from_dict(_schema._thaw(handed))
        if mesh.cell is not None or mesh.spacing is not None:
            written_pbc = tuple(i < cell.periodicity for i in range(3))
            mapped, mapped_notes = map_kmesh(mesh, [tuple(v) if p else None for v, p in zip(cell.lattice, written_pbc)],
                                             written_pbc)
            grid = tuple(mapped.grid)
    if cell.periodicity == 0:
        grid = (1, 1, 1)
    mesh_note = ""
    if cell.periodicity == 3 and detected == 3:
        # O4: the factors must be ones the written cell's symmetry maps onto itself (pw.x keeps the symmetry)
        types = _types(cell.numbers, cell.magmoms, own_species)[0]
        rotations = _rotations(cell.lattice, cell.fractions, types, symprec) if val("qe.symmetry") != "off" else []
        if rule in ("user", "parent"):           # typed by the user or kept from a QE parent: R44, never adjusted
            bad = mesh_breaks(grid, rotations)
            if bad:
                vectors = sorted({n + 1 for pair in bad for n in pair})
                raise RefusedError([_refusal(caps.R44.format(grid=" ".join(map(str, grid)),
                                                             vectors=", ".join(map(str, vectors))), "kmesh.grid")])
        else:
            grid, mesh_note = symmetric_scf_grid(grid, rule != "scf_density" or _is_conventional_basis(
                cell.lattice, ctx_structure, symprec), rotations, rule=rule)
            if mesh_note:
                policy["kmesh.grid"] = (list(grid), mesh_note)
    if rule == "mapped" and isinstance(stored.get("kmesh.grid"), Mapping):
        stored["kmesh.grid"] = dict(stored["kmesh.grid"], value=list(grid))      # the record holds the grid written
    lines.append("K_POINTS automatic")
    lines.append("  %d %d %d 0 0 0" % grid)
    pwi = "\n".join(lines) + "\n"

    # the record
    n_irr = irreducible_count(cell.lattice, cell.fractions, _types(cell.numbers, cell.magmoms, own_species)[0], grid,
                              symmetry=val("qe.symmetry") != "off", time_reversal=not val("qe.noinv", False),
                              symprec=symprec)
    kmesh = {"grid": list(grid), "shift": [0, 0, 0], "rule": rule, "notes": [], "n_irr": n_irr}
    if resolved.get("kmesh.grid") is not None and resolved["kmesh.grid"].note:
        kmesh["notes"].append(resolved["kmesh.grid"].note)
    kmesh["notes"].extend(mapped_notes)
    if mesh_note:
        kmesh["notes"].append(mesh_note)
    derived = {"qe.periodicity": cell.periodicity,
               "qe.cell_dofree": dofree, "kmesh.grid": list(grid), "qe.ecutwfc": ecutwfc}
    if charge != 0 and not charge_given:
        policy["qe.tot_charge"] = (charge, "the net charge of the calculation")
    options = _stored_options(stored, resolved, specs, derived, policy)
    if options.get("qe.tot_charge", {}).get("value") is None:
        options.pop("qe.tot_charge", None)        # unset: left out of the record and the input (neutral unchanged)
    settings: Dict[str, Any] = {
        "options": options,
        "kmesh": kmesh,
        "pseudo": pseudo_record,
        "qe": {"calculation": calculation, "assume_isolated": s.get("assume_isolated", "'none'").strip("'"),
               "cell": cell.record, "n_electrons": _n_electrons(cell.structure((True, True, True)), files, charge),
               "notes": notes},
    }
    # the run's net charge is always a number (0 neutral; REV-W18's condition for an unrecorded qe.tot_charge);
    # charge_set (core.calculation.intent_of) only for a nonzero integral charge, as the intent holds it
    settings["charge"] = int(charge) if charge.is_integer() else charge
    if charge != 0 and charge.is_integer():
        settings["charge_set"] = True
    if cell.vacuum_A is not None:
        settings["vacuum_A"] = cell.vacuum_A
    material = calc.settings.get("material_id")
    if not isinstance(material, str) or not material.strip():
        material = "structure-" + short_hash(structure_fingerprint(structure), 12)
    from mace.codes import parent_run         # a follow-up records its parent run; a CIF source nothing, as before
    parent_of, parent_calc = parent_run.entry(parent, backend, ".pwi", work_dir)
    record = RunRecord(code=CODE, calc_type=calc.calc_type, material_id=material, method=calc.method,
                       flags=flags, settings=settings, geometry_source_calc_id=parent_calc)
    run = {**record.to_columns(), **record.settings_json_additions(), **({"parent": parent_of} if parent_of else {})}
    # the hash of the bytes written: an input edited afterwards is caught (foreign.input_state, work order D6)
    run["inputs"] = [{"file": job + ".pwi", "role": "main", "sha256": hashlib.sha256(pwi.encode("utf-8")).hexdigest()}]
    sidecar = canonical_json({"schema": 1, "run": run, "material_id": material,
                              "periodicity": cell.periodicity}) + "\n"
    sums = "".join("%s  %s\n" % (files[el].sha256, files[el].file) for el in elements)

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = [work / (job + suffix) for suffix in WRITTEN]
    for path, text in zip(out, (pwi, sidecar, sums)):
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    return out


def _unique(refusals: Sequence[Refusal]) -> List[Refusal]:
    out: List[Refusal] = []
    for r in refusals:
        if r.reason not in [x.reason for x in out]:
            out.append(r)
    return out


def _family_xc(files: Mapping[str, "pseudo_files.PseudoFile"]) -> Optional[str]:
    """The functional every staged file's ``<PP_HEADER functional>`` names, else ``None``."""
    names = set()
    for pf in files.values():
        name = pseudo_files.header_attributes(Path(pf.path).read_bytes()).get("functional", "").strip().upper()
        names.add(name.replace(" ", ""))
    return names.pop() if len(names) == 1 and "" not in names else None


def _masses() -> Dict[str, float]:
    """ASE's standard atomic masses (QE.md Q3 item 6)."""
    from ase.data import atomic_masses, chemical_symbols
    return {sym: float(atomic_masses[z]) for z, sym in enumerate(chemical_symbols) if z}


def _ordered(namelist: str, keys: Mapping[str, str]) -> List[str]:
    order = _ORDER[namelist]

    def rank(k):
        base = k.split("(")[0]
        idx = int(k.split("(")[1].rstrip(")")) if "(" in k else 0
        return (order.index(base) if base in order else len(order), idx, k)
    return sorted(keys, key=rank)


def _generic_rows():
    """(spec key, index or None, KeyRow) for every G row a single qe.* spec without its own rule writes, and every
    generated O row (its own ``qe.<key>`` spec; PQ-B2)."""
    out = []
    for row in qschema.KEY_TABLE:
        if row.tag not in ("G", "O") or row.where.startswith("CARD") or len(row.spec) != 1:
            continue
        key = row.spec[0]
        if not key.startswith("qe.") or key in _OWN_RULE:
            continue
        digits = [ch for ch in row.key if ch.isdigit()] if row.tag == "G" else []
        out.append((key, int(digits[0]) - 1 if digits else None, row))
    return out


def _generic_keys(nl, resolved, kind: str, vc: bool, species=()) -> None:
    """W1 for every other qe.* spec (QE.md Q0): written when the value is not INPUT_PW's default or its origin
    is user, parent or parent-mapped; an ``element_map`` value as ``key(i)`` for each species ``i`` of a mapped
    element."""
    for key, index, row in _generic_rows():
        if kind not in row.calc_kinds or row.where == "&CELL" and not vc:
            continue
        r = resolved.get(key)
        if r is None or r.value is None:
            continue
        if isinstance(r.value, Mapping):
            for i, (_, el, _) in enumerate(species, 1):
                if el in r.value:
                    nl[row.where]["%s(%d)" % (row.key, i)] = _value_text(float(r.value[el]))
            continue
        value = r.value[index] if index is not None else r.value
        value = qschema.canonical(key, value)
        if r.origin not in _GIVEN and _same(value, _parse_default(row.default)):
            continue
        nl[row.where][row.key] = _value_text(value)


def _kmesh_rule(resolved, stored=None) -> str:
    """The k-mesh rule of the record: ``mapped`` for a grid of origin ``parent-mapped`` (carried from another code's
    parent, as the caller's options map stores it; the parent values resolve with origin ``parent``), ``parent``
    for a same-code QE parent's grid."""
    r = resolved.get("kmesh.grid")
    if r is None:
        return "scf_density"
    if r.origin == "user":
        return "user"
    given = (stored or {}).get("kmesh.grid")
    if r.origin == "parent-mapped" or (r.origin == "parent" and isinstance(given, Mapping)
                                       and given.get("origin") == "parent-mapped"):
        return "mapped"
    if r.origin == "parent":
        return "parent"
    s = resolved.get("kmesh.spacing")
    if s is not None and s.value is not None and s.origin == "user":
        return "spacing:%s" % _fmt_float(s.value, ".6g")
    return "scf_density"


def _stored_options(stored, resolved, specs, derived, policy) -> Dict[str, Any]:
    """The caller's options map, each ``None`` the writer computed filled with origin ``policy`` and each value
    the writer fixed (``policy``) replaced; entries the caller could not resolve without the structure are added
    from this pass (CODES §10, PQ-B §1.2)."""
    mine = _schema.provenance_settings(resolved, specs, derived=derived)["options"]
    out = {k: dict(v) for k, v in stored.items()} if stored else {}
    for k, entry in mine.items():
        if k not in out:
            out[k] = entry
        elif out[k].get("value") is None and entry.get("value") is not None:
            out[k] = {"value": entry["value"], "origin": "policy", "note": entry.get("note") or "computed by the code"}
    for k, (value, note) in policy.items():
        if k in out and out[k].get("origin") in _GIVEN:
            continue
        out[k] = {"value": _schema._thaw(value), "origin": "policy", "note": note}
    return out
