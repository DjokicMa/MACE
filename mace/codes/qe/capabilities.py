"""The Quantum ESPRESSO (pw.x) capability record and every QE refusal and note string (QE.md Q18; PQ-A §1.2).

``record()`` builds the ``CodeCapabilities`` ``QEBackend.capabilities`` returns, from literals and
``mace.methods.dft.QE_INPUT_DFT`` only (no ``mace.methods.descriptor()`` call, so building it imports no
``d12_constants``; QE.md Q18 "Record import budget"). The strings are data (CODES R-2): each passes
``lint_reason`` once its ``{placeholders}`` are filled, and every QE module takes its text from here, so one
text exists per refusal. R10-R12 and R26 belong to the pseudopotential modules (PQ-B1, PQ-D), R33 to the
reader (PQ-C), R31 to ``dft_names``.

Whether a refusal promises a release follows QE_PARITY.md §5 Q2 (Marcus, round 27: "recc"): only FREQ,
BAND and DOSS use ``FULL_TEXT`` ("arrives in the MACE 1.2.0 full release": Marcus, round 347), FREQ ``NOT_YET``
("arrives in MACE 1.2.1": round 206, question 11 "11c"); every other refused axis
says "QE does not run".

Imports: the standard library, ``mace.core`` and ``mace.codes.base`` at module level, and
``mace.methods.dft`` (stdlib and ``mace.core`` at its module level).
"""
from typing import Dict, Tuple

from mace.codes.base import (NEEDS_BUILD, NOT_RUN, NOT_YET, CodeCapabilities, FeatureSupport, ModelSupport,
                             VersionTable, bounded_listing)
from mace.core.calc_types import KINDS
from mace.methods.dft import COMPOSITES_3C, QE_INPUT_DFT

CODE = "Quantum ESPRESSO"
RELEASE = "1.2.1"                            # the release FREQ arrives in (round 206 "11c"; round 347 keeps it)
FULL_RELEASE = "1.2.0"                       # the full release BAND and DOSS arrive in (round 347)
FULL_TEXT = "{what} in {code} arrives in the MACE {release} full release"
RUNS = ("SP", "OPT")
LATER = ("FREQ", "BAND", "DOSS")              # QE.md X15: the only kinds with a promised release
# R28g's kinds and every other calc kind of mace.core.calc_types, plus CRYSTAL's setup-only PHONOPY
NOT_RUN_KINDS = tuple(k for k in KINDS if k not in RUNS + LATER) + ("PHONOPY",)
OPT_TYPES = ("atoms only", "cell and atoms", "cell only", "constant volume")    # QC17; QE_PARITY §5 Q8 "recc"
#: Settings › Calculation defaults: the folder key and the variable of QE's method default for an input without a parent
#: (``mace.utils.folder_settings.code_setup_default`` reads it through the registry)
SETTINGS_METHOD = ("setup.qe_functional", "MACE_SETUP_QE_FUNCTIONAL")

# --- refusal and note strings (QE.md Q18 and its addenda R35-R41; verbatim) -----------------------------------
R5 = "3c composites need CRYSTAL's Gaussian basis; not available in Quantum ESPRESSO"
R6 = "MACE runs Quantum ESPRESSO with DFT functionals only; Hartree-Fock is not offered for Quantum ESPRESSO"
# charged cells per periodicity (PQ-CHG; QE_PARITY §5 Q7 "alt", round 27: charged 3D cells in 1.1.7; Marcus Djokic,
# 2026-11-14, "4 a": charged molecules too, isolated by Martyna-Tuckerman). R8 keeps its id for the generated key rows
# that name it (keys.py: the gammaDFT polaron and GC-SCF keys)
R8 = ("Quantum ESPRESSO does not run gammaDFT polarons or grand-canonical SCF (it runs: a fixed net charge on 3D "
      "cells and molecules)")
# pw.x accepts tot_charge with assume_isolated='2D' and has ESM electrodes and the gate: which counter-charge a slab
# needs is a choice of the study, so MACE does not pick one; a chain has no Coulomb truncation in pw.x at all
R8_2D = ("Quantum ESPRESSO does not run charged 2D cells (it runs: charged 3D cells and charged molecules): a "
         "charged slab needs a counter-charge model (ESM electrodes or a gate) chosen per study")
R8_1D = ("Quantum ESPRESSO does not run charged 1D cells (it runs: charged 3D cells and charged molecules): pw.x "
         "has no 1D Coulomb truncation, so its background would fill the vacuum")
R8_START = ("Quantum ESPRESSO does not run per-species starting charges (it runs: a net charge on 3D cells and "
            "molecules)")
#: the record's charged_cells, one table for offer(), the qe.tot_charge check and the writer
CHARGED_CELLS = {3: (True, ""), 2: (False, R8_2D), 1: (False, R8_1D), 0: (True, "")}
#: a periodicity CHARGED_CELLS leaves out is refused, with mace.codes.base's text for it (_r_charge's fallback)
R8_UNLISTED = "Quantum ESPRESSO does not run charged cells (it runs: neutral cells)"


def charged_cell(periodicity) -> Tuple[bool, str]:
    """``CHARGED_CELLS`` for ``periodicity``: (True, "") or (False, the reason); a periodicity the table leaves
    out is refused, as ``mace.codes.base`` refuses it."""
    ok, reason = CHARGED_CELLS.get(periodicity, (False, ""))
    return ok, reason or ("" if ok else R8_UNLISTED)
#: on every charged 3D run, and on a charged molecule under 'none' or '2D' (INPUT_PW tot_charge: "a compensating
#: jellium background is inserted")
N5 = ("pw.x adds a uniform compensating background (jellium) to a charged cell: compare energies only between "
      "cells of the same charge and size")
#: a charged molecule under 'none' or '2D', after N5 (pw.x runs them: "we should support whatever QE actually
#: supports", Marcus Djokic, 2026-11-14)
N5_IMAGES = ("the ion interacts with its images and the compensating background: the energy carries a 1/L error; "
             "Martyna-Tuckerman (the default) removes it")
#: a charged molecule under Martyna-Tuckerman, the 0D default (INPUT_PW assume_isolated: "correction to both total
#: energy and scf potential"), in place of N5
N5_MT = "the ion is isolated by the Martyna-Tuckerman correction: pw.x adds no compensating background"
#: a charged simple-cubic 3D cell under Makov-Payne, after N5 ("i htink a is best?", Marcus Djokic, 2026-11-14: pw.x's
#: Makov-Payne terms are kept as notes, the uncorrected total is stored; Modules/makov_payne.f90:193 has no dielectric
#: constant and :134-141 take the whole cell's quadrupole)
N_MP_3D = ("pw.x's Makov-Payne terms assume vacuum screening (no dielectric constant) and the whole cell's "
           "quadrupole: for a defect in a solid they are not a correction; MACE stores the uncorrected total")
R15 = ("the 2D cell needs at least {n} Å along z for assume_isolated='2D' (the layer is {t} Å thick): "
       "raise the vacuum")
R16 = ("{El} needs more species labels for its distinct starting moments than pw.x allows (at most 6 characters, "
       "10 species)")
#: FIX-W15 (pw.x run 8): fixed atoms get their own species labels; INPUT_PW ATOMIC_SPECIES caps such a label at 3
R16F = ("the fixed atoms need their own species labels and {El} would need more than pw.x allows (at most 3 "
        "characters, 10 species): fix fewer atoms or set the Quantum ESPRESSO symmetry off")
N_FIXED = ("the fixed atoms are written as their own species ({labels}, same pseudopotential), so pw.x keeps only "
           "the symmetry the constraint allows")
R17 ="the charge-density cutoff must be above the wavefunction cutoff ({x} Ry)"
#: raised by PQ-B's writer from origins (E24, E27): a user or parent cell relaxation with a hybrid functional
R21 = NOT_RUN.format(code=CODE, what="cell relaxation with hybrid functionals", listing="atoms only")
#: raised by PQ-B's writer from origins (E24): a user or parent ``opt.cell_relax`` true on a 0D cell
R22 = "Quantum ESPRESSO does not relax the box of a 0D cell (assume_isolated='mt')"
R23 = ("Quantum ESPRESSO computes no correct stress with a reduced exact-exchange cutoff: leave ecutfock at "
       "ecutrho for a cell relaxation")
R24 = "pw.x computes no hybrid-functional stress with k-point pools: use one pool (qe pools 1)"
R25 = ("the vcut exact-exchange treatments need x_gamma_extrapolation off, and pw.x gives their stress no "
       "exact-exchange term")
W1 = ("the charge-density cutoff is below 4 × the wavefunction cutoff: INPUT_PW advises the default for "
      "norm-conserving pseudopotentials (noise in forces and stress)")
#: the 0D notes, one per treatment (pw.x 7.4.1: Martyna-Tuckerman corrects "both total energy and scf potential" and
#: switches the stress off, PW/src/input.f90:1368-1372; Makov-Payne needs a cubic cell, :1698-1703; 'none' and '2D'
#: leave the molecule's images in place); {a} {b} {c} the box sides in Å, {v} the smallest vacuum
N1 = ("the molecule is isolated by the Martyna-Tuckerman correction (assume_isolated='martyna-tuckerman') in a "
      "{a} × {b} × {c} Å box; pw.x computes no stress for it")
N1_MP = ("the molecule's energy is corrected by Makov-Payne (assume_isolated='makov-payne') in a cubic {a} Å box, "
         "the cell pw.x's correction needs")
N1_NONE = ("a periodic box: the molecule interacts with its images through {v} Å of vacuum ({a} × {b} × {c} Å "
           "box)")
N1_2D = ("the molecule's box is truncated along z only (assume_isolated='2D'): it interacts with its images in x and "
         "y through {v} Å of vacuum")
N2 = "pw.x has no 1D Coulomb truncation: the chain is separated from its images by {v} Å of vacuum on y and z only"
N3 = "QE has no D3 parameters for {name}: the D3 correction is dropped"
N4 = "QE runs this step collinear: the parent's spin-orbit coupling is not carried"
R27a = bounded_listing("{code} has no ITATOCEL optimization (it has: {listing})", OPT_TYPES, code=CODE)
R27b = bounded_listing("{code} has no INTREDUN optimization (it has: {listing})", OPT_TYPES, code=CODE)
R27c = bounded_listing("{code} has no level shifting (it has: {listing})",
                       ("mixing_beta", "mixing_mode", "mixing_ndim"), code=CODE)
R28a = bounded_listing(NOT_RUN, ("closed", "collinear"), code=CODE, what="noncollinear spin")
R28b = bounded_listing(NOT_RUN, ("plain DFT",), code=CODE, what="DFT+U")
R28c = bounded_listing(NOT_RUN, ("fixed", "smearing"), code=CODE, what="user-set occupations")
R28d = bounded_listing(NOT_RUN, RUNS, code=CODE, what="electric fields or dipole corrections")
R28e = bounded_listing(NOT_RUN, RUNS, code=CODE, what="RISM solvation")
R28f = bounded_listing(NOT_RUN, RUNS, code=CODE, what="constant-potential (FCP) calculations")
R28h = bounded_listing(NOT_RUN, RUNS, code=CODE, what="MD")
R28i = bounded_listing(NOT_RUN, OPT_TYPES[:3], code=CODE, what="constrained geometry optimization")
R28k = bounded_listing(NOT_RUN, ("atomic", "atomic+random", "random starting guesses"), code=CODE,
                       what="restarts from a saved density or wavefunctions")
#: QE_PARITY.md §2.14 N3 ("NOT_RUN", no text given there): the NOT_RUN form
R28n3 = bounded_listing(NOT_RUN, RUNS, code=CODE, what="external ionic force fields")
R29 = NEEDS_BUILD.format(what="implicit solvation (Environ)", code=CODE, feature="Environ")
R30 = "{key} is set by MACE's Quantum ESPRESSO writer (it stages and reads the run through it)"
R32 = "set {key} through its own option ({flag})"
#: pw.x 7.4.1 reads an ibrav=0 cell's lattice itself for Makov-Payne (PW/src/input.f90:1698-1703, at2ibrav); MACE
#: writes it for a molecule's cubic box and for a charged simple-cubic 3D cell (D9, "i htink a is best?", Marcus
#: Djokic, 2026-11-14: Makov-Payne kept as pw.x's option on charged simple-cubic cells)
R34 = ("Makov-Payne is pw.x's correction for a molecule (0D) in a cubic box or a charged simple-cubic 3D cell "
       "(INPUT_PW assume_isolated): MACE writes it for those")
#: Makov-Payne on a neutral 3D cell
R34_NEUTRAL = ("Makov-Payne is pw.x's term for a charged cell (INPUT_PW assume_isolated): set a net charge, or leave "
               "it unset for a neutral crystal")
#: Makov-Payne on a charged 3D cell that is not simple cubic: its Madelung constant assumes L = Ω^(1/3), which is
#: pw.x's alat only for a simple-cubic cell (Modules/makov_payne.f90:123, :193); {got} is what pw.x's at2ibrav reads
#: (MP_IBRAV, or MP_UNEQUAL for a cell whose sides differ)
R34_LATTICE = ("pw.x's Makov-Payne term is right only for a simple-cubic cell (this cell reads as {got}): use a "
               "supercell of the conventional cube")
MP_IBRAV = "ibrav={n}"
MP_UNEQUAL = "a cell with unequal sides"
R35 = "Quantum ESPRESSO writes the dimensionality MACE detected ({d}D): give a structure cut to {n}D to change it"
R36 = "cell only already fixes every atom: leave fixed atoms empty"
#: FIX-W15 (REV-W15 finding 1): fixed-atom numbers refer to the user's structure, so its cell is written as given
R36b = ("fixed atoms are numbered on your structure, which a primitive or conventional cell would rewrite: set the "
        "written cell to as given or leave it unset")
#: raised by PQ-B's writer from origins (E24): a user width and a user temperature together
R37 = "set the smearing width or the smearing temperature, not both"
R37b = ("the smearing temperature is a temperature only for Fermi-Dirac smearing: set the Quantum ESPRESSO smearing to "
        "fermi-dirac or give a width")
R38 = ("pw.x optimizes the volume alone only for a simple-cubic cell given as ibrav=1, which MACE does not "
       "write")
R39 = "cell_dofree='ibrav' has no effect with the ibrav=0 cell MACE writes"
#: raised by PQ-B's writer on the written cell (E21, E28); {need} is ORTHOGONAL or PERPENDICULAR
R40 = ("cell_dofree='{value}' needs {need}, which the written cell does not have (pw.x would break its symmetry): "
       "use all or shape")
R40_ORTHOGONAL = "orthogonal axes"
R40_PERPENDICULAR = "axis 3 perpendicular to axes 1 and 2"
#: the per-value condition of R40 (QE.md E28; Modules/cell_base.f90:772-776, 783-785, 792-794, 825-830@qe-7.4.1)
R40_AXIS3_ONLY = frozenset({"c", "z", "fixc", "epitaxial_ab", "2Dxy", "2Dshape"})
R40_ALL_AXES = frozenset({"a", "b", "fixa", "fixb", "x", "y", "xy", "xz", "yz", "xyz", "epitaxial_ac",
                          "epitaxial_bc"})
R41 = "a {d}D cell takes cell_dofree {allowed} only, so the vacuum axes do not move"
R41_ALLOWED = {2: "2Dxy, 2Dshape or fixc", 1: "x"}
#: FIX-W15 (O4): a given k mesh the written cell's symmetry does not map onto itself (CRYSTAL stops on such a
#: mesh: "SHRINK BREAKS SYMMETRY", d12_constants.slab_k_points)
R44 = ("the k mesh {grid} breaks the symmetry of the written cell (its vectors {vectors} are equivalent): give "
       "them one factor, as CRYSTAL's SHRINK also needs")

# Strings for INPUT_PW conditions the contract names without a text (QE_PARITY.md §2.4 D7, §2.13 M4/M6,
# QE.md D32, QC9); worded as the strings above, one sentence each.
USE_ALL_FRAC_HYBRID = ("use_all_frac may give wrong results with a hybrid functional (INPUT_PW use_all_frac): "
                       "leave it off")
#: MACE centers the slab at z = 0 itself (QE.md D32; INPUT_PW assume_isolated 'esm')
ESM_CENTERED = "ESM is for a 2D slab (INPUT_PW assume_isolated 'esm'): MACE writes it for 2D structures"
ECUTFOCK_RANGE = ("the exact-exchange cutoff must be above the wavefunction cutoff and at most the "
                  "charge-density cutoff ({lo} < ecutfock ≤ {hi} Ry)")
ION_CELL_BFGS = "cell_dynamics='bfgs' needs ion_dynamics='bfgs' (INPUT_PW cell_dynamics)"
ION_BFGS_CELL = "ion_dynamics='bfgs' with a cell relaxation needs cell_dynamics='bfgs' (INPUT_PW ion_dynamics)"
ION_FIRE_CELL = "ion_dynamics='fire' runs only with atoms only (INPUT_PW ion_dynamics: vc-relax takes bfgs or damp)"

#: the meta functionals QE offers (REV-W17 finding 2): pw.x stops in the stress of every one with nspin 2
#: (PW/src/stres_gradcorr.f90:54-55@qe-7.4.1: ``xclib_dft_is('meta') .AND. nspin>1`` -> "Meta-GGA stress does not
#: work with spin polarization"; PQ-B2c's si_scan_sp replay, pq-b2c/session.log:163-164). SCAN0 is rung hybrid
#: (meta-GGA hybrid, libxc 264/267), so the writer keys on this set, never on the rung. Spin-polarized stays the
#: default: SP and relax are written without the stress (tstress false), a cell relaxation is refused (R45)
META_GGA = ("SCAN", "r2SCAN", "SCAN0")
R45 = ("pw.x computes no meta-GGA stress with spin polarization, so a spin-polarized {name} cell relaxation does not "
       "run: relax the atoms only, or switch spin polarization off")
N_META_NO_STRESS = "no stress: pw.x computes no meta-GGA stress with spin polarization (stres_gradcorr)"
N_META_ATOMS_ONLY = "atoms only: pw.x computes no meta-GGA stress with spin polarization (stres_gradcorr)"


def not_yet(kind: str) -> str:
    """FREQ: ``NOT_YET`` ("FREQ in QE arrives in MACE 1.2.1"); BAND, DOSS: "BAND in QE arrives in the MACE 1.2.0 full release"."""
    if kind == "FREQ":
        return NOT_YET.format(what=kind, code=CODE, release=RELEASE)
    return FULL_TEXT.format(what=kind, code=CODE, release=FULL_RELEASE)


def not_run_kind(kind: str) -> str:
    """R28g's form for a kind QE does not run: "QE does not run ELASTIC (it runs: SP, OPT)"."""
    return bounded_listing(NOT_RUN, RUNS, code=CODE, what=kind)


def offered_functionals() -> Tuple[str, ...]:
    """The functional names QE offers: the keys of ``QE_INPUT_DFT``, in its order."""
    return tuple(QE_INPUT_DFT)


def r28j() -> str:
    """R28j: long-range-corrected hybrids, with the offered list."""
    return bounded_listing(NOT_RUN, offered_functionals(), code=CODE, what="long-range-corrected hybrids")


# --- dispersion (QE.md QC2, dft-d3/core.f90@qe-7.4.1 parameter tables) ----------------------------------------
#: the dispersion names, in the order ``method.dispersion`` offers them; the record's frozenset is built from it.
#: D2, TS and MBD (round 27 item 1 "b") each passed a pw.x 7.4.1 SCF on PBE diamond and PBE 2D hBN in PQ-B2c's
#: dev-node session (its session log, the lines named below). XDM did not (:70-71:
#: NaN energy, then SIGSEGV, with the PseudoDojo NC files on both cells): it stays an expert override (qe.xdm).
DISPERSION = ("D3BJ", "D3BJ-3B", "D3ZERO", "D3ZERO-3B", "D2", "TS", "MBD")
#: the ``vdw_corr`` of each non-D3 name, as the probe wrote it (INPUT_PW.def@qe-7.4.1 :1800, :1813, :1821)
VDW_CORR = {
    "D2": "grimme-d2",      # session.log:64-65 (a_diamond_d2, a_hbn_d2: "Dispersion Correction", JOB DONE.)
    "TS": "ts",             # session.log:66-67 (a_diamond_ts, a_hbn_ts: sR 0.94, "Dispersion Correction")
    "MBD": "mbd",           # session.log:68-69 (a_diamond_mbd, a_hbn_mbd: "Dispersion Correction")
}
#: the functionals pw.x 7.4.1 runs TS and MBD with; any other one stops in pw.x, so it is refused here (QE source:
#: Modules/tsvdw.f90:206-221 sR only for PBE and PBE0, never libxc; Modules/mbdlib.f90:110-120 PBE, PBE0, HSE)
NON_D3_FUNCTIONALS = {"TS": ("PBE", "PBE0"), "MBD": ("PBE", "PBE0", "HSE06")}
#: D2 runs with any functional, but its london_s6 is 0.75 for every one (PW/src/input.f90:1319,
#: Modules/mm_dispersion.f90:398; INPUT_PW london_s6 "Default is good for PBE"): another functional needs its own
#: s6 as an expert override
OVERRIDE_PARAMETERS = {"D2": (("PBE",), ("qe.london_s6",))}
#: {override}: "an expert override" for one key, "expert overrides" for several (REV-W17 finding 14)
NEEDS_PARAMETERS = "Quantum ESPRESSO has no {dispersion} parameters for {name}: set {keys} as {override}"
#: qe.xdm (the obsolescent logical, PW/src/input.f90:1298-1301) is a second vdW correction: pw.x stops "must choose a
#: unique vdW correction!" (input.f90:1313-1315) with any guided dispersion (REV-W17 finding 20)
XDM_NEEDS_NONE = "qe.xdm adds its own dispersion correction and pw.x takes one: set the dispersion to none"
#: a free-text pw.x key (title) is one line (REV-W17 finding 10)
TEXT_ONE_LINE = "{key} takes one line of text: remove the line break or control character"
#: QC2's table: dispersion family -> the MACE names QE has no D3 parameters for (BJ = version 4, ZERO = 3).
#: The D2/TS/MBD limits are NON_D3_FUNCTIONALS and OVERRIDE_PARAMETERS above (PQ-B2c), never a spec change.
#: SOGGA, WCGGA, SVWN (FIX-W17, PQ-B2c's probes): pw.x stops "functional name unknown" with dftd3_version 4 and 3
#: (that session log, lines 136-137, 140-141 and 143-144)
D3_LIMITED = {
    "D3BJ": ("M06L", "PWGGA", "SCAN0", "PBESOL0", "HSEsol", "SOGGA", "WCGGA", "SVWN"),
    "D3ZERO": ("SCAN", "r2SCAN", "PWGGA", "SCAN0", "PBESOL0", "HSEsol", "SOGGA", "WCGGA", "SVWN"),
}
LIMITED = "QE has no D3 parameters for {name}"
#: the nonlocal vdW-DF family (QE-only, mace.methods.dft.QE_ONLY): its kernel is the dispersion, so MACE adds no
#: other correction (PQ-B2c §1.3, "D3 limited by policy"); every dispersion name is limited for them
NONLOCAL_VDW = ("vdW-DF", "vdW-DF2", "vdW-DF-cx", "optB88-vdW", "rVV10")
NONLOCAL = "{name} includes its own nonlocal dispersion, so MACE adds no other dispersion correction"
N_NONLOCAL = "{name} includes its own nonlocal dispersion: the {dispersion} correction is dropped"


def _family(dispersion: str) -> str:
    return dispersion[:-3] if dispersion.endswith("-3B") else dispersion


def dispersion_limits() -> Dict[Tuple[str, str], str]:
    """The live rows of QC2's table, then TS and MBD with a functional pw.x does not run them with: only for the
    functionals QE offers."""
    names = offered_functionals()
    offered = set(names)
    out = {(d, name): LIMITED.format(name=name) for d in DISPERSION for name in D3_LIMITED.get(_family(d), ())
           if name in offered}
    for d, allowed in NON_D3_FUNCTIONALS.items():
        for name in names:
            if name not in allowed:
                out[(d, name)] = bounded_listing(NOT_RUN, allowed, code=CODE, what="%s dispersion with %s" % (d, name))
    for name in NONLOCAL_VDW:
        if name in offered:
            out.update({(d, name): NONLOCAL.format(name=name) for d in DISPERSION})
    return out


def override_limits() -> Dict[Tuple[str, str], str]:
    """``(dispersion, functional) -> NEEDS_PARAMETERS`` for D2 with an offered functional pw.x has no parameters
    for: the writer refuses it unless every key of ``OVERRIDE_PARAMETERS`` is set."""
    out = {}
    for d, (allowed, keys) in OVERRIDE_PARAMETERS.items():
        listed = " and ".join(k.split(".", 1)[1] for k in keys)
        override = "an expert override" if len(keys) == 1 else "expert overrides"
        for name in offered_functionals():
            if name not in allowed and name not in NONLOCAL_VDW:      # a nonlocal functional: dispersion_limits
                out[(d, name)] = NEEDS_PARAMETERS.format(dispersion=d, name=name, keys=listed, override=override)
    return out


# --- versions (QE.md QC15; QC3 libxc) ---------------------------------------------------------------------------
#: WCGGA and SVWN are written as libxc ids (dft.QE_INPUT_DFT; FIX-W17 from PQ-B2c's probes)
LIBXC_FUNCTIONALS = ("SCAN", "SCAN0", "r2SCAN", "TB09", "HSEsol", "PBESOL0", "WCGGA", "SVWN")   # never TPSS, M06L


def versions() -> VersionTable:
    """QE's version table: ``mace/codes/qe/versions.json`` (``versions.load_table``, generated by
    ``tests/tools/gen_version_tables.py``); the built-in rows (``builtin_versions``) when it cannot be read."""
    from mace.codes.versions import load_table
    return load_table("qe", fallback=builtin_versions)


def builtin_versions() -> VersionTable:
    """The rows QE's table had before it was generated (pending: they give no verdict)."""
    features = {"method:%s" % n: FeatureSupport(requires=frozenset({"libxc"}), status="untested",
                                                note="%s runs in pw.x through libxc" % n)
                for n in LIBXC_FUNCTIONALS}
    features["keyword:diagonalization=ppcg"] = FeatureSupport(
        status="untested", note="the ppcg diagonalization ends support in QE 7.5 (INPUT_PW 7.5)")
    features["keyword:starting_magnetization>=1"] = FeatureSupport(
        min_version="7.3", status="untested",
        note="starting_magnetization values of 1 or more read as moments need QE 7.3 (MACE writes fractions)")
    return VersionTable(reference="7.4.1", floor=None, pending=True, features=features)


def needs_libxc(name: str) -> str:
    """``NEEDS_BUILD`` for a libxc functional: "SCAN needs a Quantum ESPRESSO build with libxc"."""
    return NEEDS_BUILD.format(what=name, code=CODE, feature="libxc")


#: the keys of the extractor's own table (mace.utils.property_keys.KEYS) that QE's reader stores too: the property
#: listing (``mace analyze --list-properties``, the GUI's property list) names QE beside CRYSTAL23 for them
SHARED_PROPERTY_KEYS = frozenset({
    "alpha_band_gap", "atomic_positions", "atoms_in_unit_cell", "band_gap", "beta_band_gap", "d3_dispersion_energy_au",
    "d3_dispersion_energy_ev", "density", "fermi_energy_au", "initial_atomic_positions", "initial_atoms_count",
    "initial_density", "initial_primitive_a", "initial_primitive_alpha", "initial_primitive_b", "initial_primitive_beta",
    "initial_primitive_c", "initial_primitive_cell_area", "initial_primitive_cell_length",
    "initial_primitive_cell_volume", "initial_primitive_gamma", "layer_group_number", "magnetic_classification",
    "optimization_converged", "optimization_cycles", "point_group_number", "point_group_symbol", "primitive_a", "primitive_alpha", "primitive_b", "primitive_beta",
    "primitive_c", "primitive_cell_area", "primitive_cell_length", "primitive_cell_volume", "primitive_gamma",
    "rod_group_number", "rod_group_symbol", "scf_cycles", "space_group_number", "spin_polarized", "total_energy_au", "total_energy_ev",
    "total_energy_corrected_au", "total_energy_corrected_ev", "total_energy_plus_d3_au", "total_energy_plus_d3_ev",
    "wall_time_s"})


#: the cell a run's ``primitive_*`` keys hold: the cell as run (the cell pw.x ran, a supercell when the parent's frame was one), not a reduced primitive cell;
#: the Results and Key results label those rows so (``mace.properties.display.cell_as_run``)
STORED_CELL = "as run"

# --- the record --------------------------------------------------------------------------------------------------

def record(model_kind: str) -> CodeCapabilities:
    """QE's ``CodeCapabilities`` (QE.md Q18 with every change since: CON-FIX-1, E9, QA-7)."""
    names = offered_functionals()
    kinds = {k: ("supported", "") for k in RUNS}
    kinds.update({k: ("unsupported", not_yet(k)) for k in LATER})
    kinds.update({k: ("unsupported", not_run_kind(k)) for k in NOT_RUN_KINDS})
    functionals = {n: (True, "") for n in names}
    functionals.update({n: (False, R5) for n in COMPOSITES_3C})
    return CodeCapabilities(
        domain=frozenset({"electronic"}), facets=frozenset({"electronic"}), drive="batch",
        model_kind=model_kind, schema="optionspec", trajectory_source="output",
        periodicities={3: ("supported", ""), 2: ("supported", ""), 1: ("supported", ""), 0: ("supported", "")},
        calc_kinds=kinds,
        method_classes={"dft": ("supported", ""), "hf": ("unsupported", R6)},
        models={"dft": ModelSupport(names=names, mechanism="native",
                                    refused={n: R5 for n in COMPOSITES_3C})},
        functionals=functionals,
        dispersion=frozenset(DISPERSION), corrections=frozenset(), dispersion_limits=dispersion_limits(),
        spin_modes=frozenset({"closed", "collinear"}),
        charged_cells=CHARGED_CELLS,
        property_kinds=frozenset({"energy", "structure", "forces", "stress", "electronic_summary", "magnetization"}),
        restart_kinds=frozenset({"geometry"}),
        input_suffixes={"SP": ".pwi", "OPT": ".pwi"},
        versions=versions(),
    )


def strings() -> Dict[str, str]:
    """Every QE string of this module by id, ``{placeholders}`` filled with sample values (for the R-1 lint)."""
    filled = {
        "R15": R15.format(n=12.5, t=2.5), "R16": R16.format(El="Fe"), "R17": R17.format(x=40),
        "R16F": R16F.format(El="Fe"), "N_FIXED": N_FIXED.format(labels="C2"),
        "R44": R44.format(grid="12 12 3", vectors="1, 2, 3"),
        "R30": R30.format(key="prefix"), "R32": R32.format(key="ecutwfc", flag="--qe-ecutwfc"),
        "R35": R35.format(d=2, n=3), "R40": R40.format(value="x", need=R40_ORTHOGONAL),
        "R40p": R40.format(value="2Dxy", need=R40_PERPENDICULAR), "R41": R41.format(d=2, allowed=R41_ALLOWED[2]),
        "R41_1": R41.format(d=1, allowed=R41_ALLOWED[1]), "N2": N2.format(v=20.0), "N3": N3.format(name="SCAN"),
        "N1": N1.format(a=22.7292, b=23.8378, c=22.8605), "N1_MP": N1_MP.format(a=23.8378),
        "N1_NONE": N1_NONE.format(v=20, a=22.7292, b=23.8378, c=22.8605), "N1_2D": N1_2D.format(v=20),
        "R34_LATTICE": R34_LATTICE.format(got=MP_IBRAV.format(n=2)),
        "R34_LATTICE_UNEQUAL": R34_LATTICE.format(got=MP_UNEQUAL), "N_MP_3D": N_MP_3D,
        "ECUTFOCK_RANGE": ECUTFOCK_RANGE.format(lo=40, hi=160), "LIMITED": LIMITED.format(name="SCAN"),
        "R28j": r28j(), "NEEDS_LIBXC": needs_libxc("SCAN"),
        "NEEDS_PARAMETERS": NEEDS_PARAMETERS.format(dispersion="D2", name="SCAN", keys="london_s6",
                                                    override="an expert override"),
        "XDM_NEEDS_NONE": XDM_NEEDS_NONE, "TEXT_ONE_LINE": TEXT_ONE_LINE.format(key="qe.title"),
        "NONLOCAL": NONLOCAL.format(name="optB88-vdW"),
        "N_NONLOCAL": N_NONLOCAL.format(name="optB88-vdW", dispersion="D3BJ"),
        "R45": R45.format(name="r2SCAN"), "N_META_NO_STRESS": N_META_NO_STRESS,
        "N_META_ATOMS_ONLY": N_META_ATOMS_ONLY,
    }
    plain = {k: v for k, v in globals().items()
             if (k[:1] in "RWN" and k[1:2].isdigit() or k in ("USE_ALL_FRAC_HYBRID", "ESM_CENTERED", "ION_CELL_BFGS",
                                                             "ION_BFGS_CELL", "ION_FIRE_CELL"))
             and isinstance(v, str) and "{" not in v}
    out = dict(plain)
    out.update(filled)
    out.update({"NOT_YET:" + k: not_yet(k) for k in LATER})
    out.update({"NOT_RUN:" + k: not_run_kind(k) for k in NOT_RUN_KINDS})
    return out
