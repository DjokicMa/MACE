"""QE's option catalog in CRYSTAL's section order and the pw.x key table (QE.md Q0, Q18; QE_PARITY.md §2-§4.1;
PQ-A §1.3-§1.4).

``SECTIONS`` is the order every surface shows, CRYSTAL23's layout (UX-2 §1; UX audit §3.1): Structure, Method,
k-points and SCF, Optimization (OPT), Charged system, Spin-orbit coupling (drawn grayed in the GUI only:
``SECTION_NOTES``), Other pw.x keys (PQ-B2's expert overrides); each section's rows Basic or Advanced. The in-form
``calc_type`` mirror sits in section ``calculation``, which no layout lists, so it is neither drawn nor asked.
``CATALOG`` places every field QE shows, generic ones included, as ``(section, key, advanced)``; ``SPECS`` holds
QE's own specs. ``GENERIC_SECTIONS`` gives the section of each generic field (``mace/calculations``), whose
``section`` attribute is empty. ``section_of(spec)`` reads either.

The method type (rounds 53, 58, 59) is a display row, not a spec: ``method_types()`` gives its list (DFT offered, HF
and Post-HF grayed with their reasons) for the surface that draws it. A ``dynamic_choice`` spec would break
``tests/test_surface_parity.py`` (no offered set on the CLI and MCP surfaces) and a static choice cannot gray a value.

The three axis mirrors (``calc_type``, ``method.functional``, ``method.dispersion``) are ``record=False``: the
writer reads the kind and method from ``calc`` and records them once (PQ-A §1.3 item 2, CRT-D B2). They are
the only specs with a literal default, so they take scope ``builder``, the one scope that holds a literal
(``core/options.py`` S4); the functional and dispersion defaults are the ``method.*`` rows of
``mace.calculations.deviations`` (HSE06, D3BJ), never downgraded. The mirrors are static choices (the kinds QE
runs; ``QE_INPUT_DFT``'s names; ``"none"`` plus the record's dispersion names), not ``dynamic_choice``: a dynamic
choice has no offered set on the CLI and MCP surfaces, so ``tests/test_surface_parity.py``'s field views (``:37-58``)
would differ for ``qe``. A hybrid-gated spec is therefore reachable once ``QE_INPUT_DFT`` holds a hybrid (PQ-B2),
whatever the default. Every Optimization spec gates on
``axis:calc_type`` OPT, never on the mirror (CRT-E E4), and is listed only for an OPT selection, because its
``field:`` refs name OPT's generic fields (``validate_specs`` S3). Every hybrid gate reads the mirror
``field:method.functional``.

Units: generic specs carry MACE's units, ``qe.*`` specs pw.x's, except a ``qe.*`` spec on a ``switch`` or
``mace_choice`` row (``qe.float_smearing`` eV, ``qe.vacuum`` Å; QE.md Q0 units rule). Choices are every value
INPUT_PW 7.4.1 lists, each labeled in plain words (UX-2 §1); an alias INPUT_PW accepts is taken on input (flag,
options file, typed answer: ``labels.alias_of``, G3) and never listed, and ``canonical(key, value)`` gives
the spelling MACE writes (QE.md E17).

``KEYS`` is the pw.x key table: one ``KeyRow`` per ``(key, value)``, tag ``G`` (a curated spec writes it), ``L``
(refused, with its text), ``P`` (plumbing, R30), and from PQ-B2 ``O`` (generated expert overrides).
``key_row(key, value)`` finds the value row, else the key's row. PQ-B2 adds the rows ``keys.py`` generates
(``GENERATED_KEYS``, tags O and L; ``KEY_TABLE`` = both) and one spec per O row (``KEY_SPECS``, section
``pw_keys``, listed by ``specs_for_kind`` after ``SPECS``) without editing these rows or specs.

The ``check_fn`` targets here see resolved values without origins and refuse only on values (CRT-C M1): R21,
R22, R37 and R40 are PQ-B's writer's. Stdlib, ``mace.core`` and this
package's ``capabilities``, ``keys`` (generated data) and ``defaults`` (the alias table) at module level (CODES L6:
no ``mace.calculations``).
"""
import dataclasses
import functools
import math
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

from mace.codes.qe import capabilities as caps
from mace.codes.qe.defaults import CHOICE_ALIASES
from mace.codes.qe import keys as _keys
from mace.core.options import Constraints, DefaultRule, OptionSpec, When, all_, axis, field
from mace.core.refusal import Choice, Refusal

CODE = "qe"

# --- sections ------------------------------------------------------------------------------------------------
SECTIONS: Tuple[Tuple[str, str], ...] = (
    ("structure", "Structure"),
    ("method", "Method"),
    ("kpoints_scf", "k-points and SCF"),
    ("optimization", "Optimization"),
    ("charge", "Charged system"),
    ("soc", "Spin-orbit coupling"),
    ("pw_keys", "Other pw.x keys"),
)
SECTION_IDS = tuple(s for s, _ in SECTIONS)
#: a section the GUI draws grayed with this text, holding no setting (UX-2 §1, Q7 (a)); the CLI asks nothing
SECTION_NOTES: Mapping[str, str] = {"soc": "Spin-orbit coupling with Quantum ESPRESSO is not in this release"}
#: the section of the in-form ``calc_type`` mirror: in no layout, so never drawn or asked (UX-2 §1, issue 18)
MIRROR_SECTION = "calculation"

# --- names the gates read ---------------------------------------------------------------------------------------
#: the hybrid functionals of QE.md QC2's table (MACE names; mace.methods rung "hybrid")
HYBRIDS = ("HSE06", "HSEsol", "PBE0", "PBESOL0", "B3LYP", "SCAN0")
#: the HSE-type (screened) hybrids, for screening_parameter (QE.md D38)
HSE_TYPE = ("HSE06", "HSEsol")
D3_NAMES = caps.DISPERSION

_OPT = axis("calc_type").eq("OPT")
_VC = all_(_OPT, field("opt.cell_relax").true())             # a cell relaxation (vc-relax)
_HYBRID = When("in", "field:method.functional", value=HYBRIDS)
_HSE = When("in", "field:method.functional", value=HSE_TYPE)

# --- choices (INPUT_PW.def @ qe-7.4.1, as QE_PARITY.md §1.1 lists them) ------------------------------------------
CELL_DOFREE = ("all", "shape", "2Dxy", "2Dshape", "x", "ibrav", "a", "b", "c", "fixa", "fixb", "fixc", "y", "z",
               "xy", "xz", "yz", "xyz", "volume", "epitaxial_ab", "epitaxial_ac", "epitaxial_bc")
#: plain labels, each checked against INPUT_PW 7.5's cell_dofree text (UX-2 §1)
_DOFREE_LABELS = {"all": "Cell and atoms", "shape": "Cell shape and atoms (constant volume)",
                  "2Dxy": "In-plane cell and atoms", "2Dshape": "In-plane shape and atoms (constant area)",
                  "x": "Only x (chain length)", "ibrav": "Cell within its Bravais lattice",
                  "a": "Fix the x component of a", "b": "Fix the y component of b", "c": "Fix the z component of c",
                  "fixa": "Fix a", "fixb": "Fix b", "fixc": "Fix c", "y": "Only y", "z": "Only z",
                  "xy": "x and y", "xz": "x and z", "yz": "y and z", "xyz": "x, y and z (no shear)",
                  "volume": "Volume only (shape kept)", "epitaxial_ab": "Epitaxial ab (only c moves)",
                  "epitaxial_ac": "Epitaxial ac (only b moves)", "epitaxial_bc": "Epitaxial bc (only a moves)"}
CELL_DOFREE_LABELS = tuple(_DOFREE_LABELS[v] for v in CELL_DOFREE)
#: the aliases INPUT_PW accepts for canonical values (E17): taken on input, never listed (G3; the table lives in
#: ``defaults.CHOICE_ALIASES``, which ``mace.codes.labels.alias_of`` reads)
ALIASES: Mapping[str, Mapping[str, str]] = CHOICE_ALIASES
DIAGONALIZATION = ("david", "cg", "ppcg", "paro", "rmm-davidson")
SMEARING = ("gaussian", "methfessel-paxton", "marzari-vanderbilt", "fermi-dirac")
ASSUME_ISOLATED = ("none", "makov-payne", "martyna-tuckerman", "esm", "2D")
EXXDIV = ("gygi-baldereschi", "vcut_spherical", "vcut_ws", "none")
DISK_IO = ("high", "medium", "low", "nowf", "minimal", "none")
MIXING_MODE = ("plain", "TF", "local-TF")
STARTINGWFC = ("atomic", "atomic+random", "random", "file")
STARTINGPOT = ("atomic", "file")
ION_DYNAMICS = ("bfgs", "damp", "fire")                       # relax: bfgs, damp, fire; vc-relax: bfgs, damp
CELL_DYNAMICS = ("bfgs", "none", "damp-pr", "damp-w")         # bfgs (the vc-relax default) first; 'sd' ("not
#                                                              implemented", INPUT_PW) not offered
POT_EXTRAPOLATION = ("none", "atomic", "first_order", "second_order")
WFC_EXTRAPOLATION = ("none", "first_order", "second_order")
PSEUDO_FAMILIES = ("pseudodojo-nc-sr-pbe-0.5", "pseudodojo-nc-sr-pbe-0.4", "pseudodojo-nc-sr-pbesol-0.4", "user")
PSEUDO_LABELS = ("PseudoDojo NC SR PBE v0.5", "PseudoDojo NC SR PBE v0.4.1", "PseudoDojo NC SR PBEsol v0.4.1",
                 "your own folder (pseudo_dir)")
#: the setup list's labels and groups of the families (UX-2 §1; ``PSEUDO_LABELS`` stays the messages' text)
PSEUDO_CHOICE_LABELS = ("PBE v0.5", "PBE v0.4.1", "PBEsol v0.4.1", "Folder (pseudo_dir)")
PSEUDO_GROUPS = (("PseudoDojo (norm-conserving)", PSEUDO_FAMILIES[:3]), ("Your own", PSEUDO_FAMILIES[3:]))
#: the group of the families installed from a tarball (``mace qe pseudo install --from-tarball``), between the two
PSEUDO_INSTALLED_GROUP = "Installed from a tarball"
#: the CLI's text for a family that is neither bundled, installed nor ``user`` (``pseudo.R_UNKNOWN``'s words)
UNKNOWN_CHOICE = {"qe.pseudo_family": "{value} is not a known Quantum ESPRESSO pseudopotential family: name a "
                                      "bundled or installed family, or user"}
#: plain labels of the lists (UX-2 §1), in each tuple's order
_LABELS: Mapping[str, Tuple[str, ...]] = {
    "qe.diagonalization": ("Davidson", "Conjugate gradient", "PPCG", "ParO", "RMM-DIIS + Davidson"),
    "qe.smearing": ("Gaussian", "Methfessel-Paxton", "Marzari-Vanderbilt (cold)", "Fermi-Dirac"),
    "qe.assume_isolated": ("None", "Makov-Payne", "Martyna-Tuckerman", "ESM (effective screening medium)",
                           "2D (slab Coulomb cutoff)"),
    "qe.exxdiv_treatment": ("Gygi-Baldereschi", "Spherical cutoff", "Wigner-Seitz cutoff", "None"),
    "qe.disk_io": ("High", "Medium", "Low", "No wavefunctions", "Minimal", "None"),
    "qe.mixing_mode": ("Plain", "Thomas-Fermi (TF)", "Local Thomas-Fermi"),
    "qe.startingwfc": ("Atomic", "Atomic + random", "Random", "From file"),
    "qe.startingpot": ("Atomic", "From file"),
    "qe.ion_dynamics": ("BFGS", "Damped dynamics", "FIRE"),
    "qe.cell_dynamics": ("BFGS", "None", "Damped (Parrinello-Rahman)", "Damped (Wentzcovitch)"),
    "qe.pot_extrapolation": ("None", "Atomic", "First order", "Second order"),
    "qe.wfc_extrapolation": ("None", "First order", "Second order"),
}


def _with_aliases(key: str, canonical: Tuple[str, ...]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """The listed values and labels of ``key``: the canonical values only (its aliases are taken, never listed: G3)."""
    return canonical, tuple(_LABELS.get(key, canonical))


def canonical(key: str, value: Any) -> Any:
    """The spelling MACE writes for ``value`` of ``key`` (an INPUT_PW alias -> its canonical value)."""
    return ALIASES.get(key, {}).get(value, value)


def _cf(name: str) -> str:
    return "mace.codes.qe.schema:" + name


def _spec(key: str, type: str, section: str, label: str, help: str, *, advanced: bool = False,
          scope: str = "code", flag: Optional[str] = None, **kw) -> OptionSpec:
    flag = flag or "--" + key.replace(".", "-").replace("_", "-")
    return OptionSpec(key=key, type=type, scope=scope, section=section, label=label, help=help, cli_flag=flag,
                      advanced=advanced, **kw)


def _pseudo_spec(installed: Tuple[str, ...]) -> OptionSpec:
    """``qe.pseudo_family``, a dynamic list grouped as the families are: PseudoDojo, those ``installed`` from a
    tarball (a group only when there is one), your own folder."""
    groups = PSEUDO_GROUPS[:1] + (((PSEUDO_INSTALLED_GROUP, installed),) if installed else ()) + PSEUDO_GROUPS[1:]
    return _spec("qe.pseudo_family", "dynamic_choice", "method", "Pseudopotentials",
                 "PseudoDojo norm-conserving scalar-relativistic tables, a family installed from a tarball, or your "
                 "own folder", choices_fn=_cf("pseudo_family_choices"), choice_groups=groups)


#: the ``method.functional`` and ``method.dispersion`` rows of ``mace.calculations.deviations`` (switch HSE06, D3BJ;
#: a test pins the equality, because CODES L6 keeps ``mace.calculations`` out of a backend's module level)
FUNCTIONAL_DEFAULT = "HSE06"
DISPERSION_DEFAULT = "D3BJ"

#: the rung of each functional QE offers, as ``mace.methods.descriptor(name).rung`` gives it (a test compares them;
#: no descriptor() call at import, QE.md Q18 budget)
RUNGS: Mapping[str, str] = {"PBE": "GGA", "PBESOL": "GGA", "HSE06": "hybrid", "PBE0": "hybrid", "B3LYP": "hybrid",
                             "HSEsol": "hybrid", "PBESOL0": "hybrid", "BLYP": "GGA", "PWGGA": "GGA",
                             "SCAN": "meta-GGA", "r2SCAN": "meta-GGA", "SCAN0": "hybrid",
                             "SOGGA": "GGA", "WCGGA": "GGA", "SVWN": "LDA", "vdW-DF": "GGA", "vdW-DF2": "GGA",
                             "vdW-DF-cx": "GGA", "optB88-vdW": "GGA", "rVV10": "GGA"}


#: the five functional groups of README rule 3, in their fixed numbers (``labels.DFT_GROUPS``' labels; a test pins
#: the equality, as for ``RUNGS``): inside a group CRYSTAL's order (``d12_constants.py:784-928``) for the functionals
#: both codes list; the nonlocal-vdW family in GGA, its rung, after the plain GGAs in ``caps.NONLOCAL_VDW``'s order;
#: SCAN0 under meta-GGA as in CRYSTAL; ``Composite (3c)`` empty (listed grayed, ``labels.SHORT_REASONS``)
FUNCTIONAL_GROUPS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("LDA/LSD Functionals", ("SVWN",)),
    ("GGA Functionals", ("BLYP", "PBE", "PBESOL", "PWGGA", "SOGGA", "WCGGA") + tuple(caps.NONLOCAL_VDW)),
    ("meta-GGA Functionals", ("SCAN", "r2SCAN", "SCAN0")),
    ("Hybrid Functionals (including range-separated)", ("B3LYP", "PBE0", "PBESOL0", "HSE06", "HSEsol")),
    ("Composite (3c)", ()),
)
#: the functional Enter takes after a category whose list does not hold the default (U-320, round 228 item 11 a):
#: the name most users mean (BLYP, the first GGA, beside PBE pseudopotentials was a wrong input); LDA has one name
#: and the hybrid list holds HSE06, the default
CATEGORY_DEFAULT: Mapping[str, str] = {"GGA Functionals": "PBE", "meta-GGA Functionals": "r2SCAN"}
#: key -> the example a question names after its label, "(for example …)" (``schema._example_text``; U-444)
EXAMPLES: Mapping[str, str] = {"qe.starting_magnetization": "Ni1=0.6,Ni2=-0.6"}
#: ``labels.NONLOCAL_VDW_SUFFIX`` (a test pins the equality)
NONLOCAL_VDW_SUFFIX = " (nonlocal vdW)"


def _functional_label(name: str) -> str:
    """The name alone (UX-1 §1.9); a nonlocal-vdW functional with the family's suffix (README rule 3)."""
    return name + NONLOCAL_VDW_SUFFIX if name in caps.NONLOCAL_VDW else name


#: the method types (``labels.METHOD_TYPES``; rounds 53, 58, 59): QE offers DFT; HF grayed (caps.R6) and Post-HF
#: grayed "later"; the short captions are ``labels.SHORT_REASONS``' ``("qe", "method_type", …)`` rows
METHOD_TYPES: Tuple[Tuple[str, str], ...] = (("HF", "Hartree-Fock (HF)"), ("DFT", "Density Functional Theory (DFT)"),
                                             ("POSTHF", "Post-HF"))
POSTHF_REASON = "MACE has no post-Hartree-Fock method for Quantum ESPRESSO yet"
_METHOD_TYPE_SHORT = {"HF": "Quantum ESPRESSO runs DFT only in this release", "POSTHF": "later"}


def method_types(values=None, ctx=None):
    """The method-type list (a display row, never recorded): DFT offered, HF and Post-HF grayed."""
    reasons = {"HF": caps.R6, "POSTHF": POSTHF_REASON}
    return [Choice(value=v, label=lab, offered=v == "DFT", reason=reasons.get(v, ""),
                   short=_METHOD_TYPE_SHORT.get(v, ""), later=v == "POSTHF") for v, lab in METHOD_TYPES]


#: the dispersion list's labels (UX-2 §1), in ``("none",) + caps.DISPERSION``'s order
DISPERSION_LABELS = ("None", "D3(BJ)", "D3(BJ) + three-body", "D3(zero)", "D3(zero) + three-body", "D2",
                     "TS (Tkatchenko-Scheffler)", "MBD (many-body)")

_DIAG_CHOICES, _DIAG_LABELS = _with_aliases("qe.diagonalization", DIAGONALIZATION)
_SMEAR_CHOICES, _SMEAR_LABELS = _with_aliases("qe.smearing", SMEARING)
_ISO_CHOICES, _ISO_LABELS = _with_aliases("qe.assume_isolated", ASSUME_ISOLATED)

# --- the catalog -----------------------------------------------------------------------------------------------
SPECS: Tuple[OptionSpec, ...] = (
    # 1. Structure
    _spec("qe.periodicity", "choice", "structure", "Periodic directions written",
          "how many cell axes the written run treats as periodic (default: the dimensionality detected from the "
          "structure, or your dimensionality answer)",
          choices=(3, 2, 1, 0), choice_labels=("3D", "2D", "1D", "0D"),
          default=DefaultRule("structure.periodicity"), check_fn=_cf("check_periodicity")),
    _spec("qe.vacuum", "float", "structure", "Vacuum",
          "vacuum added around a 2D, 1D or 0D structure (total)", units="Å", default=DefaultRule("box.vacuum"),
          # the written periodicity; without a structure to resolve it from (the CLI's validation), the
          # dimensionality answer it defaults to
          visible_when=When("any", parts=(
              When("in", "field:qe.periodicity", value=(2, 1, 0)),
              When("all", parts=(When("not", parts=(When("set", "field:qe.periodicity"),)),
                                 When("in", "axis:dimensionality", value=(2, 1, 0)))))),
          constraints=Constraints(min=0.0)),
    # the run's net charge (PQ-CHG): pw.x's tot_charge, CRYSTAL's flag; unset = pw.x's 0.0, nothing written
    _spec("qe.tot_charge", "float", "charge", "Net charge",
          "3D cells and molecules (0D); +1 = one electron removed", units="e", flag="--net-charge",
          check_fn=_cf("check_tot_charge")),
    _spec("qe.assume_isolated", "choice", "structure", "Isolated-system treatment",
          "Coulomb truncation (default: 2D for 2D, martyna-tuckerman for 0D, none for 1D and 3D)", advanced=True,
          choices=_ISO_CHOICES, choice_labels=_ISO_LABELS, check_fn=_cf("check_assume_isolated")),
    _spec("qe.symmetry", "choice", "structure", "Symmetry", "use the crystal symmetry, or switch it off (nosym)",
          advanced=True, choices=("use", "off"), choice_labels=("Use symmetry", "Off (nosym)")),
    _spec("qe.cell", "choice", "structure", "Written cell",
          "the cell written: primitive (default; rhombohedral (primitive) for a trigonal R cell), conventional "
          "(hexagonal (conventional, 3× atoms) for trigonal R) or the input cell", advanced=True,
          choices=("primitive", "conventional", "input"), choice_labels=("Primitive", "Conventional", "As given")),
    _spec("qe.symprec", "float", "structure", "Symmetry tolerance",
          "spglib symmetry tolerance (MACE uses 1e-5 when not set; never written to pw.x)", advanced=True,
          units="Å", constraints=Constraints(min=1e-8, max=0.1)),
    _spec("qe.noinv", "bool", "structure", "No time-reversal k reduction",
          "disable k => -k (time reversal) in the k-point generation", advanced=True),
    _spec("qe.use_all_frac", "bool", "structure", "FFT grid ignores fractional translations",
          "do not force the FFT grid to be commensurate with fractional translations (not with hybrids)",
          advanced=True, check_fn=_cf("check_use_all_frac")),
    # the axis mirror (not drawn or asked: MIRROR_SECTION is in no layout)
    _spec("calc_type", "choice", MIRROR_SECTION, "Calculation type",
          "SP (single point) or OPT (geometry optimization); BAND and DOSS arrive in the MACE " + caps.FULL_RELEASE
          + " full release, FREQ in MACE " + caps.RELEASE,
          scope="builder", choices=caps.RUNS, record=False),
    # 3. Optimization (OPT selections only; every spec gates on axis:calc_type OPT)
    _spec("qe.cell_only", "bool", "optimization", "Cell only (every atom fixed)",
          "relax the cell with every atom fixed (vc-relax with if_pos 0 0 0)", visible_when=_VC,
          check_fn=_cf("check_cell_only")),
    _spec("qe.press_conv_thr", "float", "optimization", "Stress tolerance",
          "remaining pressure error at which a cell relaxation counts as converged (10 kbar = 1 GPa)", units="kbar",
          default=DefaultRule("opt.stress_tol", tiered=True), visible_when=_VC, constraints=Constraints(min=0.0)),
    _spec("qe.cell_dofree", "choice", "optimization", "Cell freedom",
          "which cell parameters move in a cell relaxation (default: all 3D, 2Dxy 2D, x 1D)", advanced=True,
          choices=CELL_DOFREE, choice_labels=CELL_DOFREE_LABELS, default=DefaultRule("opt.cell_dofree"),
          visible_when=_VC, check_fn=_cf("check_cell_dofree")),
    _spec("qe.press", "float", "optimization", "Target pressure",
          "target pressure of a cell relaxation (10 kbar = 1 GPa)", units="kbar",
          visible_when=_VC),
    _spec("qe.fixed_atoms", "atoms", "optimization", "Fixed atoms",
          "atoms kept fixed in the optimization (1-based numbers; if_pos 0 0 0)", advanced=True,
          visible_when=_OPT),
    _spec("qe.trust_radius_min", "float", "optimization", "Min ionic step",
          "BFGS resets below this ionic displacement", advanced=True, units="bohr", visible_when=_OPT),
    _spec("qe.trust_radius_ini", "float", "optimization", "Initial ionic step",
          "initial ionic displacement of BFGS", advanced=True, units="bohr", visible_when=_OPT),
    _spec("qe.ion_dynamics", "choice", "optimization", "Ionic optimizer",
          "relax: bfgs, damp or fire; a cell relaxation: bfgs or damp", advanced=True,
          choices=ION_DYNAMICS, choice_labels=_LABELS["qe.ion_dynamics"],
          visible_when=_OPT, check_fn=_cf("check_dynamics")),
    _spec("qe.cell_dynamics", "choice", "optimization", "Cell optimizer",
          "none, damp-pr, damp-w or bfgs (bfgs needs the bfgs ionic optimizer)", advanced=True,
          choices=CELL_DYNAMICS, choice_labels=_LABELS["qe.cell_dynamics"], visible_when=_VC),
    _spec("qe.bfgs_ndim", "int", "optimization", "BFGS history",
          "GDIIS history length; 1 is standard BFGS", advanced=True, visible_when=_OPT,
          constraints=Constraints(min=1)),
    _spec("qe.upscale", "float", "optimization", "Upscale",
          "largest reduction factor of conv_thr near the ionic convergence (BFGS)", advanced=True,
          visible_when=_OPT, constraints=Constraints(min=1.0)),
    _spec("qe.pot_extrapolation", "choice", "optimization", "Potential extrapolation",
          "charge-density extrapolation between ionic steps", advanced=True,
          choices=POT_EXTRAPOLATION, choice_labels=_LABELS["qe.pot_extrapolation"],
          visible_when=_OPT),
    _spec("qe.wfc_extrapolation", "choice", "optimization", "Wavefunction extrapolation",
          "wavefunction extrapolation between ionic steps", advanced=True,
          choices=WFC_EXTRAPOLATION, choice_labels=_LABELS["qe.wfc_extrapolation"],
          visible_when=_OPT),
    _spec("qe.cell_factor", "float", "optimization", "Cell factor",
          "pseudopotential-table margin of a cell relaxation; must exceed the largest linear contraction",
          advanced=True, visible_when=_VC, constraints=Constraints(min=1.0)),
    _spec("qe.wmass", "float", "optimization", "Cell mass",
          "fictitious cell mass of the damped cell dynamics", advanced=True, units="amu", visible_when=_VC,
          constraints=Constraints(min=0.0)),
    # Method: the two axis mirrors (the method type row is not a spec: ``method_types``)
    _spec("method.functional", "choice", "method", "Functional",
          "exchange-correlation functional, by rung (default HSE06; Quantum ESPRESSO runs LDA, GGA, meta-GGA and "
          "hybrid functionals, and the nonlocal vdW-DF family)",
          scope="builder", choices=caps.offered_functionals(),
          choice_labels=tuple(_functional_label(n) for n in caps.offered_functionals()),
          choice_groups=FUNCTIONAL_GROUPS, default=FUNCTIONAL_DEFAULT, record=False),
    _spec("method.dispersion", "choice", "method", "Dispersion correction",
          "Grimme D3 with BJ or zero damping, two-body or with the three-body term (-3B); Grimme D2, "
          "Tkatchenko-Scheffler (TS) or many-body dispersion (MBD)", scope="builder",
          choices=("none",) + caps.DISPERSION, choice_labels=DISPERSION_LABELS, default=DISPERSION_DEFAULT,
          record=False,
          check_fn=_cf("check_dispersion")),
    _spec("qe.dftd3_threebody", "bool", "method", "D3 three-body term",
          "the Axilrod-Teller-Muto three-body term of D3 (default from the dispersion name)", advanced=True,
          visible_when=When("in", "field:method.dispersion", value=D3_NAMES)),
    _spec("qe.screening_parameter", "float", "method", "Screening parameter",
          "HSE screening parameter ω (Quantum ESPRESSO's default 0.106 for HSE06, libxc's 0.11 for HSEsol)",
          advanced=True, units="bohr⁻¹", visible_when=_HSE, constraints=Constraints(min=0.0)),
    _spec("qe.exx_fraction", "float", "method", "Exact-exchange fraction",
          "fraction of exact exchange (the functional's own value when not set)", advanced=True,
          visible_when=_HYBRID, constraints=Constraints(min=0.0, max=1.0)),
    _spec("qe.exxdiv_treatment", "choice", "method", "Divergence treatment",
          "treatment of the Coulomb divergence at small q", advanced=True,
          choices=EXXDIV, choice_labels=_LABELS["qe.exxdiv_treatment"],
          check_fn=_cf("check_exxdiv")),
    _spec("qe.x_gamma_extrapolation", "bool", "method", "G = 0 extrapolation",
          "treat the G = 0 term of exact exchange by extrapolation; switch it off for GAU-PBE", advanced=True),
    _spec("qe.nqx", "triple_i", "method", "Exact-exchange q mesh",
          "q mesh of the Fock operator (default: the k mesh)", advanced=True, constraints=Constraints(min=1)),
    _spec("qe.ecutvcut", "float", "method", "Coulomb correction cutoff",
          "reciprocal cutoff of the Coulomb divergence correction", advanced=True, units="Ry",
          constraints=Constraints(min=0.0)),
    _spec("qe.ecutfock", "float", "method", "Exact-exchange cutoff",
          "kinetic cutoff of the exact-exchange operator (default ecutrho)", advanced=True, units="Ry",
          check_fn=_cf("check_ecutfock"), constraints=Constraints(min=0.0)),
    # Method: pseudopotentials, cutoffs, spin
    _pseudo_spec(()),
    _spec("qe.cutoff_hint", "choice", "method", "Wavefunction cutoff hint", "which hint of the pseudopotential "
          "family sets the wavefunction cutoff", choices=("hint:low", "hint:normal", "hint:high"),
          choice_labels=("Family hint: low", "Family hint: normal", "Family hint: high"),
          default=DefaultRule("basis.pw_cutoff")),
    _spec("qe.ecutwfc", "float", "method", "Wavefunction cutoff",
          "kinetic-energy cutoff of the wavefunctions (default from the cutoff hint)", units="Ry",
          constraints=Constraints(min=0.0)),
    _spec("qe.ecutrho", "float", "method", "Charge-density cutoff",
          "kinetic-energy cutoff of the charge density (default 4 × ecutwfc)", units="Ry",
          check_fn=_cf("check_ecutrho"), constraints=Constraints(min=0.0)),
    _spec("qe.starting_magnetization", "site_map", "method", "Starting magnetization per element or site",
          "starting magnetization per element or CIF site label, e.g. Ni1=0.6,Ni2=-0.6 for an antiferromagnet "
          "(fraction, -1 to 1; default from the structure's moments)",
          advanced=True, visible_when=field("spin.polarized").true(), constraints=Constraints(min=-1.0, max=1.0)),
    _spec("qe.float_smearing", "float", "method", "Smearing for a floating moment",
          "Gaussian smearing pw.x needs so a spin-polarized moment can float", advanced=True, units="eV",
          default=DefaultRule("spin.float_smearing"), visible_when=field("spin.polarized").true(),
          constraints=Constraints(min=0.0)),
    _spec("qe.nbnd", "int", "method", "Number of bands", "number of Kohn-Sham states (pw.x's default when "
          "not set)", advanced=True, constraints=Constraints(min=1)),
    # k-points and SCF
    _spec("qe.smearing", "choice", "kpoints_scf", "Smearing type",
          "smearing function (default fermi-dirac for the smearing you ask for)",
          choices=_SMEAR_CHOICES, choice_labels=_SMEAR_LABELS, visible_when=field("scf.smearing").true()),
    _spec("qe.smearing_temperature", "float", "kpoints_scf", "Smearing temperature",
          "smearing given as an electronic temperature (Fermi-Dirac, as CRYSTAL's temperature form)",
          advanced=True, units="K", visible_when=field("scf.smearing").true(),
          check_fn=_cf("check_smearing_temperature"), constraints=Constraints(min=0.0)),
    _spec("qe.mixing_beta", "float", "kpoints_scf", "Mixing factor", "charge-density mixing factor",
          advanced=True, constraints=Constraints(min=0.0, max=1.0)),
    _spec("qe.mixing_mode", "choice", "kpoints_scf", "Mixing mode", "Broyden charge-mixing variant",
          advanced=True, choices=MIXING_MODE, choice_labels=_LABELS["qe.mixing_mode"]),
    _spec("qe.mixing_ndim", "int", "kpoints_scf", "Mixing history", "Broyden mixing history length",
          advanced=True, constraints=Constraints(min=1)),
    _spec("qe.diagonalization", "choice", "kpoints_scf", "Eigensolver",
          "iterative eigensolver (ppcg ends support in Quantum ESPRESSO 7.5)", advanced=True, choices=_DIAG_CHOICES,
          choice_labels=_DIAG_LABELS),
    _spec("qe.startingwfc", "choice", "kpoints_scf", "Starting wavefunctions",
          "initial wavefunctions (file: not offered, MACE restarts from the geometry)", advanced=True,
          choices=STARTINGWFC, choice_labels=_LABELS["qe.startingwfc"], check_fn=_cf("check_starting")),
    _spec("qe.startingpot", "choice", "kpoints_scf", "Starting potential",
          "initial potential (file: not offered, MACE restarts from the geometry)", advanced=True,
          choices=STARTINGPOT, choice_labels=_LABELS["qe.startingpot"], check_fn=_cf("check_starting")),
    _spec("qe.scf_must_converge", "bool", "kpoints_scf", "Stop when the SCF fails",
          "stop the run when the SCF does not converge in electron_maxstep", advanced=True),
    _spec("qe.exx_maxstep", "int", "kpoints_scf", "Outer exact-exchange cycles",
          "maximum outer exact-exchange iterations", advanced=True, visible_when=_HYBRID,
          constraints=Constraints(min=1)),
    _spec("qe.disk_io", "choice", "kpoints_scf", "Disk I/O",
          "how much pw.x writes to disk (nowf keeps the XML and few files)", advanced=True,
          choices=DISK_IO, choice_labels=_LABELS["qe.disk_io"]),
    _spec("qe.max_seconds", "float", "kpoints_scf", "Time limit",
          "clean stop after this many seconds", advanced=True, units="s", constraints=Constraints(min=0.0)),
    _spec("qe.nr", "triple_i", "kpoints_scf", "Dense FFT grid", "dense FFT grid (three counts)",
          advanced=True, constraints=Constraints(min=1)),
    _spec("qe.nrs", "triple_i", "kpoints_scf", "Smooth FFT grid",
          "smooth FFT grid (three counts)", advanced=True, constraints=Constraints(min=1)),
)
#: Method: Magnetic order, the keys and advanced flags of the eight options of the one declaration
#: (``mace.magnetic.specs.FIELDS``; MAG-SPEC §4.1, §6.1), the catalog's rows right after Spin polarized; the specs
#: are built when asked (``magnetic_specs``: this module imports no ``mace.magnetic``, CODES L6)
MAGNETIC_ROWS: Tuple[Tuple[str, bool], ...] = (
    ("magnetic.order", False), ("magnetic.cell", False), ("magnetic.supercell", False), ("magnetic.pick", False),
    ("magnetic.with_fm", False), ("magnetic.with_nm", False), ("magnetic.moments", True), ("magnetic.symprec", True))


@functools.lru_cache(maxsize=None)
def magnetic_specs() -> Tuple[OptionSpec, ...]:
    """The eight specs of ``mace.magnetic.specs``, not recorded: each ordering's input is written from its magnetic
    CIF, and "Not set" stores nothing (MAG-SPEC §5.4)."""
    from mace.magnetic import specs as magnetic
    return tuple(dataclasses.replace(s, record=False) for s in magnetic.option_specs(CODE))

#: the section of each generic field QE shows (its ``section`` attribute is empty)
GENERIC_SECTIONS: Mapping[str, str] = {
    "opt.cell_relax": "optimization", "opt.tier": "optimization", "opt.grad_rms_tol": "optimization",
    "opt.energy_tol": "optimization", "opt.max_steps": "optimization", "opt.trust_radius_max": "optimization",
    "scf.tier": "kpoints_scf", "scf.energy_tol": "kpoints_scf", "kmesh.grid": "kpoints_scf",
    "kmesh.spacing": "kpoints_scf", "scf.max_cycles": "kpoints_scf", "scf.smearing": "kpoints_scf",
    "scf.smearing_width": "kpoints_scf",
    "spin.polarized": "method", "spin.initial_moment": "method", "spin.lock": "method",
}


def _rows(section: str, basic: Tuple[str, ...], advanced: Tuple[str, ...]) -> List[Tuple[str, str, bool]]:
    return [(section, k, False) for k in basic] + [(section, k, True) for k in advanced]


#: every field QE shows, in surface order: (section, key, advanced); generic keys included (PQ-A §1.3; the Basic and
#: Advanced rows of UX-2 §1)
CATALOG: Tuple[Tuple[str, str, bool], ...] = tuple(
    _rows("structure", ("qe.vacuum",),
          ("qe.periodicity", "qe.assume_isolated", "qe.symmetry", "qe.cell", "qe.symprec", "qe.noinv",
           "qe.use_all_frac"))
    + _rows("method", ("method.functional", "method.dispersion", "qe.pseudo_family",
                       "qe.cutoff_hint", "qe.ecutwfc", "qe.ecutrho", "spin.polarized"), ())
    + [("method", key, adv) for key, adv in MAGNETIC_ROWS]       # directly after Spin polarized (MAG-SPEC §4.1)
    + _rows("method", (),
            ("qe.starting_magnetization", "spin.initial_moment", "spin.lock", "qe.float_smearing",
             "qe.nbnd", "qe.screening_parameter", "qe.exx_fraction", "qe.exxdiv_treatment",
             "qe.x_gamma_extrapolation", "qe.nqx", "qe.ecutvcut", "qe.ecutfock", "qe.dftd3_threebody"))
    + _rows("kpoints_scf", ("kmesh.grid", "kmesh.spacing", "scf.tier", "scf.energy_tol", "scf.max_cycles",
                            "scf.smearing", "scf.smearing_width", "qe.smearing"),
            ("qe.smearing_temperature", "qe.mixing_beta", "qe.mixing_mode", "qe.mixing_ndim",
             "qe.diagonalization", "qe.startingwfc", "qe.startingpot", "qe.scf_must_converge", "qe.exx_maxstep",
             "qe.disk_io", "qe.max_seconds", "qe.nr", "qe.nrs"))
    + _rows("optimization", ("opt.cell_relax", "qe.cell_only", "opt.tier", "opt.grad_rms_tol", "opt.energy_tol",
                             "qe.press_conv_thr", "qe.press", "opt.max_steps"),
            ("qe.cell_dofree", "opt.trust_radius_max", "qe.trust_radius_min", "qe.trust_radius_ini",
             "qe.ion_dynamics", "qe.cell_dynamics", "qe.bfgs_ndim", "qe.upscale", "qe.pot_extrapolation",
             "qe.wfc_extrapolation", "qe.cell_factor", "qe.wmass", "qe.fixed_atoms"))
    + _rows("charge", ("qe.tot_charge",), ())
    + _rows(MIRROR_SECTION, ("calc_type",), ()))
_PLACE = {k: i for i, (_, k, _) in enumerate(CATALOG)}
_PLACE["qe.periodicity"] = _PLACE["qe.vacuum"] - 0.5          # before the field its gate reads (S3)
#: QE's own specs in surface order (``qe.periodicity`` before ``qe.vacuum``)
SPECS = tuple(sorted(SPECS, key=lambda s: _PLACE[s.key]))

_BY_KEY = {s.key: s for s in SPECS}


def section_of(spec: OptionSpec) -> str:
    """The section id of a QE spec or of a generic field QE shows (``""`` for any other field)."""
    return spec.section or GENERIC_SECTIONS.get(spec.key, "")


def specs_for_kind(kind: Optional[str]) -> Tuple[OptionSpec, ...]:
    """``SPECS`` for a base kind: every spec for OPT, every spec but the Optimization ones for SP, none for a
    kind QE does not run (their generic fields, which the gates read, exist only for SP and OPT); then the
    "pw.x keys" specs (``KEY_SPECS``) whose row applies to the kind (``&IONS`` keys: OPT only). The family list's
    groups are read here (``installed_families``), when the specs are built, never at import."""
    if kind == "OPT":
        own = SPECS
    elif kind == "SP":
        own = tuple(s for s in SPECS if s.section != "optimization")
    else:
        return ()
    installed = installed_families()
    if installed:
        own = tuple(_pseudo_spec(installed) if s.key == "qe.pseudo_family" else s for s in own)
    own = tuple(sorted(own + magnetic_specs(), key=lambda s: _PLACE[s.key]))
    return own + (KEY_SPECS if kind == "OPT" else tuple(s for s in KEY_SPECS if "SP" in _KEY_KINDS[s.key]))


# --- the pseudopotential families (FC3 #7: an installed family is a choice of the run) --------------------------------

def installed_families() -> Tuple[str, ...]:
    """The families installed under the pseudopotential root that are not bundled (``pseudo.installed``), in its
    order; () when the root cannot be read."""
    from mace.codes.qe import pseudo
    from mace.core.refusal import RefusedError
    try:
        found = pseudo.installed()
    except (RefusedError, OSError, ValueError):
        return ()
    return tuple(f for f in found if f not in PSEUDO_FAMILIES)


def pseudo_family_choices(values=None, ctx=None) -> List[Choice]:
    """The family list: the bundled PseudoDojo tables, the families installed from a tarball, your own folder."""
    named = dict(zip(PSEUDO_FAMILIES, PSEUDO_CHOICE_LABELS))
    order = PSEUDO_FAMILIES[:3] + installed_families() + PSEUDO_FAMILIES[3:]
    return [Choice(value=f, label=named.get(f, f), offered=True) for f in order]


# --- the temperature form of the smearing width (QE.md D47) ---------------------------------------------------
#: kelvin per hartree in CRYSTAL's temperature form (``Crystal_d12/d12_interactive.py:897-898``: "1 Ha = 315775 K")
K_PER_HARTREE = 315775.0


def degauss_from_temperature(kelvin: float) -> float:
    """``degauss`` in Ry for a smearing temperature: 2 × T / 315775 (Ha -> Ry), as CRYSTAL's form (D47)."""
    return 2.0 * float(kelvin) / K_PER_HARTREE


# --- check_fn targets (value-only; each returns a list of Refusal) ----------------------------------------------

def _refuse(reason: str, key: str) -> List[Refusal]:
    return [Refusal(reason, axis=key, code=CODE, category="setting")]


def _written_dimension(current: Mapping[str, Any], structure: Any) -> Optional[int]:
    """The periodicity the run is written with: the resolved ``qe.periodicity``, else the structure's."""
    d = current.get("qe.periodicity")
    if d is None and structure is not None:
        d = structure.periodicity
    return d


def _is_hybrid(current: Mapping[str, Any]) -> bool:
    return current.get("method.functional") in HYBRIDS


def check_periodicity(current, structure, ctx):
    """R35 for a value other than the detected dimensionality or 3 (only with a structure)."""
    d = current.get("qe.periodicity")
    if d is None:
        return []
    if structure is None:
        return []                                # the writer re-validates with the structure (CRT-D B2)
    detected = structure.periodicity
    if d != detected and d != 3:
        return _refuse(caps.R35.format(d=detected, n=d), "qe.periodicity")
    return []


def check_tot_charge(current, structure, ctx):
    """R8_2D, R8_1D for a nonzero net charge on a 2D or 1D structure; 3D cells and molecules (0D) run charged
    (``caps.charged_cell``: the record's table; the structure's own periodicity, as ``offer()`` reads it; only with a
    structure)."""
    q = current.get("qe.tot_charge")
    if not q or structure is None:
        return []
    ok, reason = caps.charged_cell(structure.periodicity)
    return [] if ok else _refuse(reason, "qe.tot_charge")


def check_cell_dofree(current, structure, ctx):
    """R38 for volume, R39 for ibrav (texts from ``KEYS``), R41 for a value a 2D or 1D written cell cannot move."""
    v = current.get("qe.cell_dofree")
    if v is None:
        return []
    text = key_refusal("cell_dofree", v)
    if text:
        return _refuse(text, "qe.cell_dofree")
    d = _written_dimension(current, structure)
    if d == 2 and v not in ("2Dxy", "2Dshape", "fixc") or d == 1 and v != "x":
        return _refuse(caps.R41.format(d=d, allowed=caps.R41_ALLOWED[d]), "qe.cell_dofree")
    return []


def check_cell_only(current, structure, ctx):
    """R36: cell only with fixed atoms."""
    if current.get("qe.cell_only") is True and current.get("qe.fixed_atoms"):
        return _refuse(caps.R36, "qe.cell_only")
    return []


def check_dynamics(current, structure, ctx):
    """INPUT_PW ion_dynamics/cell_dynamics: vc-relax takes bfgs or damp; cell bfgs needs ion bfgs and back."""
    if current.get("opt.cell_relax") is not True:
        return []                                  # relax takes bfgs, damp and fire
    ion = current.get("qe.ion_dynamics") or "bfgs"            # INPUT_PW: bfgs is the default for both
    cell = current.get("qe.cell_dynamics") or "bfgs"
    if ion == "fire":
        return _refuse(caps.ION_FIRE_CELL, "qe.ion_dynamics")
    if cell == "bfgs" and ion != "bfgs":
        return _refuse(caps.ION_CELL_BFGS, "qe.ion_dynamics")
    if ion == "bfgs" and cell != "bfgs":
        return _refuse(caps.ION_BFGS_CELL, "qe.ion_dynamics")
    return []


def check_use_all_frac(current, structure, ctx):
    """use_all_frac with a hybrid (INPUT_PW: "may lead to wrong results for hybrid functionals")."""
    if current.get("qe.use_all_frac") is True and _is_hybrid(current):
        return _refuse(caps.USE_ALL_FRAC_HYBRID, "qe.use_all_frac")
    return []


def check_exxdiv(current, structure, ctx):
    """R25: a vcut treatment with x_gamma_extrapolation on (pw.x's default) or with a cell relaxation."""
    v = current.get("qe.exxdiv_treatment")
    if v not in ("vcut_spherical", "vcut_ws"):
        return []
    if current.get("qe.x_gamma_extrapolation") is not False or current.get("opt.cell_relax") is True:
        return _refuse(caps.R25, "qe.exxdiv_treatment")
    return []


def _cutoffs(current) -> Tuple[Optional[float], Optional[float]]:
    wfc = current.get("qe.ecutwfc")
    rho = current.get("qe.ecutrho")
    if rho is None and wfc is not None:
        rho = 4 * wfc                              # INPUT_PW ecutrho default
    return wfc, rho


def check_ecutrho(current, structure, ctx):
    """R17: ecutrho at or below ecutwfc (pw.x stops); below 4 × ecutwfc is the writer's warning W1."""
    wfc, rho = current.get("qe.ecutwfc"), current.get("qe.ecutrho")
    if wfc is not None and rho is not None and rho <= wfc:
        return _refuse(caps.R17.format(x=wfc), "qe.ecutrho")
    return []


def check_ecutfock(current, structure, ctx):
    """QC9: ecutwfc < ecutfock ≤ ecutrho; below ecutrho with a cell relaxation: R23."""
    fock = current.get("qe.ecutfock")
    if fock is None:
        return []
    wfc, rho = _cutoffs(current)
    if wfc is not None and rho is not None and not wfc < fock <= rho:
        return _refuse(caps.ECUTFOCK_RANGE.format(lo=wfc, hi=rho), "qe.ecutfock")
    if current.get("opt.cell_relax") is True and rho is not None and fock < rho:
        return _refuse(caps.R23, "qe.ecutfock")       # unknown cutoffs: the writer re-checks with its derived ones
    return []


def check_starting(current, structure, ctx):
    """R28k for startingwfc or startingpot 'file' (the text of their ``KEYS`` value rows)."""
    out = []
    for key, pw in (("qe.startingwfc", "startingwfc"), ("qe.startingpot", "startingpot")):
        text = key_refusal(pw, current.get(key)) if current.get(key) is not None else None
        if text:
            out += _refuse(text, key)
    return out


def check_smearing_temperature(current, structure, ctx):
    """R37b: the temperature form needs Fermi-Dirac smearing (or ``None``: the writer's Fermi-Dirac default)."""
    if current.get("qe.smearing_temperature") is None:
        return []
    smearing = current.get("qe.smearing")
    if smearing is not None and canonical("qe.smearing", smearing) != "fermi-dirac":
        return _refuse(caps.R37b, "qe.smearing_temperature")
    return []


def check_assume_isolated(current, structure, ctx):
    """On the written periodicity (QE.md D32, E16): Makov-Payne for a molecule (0D; the writer gives it a cubic box,
    which pw.x 7.4.1 reads as ibrav 1 itself) and for a charged 3D cell that reads as simple cubic (``_mp_lattice`` of
    the cell the writer writes), else R34, R34_NEUTRAL or R34_LATTICE; ESM for a 2D slab (the writer centers it at
    z = 0), else ``ESM_CENTERED``. The texts are the Isolated-system list's (``assume_isolated_limits_for``). Without a
    periodicity or a structure the writer checks again."""
    v = canonical("qe.assume_isolated", current.get("qe.assume_isolated"))
    limited = _isolated_limits(current, structure, ctx).get(v)
    return _refuse(limited[0], "qe.assume_isolated") if limited else []


def _mp_lattice(cell) -> Optional[int]:
    """pw.x 7.4.1's ``at2ibrav`` (``Modules/latgen.f90:490-625``) for a cell whose three vectors have equal lengths:
    its a = b = c branch whole (``:510-553``: the lengths, the cosines and the Cartesian component tests) on the
    vectors in alat units (alat = |a1|, as pw.x sets it for ``CELL_PARAMETERS`` in Å) with pw.x's absolute tolerance
    (``eqq``/``neqq``, 1e-5, ``:616-623``): 1 simple cubic, 2 fcc, -3 and 3 bcc, 7 body-centered tetragonal, 5 and -5
    trigonal, 11, else 14. None for a cell whose sides differ (pw.x's other branches: never 1)."""
    rows = [[float(x) for x in row] for row in cell]
    alat = math.sqrt(sum(x * x for x in rows[0]))
    a1, a2, a3 = ([x / alat for x in row] for row in rows)

    def eqq(x, y):
        return abs(x - y) < 1.0e-5

    def neqq(x, y):
        return abs(x - y) > 1.0e-5

    def dot(u, w):
        return sum(p * q for p, q in zip(u, w))

    v1, v2, v3 = (math.sqrt(dot(a, a)) for a in (a1, a2, a3))
    if not (eqq(v1, v2) and eqq(v1, v3)):
        return None
    cosbc, cosac, cosab = dot(a2, a3) / v2 / v3, dot(a1, a3) / v1 / v3, dot(a1, a2) / v1 / v2
    if eqq(cosab, cosac) and eqq(cosab, cosbc):
        if eqq(cosab, 0.0):
            return 1
        if eqq(cosab, 0.5):
            return 2
        if eqq(cosab, -1.0 / 3.0):
            return -3
        return 5 if eqq(abs(a1[2]), abs(a2[2])) and eqq(abs(a2[2]), abs(a3[2])) else -5
    if eqq(cosab, cosac) and neqq(cosab, cosbc):
        return 7 if eqq(abs(a1[0]), abs(a1[1])) and eqq(abs(a2[0]), abs(a2[1])) else 3
    if eqq(cosab, -cosac) and eqq(cosab, cosbc) and eqq(cosab, 1.0 / 3.0):
        return 3
    if eqq(abs(a1[0]), abs(a2[0])) and eqq(abs(a2[1]), abs(a2[1])):    # pw.x compares a2(2) with itself (:548-549)
        return 11
    return 14


def _net_charge(current: Mapping[str, Any], ctx) -> float:
    """The run's net charge as the writer takes it: ``qe.tot_charge`` as given, else the offer context's (the intent's
    or the structure's, which the GUI form and the writer pass), else 0."""
    q = current.get("qe.tot_charge")
    if q is None:
        q = getattr(ctx, "charge", 0) if ctx is not None else 0
    return float(q or 0)


def _written_lattice(current: Mapping[str, Any], structure: Any):
    """The 3D cell pw.x gets (rows in Å): the writer's own cell function, read only (``write._cell_3d`` with the
    resolved ``qe.cell``; a molecule, slab or chain written periodic is its box from ``write._cell_low_dim``), so the
    list, this check and the written ``CELL_PARAMETERS`` agree on a cell ``qe.cell`` reshapes; None without spglib."""
    from mace.codes.qe import write
    try:
        if structure.periodicity == 3:
            form = current.get("qe.cell")
            if current.get("qe.fixed_atoms") and form != "input":
                form = "input"                   # the writer's fixed-atom rule (REV-W15 finding 1)
            symprec = current.get("qe.symprec")
            return write._cell_3d(structure, form, write.SYMPREC if symprec is None else float(symprec)).lattice
        vacuum = current.get("qe.vacuum")
        cell, _ = write._cell_low_dim(structure, structure.periodicity, 20.0 if vacuum is None else float(vacuum),
                                      False, True, "makov-payne")
        return None if cell is None else cell.lattice
    except ImportError:
        return None


def _isolated_limits(current: Mapping[str, Any], structure: Any, ctx) -> Dict[str, Tuple[str, str]]:
    """``{value: (reason, short)}`` of the treatments the written cell cannot take: ESM off a 2D slab; Makov-Payne
    on a 2D or 1D cell, on a neutral 3D cell, and on a charged 3D cell that is not simple cubic (round 102, "i htink
    a is best?", Marcus Djokic, 2026-11-14: Makov-Payne on charged simple-cubic 3D cells, the uncorrected total
    stored). Martyna-Tuckerman and '2D' run on any cell (pw.x runs them: never limited)."""
    d = _written_dimension(current, structure)
    out: Dict[str, Tuple[str, str]] = {}
    if d is None:
        return out
    if d != 2:
        out["esm"] = (caps.ESM_CENTERED, "for 2D slabs")
    if d in (1, 2):
        out["makov-payne"] = (caps.R34, "for molecules and charged cubic cells")
    elif d == 3:
        if not _net_charge(current, ctx):
            out["makov-payne"] = (caps.R34_NEUTRAL, "for charged cells")
        elif structure is not None:
            lattice = _written_lattice(current, structure)
            n = None if lattice is None else _mp_lattice(lattice)
            if lattice is not None and n != 1:
                got = caps.MP_UNEQUAL if n is None else caps.MP_IBRAV.format(n=n)
                out["makov-payne"] = (caps.R34_LATTICE.format(got=got), "not a simple-cubic cell")
    return out


def check_dispersion(current, structure, ctx):
    """D2 with a functional pw.x has no s6 for, unless its keys are set (``caps.override_limits``; REV-W17 finding
    14: refused in ``validate``/``offer``, not first at write time); ``qe.xdm`` with any guided dispersion (pw.x takes
    one vdW correction; finding 20)."""
    d = current.get("method.dispersion")
    out = []
    if current.get("qe.xdm") is True and d not in (None, "none"):
        out += _refuse(caps.XDM_NEEDS_NONE, "qe.xdm")
    need = caps.override_limits().get((d, current.get("method.functional")))
    if need is not None and any(current.get(k) is None for k in caps.OVERRIDE_PARAMETERS[d][1]):
        out += _refuse(need, "method.dispersion")
    return out


# --- the pw.x key table (CRT-C B1; QE_PARITY §1.1, §2) ---------------------------------------------------------

class KeyRow(NamedTuple):
    """One pw.x key (``value`` None) or one value of a key (for a card: one card option)."""
    key: str
    value: Optional[str]
    where: str                                  # "&CONTROL" ... "&CELL" or "CARD:<name>"
    type: str                                   # INPUT_PW's type ("" for a value row)
    default: Optional[str]                      # INPUT_PW's default, as INPUT_PW states it
    choices: Tuple[str, ...]
    units: Optional[str]
    calc_kinds: Tuple[str, ...]
    tag: str                                    # G, O, L, P (QE_PARITY front matter)
    spec: Tuple[str, ...]                       # the curated specs that write it (G rows)
    refusal: Optional[str]                      # the text for an L or P row


_BOTH = ("SP", "OPT")


def _g(key, where, type, default, spec, *, choices=(), units=None, kinds=_BOTH):
    return KeyRow(key, None, where, type, default, tuple(choices), units, kinds, "G", tuple(spec), None)


def _l(key, where, text, value=None, tag="L"):
    return KeyRow(key, value, where, "", None, (), None, (), tag, (), text)


def _p(key, where, value=None):
    return KeyRow(key, value, where, "", None, (), None, (), "P", (), caps.R30.format(key=key))


C, S, E, I, CE = "&CONTROL", "&SYSTEM", "&ELECTRONS", "&IONS", "&CELL"

_G_ROWS = (
    _g("calculation", C, "CHARACTER", "'scf'", ("calc_type", "opt.cell_relax", "qe.cell_only"),
       choices=("scf", "relax", "vc-relax")),
    _g("nstep", C, "INTEGER", "1 (scf), 50 (relax, vc-relax)", ("opt.max_steps",), kinds=("OPT",)),
    _g("max_seconds", C, "REAL", "1.D+7", ("qe.max_seconds",), units="s"),
    _g("etot_conv_thr", C, "REAL", "1.0D-4", ("opt.energy_tol",), units="Ry", kinds=("OPT",)),
    _g("forc_conv_thr", C, "REAL", "1.0D-3", ("opt.grad_rms_tol",), units="Ry/bohr", kinds=("OPT",)),
    _g("disk_io", C, "CHARACTER", "'low' (scf), 'medium' otherwise", ("qe.disk_io",), choices=DISK_IO),
    _g("nbnd", S, "INTEGER", "nelec/2 (insulator), +20% (metal)", ("qe.nbnd",)),
    _g("tot_charge", S, "REAL", "0.0", ("qe.tot_charge",), units="e"),
    _g("tot_magnetization", S, "REAL", "-10000 (unspecified)", ("spin.lock",)),
    _g("starting_magnetization", S, "REAL(1:ntyp)", "0", ("spin.initial_moment", "qe.starting_magnetization")),
    _g("ecutwfc", S, "REAL", None, ("qe.ecutwfc", "qe.cutoff_hint"), units="Ry"),
    _g("ecutrho", S, "REAL", "4 * ecutwfc", ("qe.ecutrho",), units="Ry"),
    _g("ecutfock", S, "REAL", "ecutrho", ("qe.ecutfock",), units="Ry"),
    _g("nr1", S, "INTEGER", None, ("qe.nr",)), _g("nr2", S, "INTEGER", None, ("qe.nr",)),
    _g("nr3", S, "INTEGER", None, ("qe.nr",)),
    _g("nr1s", S, "INTEGER", None, ("qe.nrs",)), _g("nr2s", S, "INTEGER", None, ("qe.nrs",)),
    _g("nr3s", S, "INTEGER", None, ("qe.nrs",)),
    _g("nosym", S, "LOGICAL", ".FALSE.", ("qe.symmetry",)),
    _g("noinv", S, "LOGICAL", ".FALSE.", ("qe.noinv",)),
    _g("use_all_frac", S, "LOGICAL", ".FALSE.", ("qe.use_all_frac",)),
    _g("occupations", S, "CHARACTER", None, ("scf.smearing", "qe.float_smearing"), choices=("smearing", "fixed")),
    _g("degauss", S, "REAL", "0.D0", ("scf.smearing_width", "qe.float_smearing", "qe.smearing_temperature"),
       units="Ry"),
    _g("smearing", S, "CHARACTER", "'gaussian'", ("qe.smearing",), choices=SMEARING),
    _g("nspin", S, "INTEGER", "1", ("spin.polarized",), choices=("1", "2")),
    _g("input_dft", S, "CHARACTER", "read from the pseudopotential file", ("method.functional",)),
    _g("exx_fraction", S, "REAL", "the functional's", ("qe.exx_fraction",)),
    _g("screening_parameter", S, "REAL", "0.106", ("qe.screening_parameter",), units="bohr⁻¹"),
    _g("exxdiv_treatment", S, "CHARACTER", "'gygi-baldereschi'", ("qe.exxdiv_treatment",), choices=EXXDIV),
    _g("x_gamma_extrapolation", S, "LOGICAL", ".true.", ("qe.x_gamma_extrapolation",)),
    _g("ecutvcut", S, "REAL", "0.0 Ry", ("qe.ecutvcut",), units="Ry"),
    _g("nqx1", S, "INTEGER", "the k mesh", ("qe.nqx",)), _g("nqx2", S, "INTEGER", "the k mesh", ("qe.nqx",)),
    _g("nqx3", S, "INTEGER", "the k mesh", ("qe.nqx",)),
    _g("assume_isolated", S, "CHARACTER", "'none'", ("qe.assume_isolated", "qe.periodicity"),
       choices=ASSUME_ISOLATED),
    _g("vdw_corr", S, "CHARACTER", "'none'", ("method.dispersion",),
       choices=("none", "dft-d3", "grimme-d2", "ts", "mbd")),               # caps.VDW_CORR's spellings (nit 22)
    _g("dftd3_version", S, "integer", "3", ("method.dispersion",), choices=("3", "4")),
    _g("dftd3_threebody", S, "LOGICAL", "TRUE", ("qe.dftd3_threebody",)),
    # INPUT_PW london "OBSOLESCENT, same as vdw_corr='DFT-D'": the D2 choice of method.dispersion (REV-W17 f. 20)
    _g("london", S, "LOGICAL", ".FALSE.", ("method.dispersion",)),
    _g("electron_maxstep", E, "INTEGER", "100", ("scf.max_cycles",)),
    _g("exx_maxstep", E, "INTEGER", "100", ("qe.exx_maxstep",)),
    _g("scf_must_converge", E, "LOGICAL", ".TRUE.", ("qe.scf_must_converge",)),
    _g("conv_thr", E, "REAL", "1.D-6", ("scf.energy_tol",), units="Ry"),
    _g("mixing_mode", E, "CHARACTER", "'plain'", ("qe.mixing_mode",), choices=MIXING_MODE),
    _g("mixing_beta", E, "REAL", "0.7D0", ("qe.mixing_beta",)),
    _g("mixing_ndim", E, "INTEGER", "8", ("qe.mixing_ndim",)),
    _g("diagonalization", E, "CHARACTER", "'david'", ("qe.diagonalization",), choices=DIAGONALIZATION),
    _g("startingpot", E, "CHARACTER", "'atomic' (scf, relax)", ("qe.startingpot",), choices=STARTINGPOT),
    _g("startingwfc", E, "CHARACTER", "'atomic+random'", ("qe.startingwfc",), choices=STARTINGWFC),
    _g("ion_dynamics", I, "CHARACTER", "'bfgs' (relax, vc-relax)", ("qe.ion_dynamics",), choices=ION_DYNAMICS,
       kinds=("OPT",)),
    _g("pot_extrapolation", I, "CHARACTER", "'atomic'", ("qe.pot_extrapolation",), choices=POT_EXTRAPOLATION,
       kinds=("OPT",)),
    _g("wfc_extrapolation", I, "CHARACTER", "'none'", ("qe.wfc_extrapolation",), choices=WFC_EXTRAPOLATION,
       kinds=("OPT",)),
    _g("upscale", I, "REAL", "100.D0", ("qe.upscale",), kinds=("OPT",)),
    _g("bfgs_ndim", I, "INTEGER", "1", ("qe.bfgs_ndim",), kinds=("OPT",)),
    _g("trust_radius_max", I, "REAL", "0.8D0", ("opt.trust_radius_max",), units="bohr", kinds=("OPT",)),
    _g("trust_radius_min", I, "REAL", "1.D-3", ("qe.trust_radius_min",), units="bohr", kinds=("OPT",)),
    _g("trust_radius_ini", I, "REAL", "0.5D0", ("qe.trust_radius_ini",), units="bohr", kinds=("OPT",)),
    _g("cell_dynamics", CE, "CHARACTER", "'bfgs' (vc-relax)", ("qe.cell_dynamics",), choices=CELL_DYNAMICS,
       kinds=("OPT",)),
    _g("press", CE, "REAL", "0.D0", ("qe.press",), units="kbar", kinds=("OPT",)),
    _g("wmass", CE, "REAL", "0.75*Tot_Mass/pi**2", ("qe.wmass",), units="amu", kinds=("OPT",)),
    _g("cell_factor", CE, "REAL", "2.0 (variable cell)", ("qe.cell_factor",), kinds=("OPT",)),
    _g("press_conv_thr", CE, "REAL", "0.5D0", ("qe.press_conv_thr",), units="kbar", kinds=("OPT",)),
    _g("cell_dofree", CE, "CHARACTER", "'all'", ("qe.cell_dofree",), choices=CELL_DOFREE, kinds=("OPT",)),
    _g("ATOMIC_SPECIES", "CARD:ATOMIC_SPECIES", "card", None, ("qe.pseudo_family",)),
    _g("ATOMIC_POSITIONS", "CARD:ATOMIC_POSITIONS", "card", None, ("qe.fixed_atoms", "qe.cell_only")),
    _g("K_POINTS", "CARD:K_POINTS", "card", None, ("kmesh.grid", "kmesh.spacing")),
    _g("CELL_PARAMETERS", "CARD:CELL_PARAMETERS", "card", None, ("qe.cell", "qe.vacuum")),
)

# L rows: the L120 rows of QE_PARITY §2.1-§2.18 named in PQ-A §1.4 ("pw.x keys" column), with QE.md Q18's text
_BAND, _DOSS = caps.not_yet("BAND"), caps.not_yet("DOSS")
_L_ROWS = (
    # A7, A8 (value rows of the G key calculation), the MD keys of &IONS and ATOMIC_VELOCITIES
    _l("calculation", C, _BAND, "bands"), _l("calculation", C, _DOSS, "nscf"),
    _l("calculation", C, caps.R28h, "md"), _l("calculation", C, caps.R28h, "vc-md"),
    _l("ion_velocities", I, caps.R28h), _l("ion_temperature", I, caps.R28h), _l("tempw", I, caps.R28h),
    _l("tolp", I, caps.R28h), _l("delta_t", I, caps.R28h), _l("nraise", I, caps.R28h),
    _l("ATOMIC_VELOCITIES", "CARD:ATOMIC_VELOCITIES", caps.R28h),
    # B13
    _l("CONSTRAINTS", "CARD:CONSTRAINTS", caps.R28i),
    # B5, B2 (CRT-C B2): value rows of the G key cell_dofree
    _l("cell_dofree", CE, caps.R38, "volume"), _l("cell_dofree", CE, caps.R39, "ibrav"),
    # C11 (and P3: gate, zgate, relaxz, block*)
    _l("dipfield", C, caps.R28d), _l("tefield", C, caps.R28d), _l("edir", S, caps.R28d), _l("emaxpos", S, caps.R28d),
    _l("eopreg", S, caps.R28d), _l("eamp", S, caps.R28d), _l("gate", C, caps.R28d), _l("zgate", S, caps.R28d),
    _l("relaxz", S, caps.R28d), _l("block", S, caps.R28d), _l("block_1", S, caps.R28d),
    _l("block_2", S, caps.R28d), _l("block_height", S, caps.R28d),
    # H5, H6, H7 (B_field is not an INPUT_PW 7.4.1 variable)
    _l("noncolin", S, caps.R28a), _l("angle1", S, caps.R28a), _l("angle2", S, caps.R28a), _l("lforcet", S, caps.R28a),
    _l("starting_spin_angle", S, caps.R28a), _l("report", S, caps.R28a), _l("lspinorb", S, caps.R28a),
    _l("constrained_magnetization", S, caps.R28a), _l("lambda", S, caps.R28a),
    _l("fixed_magnetization", S, caps.R28a),
    # I1, I2
    _l("HUBBARD", "CARD:HUBBARD", caps.R28b), _l("Hubbard_occ", S, caps.R28b), _l("Hubbard_alpha", S, caps.R28b),
    _l("Hubbard_beta", S, caps.R28b), _l("starting_ns_eigenvalue", S, caps.R28b),
    _l("mixing_fixed_ns", E, caps.R28b),
    # J7
    _l("occupations", S, caps.R28c, "from_input"), _l("OCCUPATIONS", "CARD:OCCUPATIONS", caps.R28c),
    _l("one_atom_occupations", S, caps.R28c),
    # K5 (value rows of the G card K_POINTS)
    _l("K_POINTS", "CARD:K_POINTS", _BAND, "tpiba_b"), _l("K_POINTS", "CARD:K_POINTS", _BAND, "crystal_b"),
    _l("K_POINTS", "CARD:K_POINTS", _BAND, "tpiba_c"), _l("K_POINTS", "CARD:K_POINTS", _BAND, "crystal_c"),
    _l("ADDITIONAL_K_POINTS", "CARD:ADDITIONAL_K_POINTS", _BAND),
    # L8 (value rows of the G keys startingwfc, startingpot)
    _l("startingwfc", E, caps.R28k, "file"), _l("startingpot", E, caps.R28k, "file"),
    # N1, N2, N3
    _l("lelfield", C, caps.R28d), _l("efield", E, caps.R28d), _l("efield_cart", E, caps.R28d),
    _l("efield_phase", E, caps.R28d), _l("lberry", C, caps.R28d), _l("gdir", C, caps.R28d),
    _l("nppstr", C, caps.R28d), _l("nberrycyc", C, caps.R28d), _l("lorbm", C, caps.R28d),
    _l("nextffield", S, caps.R28n3),
    # O2, Q6 (the switches; &RISM, &FCP and SOLVENTS go with them)
    _l("trism", C, caps.R28e), _l("SOLVENTS", "CARD:SOLVENTS", caps.R28e), _l("lfcp", C, caps.R28f),
    # P2 (P1, tot_charge, is a G row since PQ-CHG: charged 3D cells, QE_PARITY §5 Q7 "alt")
    _l("starting_charge", S, caps.R8_START),
)

# P rows: QE.md Q0 "Plumbing keys", QE_PARITY §2.4 D4/D5/D8, §2.17 Q4, and wfcdir (QE_PARITY §1.1 tag P)
_P_ROWS = tuple(_p(k, w) for k, w in (
    ("prefix", C), ("outdir", C), ("wfcdir", C), ("pseudo_dir", C), ("tprnfor", C), ("tstress", C),
    ("restart_mode", C), ("ibrav", S), ("celldm", S), ("A", S), ("B", S), ("C", S), ("cosAB", S), ("cosAC", S),
    ("cosBC", S), ("nat", S), ("ntyp", S), ("space_group", S), ("uniqueb", S), ("origin_choice", S),
    ("rhombohedral", S), ("ion_positions", I))) + (_p("ATOMIC_POSITIONS", "CARD:ATOMIC_POSITIONS", "crystal_sg"),)

KEYS: Tuple[KeyRow, ...] = _G_ROWS + _L_ROWS + _P_ROWS

_ROWS: Dict[Tuple[str, Optional[str]], KeyRow] = {(r.key, r.value): r for r in KEYS}
#: QE specs whose G row is a side effect, not their keyword: the vacuum (a box size) and the written periodicity
_NO_NATIVE = ("qe.vacuum", "qe.periodicity")


def _native_keys() -> Dict[str, str]:
    """QE spec key -> the pw.x keys and cards its G rows write, in table order (``nr1, nr2, nr3``)."""
    out: Dict[str, List[str]] = {}
    for row in _G_ROWS:
        for key in row.spec:
            if key.startswith("qe.") and key not in _NO_NATIVE and row.key not in out.setdefault(key, []):
                out[key].append(row.key)
    return {k: ", ".join(v) for k, v in out.items()}


#: the help line's `` · pw.x: <key>`` of each QE spec (UX-1 §1.2, REV-b 35; ``mace.codes.schema._native_key``)
NATIVE_KEYS: Mapping[str, str] = _native_keys()


def key_row(key: str, value: Optional[str] = None) -> Optional[KeyRow]:
    """The ``(key, value)`` row, falling back to the ``(key, None)`` row; ``None`` for a key not in ``KEYS``."""
    if value is not None:
        row = _ROWS.get((key, str(value)))
        if row is not None:
            return row
    return _ROWS.get((key, None))


def key_refusal(key: str, value: Optional[str] = None) -> Optional[str]:
    """The refusal text of an L or P row for ``(key, value)``; ``None`` for a G row or an unknown key."""
    row = key_row(key, value)
    return row.refusal if row is not None and row.tag in ("L", "P") else None


# --- the generated rows and the "pw.x keys" specs (PQ-B2; QE.md QC5, D40; QE_PARITY.md §3.4) --------------------
#: the section of the generated expert overrides; ``mace.codes.schema.KEY_TABLE_SECTIONS`` names it, so the TUI
#: reaches them through its key loop, and an unset one is not recorded (PQ-B2 §1.6, §1.8)
KEY_SECTION = "pw_keys"
_KEY_TYPES = {"LOGICAL": "bool", "INTEGER": "int", "REAL": "float", "CHARACTER": "str"}


def _generated_row(row) -> KeyRow:
    key, where, type_, default, choices, info, kinds, tag, text_id = row
    if tag == "L":
        text = _keys.OBSOLETE.format(key=key) if text_id == "OBSOLETE" else getattr(caps, text_id)
        return KeyRow(key, None, where, type_, default, tuple(choices), None, tuple(kinds), "L", (), text)
    return KeyRow(key, None, where, type_, default, tuple(choices), None, tuple(kinds), "O", ("qe." + key,), None)


#: the rows ``keys.py`` generates (tags O and L), after PQ-A's ``KEYS``; ``key_row`` finds both
GENERATED_KEYS: Tuple[KeyRow, ...] = tuple(_generated_row(r) for r in _keys.ROWS)
#: the whole pw.x key table: every name and card of ``INPUT_PW.def@qe-7.4.1`` has a row here or is covered by its
#: card's row (``tests/test_codes_qe_keys.py``)
KEY_TABLE: Tuple[KeyRow, ...] = KEYS + GENERATED_KEYS
_ROWS.update({(r.key, r.value): r for r in GENERATED_KEYS})


def _key_spec(row: KeyRow) -> OptionSpec:
    """An O row as a spec: advanced, in the "pw.x keys" section, no default (pw.x's own; W1 writes a set value)."""
    info = next(r[5] for r in _keys.ROWS if r[0] == row.key)
    help = "%s (INPUT_PW default: %s)" % (info or "pw.x " + row.key, row.default or "none stated")
    if row.type.startswith("REAL("):
        return _spec("qe." + row.key, "element_map", KEY_SECTION, row.key, help, advanced=True)
    if row.choices:
        return _spec("qe." + row.key, "choice", KEY_SECTION, row.key, help, advanced=True, choices=row.choices)
    if row.type == "CHARACTER":                     # free text (title): one line, no control character
        return _spec("qe." + row.key, "str", KEY_SECTION, row.key, help, advanced=True, check_fn=_cf("check_text"))
    return _spec("qe." + row.key, _KEY_TYPES[row.type], KEY_SECTION, row.key, help, advanced=True)


def check_text(current, structure, ctx):
    """A free-text pw.x key (a CHARACTER O row without choices: ``title``) holds one line without control
    characters (REV-W17 finding 10: a line break would end the value and start a namelist of its own; the writer
    doubles an apostrophe)."""
    out = []
    for key in _TEXT_KEYS:
        v = current.get(key)
        if isinstance(v, str) and any(ord(ch) < 32 or ord(ch) == 127 for ch in v):
            out += _refuse(caps.TEXT_ONE_LINE.format(key=key), key)
    return out


#: the expert overrides (one per O row), in ``keys.py`` order; ``specs_for_kind`` lists them after ``SPECS``
KEY_SPECS: Tuple[OptionSpec, ...] = tuple(_key_spec(r) for r in GENERATED_KEYS if r.tag == "O")
_KEY_KINDS: Mapping[str, Tuple[str, ...]] = {"qe." + r.key: r.calc_kinds for r in GENERATED_KEYS if r.tag == "O"}
#: the free-text expert overrides ``check_text`` reads
_TEXT_KEYS: Tuple[str, ...] = tuple(s.key for s in KEY_SPECS if s.check_fn == _cf("check_text"))


# --- choice limits that depend on other values (REV-b 15; ``mace.codes.schema._offered_choices``) ------------------
#: the short caption of each kind of dispersion limit (the full reason is ``caps.dispersion_limits``')
_DISPERSION_SHORT = {caps.NONLOCAL: "the functional has its own dispersion", caps.LIMITED: "no D3 parameters"}


def dispersion_limits_for(values: Mapping[str, Any]) -> Dict[str, Tuple[str, str]]:
    """``{dispersion: (reason, short)}`` the resolved functional limits (QC2's table, TS/MBD and the nonlocal vdW
    family, ``caps.dispersion_limits``); "none" is never limited."""
    name = values.get("method.functional")
    out: Dict[str, Tuple[str, str]] = {}
    for (d, functional), reason in _limits().items():
        if functional == name:
            short = next((s for text, s in _DISPERSION_SHORT.items() if reason == text.format(name=name)),
                         "not with this functional")
            out[d] = (reason, short)
    return out


_LIMITS: Dict[Tuple[str, str], str] = {}


def _limits() -> Dict[Tuple[str, str], str]:
    if not _LIMITS:
        _LIMITS.update(caps.dispersion_limits())
    return _LIMITS


def assume_isolated_limits_for(values: Mapping[str, Any], ctx=None) -> Dict[str, Tuple[str, str]]:
    """The Isolated-system list's grayed treatments on the cell the writer would write (``_isolated_limits``: the
    structure and charge of the offer context ``mace.codes.schema._offered_choices`` passes); {} without a structure,
    and for a one-argument caller (``check_assume_isolated`` refuses a chosen value with the same texts)."""
    structure = None if ctx is None else ctx.structure
    return {} if structure is None else _isolated_limits(values, structure, ctx)


#: spec key -> the limits of its choices for the resolved values (read by ``mace.codes.schema._offered_choices``; a
#: two-argument limit also gets the offer context)
CHOICE_LIMITS: Mapping[str, Any] = {"method.dispersion": dispersion_limits_for,
                                    "qe.assume_isolated": assume_isolated_limits_for}


def dispersion_default_for(values: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
    """``("none", reason)`` under a nonlocal vdW functional (its kernel is the dispersion: every correction is
    grayed and the writer drops one, ``write._method_keys``), else None (``DISPERSION_DEFAULT`` stays)."""
    name = values.get("method.functional")
    if name in caps.NONLOCAL_VDW:
        return "none", caps.NONLOCAL.format(name=name)
    return None


#: spec key -> a function of the resolved values giving (default, note) in place of the spec's own default, or None
#: (read by ``mace.codes.schema._resolve_all``; a user's or a parent's value is kept)
DEFAULT_FOLLOWS: Mapping[str, Any] = {"method.dispersion": dispersion_default_for}
