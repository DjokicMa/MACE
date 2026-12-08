"""QE's manual defaults: one ``ManualDefault`` per setting pw.x resolves, in pw.x's units (QE.md Q0; PQ-A §1.6).

Values from ``PW/Doc/INPUT_PW.def`` at ``qe-7.4.1`` as QE_PARITY.md §1.1 and ``DEFAULTS_DEVIATIONS.md`` §5 list
them; the citation is ``"INPUT_PW <key>"``. ``manual_default(setting, kind)`` is per kind (CRT-D M1, CRT-E E5):

- ``KeyError`` for a setting QE does not resolve at all, for every ``opt.*`` setting outside OPT, and for the
  six generic fields QE never shows (``scf.max_cycles_floor``, ``scf.mixing_fraction``, ``scf.mixing_method``,
  ``scf.level_shift``, ``scf.initial_guess``, ``opt.disp_rms_tol``: their pw.x counterparts are ``qe.*`` specs or
  absent), so ``specs_for`` drops them (``codes/schema.py`` ``_split_generic``);
- ``NO_MANUAL_DEFAULT`` for a setting QE resolves only from MACE's row (``box.vacuum``, ``structure.periodicity``,
  ``opt.cell_dofree``, ``basis.pw_cutoff``, ``kmesh.density``, ``scf.tier``, ``opt.tier``) or that INPUT_PW leaves
  unset (``spin.lock``, ``method.functional``), so ``resolve_default`` reaches the row (``codes/schema.py``
  ``resolve_default``: a ``KeyError`` returns ``None`` before the row is read).

The presentation tables ``mace.codes.labels`` reads (UX-2 §1, CRT-UX B1; display only, never stored): ``PROGRAM``
(the program the manual rows name), ``DISPLAY_UNITS`` (QE's native units: Ry, Ry/bohr, bohr, Å⁻¹; a canonical value
is shown and typed in them), ``NOT_SET`` (the text after ``Not set: `` of a field with no default, each from INPUT_PW
7.5 or the writer line it names) and ``MANUAL_RULES`` (the text after ``pw.x: `` of a MACE value whose manual has no
plain value).

``CHOICE_ALIASES`` (G3) holds the spellings INPUT_PW accepts beside a choice's canonical values (taken on input,
never listed); ``DISPLAY_POLICIES`` (G4) names the function that resolves, for display only, a value the writer
picks when it is not set.

Stdlib and ``mace.core`` only (CODES L6); ``DisplayUnit`` is the shape ``mace.codes.labels`` reads.
"""
from collections import namedtuple
from types import MappingProxyType

from mace.core.options import NO_MANUAL_DEFAULT, ManualDefault
from mace.core.units import BOHR_TO_ANGSTROM, RY_TO_EV

ROW_ONLY = "MACE's choice, resolved by its mace_choice row"

_BOTH = MappingProxyType({
    "scf.energy_tol": ManualDefault(1e-6, "Ry", "conv_thr", "INPUT_PW conv_thr"),
    "scf.max_cycles": ManualDefault(100, None, "electron_maxstep", "INPUT_PW electron_maxstep"),
    "scf.tier": ManualDefault(NO_MANUAL_DEFAULT, None, "", "MACE's tier (INPUT_PW has none)"),
    "spin.polarized": ManualDefault(False, None, "nspin", "INPUT_PW nspin (1: not spin-polarized)"),
    "spin.initial_moment": ManualDefault(0.0, None, "starting_magnetization", "INPUT_PW starting_magnetization"),
    "spin.lock": ManualDefault(NO_MANUAL_DEFAULT, None, "tot_magnetization",
                               "INPUT_PW tot_magnetization (-10000, unspecified: the moment floats)"),
    "spin.float_smearing": ManualDefault(0.0, "Ry", "degauss", "INPUT_PW degauss"),
    "scf.smearing": ManualDefault(False, None, "occupations", "INPUT_PW occupations (fixed, read_namelists.f90:183)"),
    "scf.smearing_width": ManualDefault(0.0, "Ry", "degauss", "INPUT_PW degauss"),
    "method.functional": ManualDefault(NO_MANUAL_DEFAULT, None, "input_dft",
                                       "INPUT_PW input_dft (read from the pseudopotential file)"),
    "method.dispersion": ManualDefault("none", None, "vdw_corr", "INPUT_PW vdw_corr"),
    "basis.pw_cutoff": ManualDefault(NO_MANUAL_DEFAULT, "Ry", "ecutwfc", "INPUT_PW ecutwfc (required, no default)"),
    "kmesh.density": ManualDefault(NO_MANUAL_DEFAULT, None, "K_POINTS",
                                   "INPUT_PW K_POINTS (Gamma only when the card is absent)"),
    "box.vacuum": ManualDefault(NO_MANUAL_DEFAULT, "Å", "", ROW_ONLY),
    "structure.periodicity": ManualDefault(NO_MANUAL_DEFAULT, None, "", ROW_ONLY),
})

_OPT = MappingProxyType({
    "opt.tier": ManualDefault(NO_MANUAL_DEFAULT, None, "", "MACE's tier (INPUT_PW has none)"),
    "opt.grad_rms_tol": ManualDefault(1e-3, "Ry/bohr", "forc_conv_thr", "INPUT_PW forc_conv_thr"),
    "opt.energy_tol": ManualDefault(1e-4, "Ry", "etot_conv_thr", "INPUT_PW etot_conv_thr"),
    "opt.max_steps": ManualDefault(50, None, "nstep", "INPUT_PW nstep (50 for relax and vc-relax)"),
    "opt.cell_relax": ManualDefault(True, None, "calculation",
                                    "INPUT_PW has no default between relax and vc-relax; MACE's FULLOPTG analogue"),
    "opt.trust_radius_max": ManualDefault(0.8, "bohr", "trust_radius_max", "INPUT_PW trust_radius_max"),
    "opt.stress_tol": ManualDefault(0.5, "kbar", "press_conv_thr", "INPUT_PW press_conv_thr"),
    "opt.cell_dofree": ManualDefault(NO_MANUAL_DEFAULT, None, "cell_dofree", ROW_ONLY),
})

# the kinds QE resolves settings for (QE.md X15); any other kind resolves nothing
KINDS = ("SP", "OPT")


def manual_default(setting: str, calc_kind: str) -> ManualDefault:
    """QE's manual default of ``setting`` for ``calc_kind`` (a base kind), or ``KeyError(setting)``."""
    if calc_kind in KINDS and setting in _BOTH:
        return _BOTH[setting]
    if calc_kind == "OPT" and setting in _OPT:
        return _OPT[setting]
    raise KeyError(setting)


def settings(calc_kind: str):
    """The setting ids QE resolves for ``calc_kind``, in table order."""
    out = list(_BOTH) if calc_kind in KINDS else []
    return tuple(out + (list(_OPT) if calc_kind == "OPT" else []))


# --- the presentation tables (UX-2 §1; mace.codes.labels reads them) ------------------------------------------------
PROGRAM = "pw.x"
#: how a code shows one key (``mace.codes.labels.DisplayUnit``'s fields)
DisplayUnit = namedtuple("DisplayUnit", ("units", "to_display", "from_display"))
#: key -> {alias: canonical value} (QE.md E17; INPUT_PW 7.4.1's accepted spellings)
CHOICE_ALIASES = MappingProxyType({
    "qe.diagonalization": {"ParO": "paro", "rmm-paro": "rmm-davidson"},
    "qe.smearing": {"gauss": "gaussian", "m-p": "methfessel-paxton", "mp": "methfessel-paxton",
                    "cold": "marzari-vanderbilt", "m-v": "marzari-vanderbilt", "mv": "marzari-vanderbilt",
                    "f-d": "fermi-dirac", "fd": "fermi-dirac"},
    "qe.assume_isolated": {"m-p": "makov-payne", "mp": "makov-payne", "m-t": "martyna-tuckerman",
                           "mt": "martyna-tuckerman"},
})
#: key -> the display policy of an unset field (G4; ``mace.codes.schema._display_policy``)
DISPLAY_POLICIES = MappingProxyType({"qe.pseudo_family": "mace.codes.qe.prompts:shown_family",
                                     "qe.assume_isolated": "mace.codes.qe.prompts:shown_isolated",
                                     "qe.cell": "mace.codes.qe.prompts:shown_cell"})
#: an unset toggle -> the value pw.x uses when MACE writes nothing (INPUT_PW 7.5, QE_PARITY.md §1.1; U6): the CLI's
#: ``[Y/n]``/``[y/N]`` follows it, as the form's ``Not set: pw.x uses Yes/No`` line does (Enter records nothing)
UNSET_TOGGLES = MappingProxyType({"qe.noinv": False, "qe.use_all_frac": False, "qe.scf_must_converge": True,
                                  "qe.x_gamma_extrapolation": True})


def _ry(v: float) -> float:
    return v / RY_TO_EV


def _ev(v: float) -> float:
    return v * RY_TO_EV


_ENERGY = DisplayUnit("Ry", _ry, _ev)
_SAME = (lambda v: v, lambda v: v)
#: key -> the unit every surface shows it in (the canonical unit stays the spec's: eV, eV/Å, Å)
DISPLAY_UNITS = MappingProxyType({
    "scf.energy_tol": _ENERGY, "opt.energy_tol": _ENERGY, "scf.smearing_width": _ENERGY,
    "qe.float_smearing": _ENERGY,
    "opt.grad_rms_tol": DisplayUnit("Ry/bohr", lambda v: v / RY_TO_EV * BOHR_TO_ANGSTROM,
                                    lambda v: v * RY_TO_EV / BOHR_TO_ANGSTROM),
    "opt.trust_radius_max": DisplayUnit("bohr", lambda v: v / BOHR_TO_ANGSTROM, lambda v: v * BOHR_TO_ANGSTROM),
    "kmesh.spacing": DisplayUnit("Å⁻¹", *_SAME),
})
#: key -> the text after ``Not set: `` (INPUT_PW 7.5, https://www.quantum-espresso.org/Doc/INPUT_PW.html#<key>, or
#: the writer line named)
NOT_SET = MappingProxyType({
    "qe.symprec": "MACE uses 1e-5 Å",                         # write.py:60 SYMPREC = 1e-5 when unset
    "qe.ecutrho": "4 × wavefunction cutoff",                  # INPUT_PW ecutrho: 4 * ecutwfc
    "spin.lock": "the moment floats",                         # INPUT_PW tot_magnetization: -10000 (unspecified)
    "qe.nbnd": "pw.x chooses",                                # INPUT_PW nbnd: from the valence bands
    "qe.screening_parameter": "pw.x uses 0.106 bohr⁻¹",      # INPUT_PW screening_parameter: 0.106
    "qe.exx_fraction": "pw.x uses the functional's own",      # INPUT_PW exx_fraction: depends on the functional
    "qe.exxdiv_treatment": "pw.x uses Gygi-Baldereschi",      # INPUT_PW exxdiv_treatment: 'gygi-baldereschi'
    "qe.x_gamma_extrapolation": "pw.x uses Yes",              # INPUT_PW x_gamma_extrapolation: .true. (QE.md D39)
    "qe.noinv": "pw.x uses No",                               # INPUT_PW noinv: .FALSE. (QE_PARITY.md §1.1)
    "qe.use_all_frac": "pw.x uses No",                        # INPUT_PW use_all_frac: .FALSE. (QE_PARITY.md §1.1)
    "qe.scf_must_converge": "pw.x uses Yes",                  # INPUT_PW scf_must_converge: .TRUE. (QE_PARITY §1.1)
    "qe.smearing": "MACE writes Fermi-Dirac",                 # write.py:1016 val("qe.smearing", "fermi-dirac")
    "qe.nqx": "pw.x uses the k-point mesh",                   # INPUT_PW nqx1-3: the size of the k-point mesh
    "qe.ecutvcut": "pw.x uses 0 Ry",                          # INPUT_PW ecutvcut: 0.0 Ry
    "qe.ecutfock": "pw.x uses the charge-density cutoff",     # INPUT_PW ecutfock: ecutrho
    "qe.smearing_temperature": "from the smearing width",     # write.py: degauss from scf.smearing_width
    "qe.mixing_beta": "pw.x uses 0.7",                        # INPUT_PW mixing_beta: 0.7D0
    "qe.mixing_ndim": "pw.x uses 8",                          # INPUT_PW mixing_ndim: 8
    "qe.disk_io": "MACE writes Low",                          # write.py:961 val("qe.disk_io", "low")
    "qe.press": "0 kbar",                                     # INPUT_PW press: 0.D0
    "qe.tot_charge": "pw.x uses 0 (neutral)",                 # INPUT_PW tot_charge: 0.0
    "qe.assume_isolated": "pw.x uses None",                   # INPUT_PW assume_isolated: 'none'
    "qe.exx_maxstep": "pw.x uses 100",                        # INPUT_PW exx_maxstep: 100
    "qe.max_seconds": "pw.x uses 1e7 s",                      # INPUT_PW max_seconds: 1.D+7 (no limit)
    "qe.nr": "pw.x chooses",                                  # INPUT_PW nr1, nr2, nr3: from ecutrho
    "qe.nrs": "pw.x chooses",                                 # INPUT_PW nr1s, nr2s, nr3s: from ecutwfc
    "qe.ecutwfc": "pw.x needs a value",                       # INPUT_PW ecutwfc: REQUIRED
    "kmesh.spacing": "the automatic mesh",                    # write.py: kmesh.grid's scf_density policy
    "qe.symmetry": "MACE uses symmetry",                      # write.py:975 nosym only for Off; INPUT_PW nosym: .FALSE.
    "qe.cell": "MACE writes the 2D, 1D or 0D box it builds",  # write.py: _cell_low_dim (a 3D cell: shown_cell)
    "qe.starting_magnetization": "from the file's moments, else Starting magnetization",  # write.py:1155-1165
    "qe.fixed_atoms": "every atom moves",                     # write.py:1045 no if_pos 0 0 0 when unset
    "qe.mixing_mode": "pw.x uses Plain",                      # INPUT_PW mixing_mode: 'plain'
    "qe.diagonalization": "pw.x uses Davidson",               # INPUT_PW diagonalization: 'david'
    "qe.startingwfc": "pw.x uses Atomic + random",            # INPUT_PW startingwfc: 'atomic+random'
    "qe.startingpot": "pw.x uses Atomic",                     # INPUT_PW startingpot: 'atomic' (scf, *relax)
    "qe.ion_dynamics": "pw.x uses BFGS",                      # INPUT_PW ion_dynamics: 'bfgs' (relax, vc-relax)
    "qe.cell_dynamics": "pw.x uses BFGS",                     # INPUT_PW cell_dynamics: 'bfgs' (vc-relax)
    "qe.bfgs_ndim": "pw.x uses 1",                            # INPUT_PW bfgs_ndim: 1
    "qe.upscale": "pw.x uses 100",                            # INPUT_PW upscale: 100.D0
    "qe.trust_radius_min": "pw.x uses 0.001 bohr",            # INPUT_PW trust_radius_min: 1.D-3
    "qe.trust_radius_ini": "pw.x uses 0.5 bohr",              # INPUT_PW trust_radius_ini: 0.5D0
    "qe.pot_extrapolation": "pw.x uses Atomic",               # INPUT_PW pot_extrapolation: 'atomic'
    "qe.wfc_extrapolation": "pw.x uses None",                 # INPUT_PW wfc_extrapolation: 'none'
    "qe.cell_factor": "pw.x uses 2",                          # INPUT_PW cell_factor: 2.0 for variable-cell runs
    "qe.wmass": "pw.x derives it from the total mass",        # INPUT_PW wmass: 0.75*Tot_Mass/pi**2 (P-R)
    "qe.pseudo_family": "none available (the run is refused)",  # pseudo.py derive: R10 when nothing is available
})
#: key -> the text after ``pw.x: `` in a MACE default line whose manual has no plain value
MANUAL_RULES = MappingProxyType({
    "method.functional": "from the pseudopotentials",         # INPUT_PW input_dft: read from the pseudopotential file
    "opt.cell_relax": "no default",                           # INPUT_PW calculation: relax or vc-relax, no default
})
