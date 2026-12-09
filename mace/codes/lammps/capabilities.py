"""The LAMMPS capability record and every LAMMPS refusal and note string (LAMMPS.md LK36, LK38; PL-A).

``record(model_kind)`` builds the ``CodeCapabilities`` ``LammpsBackend.capabilities`` returns, from literals
only. The strings are data (CODES R-2): one text per refusal, each passing ``lint_reason`` once its
``{placeholders}`` are filled (``strings()`` fills them for the R-1 test), and every LAMMPS module takes its text
from here.

What 1.1.7 runs (LC11, Marcus third round C7: "UFF for now xtb, MLIP, and other FF will be in 1.2.0"): UFF and
UFF4MOF, SP, OPT and NVT MD on 0D-3D structures. MLIPs are refused with the 1.2.0 promise, xtb and the NVE, NPT
and NPH ensembles with the 1.2.0 full release (``FULL_TEXT``; Marcus, round 342 question 1), xtb with 1.2.1 (``NOT_YET``;
rounds 330-332); the muVT and osmotic ensembles and
every other calc kind and method class are
absent, so ``offer()`` gives ``NOT_RUN`` with the listing (LK36's bullet; no release is promised).

Imports: the standard library, ``mace.core`` and ``mace.codes.base`` only (LAMMPS.md L14 imports fix).
"""
import re
from collections import namedtuple
from typing import Dict, Optional

from mace.codes.base import NEEDS_BUILD, NO_SETTING, NOT_YET, CodeCapabilities, FeatureSupport, ModelSupport, \
    VersionTable

CODE = "LAMMPS"
RELEASE = "1.2.1"                            # the release xtb arrives in (rounds 330-332)
FULL_RELEASE = "1.2.0"                       # the full release the NVE, NPT and NPH ensembles arrive in (round 342 (1))
FULL_TEXT = "{what} in {code} arrives in the MACE {release} full release"
_SUPPORTED = ("supported", "")
#: Settings › Calculation defaults: the folder key and the variable of LAMMPS's force-field default for an input without a
#: parent (``mace.utils.folder_settings.code_setup_default`` reads it through the registry)
SETTINGS_METHOD = ("setup.lammps_force_field", "MACE_SETUP_LAMMPS_FORCE_FIELD")

# --- refusal and note strings (LAMMPS.md LK38, verbatim; the CON-FIX-1 notes applied) ---------------------------
#: MLIPs arrive in the full release of the version this preview is named after (the release rulings' own words,
#: kept as a literal: ``NOT_YET`` names a release number only); xtb in 1.2.1 (rounds 330-332)
RL1 = "MLIP support in LAMMPS arrives in the MACE 1.2.0 full release"
#: the RL1 note (CON-FIX-1, third-round C7): the semiempirical class (xtb) gets the same promise
RL1_XTB = NOT_YET.format(what="xtb", code=CODE, release=RELEASE)
RL2 = "MACE runs UFF in LAMMPS without charges: EQeq charges run only through mace calc"
RL3 = "GFN-FF runs through xtb (mace calc), not through LAMMPS"
RL4 = "MACE runs LAMMPS on neutral cells only: UFF carries no charges here"
RL5 = FULL_TEXT.format(what="NVE", code=CODE, release=FULL_RELEASE)
RL6 = FULL_TEXT.format(what="NPT", code=CODE, release=FULL_RELEASE)
RL7 = FULL_TEXT.format(what="NPH", code=CODE, release=FULL_RELEASE)
#: one per untyped atom (``ModelPolicy.refusals``, ``assign_types``); ``n`` 1-based, ``label`` the force field
RT1 = "{label} has no parameters for atom {n} ({El}): LAMMPS cannot type it"
RS1 = "the supercell {n1} {n2} {n3} is too small for UFF's bonded terms in LAMMPS: use at least {m1} {m2} {m3}"
RS2 = "the supercell must be 1 along the non-periodic axes of a {d}D structure"
RS3 = "the vdW switching width ({w} Å) must be smaller than the vdW cutoff ({rc} Å)"
#: PLX-1's text for a true box relaxation on a known 0D or 1D structure (C5 stays visible while the
#: dimensionality is unknown, so the check, not the gate, refuses it)
RS4 = "LAMMPS relaxes the box only for 2D and 3D structures"
RS5 = "a box-relaxation pressure target in LAMMPS applies to 3D structures only"
RS6 = "the LAMMPS seed must be at most 899000000 so every rank's Langevin seed stays valid"
#: LC2: the box margin's exclusive minimum (LMP-BOX: a margin of 0 loses atoms, "Did not assign all atoms correctly")
RS7 = "the LAMMPS box margin must be larger than 0 Å"
#: LC2's soft warning above 100 Å (a note, never a refusal; PL-B shows it)
W_MARGIN = "a box margin above 100 Å changes only the MPI layout and the reported pressure"
MARGIN_WARN_ABOVE = 100.0
VELOCITY_DISTRIBUTIONS = ("maxwell-boltzmann", "uniform")
MINIMIZERS = ("cg", "sd")
RF1 = "this LAMMPS input was not written by MACE (no {name}.mace.json): write it with mace convert --code lammps"
RF2 = "the material name {m} cannot be written into a LAMMPS run name: rename the CIF"
#: the writer's refusal without a structure (PL-B: LAMMPS types, replicates and boxes the structure)
RS8 = "LAMMPS needs a structure to write an input"
#: the note on the box margin of a 3D structure, which has no non-periodic face (LAMMPS.md PLX-1, LK11)
NOTE_MARGIN_3D = "not used for 3D structures"
#: LK37's question when a same-code parent's supercell was user-set (B6 "a", LC9): a question, not a refusal
ASK_SUPERCELL = ("The parent used a supercell you set ({n1} {n2} {n3}); the child's structure is {M} copies "
                 "already. Use the rule for the child's structure, or keep your supercell?")

# --- versions (LC10: the reference build as detection prints it, PV-A; no floor; the generated versions.json) -----
REFERENCE = "2Aug2023_update2"
#: UFF and UFF4MOF write harmonic bonds and cosine/periodic angles (MOLECULE) and fourier impropers (EXTRA-MOLECULE;
#: LAMMPS.md X9 withdrawn: the source tree has improper_fourier.cpp in EXTRA-MOLECULE)
UFF_PACKAGES = frozenset({"pkg:MOLECULE", "pkg:EXTRA-MOLECULE"})


def rt1(label: str, n: int, element: str) -> str:
    return RT1.format(label=label, n=n, El=element)


def rs1(n, m) -> str:
    return RS1.format(n1=n[0], n2=n[1], n3=n[2], m1=m[0], m2=m[1], m3=m[2])


def rs2(d: int) -> str:
    return RS2.format(d=d)


def rs3(w: float, rc: float) -> str:
    return RS3.format(w="%g" % w, rc="%g" % rc)


def rn1(value: str) -> str:
    """RN1 (the writer's ``NO_SETTING`` for a velocity distribution LAMMPS does not write)."""
    return NO_SETTING.format(code=CODE, value=value, what="velocity distribution",
                             listing=", ".join(VELOCITY_DISTRIBUTIONS))


def rn2(value: str) -> str:
    """RN2 (the writer's ``NO_SETTING`` for a minimizer outside ``MINIMIZERS``)."""
    return NO_SETTING.format(code=CODE, value=value, what="minimizer", listing=", ".join(MINIMIZERS))


def ask_supercell(n) -> str:
    return ASK_SUPERCELL.format(n1=n[0], n2=n[1], n3=n[2], M=n[0] * n[1] * n[2])


def rf1(name: str) -> str:
    return RF1.format(name=name)


def rf2(m: str) -> str:
    return RF2.format(m=m)


def needs_build(what: str, feature: str) -> str:
    """The ``NEEDS_BUILD`` text: "UFF4MOF needs a LAMMPS build with pkg:EXTRA-MOLECULE"."""
    return NEEDS_BUILD.format(what=what, code=CODE, feature=feature)


def versions() -> VersionTable:
    """LAMMPS's version table: ``mace/codes/lammps/versions.json`` (``versions.load_table``, generated by
    ``tests/tools/gen_version_tables.py``); the built-in rows (``builtin_versions``) when it cannot be read."""
    from mace.codes.versions import load_table
    return load_table("lammps", fallback=builtin_versions)


def builtin_versions() -> VersionTable:
    """The rows LAMMPS's table had before it was generated (pending: they give no verdict)."""
    features = {"method:%s" % n: FeatureSupport(requires=UFF_PACKAGES, status="untested",
                                                note="%s runs on LAMMPS's MOLECULE and EXTRA-MOLECULE styles" % n)
                for n in ("UFF4MOF", "UFF")}
    features["keyword:thermo_colname"] = FeatureSupport(
        min_version="4May2022", status="untested",
        note="MACE names its thermo columns with thermo_modify colname, which needs LAMMPS 4May2022")
    return VersionTable(reference=REFERENCE, floor=None, features=features, pending=True)


# --- the build a site runs (``lmp -h``, PV-A; contracts/CODES.md §15 build features) ------------------------------
#: what ``lmp -h`` says: the version as ``detect_version`` normalizes it, the build ("kokkos", "kokkos-cuda" or None)
#: and the build features ("pkg:<NAME>", "<kind>:<style>", "cuda")
HelpInfo = namedtuple("HelpInfo", "version build features")
#: line 2 of HPCC's ``lmp -h`` (line 1 is empty): "Large-scale Atomic/Molecular Massively Parallel Simulator -
#: 2 Aug 2023 - Update 2" (tests/data/code_versions/lmp_h_2Aug2023_update2.txt), not the log banner LK27 reads
_HELP_VERSION = re.compile(r"^Large-scale Atomic/Molecular Massively Parallel Simulator - (\d{1,2}) ([A-Z][a-z]{2}) "
                           r"(\d{4})(?: - Update (\d+))?", re.M)
#: "KOKKOS package API: OpenMP" (line 39); a CUDA build prints CUDA there (or "GPU package API: CUDA")
_HELP_API = re.compile(r"^(KOKKOS|GPU) package API: (\S+)", re.M)
#: "* Pair styles:" and, without the colon, "* Fix styles" and "* Command styles"
_HELP_SECTION = re.compile(r"^\* (\w+) styles:?$")


def parse_help(text: str) -> HelpInfo:
    """``lmp -h`` read as data: the version, the build and the features ``OfferContext.site_features`` holds:
    "pkg:<NAME>" for each name under "Installed packages:" (up to the "List of individual style options" line),
    "<kind>:<style>" for each name under a "* <Kind> styles" header (kind lower case; accelerator variants such
    as ``lj/charmm/coul/charmm/kk`` are their own names; a kind a newer LAMMPS adds is kept as printed), and
    "cuda" for a CUDA package API."""
    if not isinstance(text, str):
        return HelpInfo(None, None, frozenset())
    m = _HELP_VERSION.search(text)
    version = None if m is None else ("%d%s%s" % (int(m.group(1)), m.group(2), m.group(3))
                                      + ("_update%s" % m.group(4) if m.group(4) else ""))
    features, build = set(), None
    for package, api in _HELP_API.findall(text):
        cuda = api.upper() == "CUDA"
        if cuda:
            features.add("cuda")
        if package == "KOKKOS":
            build = "kokkos-cuda" if cuda else "kokkos"
    kind = None
    for line in text.splitlines():
        s = line.strip()
        header = _HELP_SECTION.match(s)
        if s == "Installed packages:":
            kind = "pkg"
        elif s.startswith("List of individual style options"):
            kind = None
        elif header:
            kind = header.group(1).lower()
        elif kind and s:
            features.update("%s:%s" % (kind, name) for name in s.split())
    return HelpInfo(version, build, frozenset(features))


def build_of(module: Optional[str], help_text: Optional[str] = None) -> Optional[str]:
    """The LAMMPS build (LAMMPS.md LK33 ``code_build``): from ``lmp -h`` when given, else from the module name
    (``-kokkos-CUDA`` -> "kokkos-cuda", ``-kokkos`` -> "kokkos"; ``runtime.MODULES``, ``GPU_MODULES``), else None."""
    if help_text is not None:
        build = parse_help(help_text).build
        if build:
            return build
    name = module.lower() if isinstance(module, str) else ""
    if "-kokkos-cuda" in name:
        return "kokkos-cuda"
    return "kokkos" if "-kokkos" in name else None


#: the keys of the extractor's own table (mace.utils.property_keys.KEYS) that LAMMPS's reader stores too: the property
#: listing (``mace analyze --list-properties``, the GUI's property list) names LAMMPS beside CRYSTAL23 for them
SHARED_PROPERTY_KEYS = frozenset({
    "atoms_in_unit_cell", "density", "extraction_provenance", "initial_atoms_count", "kinetic_energy_ev",
    "optimization_converged", "optimization_cycles", "wall_time_s"})


#: the cell a run's ``primitive_*`` keys hold: the cell as run (the box LAMMPS ran, its replicas included), not a reduced primitive cell;
#: the Results and Key results label those rows so (``mace.properties.display.cell_as_run``)
STORED_CELL = "as run"

# --- the record -------------------------------------------------------------------------------------------------

def record(model_kind: str) -> CodeCapabilities:
    """LAMMPS's ``CodeCapabilities`` (LK36 with the RL1 note: the semiempirical class carries RL1's xtb text)."""
    return CodeCapabilities(
        domain=frozenset({"classical"}), facets=frozenset({"dynamics", "forcefield"}), drive="batch",
        model_kind=model_kind, schema="optionspec", trajectory_source="dump",
        periodicities={3: _SUPPORTED, 2: _SUPPORTED, 1: _SUPPORTED, 0: _SUPPORTED},
        calc_kinds={"SP": _SUPPORTED, "OPT": _SUPPORTED, "MD": _SUPPORTED},
        calc_kind_limits={}, calc_kind_sources={},
        method_classes={"forcefield": _SUPPORTED, "mlip": ("unsupported", RL1),
                        "semiempirical": ("unsupported", RL1_XTB)},
        models={"forcefield": ModelSupport(names=("UFF4MOF", "UFF"), mechanism="native",
                                           refused={"EQeq": RL2, "GFN-FF": RL3})},
        functionals={}, dispersion=frozenset(), corrections=frozenset(), dispersion_limits={},
        spin_modes=frozenset(), spin_mode_limits={},
        ensembles={"nvt": _SUPPORTED, "nve": ("unsupported", RL5), "npt": ("unsupported", RL6),
                   "nph": ("unsupported", RL7)},
        thermostats={"langevin": _SUPPORTED, "nose-hoover": _SUPPORTED},
        barostats={}, cell_dofs=frozenset(),
        charged_cells=(False, RL4),
        property_kinds=frozenset({"energy", "forces", "structure", "trajectory", "thermo_series"}),
        restart_kinds=frozenset({"geometry"}),
        input_suffixes={"SP": ".lmp", "OPT": ".lmp", "MD": ".lmp"}, setup_groups=(),
        versions=versions(), legacy_reasons=frozenset(),
    )


def strings() -> Dict[str, str]:
    """Every LAMMPS string of this module by id, ``{placeholders}`` filled with sample values (for the R-1 lint)."""
    out = {k: v for k, v in globals().items()
           if (k[:2] in ("RL", "RS", "RF", "RT") or k.startswith("W_")) and isinstance(v, str) and "{" not in v}
    out.update({
        "RT1": rt1("UFF4MOF", 12, "Rf"), "RS1": rs1((2, 2, 2), (5, 5, 5)), "RS2": rs2(2), "RS3": rs3(12.5, 12.5),
        "RN1": rn1("boltzmann"), "RN2": rn2("fire"), "RF1": rf1("SOD_md_lmp_nvt298p15K_UFF4MOF"),
        "RF2": rf2("S O D"), "NEEDS_BUILD": needs_build("UFF4MOF", "pkg:EXTRA-MOLECULE"),
    })
    for fid, f in versions().features.items():
        out["versions:" + fid] = f.note
    return out
