"""The CRYSTAL accepts tables (CODES §3, the CRYSTAL row and its W7 note; P2-E).

``tables()`` gives the keyword arguments ``CrystalBackend.capabilities`` passes to
``CodeCapabilities`` next to what CRYSTAL is (electronic, batch, Gaussian basis, legacy schema) and
its Setup groups. Every table is read from today's tables and refusal functions, so ``offer()`` gives
the answers Setup, the TUI and the plan validator give:

- ``calc_kinds``: the workflow ``CALC_TYPES`` (13 kinds), then Setup's ``PHONOPY``, ``CHARGE`` and
  ``POTENTIAL`` (in ``SETUP_CALC_GROUPS``, not kinds: ``options()`` never lists them);
- ``calc_kind_sources["structure"]``: ``gui.setup.check_calc("cif2d12", kind)``;
- ``calc_kind_limits``: ``d12_calc_elastic.validate``'s dimensionality check and
  ``d3_scope.molecule_refusal`` (opt2d3's, re-exported by ``CRYSTALOptToD3``);
- ``models``/``functionals``: ``FUNCTIONAL_CATEGORIES`` (``dft``: every category but ``HF``; ``hf``:
  RHF, UHF, HF3C, HFSOL3C);
- ``dispersion_limits``: D3 only for ``D3_FUNCTIONALS``, as the TUI asks it (3c composites carry
  their own dispersion and are never listed);
- ``spin_mode_limits``: two-component SOC only for ``SOC_CALCS``, in Setup's words
  (``soc_schema()["not_for"]``), else the plan validator's (``spec.soc_refusal``).

Every reason is a ``core/refusal.py`` template filled by ``bounded_listing`` or the verbatim string
of the function that gives it today (R-1a); ``legacy_reasons`` holds the verbatim strings the R-1
lint would refuse. The version table is ``backend._versions()`` (the generated ``versions.json``).

Imports: the standard library, ``mace.core`` and ``mace.codes.base`` at module level (CODES L6);
every CRYSTAL source inside ``tables()``.
"""
from typing import Any, Dict, List, Tuple

from mace.codes.base import NOT_RUN, ModelSupport, bounded_listing, lint_reason
from mace.core.intent import SPIN_MODES

#: why CRYSTAL's model policy refuses a structure: the implied basis set lacks elements (capability
#: data, R-2: no core/refusal.py template fits), filled with ``bounded_listing``
MISSING_BASIS = "the {basis} basis set has no {listing} in CRYSTAL"

#: the dispersion names of CRYSTAL methods, as ``mace.methods`` names them: ``-D3`` variants, HF3C and HFSOL3C
#: (§5.3.1 p. 158 and §5.4.1 p. 162 defer to §5.1's default; CRYSTAL23 prints "DFT-D V3(BJ)") carry two-body D3
#: with BJ damping, "D3BJ" (CRYSTAL23 manual §5.1 p. 150: "no three-body term"); the five DFT 3c composites
#: (PBEH3C, HSE3C, B973C, PBESOL03C, HSESOL3C) also carry the three-body term, "D3BJ-3B" (pp. 160, 161, 163,
#: 164: "includes per default the three-body Axilrod-Teller-Muto term"; CRYSTAL23 prints E6(ABC)). CRY-KW1 adds
#: the forms mace convert and opt2d12 now write on a -D3 functional (d12_constants.DISPERSION_FORMS, QE's names):
#: D3(BJ) + three-body, D3(zero) with and without it, and D2, each a DFTD3 block (p. 152: VERSION 3, 2; ABC)
DISPERSION = ("D3BJ", "D3BJ-3B", "D3ZERO", "D3ZERO-3B", "D2")


def _kinds() -> List[str]:
    from mace.workflow.common.constants import CALC_TYPES, SETUP_CALC_GROUPS
    out = list(CALC_TYPES)
    out.extend(t[0] for g in SETUP_CALC_GROUPS for t in g[3] if t[0] not in out)
    return out


def _methods() -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(dft names, hf names) in category then list order."""
    from mace.codes.crystal.d12 import d12_constants
    cats = d12_constants.FUNCTIONAL_CATEGORIES
    dft = tuple(n for cat, info in cats.items() if cat != "HF" for n in info["functionals"])
    return dft, tuple(cats["HF"]["functionals"])


def tables() -> Dict[str, Any]:
    """The CRYSTAL accepts tables as ``CodeCapabilities`` keyword arguments (built on each call)."""
    import mace.gui.setup as setup
    from mace.codes.crystal import d3_scope as periodic
    from mace.codes.crystal.d12 import d12_calc_elastic
    from mace.codes.crystal.d12 import d12_constants
    from mace.methods import descriptor
    from mace.workflow import spec
    from mace.workflow.common.constants import CALC_TYPES, MODULE_STEP_TYPES

    kinds = _kinds()
    structure = {}
    for k in kinds:
        try:
            setup.check_calc("cif2d12", k)
            structure[k] = ("supported", "")
        except setup.SetupError as exc:
            structure[k] = ("unsupported", str(exc))

    kind_limits: Dict[Tuple[str, int], str] = {}
    for k in MODULE_STEP_TYPES:
        for d in range(4):
            try:
                d12_calc_elastic.validate(d12_calc_elastic.normalize({}, k), d)
            except d12_calc_elastic.ElasticSettingsError as exc:
                kind_limits[(k, d)] = str(exc)
    for k in periodic.PERIODIC_ONLY:
        kind_limits[(k, 0)] = periodic.molecule_refusal(k, 0)

    dft, hf = _methods()
    d3_names = list(d12_constants.D3_FUNCTIONALS)
    # D3BJ-3B: through a DFT 3c keyword or, since CRY-KW1, the DFTD3 ABC block MACE writes on a -D3 functional
    # (manual p. 152, "ABC - switches on the three-body dispersion term"); D3ZERO, D3ZERO-3B and D2 only on a -D3
    # functional (the DFTD3 VERSION 3 and 2 blocks), less a form CRYSTAL23 refused (d12_constants)
    three_b = [n for n in dft + hf if getattr(descriptor(n), "dispersion", None) == "D3BJ-3B"]
    dispersion_limits: Dict[Tuple[str, str], str] = {}
    for d in DISPERSION:
        for n in dft + hf:
            desc = descriptor(n)
            if (d, n) in d12_constants.DISPERSION_FORM_REFUSED:
                dispersion_limits[(d, n)] = d12_constants.DISPERSION_FORM_REFUSED[(d, n)]
                continue
            if d == "D3BJ-3B":
                if n in three_b or n in d3_names:
                    continue
                dispersion_limits[(d, n)] = bounded_listing(NOT_RUN, three_b + d3_names, code="CRYSTAL",
                                                            what="the %s dispersion with %s" % (d, n))
                continue
            if d != "D3BJ":
                if n in d3_names:
                    continue
                dispersion_limits[(d, n)] = bounded_listing(NOT_RUN, d3_names, code="CRYSTAL",
                                                            what="the %s dispersion with %s" % (d, n))
                continue
            if n in d3_names or (desc is not None and desc.composite == "3c"):
                continue
            dispersion_limits[(d, n)] = bounded_listing(NOT_RUN, d3_names, code="CRYSTAL",
                                                        what="the %s dispersion with %s" % (d, n))

    not_for = setup.soc_schema()["not_for"]
    spin_limits: Dict[Tuple[str, str], str] = {}
    for k in kinds:
        if k in setup.SOC_CALCS:
            continue
        if k in not_for:
            spin_limits[("2c", k)] = not_for[k]
        elif k in CALC_TYPES:
            spin_limits[("2c", k)] = spec.soc_refusal(k)
        else:                                   # PHONOPY: no SOC text exists for a finite-displacement step
            spin_limits[("2c", k)] = bounded_listing(NOT_RUN, setup.SOC_CALCS, code="CRYSTAL",
                                                     what="%s in the 2c spin mode" % k)

    reasons = ([text for _, text in structure.values()] + list(kind_limits.values())
               + list(dispersion_limits.values()) + list(spin_limits.values()))
    return dict(
        periodicities={d: ("supported", "") for d in (0, 1, 2, 3)},
        calc_kinds={k: ("supported", "") for k in kinds},
        calc_kind_sources={"structure": structure},
        calc_kind_limits=kind_limits,
        method_classes={"dft": ("supported", ""), "hf": ("supported", "")},
        models={"dft": ModelSupport(dft, "native"), "hf": ModelSupport(hf, "native")},
        functionals={n: (True, "") for n in dft + hf},
        dispersion=frozenset(DISPERSION),
        corrections=frozenset({"gCP", "SRB"}),
        dispersion_limits=dispersion_limits,
        spin_modes=frozenset(SPIN_MODES),
        spin_mode_limits=spin_limits,
        charged_cells=(True, ""),
        legacy_reasons=frozenset(s for s in reasons if s and lint_reason(s)),
    )
