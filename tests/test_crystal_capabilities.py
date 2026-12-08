"""The CRYSTAL capability record and model policy (CODES §3 CRYSTAL row and its W7 note, §5 M6; P2-E).

Every expected value is computed here from the function that gives it today (``gui.setup``,
``workflow.spec``, ``d12_calc_elastic``, ``CRYSTALOptToD3``, ``d12_constants``), never retyped. The
``D3BJ`` agreement test ties the record to ``mace.methods`` over all 63 CRYSTAL names and their
``-D3`` variants, with ``wB97X`` the one pinned exception (the planner and ``mace.methods`` accept
``wB97X-D3``, the TUI and the record do not; backlog).
"""
import ast
import dataclasses

import pytest

from helpers import REPO_ROOT
import mace.codes as codes
from mace.codes import base
from mace.codes.base import (NOT_RUN, CodeBackend, Offer, OfferContext, Refusal, bounded_listing, lint_reason, offer,
                             reason_strings, validate_capabilities)
from mace.core.intent import SPIN_MODES, Intent


@pytest.fixture(scope="module")
def crystal():
    return codes.get("crystal")


@pytest.fixture(scope="module")
def caps(crystal):
    return crystal.capabilities


@pytest.fixture(scope="module")
def src():
    """Today's CRYSTAL sources, imported the way the record imports them."""
    import mace.gui.setup as setup
    from mace.codes.crystal.d3 import CRYSTALOptToD3
    from mace.codes.crystal.d12 import d12_calc_elastic
    from mace.codes.crystal.d12 import d12_constants
    from mace.methods import descriptor
    from mace.workflow import spec
    from mace.workflow.common import constants
    return dict(setup=setup, d3=CRYSTALOptToD3, elastic=d12_calc_elastic, C=d12_constants, descriptor=descriptor,
                spec=spec, constants=constants)


def _names(src):
    return [n for info in src["C"].FUNCTIONAL_CATEGORIES.values() for n in info["functionals"]]


def _kinds(src):
    k = list(src["constants"].CALC_TYPES)
    return k + [t[0] for g in src["constants"].SETUP_CALC_GROUPS for t in g[3] if t[0] not in k]


def _soc_text(src, k):
    not_for = src["setup"].soc_schema()["not_for"]
    if k in not_for:
        return not_for[k]
    if k in src["constants"].CALC_TYPES:
        return src["spec"].soc_refusal(k)
    return bounded_listing(NOT_RUN, src["setup"].SOC_CALCS, code="CRYSTAL", what="%s in the 2c spin mode" % k)


def _three_c(src, n):
    d = src["descriptor"](n)
    return d is not None and d.composite == "3c"


# --- 1. the record ---------------------------------------------------------------------------------

def test_record_validates_and_says_what_crystal_is(crystal, caps, src):
    validate_capabilities(caps, crystal)
    assert caps is crystal.capabilities
    assert caps.domain == caps.facets == frozenset({"electronic"})
    assert (caps.drive, caps.schema, caps.model_kind) == ("batch", "legacy", "gaussian-basis")
    assert caps.setup_groups == src["constants"].SETUP_CALC_GROUPS
    # PV-A: the reference build the reference outputs print, no floor (B12 "a"); the generated table (live)
    assert (caps.versions.reference, caps.versions.floor, caps.versions.pending) == ("23 v1.0.1", None, False)
    for name in ("ensembles", "thermostats", "barostats", "input_suffixes"):
        assert dict(getattr(caps, name)) == {}
    for name in ("cell_dofs", "property_kinds", "restart_kinds"):
        assert getattr(caps, name) == frozenset()
    assert caps.charged_cells == (True, "")
    assert dict(caps.periodicities) == {d: ("supported", "") for d in range(4)}
    assert caps.spin_modes == frozenset(SPIN_MODES) == frozenset({"closed", "collinear", "2c"})


def test_calc_kinds_and_the_structure_source(caps, src):
    setup = src["setup"]
    kinds = _kinds(src)
    assert list(caps.calc_kinds) == kinds and len(kinds) == 19          # XFAC, SPOLBP (CRY-PROP-b): 18th, 19th
    assert kinds[16:] == ["PHONOPY", "CHARGE", "POTENTIAL"]
    assert all(e == ("supported", "") for e in caps.calc_kinds.values())
    assert set(caps.calc_kind_sources) == {"structure"}
    table = caps.calc_kind_sources["structure"]
    assert list(table) == kinds
    for k in kinds:
        if k in setup.CALC_TYPES["cif2d12"]:
            assert table[k] == ("supported", "")
        else:
            with pytest.raises(setup.SetupError) as info:
                setup.check_calc("cif2d12", k)
            assert table[k] == ("unsupported", str(info.value))
    assert table["BAND"][1] == "cif2d12 makes OPT, SP, FREQ decks, not BAND"


def test_kind_x_dimension_limits(caps, src):
    el, d3 = src["elastic"], src["d3"]
    expected = {}
    for k in src["constants"].MODULE_STEP_TYPES:
        for d in range(4):
            try:
                el.validate(el.normalize({}, k), d)
            except el.ElasticSettingsError as exc:
                expected[(k, d)] = str(exc)
    for k in d3.PERIODIC_ONLY:
        expected[(k, 0)] = d3.molecule_refusal(k, 0)
    assert dict(caps.calc_kind_limits) == expected
    assert set(expected) == {("ELASTIC", 0), ("EOS", 0), ("EOS", 1), ("EOS", 2), ("QHA", 0),
                             ("BAND", 0), ("DOSS", 0), ("TRANSPORT", 0), ("COOP", 0), ("XFAC", 0)}


def test_methods_and_functionals(caps, src):
    names = _names(src)
    assert len(names) == 63
    assert dict(caps.method_classes) == {"dft": ("supported", ""), "hf": ("supported", "")}
    assert set(caps.models) == {"dft", "hf"}
    assert list(caps.models["dft"].names) + list(caps.models["hf"].names) == names
    assert list(caps.models["hf"].names) == src["setup"].hf_methods() == ["RHF", "UHF", "HF3C", "HFSOL3C"]
    assert all(ms.mechanism == "native" and dict(ms.refused) == {} for ms in caps.models.values())
    assert dict(caps.functionals) == {n: (True, "") for n in names}


def test_dispersion_names_agree_with_mace_methods(caps, src):
    names = _names(src)
    carried = {src["descriptor"](n).dispersion for n in names if _three_c(src, n)}
    # wB97X-D3 is CRYSTAL's own functional (D3ZERO), not a "-D3" variant of wB97X, and not in the record
    variants = {d.dispersion for d in (src["descriptor"](n + "-D3") for n in names) if d is not None and d.name in names}
    assert frozenset({"D3BJ", "D3BJ-3B"}) == frozenset(carried | variants)
    # CRY-KW1 (pin CRY-KW1-dispersion-record): the forms MACE writes on a -D3 functional, in QE's names
    assert caps.dispersion == frozenset(src["C"].DISPERSION_FORMS) == frozenset(
        {"D3BJ", "D3BJ-3B", "D3ZERO", "D3ZERO-3B", "D2"})
    corrections = {c for n in names if _three_c(src, n) for c in src["descriptor"](n).corrections}
    assert caps.corrections == frozenset({"gCP", "SRB"}) == frozenset(corrections)


def test_dispersion_limits_follow_the_tui(caps, src):
    d3_names = list(src["C"].D3_FUNCTIONALS)
    three_b = [n for n in _names(src) if _three_c(src, n) and src["descriptor"](n).dispersion == "D3BJ-3B"]
    assert sorted(three_b) == ["B973C", "HSE3C", "HSESOL3C", "PBEH3C", "PBESOL03C"]
    expected = {}
    for n in _names(src):
        if n not in d3_names and not _three_c(src, n):
            expected[("D3BJ", n)] = bounded_listing(NOT_RUN, d3_names, code="CRYSTAL",
                                                    what="the D3BJ dispersion with %s" % n)
    for n in _names(src):                       # the three-body term: a DFT 3c keyword or a -D3 functional's ABC block
        if n not in three_b and n not in d3_names:
            expected[("D3BJ-3B", n)] = bounded_listing(NOT_RUN, three_b + d3_names, code="CRYSTAL",
                                                       what="the D3BJ-3B dispersion with %s" % n)
    for d in ("D3ZERO", "D3ZERO-3B", "D2"):     # CRY-KW1: a DFTD3 VERSION 3 / 2 block on a -D3 functional only
        for n in _names(src):
            if n not in d3_names:
                expected[(d, n)] = bounded_listing(NOT_RUN, d3_names, code="CRYSTAL",
                                                   what="the %s dispersion with %s" % (d, n))
    for key, text in src["C"].DISPERSION_FORM_REFUSED.items():
        expected[key] = text
    assert dict(caps.dispersion_limits) == expected
    assert len(expected) == (63 - 10 - 7) + (63 - 5 - 10) + 3 * (63 - 10) + len(src["C"].DISPERSION_FORM_REFUSED)
    assert not any(_three_c(src, n) for d, n in caps.dispersion_limits if d == "D3BJ")


def test_spin_mode_limits(caps, src):
    setup = src["setup"]
    expected = {("2c", k): _soc_text(src, k) for k in _kinds(src) if k not in setup.SOC_CALCS}
    assert dict(caps.spin_mode_limits) == expected
    assert setup.SOC_CALCS == ("SP",) and ("2c", "SP") not in caps.spin_mode_limits
    assert caps.spin_mode_limits[("2c", "PHONOPY")].startswith("CRYSTAL does not run PHONOPY in the 2c spin mode")
    not_for = setup.soc_schema()["not_for"]
    by_source = {k: ("setup" if k in not_for else "spec" if k in src["constants"].CALC_TYPES else "NOT_RUN")
                 for (_, k) in expected}
    assert sorted(k for k, s in by_source.items() if s == "spec") == ["CPHF", "ELASTIC", "EOS", "QHA", "TAU"]
    assert [k for k, s in by_source.items() if s == "NOT_RUN"] == ["PHONOPY"]


def test_legacy_reasons_are_exactly_the_strings_the_lint_refuses(caps):
    texts = {text for _, text in reason_strings(caps)}
    assert caps.legacy_reasons == frozenset(s for s in texts if lint_reason(s))
    assert caps.legacy_reasons <= texts


# --- 2. D3BJ agreement with mace.methods (CARRY 1) ----------------------------------------------------

def test_every_base_name_is_offered(src):
    for n in _names(src):
        d = src["descriptor"](n)
        got = offer("crystal", "SP", None, Intent(method=d))
        assert isinstance(got, Offer) and got.method == n, (n, got)


def test_d3_variants_agree_except_wb97x(src):
    refused, offered = set(), set()
    for n in _names(src):
        d = src["descriptor"](n + "-D3")
        if d is None:
            continue
        got = offer("crystal", "SP", None, Intent(method=d))
        (refused if isinstance(got, Refusal) else offered).add(n)
    assert refused == {"wB97X"}
    assert offered == set(src["C"].D3_FUNCTIONALS)
    for n in src["C"].D3_FUNCTIONALS:
        assert src["descriptor"](n + "-D3").dispersion == "D3BJ"


def test_names_without_a_d3_variant_have_a_limit(caps, src):
    for n in _names(src):
        if src["descriptor"](n + "-D3") is None and not _three_c(src, n):
            assert ("D3BJ", n) in caps.dispersion_limits, n


def test_hf3c_and_a_refused_dispersion(src):
    for n in ("HF3C", "HFSOL3C"):
        d = src["descriptor"](n)
        assert d.dispersion == "D3BJ" and set(d.corrections) == {"gCP", "SRB"}
        assert isinstance(offer("crystal", "SP", None, Intent(method=d)), Offer)
    got = offer("crystal", "SP", None, Intent(method=src["descriptor"]("PBESOL")), ctx=OfferContext(dispersion="D3BJ"))
    assert isinstance(got, Refusal) and got.axis == "method"
    assert got.reason == bounded_listing(NOT_RUN, list(src["C"].D3_FUNCTIONALS), code="CRYSTAL",
                                         what="the D3BJ dispersion with PBESOL")
    for n in ("PBESOL", "SCAN"):              # D3BJ-3B: a DFT 3c keyword or a -D3 functional (CRY-KW1's ABC block)
        got = offer("crystal", "SP", None, Intent(method=src["descriptor"](n)), ctx=OfferContext(dispersion="D3BJ-3B"))
        assert isinstance(got, Refusal) and got.axis == "method", n
    for n in ("PBE", "B3LYP", "HSE06"):
        got = offer("crystal", "SP", None, Intent(method=src["descriptor"](n)), ctx=OfferContext(dispersion="D3BJ-3B"))
        assert not isinstance(got, Refusal), n


# --- 3. R-1 ------------------------------------------------------------------------------------------

def test_every_reason_passes_r1(caps):
    strings = reason_strings(caps)
    assert strings
    for where, text in strings:
        assert lint_reason(text, legacy=caps.legacy_reasons) == [], where
    assert len(caps.legacy_reasons) >= 1


# --- 5. the model kind and the override_keys docstring -------------------------------------------------

def test_model_kind_and_override_keys_docstring(crystal, caps):
    assert crystal.model.kind == caps.model_kind == "gaussian-basis"
    doc = " ".join(CodeBackend.__doc__.split())
    assert "derived" in doc and "specs_for" in doc


# --- 4. the model policy (M6) ------------------------------------------------------------------------

def _calc(name, **settings):
    from mace.core.calculation import CalculationSpec
    from mace.methods import descriptor
    return CalculationSpec(method=descriptor(name), calc_type="SP", code="crystal", settings=settings)


def _rock_salt(numbers):
    from mace.core.structure import Structure
    positions = [[1.5 * i, 1.5 * i, 1.5 * i] for i in range(len(numbers))]
    return Structure.from_cell(numbers, positions, [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
                               pbc=(True, True, True))


def test_choices_are_the_internal_basis_sets(crystal, caps, src):
    m = crystal.model
    ch = m.choices(None, OfferContext())
    assert [c.value for c in ch] == list(src["C"].INTERNAL_BASIS_SETS)
    assert [c.label for c in ch] == [c.value for c in ch] and all(c.offered for c in ch)
    assert m.choices(None, None) is ch
    functionals = {n.lower() for n in caps.functionals}
    assert not {c.value.lower() for c in ch} & functionals


def test_refusals_name_every_missing_element_once(crystal, src):
    m = crystal.model
    got = m.refusals(_rock_salt([82, 82, 52]), _calc("HSE3C"))
    assert len(got) == 1
    r = got[0]
    assert (r.axis, r.value, r.code, r.category) == ("method", "HSE3C", "crystal", "model")
    assert r.reason == "the def2-mSVP basis set has no Pb in CRYSTAL" and lint_reason(r.reason) == []
    assert m.refusals(_rock_salt([82, 82]), _calc("HF3C"))[0].reason == "the MINIX basis set has no Pb in CRYSTAL"
    assert m.refusals(_rock_salt([11, 17]), _calc("HSE3C")) == []
    assert m.refusals(_rock_salt([82, 82]), _calc("PBE")) == []
    two = m.refusals(_rock_salt([83, 82]), _calc("PBE", basis_set="POB-TZVP"))
    assert len(two) == 1 and two[0].reason == "the POB-TZVP basis set has no Pb in CRYSTAL"
    sto = m.refusals(_rock_salt([55, 82]), _calc("PBE", basis_set="STO-6G"))
    assert sto[0].reason == "the STO-6G basis set has no Cs, Pb in CRYSTAL"
    assert m.refusals(_rock_salt([82, 82]), _calc("PBE", basis_set="/no/such/dir", basis_set_type="EXTERNAL")) == []
    assert m.refusals(None, _calc("HSE3C")) == []


def test_offer_refuses_a_3c_method_whose_basis_lacks_an_element(src):
    from mace.methods import descriptor
    got = offer("crystal", "SP", _rock_salt([82, 82]), Intent(method=descriptor("HSE3C")))
    assert isinstance(got, Refusal) and got.category == "model" and got.axis == "method"
    assert got.reason == "the def2-mSVP basis set has no Pb in CRYSTAL"
    assert isinstance(offer("crystal", "SP", _rock_salt([82, 82]), Intent(method=descriptor("PBE"))), Offer)
    assert isinstance(offer("crystal", "SP", None, Intent(method=descriptor("HSE3C"))), Offer)


def test_describe_and_licenses(crystal, src):
    import hashlib
    m = crystal.model
    assert m.describe(_calc("PBE")) == {"basis_set": None, "basis_set_type": None}
    assert m.describe(_calc("HSESOL3C")) == {"basis_set": "SOLDEF2MSVP", "basis_set_type": "INTERNAL"}
    assert m.describe(_calc("PBE", basis_set="POB-TZVP-REV2")) == {"basis_set": "POB-TZVP-REV2",
                                                                    "basis_set_type": "INTERNAL"}
    ext = m.describe(_calc("PBE", basis_set="full.basis.triplezeta", basis_set_type="EXTERNAL", elements=[6, 8]))
    files = [{"element": z, "sha256": hashlib.sha256(src["C"].read_basis_file("full.basis.triplezeta", z, "EXTERNAL")
                                                     .encode("utf-8")).hexdigest()} for z in (6, 8)]
    assert ext == {"basis_set": "full.basis.triplezeta", "basis_set_type": "EXTERNAL", "files": files}
    assert "files" not in m.describe(_calc("PBE", basis_set="/no/such/dir", basis_set_type="EXTERNAL", elements=[6]))
    # the bundled basis families' records (Marcus, 2026-11-11, "Q1 a / Q2 yes": shipped with source and citations
    # shown; no stated terms counts as commercial-safe); tests/test_cry_set1a.py checks each record
    assert [r.component for r in m.licenses()][-1] == "crystal-ecp:stuttgart-cologne"
    assert len(m.licenses()) == 9 and all(r.commercial is True and r.source == "bundled" for r in m.licenses())


def test_no_code_module_lists_models_from_descriptors():
    hits = []
    for path in sorted((REPO_ROOT / "mace" / "codes").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                if name == "descriptors":
                    hits.append("%s:%d" % (path.relative_to(REPO_ROOT), node.lineno))
    assert hits == []
