"""Conformance of every registered code (the seed of the P8-D kit; CODES §4 "Tests first"): the capability
record validates, recognition is total (B2) on foreign files, and an in-process code is hidden and has no
job fragment (K4, C7). Parametrized per code."""
import re
import subprocess
import sys

import pytest

import mace.codes as codes
from fake_code import dev_fakes  # noqa: F401 (a fixture)
from helpers import REPO_ROOT, minimal_env
from mace.codes import base, schema
from mace.core.calc_types import KINDS, get_kind
from mace.codes import devfakes
from mace.core.refusal import STATUS, Refusal, RefusedError
from mace.core.calculation import CalculationSpec
from mace.core.selection import AXES, OfferContext, PartialSelection
from mace.core.structure import Structure
from mace.methods import descriptor

REAL = ("crystal", "qe", "lammps")
HIDDEN = ("xtb", "mlip", "ase")
DEV = ("fake", "fake_md", "fake_mc", "fake_py")
ALL = REAL + HIDDEN + DEV
CTX = OfferContext(include_hidden=True)
MAX_SELECTIONS = 500                       # per code, fixed order, no randomness (P2-E's random 2,000 stay elsewhere)


def _available(name):
    try:
        return codes.get(name)
    except codes.CodeUnavailable:
        pytest.skip("code %s is not available" % name)


@pytest.fixture
def foreign(tmp_path):
    files = {
        "a.cif": "data_x\n_cell_length_a 5.0\nloop_\n_atom_site_label\nNa\n",
        "a.d12": "title\nCRYSTAL\n0 0 0\n225\n5.64\n1\n11 0 0 0\nEND\nEND\n",
        "qe.in": "&CONTROL\n calculation='scf'\n/\n&SYSTEM\n ibrav=0\n/\n",
        "lmp.in": "units metal\nread_data foo.data\nrun 10\n",
    }
    out = []
    for name, text in files.items():
        p = tmp_path / name
        p.write_text(text)
        out.append(p)
    rnd = tmp_path / "random.bin"
    rnd.write_bytes(bytes(range(256)) * 8)
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    folder = tmp_path / "folder"
    folder.mkdir()
    return out + [rnd, empty, folder, tmp_path / "missing.out"]


@pytest.mark.parametrize("name", codes.names(include_hidden=True))
def test_conformance(name, foreign):
    b = _available(name)
    base.validate_capabilities(b.capabilities, b)
    for p in foreign:
        try:
            text = p.read_text(errors="replace") if p.is_file() else ""
            head = p.read_bytes()[:4096] if p.is_file() else b""
        except OSError:
            text, head = "", b""
        assert isinstance(b.claims_output(p, head), bool), p
        assert isinstance(b.claims_input(p, text), bool), p
        for kind in (b.calc_kind_of_input(p, text), b.calc_kind_of_output(p, text)):
            assert kind is None or isinstance(kind, str), p
    if b.capabilities.drive == "in_process":
        assert codes.entry(name).hidden
        with pytest.raises(base.RefusedError):
            b.job_template("calc")


# --- the P8-D kit (CODES §3 C1-C7, §4 B3, §6 G6, §7 O1-O3, §8 S1-S7) ----------------------------------------

def _backend(name):
    """The backend of ``name``; the dev fakes are registered by the ``dev_fakes`` fixture the caller requests."""
    return _available(name)


def _cell(d):
    cell = [[3.57, 0.0, 0.0], [0.0, 3.57, 0.0], [0.0, 0.0, 3.57]]
    return Structure.from_cell([6, 6], [[0.0, 0.0, 0.0], [0.89, 0.89, 0.89]], cell if d else None,
                               pbc=tuple(i < d for i in range(3)))


def _evolves(kind):
    try:
        return get_kind(kind).time_evolution
    except KeyError:                       # a code-native kind outside the core table (CRYSTAL's PHONOPY)
        return False


def _offered(entry):
    return entry[0] in ("supported", "experimental")


def _selections(name, backend):
    """The code's own complete selections in domain D, in a fixed order, at most ``MAX_SELECTIONS``
    (every k-th when the product is larger)."""
    out = []
    for kind in sorted(backend.capabilities.calc_kinds):
        probe = PartialSelection(code=name, calc_type=kind)
        opts = base.options(probe, ctx=CTX)
        methods = [c.value for c in opts["method"]]
        offered = [m for m in methods if next(c for c in opts["method"] if c.value == m).offered]
        refused = [m for m in methods if m not in offered]
        ensembles = [c.value for c in opts["ensemble"]] or [None]
        for method in offered[:4] + refused[:4]:
            for dim in range(4):
                for ens in ensembles:
                    sel = PartialSelection(code=name, calc_type=kind, method=method, dimensionality=dim,
                                           ensemble=ens)
                    if sel.complete():
                        out.append(sel)
    step = -(-len(out) // MAX_SELECTIONS)
    return out[::step] if step > 1 else out


def test_code_list_covers_registry():
    assert set(ALL) >= set(codes.names(include_hidden=True)), "a registered code is missing from ALL"
    assert set(REAL + HIDDEN) == set(codes.names(include_hidden=True))
    assert len(set(ALL)) == len(ALL)


def test_dev_fakes_register_the_dev_names(dev_fakes):
    assert set(DEV) <= set(dev_fakes) and set(DEV) <= set(codes.names(include_hidden=True))


@pytest.mark.parametrize("name", ALL)
def test_facets_and_capabilities(name, dev_fakes):
    b = _backend(name)
    caps = b.capabilities
    base.validate_capabilities(caps, b)
    # K1 (C5): every listed facet is implemented, its members callable
    for facet in caps.facets:
        assert base.has_facet(b, facet), facet
        for member, value in vars(base.FACETS[facet]).items():
            if callable(value) and not member.startswith("_"):
                assert callable(getattr(b, member, None)), (facet, member)
    # K2, independent of validate_capabilities (C1-C4, C6, C7)
    for table in (caps.periodicities, caps.calc_kinds, caps.method_classes, caps.ensembles, caps.thermostats,
                  caps.barostats):
        for value, entry in table.items():
            assert entry[0] in STATUS, (value, entry)
            if entry[0] == "unsupported":
                assert entry[1].strip(), (value, entry)
    assert set(caps.models) <= set(caps.method_classes)                                   # C2
    if "electronic" not in caps.domain:                                                   # C3 / K3
        assert not (caps.functionals or caps.spin_modes or caps.dispersion or caps.corrections)
    if "dynamics" not in caps.facets:                                                     # C4
        assert not (caps.ensembles or caps.thermostats or caps.barostats or caps.cell_dofs)
    for kind, entry in caps.calc_kinds.items():
        if _offered(entry) and _evolves(kind):
            assert any(_offered(e) for e in caps.ensembles.values()), kind
    assert caps.model_kind == b.model.kind                                                # C6
    if caps.drive == "in_process":                                                        # C7
        assert codes.entry(name).hidden
    assert isinstance(caps.property_kinds, frozenset)
    assert all(re.fullmatch(r"[a-z][a-z0-9_]*", k) for k in caps.property_kinds), caps.property_kinds


@pytest.mark.parametrize("name", ALL)
def test_option_specs_valid(name, dev_fakes):
    b = _backend(name)
    kinds = sorted(k for k, e in b.capabilities.calc_kinds.items() if _offered(e))
    assert kinds, name
    for kind in kinds:
        sel = PartialSelection(code=name, calc_type=kind)
        if b.capabilities.schema == "legacy":
            assert b.option_specs(sel) == ()
            with pytest.raises(schema.LegacySchemaError):
                schema.specs_for(sel)
        else:
            schema.validate_specs(schema.specs_for(sel), host="setup")


@pytest.mark.parametrize("name", ALL)
def test_options_offer_agree(name, dev_fakes):
    b = _backend(name)
    sels = _selections(name, b)
    assert sels, name
    grayed_sels = 0
    for sel in sels:
        refusals = base.evaluate(sel, CTX)[0]
        values = {a: getattr(sel, a) for a in AXES if getattr(sel, a) is not None}
        grayed = False
        for axis, value in values.items():
            choices = base.options(sel.without(axis), ctx=CTX)[axis]
            match = [c for c in choices if c.value == value]
            assert match, (sel, axis)
            grayed = grayed or not match[0].offered
        assert grayed == bool(refusals), (sel, [r.reason for _, r in refusals])
        grayed_sels += grayed
        if refusals:                                    # O2: the graying reason is the first refusal's
            check, first = refusals[0]
            axis = next(a for a in AXES if a in check.axes and a in values)
            gray = [c for c in base.options(sel.without(axis), ctx=CTX)[axis] if c.value == values[axis]][0]
            assert gray.reason == first.reason, (sel, axis)
    print("%s: %d selections compared, %d of them refused" % (name, len(sels), grayed_sels))


@pytest.mark.parametrize("name", ALL)
def test_refusal_strings_stable(name, dev_fakes):
    b = _backend(name)
    caps = b.capabilities
    strings = list(base.reason_strings(caps))
    for where, text in strings:
        assert not base.lint_reason(text, legacy=caps.legacy_reasons), (where, text)
    refused = [s for s in _selections(name, b) if base.evaluate(s, CTX)[0]][:25]
    for sel in refused:
        first = [r.reason for _, r in base.evaluate(sel, CTX)[0]]
        again = [r.reason for _, r in base.evaluate(sel, CTX)[0]]
        assert first == again and first[0].strip(), sel
    print("%s: %d reason strings linted, %d refused selections compared" % (name, len(strings), len(refused)))
    assert refused, name                     # a record may carry no reason text of its own (xtb, fake_md)


@pytest.mark.parametrize("name", ALL)
def test_write_input_refused_writes_nothing(name, dev_fakes, tmp_path):
    b = _backend(name)
    caps = b.capabilities
    if caps.drive == "in_process":
        pytest.skip("in-process code %s: write_input is read-only in 1.1.7 (mace calc runs it directly)" % name)
    refused_kinds = [k.name for k in KINDS.values()
                     if k.role == "calc" and not k.time_evolution
                     and (k.name not in caps.calc_kinds or not _offered(caps.calc_kinds[k.name]))]
    if not refused_kinds:
        pytest.skip("code %s offers every calc kind: nothing to refuse by kind" % name)
    kind = refused_kinds[0]
    calc = CalculationSpec(method=descriptor("PBE"), calc_type=kind, code=name)
    assert isinstance(base.offer(name, kind, _cell(3), None, ctx=CTX), Refusal)
    work = tmp_path / "w"
    work.mkdir()
    try:
        with pytest.raises(RefusedError):
            b.write_input(calc, work, structure=_cell(3), parent=None, job_name="job")
    except NotImplementedError:
        assert list(work.iterdir()) == []                                                  # B3, the stub too
        pytest.skip("write_input is not implemented for %s yet (NotImplementedError)" % name)
    assert list(work.iterdir()) == []                                                      # B3


def test_dev_entries_not_submittable():
    """G6 on the product path: the development switch (a ``MACE_DEV_FAKE_CODES=1`` subprocess) registers each
    ``devfakes`` name as a dev entry that is not submittable; the fixture's own ``submittable=False`` is not
    what is read here."""
    env = minimal_env(MACE_DEV_FAKE_CODES="1")
    code = ("import mace.codes as c; print(';'.join('%s,%s,%s' % (n, c.entry(n).dev, c.entry(n).submittable) "
            "for n in c.names(include_hidden=True)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    rows = [row.split(",") for row in out.stdout.strip().splitlines()[-1].split(";")]
    dev = {n: submittable for n, is_dev, submittable in rows if is_dev == "True"}
    print("%d dev entries from the switch: %s" % (len(dev), dev))
    assert set(dev) == set(devfakes.DEV_NAMES) and set(dev) <= set(DEV), out.stdout
    for name, submittable in dev.items():
        assert submittable == "False", name                                                 # G6


def test_no_dev_code_without_fixture():
    env = minimal_env()
    env.pop("MACE_DEV_FAKE_CODES", None)
    code = "import mace.codes as c; print(','.join(c.names(include_hidden=True)))"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert not set(DEV) & set(out.stdout.strip().split(",")), out.stdout
