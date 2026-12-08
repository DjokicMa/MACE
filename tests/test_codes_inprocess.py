"""The hidden in-process code entries ``xtb``, ``mlip`` and ``ase`` (CODES §3-§6; P2-G): ``code_for_backend``,
the capability records built from the calculators, the license gate, MD's method classes, and the
decision-58 view (no generic setting is resolved)."""
import ast
import subprocess
import sys
import textwrap

import pytest

import mace.codes as codes
from helpers import REPO_ROOT, minimal_env
from mace import methods
from mace.codes import base, schema
from mace.core.calc_types import get_kind
from mace.core.calculation import TASK_TO_CALC_TYPE
from mace.core.dynamics import MDIntent
from mace.core.intent import Intent
from mace.core.selection import OfferContext, PartialSelection

HIDDEN = ("xtb", "mlip", "ase")
BACKEND_CODE = {"uff": "ase", "eqeq": "ase", "dftb": "ase", "xtb": "xtb", "mlip": "mlip"}
CTX = OfferContext(include_hidden=True)


def _calc():
    import mace.calculators.base as cb
    import mace.calculators.registry as creg
    return cb, creg


def test_code_for_backend():
    for backend, code in BACKEND_CODE.items():
        assert codes.code_for_backend(backend) == code
    for bad in ("uff4mof", "crystal", ""):
        with pytest.raises(KeyError, match="no code for calculator backend"):
            codes.code_for_backend(bad)
    with pytest.raises(KeyError) as exc:
        codes.code_for_backend("nope")
    assert exc.value.args[0] == "no code for calculator backend 'nope' (known: dftb, eqeq, mlip, uff, xtb)"
    _, creg = _calc()
    assert set(codes._BACKEND_CODES) == set(creg.BUILTIN)       # a new calculator backend fails here


def test_entries_are_hidden_and_registered_after_crystal():
    assert not set(HIDDEN) & set(codes.names())
    assert codes.names(include_hidden=True)[:4] == ["crystal", "xtb", "mlip", "ase"]
    assert all(codes.entry(n).hidden for n in HIDDEN)


def test_for_output_and_for_input_never_ask_hidden_codes(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("a hidden code was asked")
    for n in HIDDEN:
        b = codes.get(n)
        monkeypatch.setattr(b, "claims_output", boom)
        monkeypatch.setattr(b, "claims_input", boom)
    out = tmp_path / "a.out"
    out.write_text("not a CRYSTAL output\n")
    inp = tmp_path / "a.d12"
    inp.write_text("title\nCRYSTAL\n0 0 0\n")
    codes.for_output(out)
    codes.for_input(inp)


def test_importing_the_modules_is_lazy():
    code = textwrap.dedent("""
        import sys
        import mace.codes.xtb.backend, mace.codes.mlip.backend, mace.codes.ase.backend
        loaded = [m for m in ("mace.calculators", "numpy", "ase") if m in sys.modules]
        assert not loaded, loaded
        import mace.codes
        mace.codes.get("xtb")
        assert "numpy" not in sys.modules
        mace.codes.get("ase")
        assert "mace.calculators" in sys.modules and "numpy" in sys.modules
        print("ok")
    """)
    p = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT),
                       env=minimal_env(PYTHONPATH=str(REPO_ROOT)), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "ok" in p.stdout, p.stderr


def _expected(code):
    """The §1.3 record computed from the calculators and the pinned tables."""
    cb, creg = _calc()
    backends = [b for b, c in BACKEND_CODE.items() if c == code]
    backends.sort(key=list(creg.BUILTIN).index)
    caps = [creg.get(b).capabilities for b in backends]
    tasks = set().union(*(c.tasks for c in caps))
    kinds = []
    for t in cb.TASKS:
        if t in tasks:
            k = "SP" if t == "charges" else TASK_TO_CALC_TYPE[t]
            if k not in kinds:
                kinds.append(k)
    classes = {}
    if code == "mlip":
        from mace.preopt import registry
        classes["mlip"] = tuple(m["id"] for m in registry.load(scope="calc", include_academic=True))
    else:
        for b in backends:
            for _mid, name, _default in methods.backend_methods(b):
                c = methods.method_class(name)
                if name not in classes.setdefault(c, []):
                    classes[c].append(name)
        classes = {c: tuple(n) for c, n in classes.items()}
    return {"kinds": kinds, "periodicities": sorted(set().union(*(c.periodicities for c in caps))),
            "classes": classes}


@pytest.mark.parametrize("code", HIDDEN)
def test_records(code):
    b = codes.get(code)
    caps = b.capabilities
    base.validate_capabilities(caps, b)
    want = _expected(code)
    assert list(caps.calc_kinds) == want["kinds"]
    assert all(v == ("supported", "") for v in caps.calc_kinds.values())
    assert sorted(caps.periodicities) == want["periodicities"] == [0, 1, 2, 3]
    assert {c: ms.names for c, ms in caps.models.items()} == want["classes"]
    assert set(caps.method_classes) == set(want["classes"])
    assert all(ms.mechanism == "in_process" for ms in caps.models.values())
    assert caps.drive == "in_process" and caps.schema == "optionspec" and caps.facets == {"dynamics"}
    assert base.has_facet(b, "dynamics") and not base.has_facet(b, "electronic")
    assert caps.model_kind == {"xtb": "none", "mlip": "ml-model", "ase": "forcefield"}[code]
    assert set(caps.ensembles) == {"nve", "nvt", "npt"} and set(caps.thermostats) == {"langevin"}
    assert set(caps.barostats) == {"berendsen"} and caps.cell_dofs == {"iso"} and caps.charged_cells == (True, "")
    assert not (caps.functionals or caps.spin_modes or caps.dispersion or caps.corrections) and caps.versions is None
    assert set(caps.method_classes) == {"xtb": {"semiempirical", "forcefield"}, "mlip": {"mlip"},
                                        "ase": {"forcefield", "semiempirical"}}[code]
    assert caps.domain == ({"classical"} if code == "mlip" else {"electronic", "classical"})


@pytest.mark.parametrize("code", HIDDEN)
def test_job_template_and_stubs(code):
    b = codes.get(code)
    with pytest.raises(base.RefusedError) as exc:
        b.job_template("calc")
    assert "runs inside MACE (mace calc), not as a batch job" in str(exc.value.refusals[0].reason)
    assert exc.value.refusals[0].code == code
    for member in ("classify", "facts", "output_for", "detect_version", "final_structure", "input_structure",
                   "extract", "extractor_script", "find_sibling", "write_input", "restart_artifacts", "runtime",
                   "scratch_subdir", "default_resources", "site_tables", "recovery_handlers", "accepts_handoff",
                   "md_intent_from_input", "trajectory_of", "frame", "thermo_series"):
        with pytest.raises(NotImplementedError, match=b.label):
            getattr(b, member)()
    assert b.version_key("1.2.3") == (1, 2, 3)


def _intent(method_name, md=None):
    return Intent(method=methods.descriptor(method_name), md=md)


def test_nothing_is_refused_that_mace_calc_runs():
    """Decision 4: no 1.1.7 change may refuse what ``mace calc`` runs today."""
    cb, creg = _calc()
    from mace.preopt import registry
    seen = 0
    for name in creg.BUILTIN:
        be = creg.get(name)
        code = codes.code_for_backend(name)
        ids = ([m["id"] for m in registry.load(scope="calc")] if name == "mlip"
               else [m.id for m in be.methods()])
        for mid in ids:
            desc = methods.descriptor_for_calcspec(cb.CalcSpec(backend=name, method=mid))
            for task in be.capabilities.tasks:
                kind = TASK_TO_CALC_TYPE.get(task, "SP")
                for md in ([MDIntent(ensemble=e, pressure_gpa=0.0001 if e == "npt" else None)
                            for e in ("nve", "nvt", "npt")] if task == "md" else [None]):
                    got = base.offer(code, kind, None, Intent(method=desc, md=md), ctx=CTX)
                    assert isinstance(got, base.Offer), (name, mid, task, getattr(got, "reason", got))
                    seen += 1
    assert seen > 30
    # one record per code: EQeq runs charges only, yet the ase record offers OPT, FREQ and MD (backlog)
    assert isinstance(base.offer("ase", "OPT", None, _intent("EQeq"), ctx=CTX), base.Offer)


def test_license_gate():
    off24 = methods.descriptor("acesuit-mace-off24-medium")
    got = base.offer("mlip", "SP", None, Intent(method=off24), ctx=CTX)
    assert isinstance(got, base.Refusal) and got.category == "license"
    assert "is for academic, non-commercial use only: acknowledge its license first" in got.reason
    assert "--accept-academic-license" in got.reason and base.lint_reason(got.reason) == []
    acked = OfferContext(include_hidden=True, acknowledged=frozenset({"acesuit-mace-off24-medium"}))
    assert isinstance(base.offer("mlip", "SP", None, Intent(method=off24), ctx=acked), base.Offer)
    b = codes.get("mlip")
    sel = PartialSelection(code="mlip", calc_type="SP")
    academic = {"acesuit-mace-off24-medium", "acesuit-mace-off23-medium"}
    reasons = {c.value: c.reason for c in b.model.choices(sel, CTX) if not c.offered}
    assert set(reasons) == academic
    assert all(len(r) < 200 and base.lint_reason(r) == [] for r in reasons.values())
    records = b.model._records()
    assert [r.id for r in records if r.default] == ["acesuit-mace-mpa-0-medium"]
    assert not any(r.default and r.id in academic for r in records)
    assert [r.license.component for r in records] == [r.id for r in records]
    for sub in HIDDEN:
        for path in (REPO_ROOT / "mace" / "codes" / sub).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Call):
                    fn = node.func
                    assert (getattr(fn, "attr", None) or getattr(fn, "id", None)) != "descriptors", path


def test_md_method_classes():
    assert get_kind("MD").valid_method_classes == {"forcefield", "mlip", "semiempirical"}
    refusals, _, _ = base.evaluate(PartialSelection(calc_type="MD", method="PBE"))
    assert refusals[0][1].reason == ("MACE does not run MD with dft methods (it runs: forcefield, mlip, "
                                     "semiempirical)")
    got = base.offer("crystal", "MD", None, None, ctx=OfferContext(include_hidden=True))
    assert isinstance(got, base.Refusal) and got.axis == "calc_type"


@pytest.mark.parametrize("code", HIDDEN)
def test_no_generic_setting_is_resolved(code):
    b = codes.get(code)
    for kind in b.capabilities.calc_kinds:
        sel = PartialSelection(code=code, calc_type=kind)
        assert schema.specs_for(sel) == () and b.option_specs(sel) == () and b.override_keys(kind) == ()
        with pytest.raises(KeyError):
            b.manual_default("scf.energy_tol", kind)
    assert b.setup_schema("setup")["subject"]["code"] == code
