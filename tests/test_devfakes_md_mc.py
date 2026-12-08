"""The classical development fakes ``fake_md`` and ``fake_mc`` (CODES §3, §4, §6 G4-G6, §7; CORE §3, §5,
§7.2 CK3), the test-only ``MC`` kind that comes and goes with ``fake_mc``, the dev-switch entry
``python -m mace.codes.devfakes ask`` and the switch that remembers each name as it registers (G5).

``tests/conftest.py`` drops the switch variable from the test process, so every child that needs the
switch gets it explicitly. The switch test (part 7) is the last test of this file and cleans up after
itself whether the switch remembers names or not.
"""
import ast
import json
import logging
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from fake_code import dev_fakes  # noqa: F401 (a fixture)
from helpers import REPO_ROOT, minimal_env
from mace import codes
from mace.codes import base, devfakes, schema
from mace.core import calc_types
from mace.core.calculation import CalculationSpec
from mace.core.dynamics import MDIntent, Reservoir
from mace.core.intent import Intent
from mace.core.methods import MethodDescriptor
from mace.core.refusal import Refusal, RefusedError
from mace.core.run import RunHandle
from mace.core.selection import AXES, PartialSelection, selection_of
from mace.core.structure import Structure
from mace.core.trajectory import parse_frame_rule, select_frames, sha256_file
from mace.methods import descriptor
from test_code_conformance import foreign  # noqa: F401 (a fixture)

VAR = "MACE_DEV_FAKE_CODES"
UFF = MethodDescriptor("forcefield", "UFF")
DEVFAKES = REPO_ROOT / "mace" / "codes" / "devfakes"
BEFORE = codes.names(include_hidden=True)          # the registry before any test of this module
ELECTRONIC = [k.name for k in calc_types.kinds(domains={"electronic"})]
NOT_REGISTERED = "development fake codes are not registered in this session"


def _cell(d, numbers=(6, 6)):
    """A cell periodic along its first ``d`` axes (two carbons by default)."""
    cell = [[3.57, 0.0, 0.0], [0.0, 3.57, 0.0], [0.0, 0.0, 3.57]]
    positions = [[0.0, 0.0, 0.0], [0.89, 0.89, 0.89], [1.78, 1.78, 0.0]][:len(numbers)]
    return Structure.from_cell(list(numbers), positions, cell if d else None, pbc=tuple(i < d for i in range(3)))


def _calc(code, kind, md=None, method=UFF, settings=None):
    return CalculationSpec(method=method, calc_type=kind, code=code, md=md, settings=settings or {})


def _refused(backend, calc, work, structure):
    work.mkdir()
    with pytest.raises(RefusedError) as info:
        backend.write_input(calc, work, structure=structure, parent=None, job_name="job")
    assert list(work.iterdir()) == [], work                       # B3: refused before touching disk
    for r in info.value.refusals:
        assert base.lint_reason(r.reason) == [], r.reason
    return info.value.refusals


def _run(code, deck):
    from importlib import import_module
    return import_module("mace.codes.devfakes." + code).run_fake(deck)


@pytest.fixture(scope="module")
def suite_out(tmp_path_factory):
    """One CRYSTAL output of the example suite, staged hydrated."""
    from mace import examples_suite
    root = examples_suite.copy_suite(tmp_path_factory.mktemp("suite") / "s", hydrated=True)
    return sorted(root.rglob("*.out"))[0]


# --- 1: records and facets ------------------------------------------------------------------------

def test_records_and_facets(dev_fakes, tmp_path):
    md, mc = dev_fakes["fake_md"], dev_fakes["fake_mc"]
    for b in (md, mc):
        base.validate_capabilities(b.capabilities, b)
        assert isinstance(b, base.CodeBackend) and b.capabilities.drive != "in_process"      # C7
        assert b.capabilities.model_kind == b.model.kind == "forcefield"
        assert b.model.choices(None, None) == [] and b.model.licenses() == []
        assert not base.has_facet(b, "electronic")
    assert base.has_facet(md, "dynamics") and base.has_facet(md, "forcefield")
    assert base.has_facet(mc, "forcefield") and not base.has_facet(mc, "dynamics")
    assert mc.capabilities.facets == {"forcefield"} and not mc.capabilities.ensembles
    for method in ("kmesh_of", "fermi"):
        with pytest.raises(base.FacetError, match="FAKEMD has no electronic facet: %s is never called" % method):
            getattr(md, method)(tmp_path / "job.json")
        assert not hasattr(mc, method)
    for method in ("trajectory_of", "frame", "thermo_series"):
        assert not hasattr(mc, method)


# --- 2: recognition (B2) --------------------------------------------------------------------------

def _decks_and_outputs(dev_fakes, tmp_path):
    """{code: (deck, output)} for the three development fakes."""
    got = {}
    work = tmp_path / "fake"
    work.mkdir()
    deck = dev_fakes["fake"].write_input(_calc("fake", "SP", method=descriptor("PBE")), work, structure=_cell(3),
                                         parent=None, job_name="job")[0]
    out = work / "job.out.json"
    out.write_text(json.dumps({"mace_fake_output": "fake", "status": "completed", "calc": {"calc_type": "SP"}},
                              sort_keys=True))
    got["fake"] = (deck, out)
    for code, kind, md in (("fake_md", "MD", MDIntent(steps=20, stride=5)), ("fake_mc", "OPT", None)):
        work = tmp_path / code
        work.mkdir()
        deck = dev_fakes[code].write_input(_calc(code, kind, md), work, structure=_cell(3), parent=None,
                                           job_name="job")[0]
        got[code] = (deck, _run(code, deck))
    return got


def test_recognition_is_total_and_disjoint(dev_fakes, foreign, suite_out, tmp_path):
    for code in ("fake_md", "fake_mc"):
        b = dev_fakes[code]
        for p in list(foreign) + [suite_out]:
            try:
                text = p.read_text(errors="replace") if p.is_file() else ""
                head = p.read_bytes()[:codes.HEAD_BYTES] if p.is_file() else b""
            except OSError:
                text, head = "", b""
            assert b.claims_output(p, head) is False and b.claims_input(p, text) is False, (code, p)
            assert b.calc_kind_of_input(p, text) is None and b.calc_kind_of_output(p, text) is None, (code, p)
    files = _decks_and_outputs(dev_fakes, tmp_path)
    for code, b in ((c, dev_fakes[c]) for c in devfakes.DEV_NAMES):
        for owner, (deck, out) in files.items():
            mine = owner == code
            text, head = deck.read_text(), out.read_bytes()[:codes.HEAD_BYTES]
            assert b.claims_input(deck, text) is mine and b.claims_output(out, head) is mine, (code, owner)
            assert (b.calc_kind_of_input(deck, text) is not None) is mine, (code, owner)
            assert (b.calc_kind_of_output(out, out.read_text()) is not None) is mine, (code, owner)
    assert codes.for_input(files["fake_md"][0]) is dev_fakes["fake_md"]
    assert codes.for_output(files["fake_md"][1]) is dev_fakes["fake_md"]
    assert codes.for_input(files["fake_mc"][0]) is dev_fakes["fake_mc"]
    assert dev_fakes["fake_md"].calc_kind_of_input(files["fake_md"][0], files["fake_md"][0].read_text()) == "MD"


# --- 3: writing and refusing (B3, M3) -------------------------------------------------------------

def test_fake_md_writes_and_refuses(dev_fakes, tmp_path):
    b = dev_fakes["fake_md"]
    opts = {"md.temperature": {"value": 350.0, "origin": "user", "note": ""}}
    for d in range(4):
        work = tmp_path / ("md%d" % d)
        work.mkdir()
        paths = b.write_input(_calc("fake_md", "MD", MDIntent(), settings={"options": opts}), work,
                              structure=_cell(d), parent=None, job_name="job")
        assert [p.name for p in paths] == ["job.json"] and sorted(work.iterdir()) == paths
        deck = json.loads(paths[0].read_text())
        assert deck["options"] == opts and deck["mace_fake_code"] == "fake_md" and deck["parent"] is None
        assert Structure.from_dict(deck["structure"]) == _cell(d)
    nve = _refused(b, _calc("fake_md", "MD", MDIntent(ensemble="nve")), tmp_path / "nve", _cell(3))
    assert [r.reason for r in nve] == ["FAKEMD does not run the NVE (microcanonical) ensemble (it runs: NVT (canonical))"]
    ber = _refused(b, _calc("fake_md", "MD", MDIntent(thermostat="berendsen")), tmp_path / "ber", _cell(3))
    assert [r.reason for r in ber] == ["FAKEMD has no berendsen thermostat (it has: langevin, nose-hoover)"]
    assert ber[0].axis == "thermostat" and ber[0].category == "setting"
    dft = _refused(b, _calc("fake_md", "SP", method=descriptor("PBE")), tmp_path / "dft", _cell(3))
    assert dft[0].axis == "method", dft
    lead = _refused(b, _calc("fake_md", "SP"), tmp_path / "pb", _cell(3, (82, 6, 82)))
    assert [(r.reason, r.axis, r.value) for r in lead] == [
        ("FAKEMD has no UFF type for atom 1 (Z = 82)", "structure", "82"),
        ("FAKEMD has no UFF type for atom 3 (Z = 82)", "structure", "82")]
    sel = PartialSelection(code="fake_md", calc_type="MD", extra={"method_class": "forcefield"})
    _, refusals = schema.validate(schema.specs_for(sel), {"scf.energy_tol": 1e-7}, sel)
    assert [r.reason.startswith("unknown setting 'scf.energy_tol' for FAKEMD") for r in refusals] == [True]
    assert base.lint_reason(refusals[0].reason) == []
    sp = tmp_path / "sp0"
    sp.mkdir()
    assert b.write_input(_calc("fake_md", "SP"), sp, structure=None, parent=None, job_name="job")[0].is_file()


def test_fake_mc_writes_and_refuses(dev_fakes, tmp_path):
    b = dev_fakes["fake_mc"]
    muvt = MDIntent(ensemble="muvt", reservoirs=(Reservoir("CO2", mu_ev=-0.3),))
    work = tmp_path / "mc"
    work.mkdir()
    deck = json.loads(b.write_input(_calc("fake_mc", "MC", muvt), work, structure=_cell(3), parent=None,
                                    job_name="job")[0].read_text())
    assert deck["calc"]["md"]["ensemble"] == "muvt" and deck["mace_fake_code"] == "fake_mc"
    nvt = _refused(b, _calc("fake_mc", "MC", MDIntent()), tmp_path / "nvt", _cell(3))
    assert [(r.reason, r.axis) for r in nvt] == [("FAKEMC does not run the nvt ensemble (it runs: muvt)", "ensemble")]
    two = MDIntent(ensemble="muvt", reservoirs=(Reservoir("CO2", mu_ev=-0.3), Reservoir("N2", mu_ev=-0.2)))
    res = _refused(b, _calc("fake_mc", "MC", two), tmp_path / "two", _cell(3))
    assert [(r.reason, r.axis, r.value) for r in res] == [
        ("FAKEMC needs exactly one reservoir (this run has 2)", "reservoirs", "2")]
    slab = _refused(b, _calc("fake_mc", "MC", muvt), tmp_path / "slab", _cell(2))
    assert [r.reason for r in slab] == ["FAKEMC runs 3D frameworks only"]
    sel = PartialSelection(code="fake_mc", calc_type="MC", extra={"method_class": "forcefield"})
    _, refusals = schema.validate(schema.specs_for(sel), {"md.timestep": 1.0}, sel)
    assert [r.reason.startswith("unknown setting 'md.timestep' for FAKEMC") for r in refusals] == [True]
    assert base.lint_reason(refusals[0].reason) == []
    none = tmp_path / "none"
    none.mkdir()
    assert b.write_input(_calc("fake_mc", "MC"), none, structure=None, parent=None, job_name="job")[0].is_file()


# --- 4: reading the fake runs ---------------------------------------------------------------------

def test_reading_the_fake_runs(dev_fakes, tmp_path):
    b = dev_fakes["fake_md"]
    md = MDIntent(steps=1000, stride=1, timestep_fs=0.5)
    s = _cell(2)
    work = tmp_path / "md"
    work.mkdir()
    deck = b.write_input(_calc("fake_md", "MD", md), work, structure=s, parent=None, job_name="job")[0]
    out = _run("fake_md", deck)
    assert out == b.output_for(deck) == work / "job.out.json"
    assert b.classify(out) == ("completed", None) and b.md_intent_from_input(deck) == md
    run = RunHandle(material_id="m1", code="fake_md", work_dir=str(work), job_name="job")
    ref = b.trajectory_of(run)
    assert ref.n_frames == md.steps // md.stride + 1 and ref.pbc == (True, True, False) and ref.code == "fake_md"
    assert ref.fmt == "extxyz" and ref.sha256 == sha256_file(ref.path) and ref.variable_cell is False
    assert ref.time_ps == (0.0, md.steps * md.timestep_fs / 1000) and ref.stride_fs == md.stride * md.timestep_fs
    first, last = b.frame(run, 0), b.frame(run, -1)
    for f, i in ((first, 0), (last, ref.n_frames - 1)):
        assert f.pbc == s.pbc
        assert dict(f.provenance) == {"frame": str(i), "trajectory_sha256": ref.sha256, "code": "fake_md"}
    assert (first.numbers, first.positions, first.lattice) == (s.numbers, s.positions, s.lattice)
    assert last.positions[0][0] == s.positions[0][0] + 0.001 * (ref.n_frames - 1)
    summary = b.thermo_series(run)
    assert set(summary.series) == {"potential_energy_ev", "temperature_k"}
    choice = select_frames(ref, summary, parse_frame_rule("representative"))
    assert choice.method == "mser5" and choice.discarded > 0, choice
    got = b.extract(out, "m1", "c1")
    assert got["md_thermo_series"] == summary.to_dict() and got["energy_ev"] == summary.series["potential_energy_ev"][-1]
    print("fake_md MD: %d frames, MSER cut %d, representative frame %s" % (ref.n_frames, choice.discarded,
                                                                         choice.indices))
    with pytest.raises(ValueError):
        b.md_intent_from_input(tmp_path / "missing.json")
    sp = tmp_path / "sp"
    sp.mkdir()
    sp_out = _run("fake_md", b.write_input(_calc("fake_md", "SP"), sp, structure=s, parent=None, job_name="job")[0])
    assert b.trajectory_of(RunHandle(material_id="m1", code="fake_md", work_dir=str(sp), job_name="job")) is None
    assert b.extract(sp_out, "m1", "c2") == {"energy_ev": -2.0} and b.final_structure(sp_out) == s
    empty = tmp_path / "empty"
    empty.mkdir()
    failed = _run("fake_md", b.write_input(_calc("fake_md", "SP"), empty, structure=None, parent=None,
                                           job_name="job")[0])
    assert b.classify(failed) == ("failed", "no structure")
    mc = dev_fakes["fake_mc"]
    work = tmp_path / "mc"
    work.mkdir()
    muvt = MDIntent(ensemble="muvt", reservoirs=(Reservoir("CO2", mu_ev=-0.3),))
    mc_out = _run("fake_mc", mc.write_input(_calc("fake_mc", "MC", muvt), work, structure=_cell(3), parent=None,
                                            job_name="job")[0])
    loads = mc.extract(mc_out, "m1", "c3")
    series = loads["mc_loading_series"]
    assert len(series) == 50 and loads["mc_average_loading_count"] == pytest.approx(sum(series[25:]) / 25)
    assert json.loads(mc_out.read_text())["reservoir"] == muvt.reservoirs[0].to_dict()
    assert mc.classify(mc_out) == ("completed", None) and mc.calc_kind_of_output(mc_out, mc_out.read_text()) == "MC"


# --- 5: decision 58 for the three development fakes ------------------------------------------------

@pytest.mark.parametrize("dev_fakes", [{"with_py": False}], indirect=True)
def test_decision_58_per_code(dev_fakes, monkeypatch):
    """Every check of ``tests/test_defaults_overridable.py`` except the four surfaces, which run once in
    ``tests/test_dev_fake_codes.py``."""
    import test_defaults_overridable as d58
    reader = lambda work, paths: json.loads(paths[0].read_text())["options"]    # noqa: E731
    for n in devfakes.DEV_NAMES:
        monkeypatch.setitem(d58.WRITE_FIXTURES, n, ("SP" if n == "fake" else "OPT", None, reader))
    checked = d58.optionspec_codes()
    for n in devfakes.DEV_NAMES:
        assert not d58._in_process_exempt(dev_fakes[n]) and n in checked
        assert d58.uncovered(n) == [], n
    d58.test_non_vacuity(None)
    d58.test_no_dead_controls(None)
    d58.test_crystal_only_and_table_only_settings(None)
    d58.test_derived_specs(None)
    mc = [s.key for s in schema.specs_for(PartialSelection(code="fake_mc", calc_type="MC",
                                                           extra={"method_class": "forcefield"}))]
    print("decision 58: checked %s; fake_mc MC keeps %d mc.* specs %s" % (checked, len(mc), mc))
    assert len([k for k in mc if k.startswith("mc.")]) == 5


# --- 6: options() and offer() agree (CODES §7 O1, O1') ---------------------------------------------

def test_options_and_offer_agree(dev_fakes):
    for code in ("fake_md", "fake_mc"):
        stats = {"D": 0, "outside": 0, "offers": 0}
        for kind in ("SP", "OPT", "MD", "MC", "BAND"):
            for method in (UFF, descriptor("PBE")):
                for d in range(4):
                    structure = _cell(d)
                    intent = Intent(method=method, md=MDIntent() if kind == "MD" else None)
                    verdict = base.offer(code, kind, structure, intent)
                    sel, ctx = selection_of(code, kind, structure, intent, None)
                    chosen, in_d = {}, True
                    for a in AXES:
                        if getattr(sel, a) is None:
                            continue
                        hit = [ch for ch in base.options(sel.without(a), ctx=ctx)[a] if ch.value == getattr(sel, a)]
                        if hit:
                            chosen[a] = hit[0]
                        else:
                            in_d = False
                    where = (code, kind, method.name, d, verdict)
                    if not in_d:
                        assert isinstance(verdict, Refusal), where
                        stats["outside"] += 1
                        continue
                    stats["D"] += 1
                    assert isinstance(verdict, base.Offer) == all(ch.offered for ch in chosen.values()), where
                    stats["offers"] += isinstance(verdict, base.Offer)
        print("%s: %s" % (code, stats))
        assert stats["D"] and stats["offers"], (code, stats)


# --- 9: python -m mace.codes.devfakes ask -----------------------------------------------------------

def _ask(*args, var=None, stdin="", by_path=False):
    env = minimal_env()
    env.pop(VAR, None)
    if var is not None:
        env[VAR] = var
    if by_path:
        env["PYTHONPATH"] = str(REPO_ROOT)
        cmd = [sys.executable, str(DEVFAKES / "__main__.py")]
    else:
        cmd = [sys.executable, "-m", "mace.codes.devfakes"]
    return subprocess.run(cmd + list(args), cwd=str(REPO_ROOT), env=env, input=stdin, capture_output=True,
                          text=True, timeout=180)


def _prompts(backend, kind):
    """The prompts ``ask`` asks for ``backend`` and ``kind`` when every answer is Enter."""
    sel = PartialSelection(code=backend.name, calc_type=kind, extra={"method_class": "forcefield"})
    specs = schema.specs_for(sel)
    asked = []
    schema.ask(specs, sel, label=backend.label, read=lambda p: asked.append(p) or "", write=lambda *a, **k: None)
    return specs, asked


def test_ask_entry(dev_fakes):
    b = dev_fakes["fake_md"]
    specs, asked = _prompts(b, "MD")
    temp = re.compile(schema._regex(next(s for s in specs if s.key == "md.temperature"), b.label), re.I | re.S)
    at = [i for i, p in enumerate(asked) if temp.search(p)]
    assert len(at) == 1, asked
    print("ask fake_md MD: %d prompts (the temperature prompt is number %d)" % (len(asked), at[0] + 1))
    off = _ask("ask", "fake_md", "MD")
    assert (off.returncode, off.stdout) == (2, "") and NOT_REGISTERED in off.stderr and VAR not in off.stderr
    helped = _ask("--help")
    assert helped.returncode == 0 and "ask" in helped.stdout and VAR not in helped.stdout + helped.stderr
    full = _ask("ask", "fake_md", "MD", var="1", stdin="\n" * len(asked))
    assert full.returncode == 0, full.stderr[-3000:]
    got = json.loads(full.stdout.strip().splitlines()[-1])
    assert (got["code"], got["calc_type"], got["method_class"]) == ("fake_md", "MD", "forcefield")
    assert got["typed"] == {} and got["values"]["md.temperature"] == 298.15, got
    short = _ask("ask", "fake_md", "MD", var="1", stdin="\n" * (len(asked) - 1))
    assert short.returncode == 2 and "the input ended at" in short.stderr, short.stderr[-3000:]
    assert "Traceback" not in short.stderr
    answers = [""] * len(asked)
    answers[at[0]] = "350"
    typed = _ask("ask", "fake_md", "MD", var="1", stdin="\n".join(answers) + "\n")
    assert typed.returncode == 0, typed.stderr[-3000:]
    got = json.loads(typed.stdout.strip().splitlines()[-1])
    assert got["typed"] == {"md.temperature": 350.0} and got["values"]["md.temperature"] == 350.0, got
    crystal = _ask("ask", "crystal", "SP", var="1")
    assert crystal.returncode == 2
    assert "crystal is not a development fake code (they are: fake, fake_md, fake_mc)" in crystal.stderr
    band = _ask("ask", "fake_md", "BAND", var="1")
    assert band.returncode == 2 and "FAKEMD does not run" in band.stderr, band.stderr
    for args in (("fake", "SP"), ("fake_mc", "MC")):
        proc = _ask("ask", *args, var="1", stdin="\n" * 40)
        assert proc.returncode == 0, (args, proc.stderr[-3000:])
        assert json.loads(proc.stdout.strip().splitlines()[-1])["code"] == args[0]
    path = _ask("ask", "fake", "SP", var="1", stdin="\n" * 40, by_path=True)
    assert path.returncode == 0, path.stderr[-3000:]
    print("ask exit codes: off 2, Enter 0, one answer short %d, 350 typed 0, crystal 2, BAND 2, fake 0, fake_mc 0, "
          "by path 0" % short.returncode)


# --- 10: imports and handlers ------------------------------------------------------------------------

_MODULES = ("fake_md.py", "fake_mc.py", "__main__.py")


def _module_imports(tree):
    for node in tree.body:
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module is None:
                yield "." * node.level + (node.module or "")
            elif node.module == "mace":
                yield from ("mace." + a.name for a in node.names)
            else:
                yield node.module


def test_imports_and_handlers():
    present = [name for name in _MODULES if (DEVFAKES / name).is_file()]
    assert present[:2] == ["fake_md.py", "fake_mc.py"]           # __main__.py: part 9 runs it
    for name in present:
        source = (DEVFAKES / name).read_text()
        tree = ast.parse(source)
        bad = [m for m in _module_imports(tree)
               if not (m.split(".")[0] in sys.stdlib_module_names or m.startswith(("mace.core.", "mace.codes.devfakes."))
                       or m in ("mace.codes", "mace.codes.base"))]
        assert bad == [], (name, bad)
        lines = source.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and (
                    node.type is None or isinstance(node.type, ast.Name) and node.type.id in ("Exception",
                                                                                             "BaseException")):
                assert "# boundary: " in lines[node.lineno - 1], (name, node.lineno)
    child = textwrap.dedent("""
        import json, sys
        import mace.codes.devfakes.fake_md, mace.codes.devfakes.fake_mc
        bad = [m for m in sys.modules if m.split(".")[0] in ("numpy", "ase")
               or m.startswith(("mace.calculators", "mace.gui"))]
        print(json.dumps(bad))
    """)
    proc = subprocess.run([sys.executable, "-c", child], cwd=str(REPO_ROOT), env=minimal_env(), capture_output=True,
                          text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == []


# --- 8: the MC kind's life (CORE CK3) ----------------------------------------------------------------

def test_the_mc_kind_comes_and_goes_with_fake_mc(monkeypatch):
    monkeypatch.delenv(VAR, raising=False)
    codes._reset_dev_switch()
    assert "MC" not in calc_types.KINDS
    added = []
    try:
        first = devfakes.register_all(lambda e: (codes.register(e), added.append(e.name)))
        assert first == list(devfakes.DEV_NAMES) and "MC" in calc_types.KINDS
        kind = calc_types.KINDS["MC"]
        assert (kind.stage, kind.domain, kind.time_evolution, kind.valid_method_classes) == \
            ("dynamics", "classical", False, frozenset({"forcefield"}))
        assert devfakes.register_all(codes.register) == [] and devfakes._ADDED_KINDS == ["MC"]
        assert [k.name for k in calc_types.kinds(domains={"electronic"})] == ELECTRONIC
    finally:
        for name in added:
            codes._unregister(name)
        devfakes.release_kinds()
    assert "MC" not in calc_types.KINDS and devfakes._ADDED_KINDS == []
    assert [k.name for k in calc_types.kinds(domains={"electronic"})] == ELECTRONIC
    devfakes.release_kinds()                                     # nothing to release: a no-op
    assert "MD" in calc_types.KINDS


def test_fixture_teardown_left_the_registry_and_the_kinds_as_they_were():
    """Runs after every ``dev_fakes`` test of this module (file order)."""
    assert codes.names(include_hidden=True) == BEFORE
    assert "MC" not in calc_types.KINDS
    assert [k.name for k in calc_types.kinds(domains={"electronic"})] == ELECTRONIC


# --- 7: the switch remembers each name as it registers (G5); the last test of this file -------------

def test_the_switch_remembers_each_name_as_it_registers(monkeypatch, caplog):
    before = codes.names(include_hidden=True)
    real = codes.register

    def flaky(entry):
        if entry.name == "fake_mc":
            raise RuntimeError("fake_mc is not registered today")
        real(entry)

    monkeypatch.setattr(codes, "register", flaky)
    monkeypatch.setenv(VAR, "1")
    try:
        codes._reset_dev_switch()
        with caplog.at_level(logging.WARNING, logger="mace.codes"):
            got = codes.names()
        assert "fake" in got and "fake_md" in got and "fake_mc" not in got, got
        assert len([r for r in caplog.records if r.name == "mace.codes"]) == 1
        monkeypatch.delenv(VAR)
        codes._reset_dev_switch()
        after = codes.names(include_hidden=True)
        print("switch: before %s; registered %s; after the reset %s" % (before, got, after))
        assert after == before
        assert "MC" not in calc_types.KINDS
    finally:
        monkeypatch.delenv(VAR, raising=False)
        codes._reset_dev_switch()
        for name in devfakes.DEV_NAMES:
            if name not in before:
                codes._unregister(name)
        devfakes.release_kinds()
