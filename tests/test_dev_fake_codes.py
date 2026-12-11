"""The development fakes (CODES §6 G4-G7; SPEC decision 18, §5.8).

The dev switch is off unless the environment variable is exactly "1"; it is read at the first registry
access, never at import, and never reaches ``mace --help``, the GUI server process or a document. The fake
DFT code ``fake`` (``mace/codes/devfakes/fake.py``) takes every protocol and decision-58 check; the
test-only ``fake_py`` (``tests/fake_code.py``) is python-driven; a fake that is not submittable carries the
G6 refusal. ``tests/conftest.py`` drops the variable from the test process, so every child that needs the
switch gets it explicitly.
"""
import importlib.util
import json
import logging
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from fake_code import dev_fakes  # noqa: F401 (a fixture)
from helpers import MACE_CLI, REPO_ROOT, minimal_env
from mace import codes
from mace.codes import base, devfakes
from mace.core.calculation import CalculationSpec, intent_of
from mace.core.intent import Intent
from mace.core.methods import MethodDescriptor
from mace.core.refusal import Refusal, RefusedError
from mace.core.run import Outcome
from mace.core.selection import AXES, selection_of
from mace.core.structure import Structure
from mace.methods import descriptor
from test_code_conformance import foreign  # noqa: F401 (a fixture)

VAR = "MACE_DEV_FAKE_CODES"
G6 = "fake codes run only under the dev switch: they are never submitted or stored"
EXISTING = REPO_ROOT / "tests" / "data" / "existing_calcs"
BEFORE = codes.names(include_hidden=True)          # the registry before any test of this module


def _child(source, value=None, *args, timeout=180):
    """Run ``source`` in a fresh interpreter (the variable set to ``value``, or unset); the last
    stdout line, parsed as JSON."""
    env = minimal_env()
    env.pop(VAR, None)
    if value is not None:
        env[VAR] = value
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(source), *args], cwd=str(REPO_ROOT), env=env,
                          capture_output=True, text=True, timeout=timeout)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _cell(d):
    """A two-carbon cell periodic along its first ``d`` axes."""
    cell = [[3.57, 0.0, 0.0], [0.0, 3.57, 0.0], [0.0, 0.0, 3.57]]
    return Structure.from_cell([6, 6], [[0.0, 0.0, 0.0], [0.89, 0.89, 0.89]], cell if d else None,
                               pbc=tuple(i < d for i in range(3)))


def _calc(kind, settings=None, method="PBE"):
    return CalculationSpec(method=descriptor(method), calc_type=kind, code="fake", settings=settings or {})


def _fake_output(path, **fields):
    doc = {"mace_fake_output": "fake", "status": "completed"}
    doc.update(fields)
    path.write_text(json.dumps(doc, sort_keys=True))
    return path


@pytest.fixture(scope="module")
def suite_out(tmp_path_factory):
    """One CRYSTAL output of the example suite, staged hydrated."""
    from mace import examples_suite
    root = examples_suite.copy_suite(tmp_path_factory.mktemp("suite") / "s", hydrated=True)
    return sorted(root.rglob("*.out"))[0]


# --- 1, 2, 2b: the switch in a fresh process --------------------------------------------------------

_OFF = """
import json, sys
import mace.codes as c
out = {"names": c.names(include_hidden=True)}
try:
    c.entry("fake")
    out["entry"] = "found"
except c.UnknownCode:
    out["entry"] = "unknown"
out["imported"] = "mace.codes.devfakes" in sys.modules
print(json.dumps(out))
"""


@pytest.mark.parametrize("value", [None, "0", "true", " 1", "yes", ""],
                         ids=["unset", "0", "true", "space-1", "yes", "empty"])
def test_switch_off(value):
    got = _child(_OFF, value)
    assert not set(devfakes.DEV_NAMES) & set(got["names"]), got
    assert got["entry"] == "unknown" and got["imported"] is False, got


_ON = """
import json, sys
import mace.codes as c
out = {"after_import": "mace.codes.devfakes" in sys.modules}
c.code_for_backend("uff")
out["after_backend"] = "mace.codes.devfakes" in sys.modules
out["names"] = c.names()
out["no_dev"] = c.names(include_dev=False)
from mace.codes import devfakes
out["dev_names"] = list(devfakes.DEV_NAMES)
out["entries"] = {n: [c.entry(n).dev, c.entry(n).submittable] for n in devfakes.DEV_NAMES}
print(json.dumps(out))
"""


def test_switch_on_registers_at_first_access():
    got = _child(_ON, "1")
    assert got["after_import"] is False and got["after_backend"] is False, got
    dev = got["dev_names"]
    assert dev == list(devfakes.DEV_NAMES) and "fake" in dev
    assert got["names"] == got["no_dev"] + dev, got            # every dev name, after the built-in ones
    assert "crystal" in got["no_dev"] and not set(dev) & set(got["no_dev"])
    assert all(v == [True, False] for v in got["entries"].values()), got


_CONCURRENT = """
import json, threading
import mace.codes as c
from mace.codes import devfakes
inside, release = threading.Event(), threading.Event()
register_all = devfakes.register_all

def held(register, **kw):                 # the first access holds while it registers the fakes
    inside.set()
    release.wait(60)
    return register_all(register, **kw)

devfakes.register_all = held
got = {}
a = threading.Thread(target=lambda: got.__setitem__("a", c.names()))
a.start()
inside.wait(60)
b = threading.Thread(target=lambda: got.__setitem__("b", c.names()))
b.start()
b.join(1.0)                               # a second thread asks while the first registers
release.set()
a.join(60)
b.join(60)
print(json.dumps(got))
"""


def test_a_second_thread_gets_every_fake_while_the_first_registers_them():
    """Two request threads of a new GUI server can read the registry at once: the one that came second gets the
    whole list, never the part registered so far (gui-smoke waited 30 s for fake_mc in the Code row)."""
    got = _child(_CONCURRENT, "1")
    assert got["b"] == got["a"] and set(devfakes.DEV_NAMES) <= set(got["b"]), got


_RECOGNIZE = """
import json, sys
import mace.codes as c
paths = json.loads(sys.argv[1])
out = {"names": c.names()}
out["outputs"] = [type(c.for_output(p)).__name__ for p in paths["outputs"]]
inp = c.for_input(paths["input"])
out["input"] = None if inp is None else type(inp).__name__
print(json.dumps(out))
"""


def test_recognition_with_the_switch_on(tmp_path, suite_out):
    """CRYSTAL files stay CRYSTAL's with ``fake`` registered by the switch; a fake output is ``fake``'s."""
    dia_out = Path(shutil.copy(EXISTING / "dia_opt.out", tmp_path / "dia_opt.out"))
    dia_in = Path(shutil.copy(EXISTING / "dia_opt.d12", tmp_path / "dia_opt.d12"))
    fake_out = _fake_output(tmp_path / "job.out.json", energy_ev=-1.5)
    arg = json.dumps({"outputs": [str(dia_out), str(suite_out), str(fake_out)], "input": str(dia_in)})
    got = _child(_RECOGNIZE, "1", arg)
    assert "fake" in got["names"], got
    assert got["outputs"] == ["CrystalBackend", "CrystalBackend", "FakeCode"], got
    assert got["input"] == "CrystalBackend", got
    print("switch on: for_output %s, for_input %s" % (got["outputs"], got["input"]))


# --- 3, 4: mace --help and the GUI server process ---------------------------------------------------

_HELP = """
import json, runpy, sys
sys.argv = ["mace", "--help"]
try:
    runpy.run_path(%r, run_name="__main__")
except SystemExit:
    pass
print()
print(json.dumps({"imported": "mace.codes.devfakes" in sys.modules}))
"""


def test_mace_help_never_reaches_the_registry():
    proc = subprocess.run([sys.executable, str(MACE_CLI), "--help"], cwd=str(REPO_ROOT),
                          env=minimal_env(**{VAR: "1"}), capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr[-3000:]
    text = proc.stdout + proc.stderr
    assert VAR not in text and "devfakes" not in text
    got = _child(_HELP % str(MACE_CLI), "1")
    assert got["imported"] is False, got


_GUI = """
import json, sys
try:
    import mace.gui.server
except ImportError as exc:
    print(json.dumps({"skip": "%s: %s" % (type(exc).__name__, exc)}))
    raise SystemExit(0)
got = mace.gui.server._setup_codes()
print(json.dumps({"names": [r["name"] for r in got["codes"]], "default": got["default"],
                  "imported": "mace.codes.devfakes" in sys.modules}))
"""


def test_gui_server_process_has_no_fake():
    """The GUI's code list (``setup/codes``) in a ``mace.gui.server`` process: without the switch it
    is the default code, QE and LAMMPS, and no fake is imported; with the switch in that child's environment
    only, it lists those and the three fakes."""
    got = _child(_GUI)
    if "skip" in got:
        pytest.skip("mace.gui.server does not import here (%s)" % got["skip"])
    assert got["names"] == [codes.code_or_default(None), "qe", "lammps"] and got["default"] == got["names"][0] \
        and got["imported"] is False, got
    on = _child(_GUI, "1")
    assert on["names"][:3] == got["names"] and on["default"] == got["default"], on
    assert sorted(on["names"][3:]) == sorted(devfakes.DEV_NAMES) and on["imported"] is True, on


# --- 5: never documented (R35) ----------------------------------------------------------------------

def _git(*args):
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=120)


def _allowed(path):
    return path == "mace/codes/__init__.py" or path.startswith(("mace/codes/devfakes/", "tests/"))


def test_switch_is_never_documented():
    if _git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout: the tracked-file ratchet needs git")
    grep = _git("grep", "-l", "-z", "-F", "-e", VAR)
    assert grep.returncode in (0, 1), grep.stderr
    hits = [p for p in grep.stdout.split("\0") if p]
    print("files naming the switch: %s" % hits)
    assert "mace/codes/__init__.py" in hits                      # the ratchet is not vacuous
    assert not [p for p in hits if p.endswith(".md") or p.startswith(("docs/", "mace/gui/static/"))], hits
    assert [p for p in hits if not _allowed(p)] == []
    needle = VAR.encode()
    on_disk = [str(p) for d in ("docs", "mace/gui/static") for p in sorted((REPO_ROOT / d).rglob("*"))
               if p.is_file() and needle in p.read_bytes()]
    assert on_disk == []


# --- 6, 7: the record, recognition, writing and reading ---------------------------------------------

def test_fake_record_and_protocol(dev_fakes, foreign, suite_out, tmp_path):
    b = dev_fakes["fake"]
    caps = b.capabilities
    base.validate_capabilities(caps, b)
    assert isinstance(b, base.CodeBackend) and base.has_facet(b, "electronic")
    assert caps.drive == "batch" and caps.drive != "in_process" and caps.model_kind == b.model.kind == "fake-pseudo"
    crystal = codes.get("crystal")
    for p in list(foreign) + [suite_out]:
        try:
            text = p.read_text(errors="replace") if p.is_file() else ""
            head = p.read_bytes()[:codes.HEAD_BYTES] if p.is_file() else b""
        except OSError:
            text, head = "", b""
        assert b.claims_output(p, head) is False and b.claims_input(p, text) is False, p
        assert b.calc_kind_of_input(p, text) is None and b.calc_kind_of_output(p, text) is None, p
    work = tmp_path / "w"
    work.mkdir()
    deck = b.write_input(_calc("SP"), work, structure=_cell(3), parent=None, job_name="job")[0]
    text = deck.read_text()
    assert b.claims_input(deck, text) and not crystal.claims_input(deck, text)
    assert b.calc_kind_of_input(deck, text) == "SP"
    assert codes.for_input(deck) is b


def test_fake_reads_its_output(dev_fakes, tmp_path):
    b = dev_fakes["fake"]
    s = _cell(3)
    calc = _calc("OPT")
    deck = b.write_input(calc, tmp_path, structure=s, parent=None, job_name="job")[0]
    out = b.output_for(deck)
    assert out == tmp_path / "job.out.json"
    _fake_output(out, energy_ev=-12.5, final_structure=s.to_dict(), fermi_ev=-3.25, calc={"calc_type": "OPT"})
    text = out.read_text()
    assert b.claims_output(out, out.read_bytes()[:codes.HEAD_BYTES]) and b.calc_kind_of_output(out, text) == "OPT"
    assert codes.for_output(out) is b
    assert b.classify(out) == ("completed", None)
    facts = b.facts(out)
    assert (facts.outcome, facts.calc_kind, facts.energy_ev) == (Outcome.COMPLETED, "OPT", -12.5)
    assert b.final_structure(out) == s and b.input_structure(deck) == s
    assert b.extract(out, "m1", "c1") == {"energy_ev": -12.5}
    fermi = b.fermi(out)
    assert (fermi.energy_ev, fermi.source) == (-3.25, "output")
    assert b.intent_from_input(deck) == intent_of(calc)
    assert b.kmesh_of(deck) is None and b.restart_artifacts(None) == [] and b.extractor_script() == ""
    missing = tmp_path / "missing.out.json"
    assert b.classify(missing) == ("unknown", None) and b.facts(missing).outcome is Outcome.UNKNOWN
    assert b.fermi(missing).source == "unknown" and b.final_structure(missing) is None


def test_write_and_refuse(dev_fakes, tmp_path):
    b = dev_fakes["fake"]
    opts = {"fake.cutoff": {"value": 50.0, "origin": "user"}}
    work = tmp_path / "sp"
    work.mkdir()
    paths = b.write_input(_calc("SP", {"options": opts}), work, structure=_cell(3), parent=None, job_name="job")
    assert [p.name for p in paths] == ["job.json"] and sorted(work.iterdir()) == paths
    deck = json.loads(paths[0].read_text())
    assert deck["options"] == opts and deck["mace_fake_code"] == "fake" and deck["parent"] is None
    assert deck["calc"]["calc_type"] == "SP" and Structure.from_dict(deck["structure"]) == _cell(3)
    one = tmp_path / "one"
    one.mkdir()
    with pytest.raises(RefusedError) as info:
        b.write_input(_calc("SP"), one, structure=_cell(1), parent=None, job_name="job")
    assert info.value.refusals[0].reason == "FAKE runs 3D and 2D cells only"
    assert list(one.iterdir()) == []                              # B3: refused before touching disk
    pbe = Intent(method=descriptor("PBE"))
    band = base.offer("fake", "BAND", _cell(3), pbe)
    assert isinstance(band, Refusal) and band.axis == "calc_type"
    assert band.reason.startswith("FAKE does not run ") and band.reason.endswith("(it runs: SP, OPT)")
    composite = base.offer("fake", "SP", _cell(3), Intent(method=descriptor("HSESOL3C")))
    assert isinstance(composite, Refusal) and composite.axis == "method", composite
    slab = base.offer("fake", "SP", _cell(2), pbe)
    assert isinstance(slab, base.Offer) and slab.dimensionality == 2 and slab.method == "PBE"


# --- 8: decision 58 ---------------------------------------------------------------------------------

@pytest.mark.parametrize("dev_fakes", [{"with_py": False}], indirect=True)
def test_decision_58(dev_fakes, monkeypatch, tmp_path):
    """The three development fakes (``fake_py`` is a test double outside decision 58) through every check of
    ``tests/test_defaults_overridable.py`` that applies to an optionspec batch code."""
    import secrets

    import test_defaults_overridable as d58
    monkeypatch.setattr(secrets, "randbelow", lambda n: 777)
    monkeypatch.setitem(d58.WRITE_FIXTURES, "fake",
                        ("SP", None, lambda work, paths: json.loads(paths[0].read_text())["options"]))
    for n in ("fake_md", "fake_mc"):
        monkeypatch.setitem(d58.WRITE_FIXTURES, n,
                            ("OPT", None, lambda work, paths: json.loads(paths[0].read_text())["options"]))
    b = dev_fakes["fake"]
    assert "fake_py" not in codes.names(include_hidden=True)
    assert not d58._in_process_exempt(b)
    checked = d58.optionspec_codes()
    assert set(devfakes.DEV_NAMES) <= set(checked)
    assert d58.uncovered("fake") == []
    d58.test_non_vacuity(None)
    d58.test_no_dead_controls(None)
    d58.test_crystal_only_and_table_only_settings(None)
    d58.test_derived_specs(None)
    per_code = {}
    counts = d58._four_surfaces(tmp_path, per_code=per_code)
    print("decision 58: checked %s; four surfaces %s" % (checked, counts))
    assert counts["done"] > 0
    # qe writes through the bundled families (FIX-W17, INT-W17 item 2): in the four surfaces here too, unless the
    # writer's ASE or spglib is missing (CI's main job)
    writable = all(importlib.util.find_spec(m) is not None for m in ("ase", "spglib"))
    assert not writable or per_code.get("qe", {}).get("done", 0) > 0, per_code


def test_options_and_offer_agree(dev_fakes):
    """CODES §7 O1 on domain D and O1' outside it, for ``fake`` over kinds, methods and periodicities."""
    stats = {"D": 0, "outside": 0, "offers": 0}
    for kind in ("SP", "OPT", "BAND"):
        for method in ("PBE", "PBESOL", "HSE06", "HSESOL3C"):
            for d in range(4):
                structure, intent = _cell(d), Intent(method=descriptor(method))
                verdict = base.offer("fake", kind, structure, intent)
                sel, ctx = selection_of("fake", kind, structure, intent, None)
                chosen, in_d = {}, True
                for a in AXES:
                    if getattr(sel, a) is None:
                        continue
                    hit = [ch for ch in base.options(sel.without(a), ctx=ctx)[a] if ch.value == getattr(sel, a)]
                    if hit:
                        chosen[a] = hit[0]
                    else:
                        in_d = False
                where = (kind, method, d, verdict)
                if not in_d:
                    assert isinstance(verdict, Refusal), where
                    stats["outside"] += 1
                    continue
                stats["D"] += 1
                assert isinstance(verdict, base.Offer) == all(ch.offered for ch in chosen.values()), where
                stats["offers"] += isinstance(verdict, base.Offer)
    assert stats["D"] and stats["offers"], stats


# --- 9: fake_py and G6 ------------------------------------------------------------------------------

def test_fake_py_and_the_g6_refusal(dev_fakes):
    py = dev_fakes["fake_py"]
    base.validate_capabilities(py.capabilities, py)
    assert py.capabilities.drive == "python" and base.has_facet(py, "python_driven")
    calc = CalculationSpec(method=MethodDescriptor("mlip", "fake-py-model"), calc_type="SP", code="fake_py")
    compile(py.script_for(calc), "<fake_py>", "exec")
    assert py.environment(None) == Path(sys.executable)
    module = re.compile(rb"\bfake_code\b")             # the module name, not the input mark "mace_fake_code"
    leaks = [str(p) for p in sorted((REPO_ROOT / "mace").rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts and module.search(p.read_bytes())]
    assert leaks == []
    assert codes.submission_refusal("crystal") is None
    want = Refusal(G6, axis="code", value="fake", code="fake", category="dev")
    assert codes.submission_refusal("fake") == want
    with pytest.raises(RefusedError) as info:
        dev_fakes["fake"].job_template("calc")
    assert info.value.refusals == (want,)
    with pytest.raises(RefusedError) as info:
        py.job_template("calc")
    assert info.value.refusals == (Refusal(G6, axis="code", value="fake_py", code="fake_py", category="dev"),)


@pytest.mark.parametrize("dev_fakes", [{"submittable": True}], indirect=True)
def test_submittable_fakes_have_no_refusal(dev_fakes):
    assert codes.entry("fake").submittable and codes.entry("fake_py").submittable
    assert codes.submission_refusal("fake") is None and codes.submission_refusal("fake_py") is None
    for b in dev_fakes.values():
        with pytest.raises(NotImplementedError):
            b.job_template("calc")


# --- 10: reset and isolation ------------------------------------------------------------------------

def test_switch_in_process_and_reset(monkeypatch):
    before = codes.names(include_hidden=True)
    monkeypatch.setenv(VAR, "1")
    codes._reset_dev_switch()
    try:
        assert codes.names()[-len(devfakes.DEV_NAMES):] == list(devfakes.DEV_NAMES)
        assert all(codes.entry(n).dev and not codes.entry(n).submittable for n in devfakes.DEV_NAMES)
        assert devfakes.register_all(codes.register) == []         # a second call registers nothing
    finally:
        monkeypatch.delenv(VAR)
        codes._reset_dev_switch()
    assert not [n for n in codes.names(include_hidden=True) if codes.entry(n).dev]
    assert codes.names(include_hidden=True) == before


def test_a_broken_fake_never_breaks_the_registry(monkeypatch, caplog):
    def broken(register, *, submittable=False):
        raise RuntimeError("no fake today")
    monkeypatch.setattr(devfakes, "register_all", broken)
    monkeypatch.setenv(VAR, "1")
    codes._reset_dev_switch()
    try:
        with caplog.at_level(logging.WARNING, logger="mace.codes"):
            assert "crystal" in codes.names() and "fake" not in codes.names(include_hidden=True)
            codes.entry("crystal")
        assert [r.getMessage() for r in caplog.records if "no fake today" in r.getMessage()] != []
        assert len([r for r in caplog.records if r.name == "mace.codes"]) == 1     # logged once
    finally:
        monkeypatch.delenv(VAR)
        codes._reset_dev_switch()


def test_fixture_teardown_left_the_registry_as_it_was():
    """Runs after every ``dev_fakes`` test of this module (file order)."""
    assert codes.names(include_hidden=True) == BEFORE
    assert not [n for n in codes.names(include_hidden=True) if codes.entry(n).dev]
