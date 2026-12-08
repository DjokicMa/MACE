"""The generated prompts of the development fake codes, driven by ``answer_driver`` through the
dev-switch entry ``python -m mace.codes.devfakes ask`` (CODES §10.1-10.2, §6 G4-G5; SPEC decision 54).

One run, three routes: the TUI (``answer_driver`` answering the prompts by the rules ``schema``
builds), the CLI flags (``schema.add_arguments`` + ``values_from_namespace``) and the direct plan
values. All three resolve to the same values. ``b`` goes back one answered prompt (decision 54); the
rules answer by text and cannot express it, so it is driven through the entry's stdin.

``tests/conftest.py`` drops the switch variable from the test process; it goes to the children only.
The ``mace_cli`` route (QL-H1b): ``mace convert --code <fake>`` asks the same generated prompts; ``CASES`` rerun
through it (``test_mace_cli_route``), and its saved options hold the same typed values.
"""
# Private helpers of ``mace.codes.schema`` this module reads (QL-H1b: keep them or give a public form):
# ``_thaw`` (frozen values to JSON), ``_flag`` (a spec's CLI flag), ``_regex`` (a prompt's anchored regex)
# and ``_prompt`` (a prompt as ``ask`` prints it).
import argparse
import json
import os
import re
import subprocess
import sys

import pytest

from fake_code import dev_fakes  # noqa: F401 (a fixture)
from helpers import REPO_ROOT, minimal_env
from mace.codes import schema
from mace.core.selection import PartialSelection

VAR = "MACE_DEV_FAKE_CODES"
ENTRY = REPO_ROOT / "mace" / "codes" / "devfakes" / "__main__.py"
DRIVER = REPO_ROOT / "mace" / "gui" / "answer_driver.py"
MACE_CLI = REPO_ROOT / "mace_cli"
# the mace_cli route of a case: ``mace convert --code <code> --calc-type <calc>`` on a 3D P1 CIF (the axis questions
# answered by flags; no fake has a prompt layout, so ``ask`` walks the specs as the entry does)
MACE_CLI_ROUTE = ("--no-banner", "convert", "--code", "{code}", "--calc-type", "{calc}", "--dimensionality", "3", "x.cif")
CIF = """data_x
_symmetry_space_group_name_H-M 'P 1'
_cell_length_a 4.0
_cell_length_b 4.0
_cell_length_c 4.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.0 0.0 0.0
C2 C 0.5 0.5 0.5
"""

# (code, calc, method class, dimensionality); CRYSTAL is never a case (its schema is legacy, CODES A1).
# No 2D case: no fake's spec list depends on dimensionality (test_spec_list_depends_on_dimensionality).
CASES = [
    ("fake", "SP", "dft", None),
    ("fake", "OPT", "dft", None),
    ("fake_md", "MD", "forcefield", None),
    ("fake_mc", "MC", "forcefield", None),
    ("fake_mc", "OPT", "forcefield", None),
]
# values a spec has no default for; they make the Expert gate and the MC questions answerable
EXTRA = {
    ("fake", "SP"): {"fake.cutoff": 6.0},
    ("fake", "OPT"): {"fake.cutoff": 6.0},
    ("fake_mc", "MC"): {"mc.temperature": 300.0, "mc.pressure": 1.0, "mc.steps": 200},
}


def _ident(case):
    code, calc, _, dim = case
    return "%s-%s%s" % (code, calc, "" if dim is None else "-%dD" % dim)


def _setup(dev_fakes, case):
    code, calc, cls, dim = case
    backend = dev_fakes[code]
    sel = PartialSelection(code=code, calc_type=calc, dimensionality=dim, extra={"method_class": cls})
    return backend, sel, schema.specs_for(sel)


def _run(case, *, rules=None, known=(), stdin="", tmp_path=None, driver=True, max_prompts=None):
    """The entry in a child with the switch on; through ``answer_driver`` when ``driver``."""
    code, calc, cls, dim = case
    env = minimal_env()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env[VAR] = "1"
    args = ["ask", code, calc, "--method-class", cls] + ([] if dim is None else ["--dimensionality", str(dim)])
    transcript = None
    if driver:
        transcript = tmp_path / ("transcript-%s.json" % _ident(case))
        spec = {"rules": list(rules or []), "known": list(known)}
        if max_prompts:
            spec["max_prompts"] = max_prompts
        rules_path = tmp_path / ("rules-%s.json" % _ident(case))
        rules_path.write_text(json.dumps(spec), encoding="utf-8")
        cmd = [sys.executable, str(DRIVER), str(rules_path), str(transcript), str(ENTRY)] + args
    else:
        cmd = [sys.executable, str(ENTRY)] + args
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, input=stdin, capture_output=True, text=True,
                          timeout=120)
    got = None
    if proc.returncode == 0:
        got = json.loads(proc.stdout.strip().splitlines()[-1])
    tr = json.loads(transcript.read_text(encoding="utf-8")) if transcript and transcript.exists() else None
    return proc, got, tr


def _json(value):
    return json.loads(json.dumps(schema._thaw(value), sort_keys=True))


def _want(specs, sel, case):
    """The deterministic target: a changed value for each visible choice, bool and number spec; a
    choice takes the first offered value (``to_form_json``'s ``offered``) that is not the default."""
    resolved, _ = schema.validate_with_origins(specs, {}, sel)
    offered = {f["key"]: [c["value"] for c in f["choices"] if c["offered"]]
               for f in schema.to_form_json(specs, sel)["fields"] if f["choices"] is not None}
    want = {}
    for spec in specs:
        if spec.key not in resolved:
            continue
        default = resolved[spec.key].value
        if spec.type == "choice":
            want[spec.key] = next(c for c in offered[spec.key] if c != default)
        elif spec.type == "bool":
            want[spec.key] = not default
        elif spec.type in ("int", "float") and default is not None:
            doubled = default * 2
            _, refusals = schema.validate(specs, {**want, spec.key: doubled}, sel, source="plan")
            want[spec.key] = default if refusals else doubled
    want.update(EXTRA.get(case[:2], {}))
    values, refusals = schema.validate(specs, want, sel, source="plan")
    assert not refusals, (case, [r.reason for r in refusals])
    return want


def _flags(specs, want):
    out = []
    by_key = {s.key: s for s in specs}
    for key, value in want.items():
        spec = by_key[key]
        flag = schema._flag(spec)
        if spec.type == "bool":
            out.append(flag if value else "--no-" + flag[2:])
        else:
            out += [flag, str(value)]
    return out


@pytest.mark.parametrize("case", CASES, ids=_ident)
def test_tui_matches_cli_flags(dev_fakes, tmp_path, case):
    backend, sel, specs = _setup(dev_fakes, case)
    want = _want(specs, sel, case)
    assert want, case
    rules = schema.tui_answer_rules(specs, want, label=backend.label)
    known = schema.tui_known_questions(specs, label=backend.label)       # Enter for the questions not in want
    proc, got, tr = _run(case, rules=rules, known=known, tmp_path=tmp_path)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr["error"])
    assert tr["error"] is None and sum(q["rule"] is not None for q in tr["questions"]) >= len(want), tr
    # (b) the CLI flags of the same run
    parser = argparse.ArgumentParser()
    schema.add_arguments(parser, specs)
    typed = schema.values_from_namespace(parser.parse_args(_flags(specs, want)), specs)
    cli, refusals = schema.validate(specs, typed, sel, source="cli")
    assert not refusals, [r.reason for r in refusals]
    # (c) the plan values
    plan, refusals = schema.validate(specs, want, sel, source="plan")
    assert not refusals, [r.reason for r in refusals]
    assert got["typed"] == _json(want), (got["typed"], want)
    assert got["values"] == _json(cli) == _json(plan), case
    print("%s: %d questions, typed %s" % (_ident(case), len(tr["questions"]), sorted(want)))


@pytest.mark.parametrize("case", CASES, ids=_ident)
def test_tui_defaults(dev_fakes, tmp_path, case):
    backend, sel, specs = _setup(dev_fakes, case)
    known = schema.tui_known_questions(specs, label=backend.label)
    proc, got, tr = _run(case, rules=[], known=known, tmp_path=tmp_path)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr["error"])
    assert got["typed"] == {} and all(q["answer"] == "" and q["known"] is not None for q in tr["questions"]), tr
    plan, refusals = schema.validate(specs, {}, sel, source="plan")
    assert not refusals and got["values"] == _json(plan), case


def _run_mace_cli(case, label, *, rules, known, tmp_path):
    """``MACE_CLI_ROUTE`` of ``case`` under ``answer_driver`` with the switch on in the child: (process, the typed
    values of the saved options file, transcript). The save question is answered by Enter (yes)."""
    pytest.importorskip("ase")
    from mace.codes import cli
    code, calc, _, _ = case
    work = tmp_path / "cli"
    work.mkdir()
    (work / "x.cif").write_text(CIF, encoding="utf-8")
    env = minimal_env()
    env[VAR] = "1"
    env["HOME"] = str(tmp_path)
    spec = {"rules": list(rules), "known": list(known) + list(cli.axis_regexes(label).values())}
    rules_path = tmp_path / ("cli-rules-%s.json" % _ident(case))
    rules_path.write_text(json.dumps(spec), encoding="utf-8")
    transcript = tmp_path / ("cli-transcript-%s.json" % _ident(case))
    args = [a.format(code=code, calc=calc) for a in MACE_CLI_ROUTE]
    proc = subprocess.run([sys.executable, str(DRIVER), str(rules_path), str(transcript), str(MACE_CLI)] + args,
                          cwd=str(work), env=env, capture_output=True, text=True, timeout=120)
    tr = json.loads(transcript.read_text(encoding="utf-8")) if transcript.exists() else None
    saved = work / cli.OPTIONS_FILE.format(code=code)
    typed = json.loads(saved.read_text(encoding="utf-8"))["values"] if saved.exists() else None
    return proc, typed, tr


@pytest.mark.parametrize("answers", ("changed", "defaults"))
@pytest.mark.parametrize("case", CASES, ids=_ident)
def test_mace_cli_route(dev_fakes, tmp_path, case, answers):
    """``CASES`` through ``mace convert --code``: the same rules give the same typed values as the entry, and Enter
    everywhere types nothing."""
    backend, sel, specs = _setup(dev_fakes, case)
    want = _want(specs, sel, case) if answers == "changed" else {}
    rules = schema.tui_answer_rules(specs, want, label=backend.label) if want else []
    known = schema.tui_known_questions(specs, label=backend.label)
    proc, typed, tr = _run_mace_cli(case, backend.label, rules=rules, known=known, tmp_path=tmp_path)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr["error"])
    assert tr["error"] is None, tr
    assert typed == _json(want), (typed, want)
    if not want:
        assert all(q["answer"] == "" and q["known"] is not None for q in tr["questions"]), tr


# --- back navigation (decision 54) ----------------------------------------------------------------

MD = ("fake_md", "MD", "forcefield", None)
SP = ("fake", "SP", "dft", None)


def test_back_navigation_changes_the_answer():
    proc, got, _ = _run(MD, stdin="350\nb\n400\n" + "\n" * 9, driver=False)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert got["typed"] == {"md.temperature": 400.0} and got["values"]["md.temperature"] == 400.0, got


def test_back_at_first_prompt():
    proc, got, _ = _run(MD, stdin="b\n350\n" + "\n" * 9, driver=False)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "nothing to go back to" in proc.stdout and got["typed"] == {"md.temperature": 350.0}, proc.stdout


def test_back_at_expert_gate():
    # six ordinary prompts, then the gate: b returns to the last one (kmesh.spacing), which is asked again
    proc, got, _ = _run(SP, stdin="\n" * 6 + "b\n0.2\nn\n", driver=False)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert got["typed"] == {"kmesh.spacing": 0.2}, got


def test_driver_passes_back(dev_fakes, tmp_path):
    backend, sel, specs = _setup(dev_fakes, MD)
    known = schema.tui_known_questions(specs, label=backend.label)
    timestep = next(s for s in specs if s.key == "md.timestep")
    rules = [{"match": schema._regex(timestep, backend.label), "answer": "b", "once": True}]
    rules += schema.tui_answer_rules(specs, {"md.temperature": 350.0, "md.timestep": 2.0}, label=backend.label)
    proc, got, tr = _run(MD, rules=rules, known=known, tmp_path=tmp_path)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr["error"])
    answers = [q["answer"] for q in tr["questions"]]
    assert answers[:4] == ["350.0", "b", "350.0", "2.0"], answers
    assert got["typed"] == {"md.temperature": 350.0, "md.timestep": 2.0}, got


def test_driver_stops_on_unknown_question(dev_fakes, tmp_path):
    backend, sel, specs = _setup(dev_fakes, MD)
    want = {"md.temperature": 350.0, "md.timestep": 2.0}
    timestep = next(s for s in specs if s.key == "md.timestep")
    rules = [r for r in schema.tui_answer_rules(specs, want, label=backend.label)
             if r["match"] != schema._regex(timestep, backend.label)]
    proc, got, tr = _run(MD, rules=rules, known=[], tmp_path=tmp_path)
    assert proc.returncode == 3 and got is None, proc.stderr[-3000:]
    assert "a question Setup does not know" in tr["error"], tr
    # the question it stopped on is the removed one: its prompt text in the error, its regex on the prompt
    asked = schema._prompt(timestep, backend.label, None).split("[")[0]
    assert asked + "[" in tr["error"], (asked, tr["error"])
    assert re.search(schema._regex(timestep, backend.label), tr["questions"][-1]["prompt"]), tr["questions"][-1]


def test_switch_is_child_only(dev_fakes, tmp_path):
    """A tripwire: true by construction (``tests/conftest.py`` drops the variable from this process); it
    fails if a later change lets the switch leak from a child into the test process."""
    assert VAR not in os.environ
    proc, got, _ = _run(MD, stdin="\n" * 10, driver=False)
    assert proc.returncode == 0 and got["code"] == "fake_md", proc.stderr[-3000:]
    assert VAR not in os.environ


# --- dimensionality (REV-code P8-I minor 1) --------------------------------------------------------

@pytest.mark.xfail(strict=True, raises=AssertionError, reason="no fake's specs depend on dimensionality")
def test_spec_list_depends_on_dimensionality(dev_fakes):
    """A 2D (or 0D/1D) case adds a prompt run only if some fake's visible spec list differs from its 3D
    one. None does in 1.1.7 (``fake`` SP shows the same specs, k-mesh included, for 0D to 3D), so this is
    a strict xfail: when a fake gains one, it passes, fails as XPASS, and that case goes into CASES."""
    def visible(case, dim):
        _, sel, specs = _setup(dev_fakes, case[:3] + (dim,))
        resolved, _ = schema.validate_with_origins(specs, {}, sel)
        return [s.key for s in specs if s.key in resolved]
    differ = [(_ident(c), d) for c in CASES for d in (2, 0, 1) if visible(c, d) != visible(c, 3)]
    assert differ, "the 0D, 1D and 2D spec lists equal the 3D one for every case"
