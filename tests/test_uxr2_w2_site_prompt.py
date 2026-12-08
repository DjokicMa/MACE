"""The per-site starting magnetization (U-444, F3-80): the sites before the question, the question before the uniform
value, an example in the question, and the uniform value's refusal by its label.

The question stays one static prompt (CODES §10.2 S1: ``tui_known_questions`` builds its patterns without a
structure); "  Sites: Ni1, Ni2, O1" is a line of its own before it, printed only when the run has a structure.
``mace_cli`` as a subprocess through ``answer_driver`` (n at the defaults gate, y at Method's Advanced gate).
"""
import re
import shutil

from mace import codes
from mace.codes import cli, schema
from mace.core.selection import PartialSelection

from test_cli_code_qe import REPO_ROOT, _ase, child_env, driven

NIO = REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"
PER_SITE = ("QE starting magnetization per element or site (for example Ni1=0.6,Ni2=-0.6) "
            "[Not set: from the file's moments, else Starting magnetization]: ")


def _walk(tmp_path, uniform=None):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(NIO, work / NIO.name)
    sel = PartialSelection(code="qe", calc_type="SP", dimensionality=3, extra={"method_class": "dft"})
    specs = tuple(s for s in schema.specs_for(sel) if s.key != "calc_type")
    layout = codes.get("qe").prompt_layout(sel)
    known = schema.tui_known_questions(specs, label="QE", layout=layout) + list(cli.axis_regexes("QE").values())
    rx = schema.layout_regexes("QE", layout)
    rules = [{"match": rx["defaults"], "answer": "n"}, {"match": rx["expert:method"], "answer": "y"}]
    if uniform is not None:
        rules.insert(0, {"match": r"QE starting magnetization \[[^\n]*\]: $", "answer": uniform, "once": True})
    return driven(child_env(tmp_path), tmp_path, rules, known, "convert", "--code", "qe", "--calc-type", "SP",
                  NIO.name, cwd=work)


def test_the_sites_then_the_per_site_question_then_the_uniform_value(tmp_path):
    proc, tr = _walk(tmp_path)
    assert tr is not None and not tr.get("error"), (proc.stderr[-3000:], tr and tr.get("error"))
    out = proc.stdout
    # the line follows the gate's prompt on the screen (a piped answer is not echoed)
    assert re.search(r"  Sites: Ni\d?, Ni\d?, O\d?\n" + re.escape(PER_SITE), out), out[-6000:]
    assert out.index(PER_SITE) < out.index("QE starting magnetization [0.1]: ")


def test_the_uniform_value_refused_by_its_label(tmp_path):
    proc, tr = _walk(tmp_path, uniform="Ni1=0.5")
    assert "Starting magnetization must be a number (you typed 'Ni1=0.5').\n" in proc.stdout, proc.stdout[-4000:]


def test_the_prompt_is_matched_by_its_own_pattern_only():
    sel = PartialSelection(code="qe", calc_type="SP", dimensionality=3, extra={"method_class": "dft"})
    specs = schema.specs_for(sel)
    spec = next(s for s in specs if s.key == "qe.starting_magnetization")
    assert schema._prompt(spec, "QE", None) == PER_SITE
    assert re.search(schema._regex(spec, "QE"), PER_SITE)
    schema._collision_check(specs, "QE", codes.get("qe").prompt_layout(sel))
