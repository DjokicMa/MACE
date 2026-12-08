"""``schema.ask``'s layout features (QL-H1b §1.3, §1.5; CODES §10.2; QE_PARITY.md §3.2; round 27 item 4, ruling 9,
decision 54), in-process with a scripted ``read``/``write``.

``layout=None`` is today's walk for every fake (the prompts ``tests/test_schema_tui.py`` drives are the same); QE's
layout asks the sections in ``SECTIONS`` order, one expert gate per section with advanced specs, the Yes route, the
spin gate and the merged "what to optimize" question, whose answer writes ``opt.cell_relax``/``qe.cell_only``/
``qe.cell_dofree`` as typed values; "b" goes back across a gate and across the merged question.
"""
import re

import pytest

from fake_code import dev_fakes  # noqa: F401 (a fixture)
from mace import codes
from mace.codes import schema
from mace.core.selection import PartialSelection

SEL = PartialSelection(code="qe", calc_type="OPT", dimensionality=3, extra={"method_class": "dft"})


class Script:
    """``read``/``write`` for ``ask``: answers by prompt regex (first match, each used once when ``once``), else Enter;
    every prompt and printed line kept."""

    def __init__(self, answers=(), queue=()):
        self.answers = list(answers)
        self.queue = list(queue)
        self.prompts, self.lines = [], []

    def read(self, prompt):
        self.prompts.append(prompt)
        if len(self.prompts) > 400:
            raise AssertionError("too many prompts")
        if self.queue:
            return self.queue.pop(0)
        for i, (rx, answer) in enumerate(self.answers):
            if re.search(rx, prompt):
                return answer
        return ""

    def write(self, text):
        self.lines.append(str(text))


def qe_case(**over):
    sel = PartialSelection(**{**dict(code="qe", calc_type="OPT", dimensionality=3, extra={"method_class": "dft"}),
                              **over})
    specs = tuple(s for s in schema.specs_for(sel) if s.key != "calc_type")
    return sel, specs, codes.get("qe").prompt_layout(sel)


def run(specs, sel, layout, script, label="QE", values=None):
    return schema.ask(specs, sel, label=label, values=values or {"method.functional": "PBE"}, read=script.read,
                      write=script.write, layout=layout)


@pytest.mark.parametrize("code,calc,cls", [("fake", "SP", "dft"), ("fake", "OPT", "dft"),
                                           ("fake_md", "MD", "forcefield"), ("fake_mc", "MC", "forcefield")])
def test_no_layout_is_todays_walk(dev_fakes, code, calc, cls):
    sel = PartialSelection(code=code, calc_type=calc, extra={"method_class": cls})
    specs = schema.specs_for(sel)
    a, b = Script(), Script()
    assert schema.ask(specs, sel, label="X", read=a.read, write=a.write) == \
        schema.ask(specs, sel, label="X", read=b.read, write=b.write, layout=None)
    assert a.prompts == b.prompts and a.lines == b.lines
    assert not any("use these default" in p for p in a.prompts)


def test_banner_and_yes_route():
    sel, specs, layout = qe_case()
    s = Script([(schema.layout_regexes("QE", layout)["defaults"], "y")])
    typed = run(specs, sel, layout, s)
    assert typed == {}
    rx = schema.layout_regexes("QE", layout)
    assert re.search(rx["defaults"], s.prompts[0])
    by_key = {sp.key: sp for sp in specs}
    asked = s.prompts[1:]
    yes = [k for k in layout.yes_keys if k in by_key]
    # a list of >= 2 groups is two questions, its category then its choice (UX-1 §1.7; the family's two groups)
    want = [rx for k in yes for rx in ([schema._category_regex(by_key[k], "QE")] if schema._grouped(by_key[k]) else [])
            + [schema._regex(by_key[k], "QE")]]
    assert len(asked) == len(want)
    assert all(re.search(r, p) for r, p in zip(want, asked))
    assert "QE settings MACE sets or you changed:" in s.lines        # UX-1 §1.5, copied
    assert any(line.strip().startswith(schema._text(by_key["spin.polarized"]) + ":") for line in s.lines)


def _section_of_prompt(prompt, specs, layout):
    rx = schema.layout_regexes("QE", layout)
    for key, r in rx.items():
        if re.search(r, prompt):
            return key
    if re.search(schema._key_regex("QE"), prompt):
        return "loop:pw_keys"
    for sp in specs:
        if re.search(schema._regex(sp, "QE"), prompt) or schema._grouped(sp) and re.search(
                schema._category_regex(sp, "QE"), prompt):
            return sp.key
    raise AssertionError(prompt)


def test_custom_route_section_order_and_gates():
    sel, specs, layout = qe_case()
    rx = schema.layout_regexes("QE", layout)
    s = Script([(rx["defaults"], "n")] +
               [(r, "y") for k, r in rx.items() if k.startswith("expert:")])
    run(specs, sel, layout, s)
    ids = [_section_of_prompt(p, specs, layout) for p in s.prompts]
    sections = [sec for sec, _ in layout.sections]
    seen = []
    for i in ids[1:]:
        sec = i.split(":", 1)[1] if i.startswith(("expert:", "defaults:", "loop:")) else (
            [m.section for m in layout.merged if "merged:" + m.id == i]
            or [q.section for q in layout.questions if "display:" + q.id == i] or [layout.section_of.get(i)])[0]
        if not seen or seen[-1] != sec:
            seen.append(sec)
    assert seen == [sec for sec in sections if sec in seen]          # sections in SECTIONS order, each once
    for sec in seen:
        gate = "expert:" + sec
        if gate in ids:
            after = ids[ids.index(gate) + 1:]
            basics = [i for i in after if layout.section_of.get(i) == sec and not layout.advanced.get(i, False)
                      and not i.startswith(("expert:", "merged:", "display:"))]
            assert basics == [], (sec, basics)                        # basic before advanced
    assert len(set(r for k, r in rx.items() if k.startswith("expert:"))) == len([k for k in rx if k.startswith("expert:")])


@pytest.mark.parametrize("label,want", [
    ("Atoms only", {"opt.cell_relax": False}),
    ("Cell and atoms", {"opt.cell_relax": True, "qe.cell_dofree": "all"}),
    ("Cell only", {"opt.cell_relax": True, "qe.cell_only": True}),
    ("Cell shape and atoms (constant volume)", {"opt.cell_relax": True, "qe.cell_dofree": "shape"})])
def test_merged_question_writes_typed_values(label, want):
    sel, specs, layout = qe_case()
    (m,) = [m for m in layout.merged if m.id == "opt.what"]
    number = [lab for lab, _ in m.choices(3)].index(label) + 1
    rx = schema.layout_regexes("QE", layout)
    s = Script([(rx["defaults"], "n"), (rx["merged:opt.what"], str(number))])
    typed = run(specs, sel, layout, s)
    assert {k: typed[k] for k in m.keys if k in typed} == want


def test_back_across_a_gate_and_the_merged_question():
    sel, specs, layout = qe_case()
    rx = schema.layout_regexes("QE", layout)
    # n at the first gate; "b" at the first question after it goes back to the gate (asked again: y ends the walk)
    s = Script(queue=["n", "b", "y"])
    run(specs, sel, layout, s)
    assert sum(1 for p in s.prompts if re.search(rx["defaults"], p)) == 2
    # the merged question answered "atoms only", then "b" at the next question undoes it
    (m,) = [m for m in layout.merged if m.id == "opt.what"]
    one = str([lab for lab, _ in m.choices(3)].index("Atoms only") + 1)
    seq = Script([(rx["defaults"], "n")])
    seen = {"merged": 0}

    def read(prompt):
        seq.prompts.append(prompt)
        if re.search(rx["defaults"], prompt):
            return "n"
        if re.search(rx["merged:opt.what"], prompt):
            seen["merged"] += 1
            return one if seen["merged"] == 1 else ""
        if seen["merged"] == 1 and "b_done" not in seen:
            seen["b_done"] = True
            return "b"
        return ""
    typed = schema.ask(specs, sel, label="QE", values={"method.functional": "PBE"}, read=read, write=seq.write,
                       layout=layout)
    assert seen["merged"] == 2 and "opt.cell_relax" not in typed


def test_first_prompt_back_out():
    """A layout with ``back_out`` raises ``GoBack`` for "b" at its first prompt (the CLI's axis questions come
    before it); without it, "nothing to go back to"."""
    import dataclasses
    sel, specs, layout = qe_case()
    s = Script(queue=["b", "y"])
    run(specs, sel, layout, s)
    assert "nothing to go back to" in s.lines
    with pytest.raises(schema.GoBack):
        run(specs, sel, dataclasses.replace(layout, back_out=True), Script(queue=["b"]))


@pytest.mark.parametrize("code,cls", [("qe", "dft"), ("lammps", "forcefield")])
def test_collision_check_passes_for_both_layouts(code, cls):
    sel = PartialSelection(code=code, calc_type="OPT", dimensionality=3, extra={"method_class": cls})
    specs = tuple(s for s in schema.specs_for(sel) if not schema.asked_elsewhere(s))   # the magnetic set: its flow
    layout = codes.get(code).prompt_layout(sel)
    schema._collision_check(specs, codes.get(code).label, layout)
    known = schema.tui_known_questions(specs, label=codes.get(code).label, layout=layout)
    assert len(known) == len(set(known))


def test_lammps_layout_c5():
    sel = PartialSelection(code="lammps", calc_type="OPT", dimensionality=3, extra={"method_class": "forcefield"})
    specs = schema.specs_for(sel)
    layout = codes.get("lammps").prompt_layout(sel)
    assert [sec for sec, _ in layout.sections] == ["structure", "method", "optimization", "md"]      # UX-3 §1
    m = layout.merged[0]                 # LMP-SET1: Convergence is the second merged question
    assert [lab for lab, _ in m.choices(3)] == ["Atoms only", "Cell and atoms"]
    assert [lab for lab, _ in m.choices(2)] == ["Atoms only", "In-plane cell and atoms"]
    rx = schema.layout_regexes("LAMMPS", layout)
    s = Script([(rx["defaults"], "n"), (rx["merged:lammps.box_relax"], "2")])
    typed = schema.ask(specs, sel, label="LAMMPS", read=s.read, write=s.write, layout=layout)
    assert typed.get("lammps.box_relax") is True


def test_answer_rules_with_a_layout():
    sel, specs, layout = qe_case()
    values = {"opt.cell_relax": False, "spin.polarized": False, "qe.mixing_beta": 0.3}
    rules = schema.tui_answer_rules(specs, values, label="QE", layout=layout)
    known = schema.tui_known_questions(specs, label="QE", layout=layout)

    def read(prompt):
        for r in rules:
            if re.search(r["match"], prompt, re.I | re.S):
                return r["answer"] if "answer" in r else str(menu.index(r["choose"]) + 1)
        assert any(re.search(k, prompt, re.I | re.S) for k in known), prompt
        return ""
    menu = []

    def write(text):
        m = re.match(r"\s+(\d+): (.*)$", str(text))
        if m:
            if m.group(1) == "1":
                del menu[:]
            menu.append(m.group(2))
    typed = schema.ask(specs, sel, label="QE", values={"method.functional": "PBE"}, read=read, write=write,
                       layout=layout)
    assert {k: typed.get(k) for k in values} == values
