"""The generic layout and display additions of UX-2 (orchestrator grants G1-G10 on UX-2's stop; ``codes/schema.py``,
``codes/labels.py``), each through QE, the one code that uses them, in-process.

Every expected text is copied from UX-2 §1 (``briefs/UX/UX-2.md``); each number carries its V2 source:
INPUT_PW 7.5 (https://www.quantum-espresso.org/Doc/INPUT_PW.html#<keyword>), a ``deviations.py`` row or a hand
calculation written out. Display only: ``resolve_default``'s value, origin and note are checked unchanged.
"""
import re

import pytest

from mace import codes
from mace.codes import labels, schema
from mace.codes.qe import capabilities as caps
from mace.core.selection import PartialSelection
from mace.core.units import RY_TO_EV


class Script:
    """Answers in order (Enter after the queue), every prompt and printed line kept."""

    def __init__(self, queue=(), answers=()):
        self.queue, self.answers = list(queue), list(answers)
        self.prompts, self.lines = [], []

    def read(self, prompt):
        self.prompts.append(prompt)
        assert len(self.prompts) < 400, "too many prompts"
        for i, (rx, answer) in enumerate(self.answers):
            if re.search(rx, prompt):
                self.answers.pop(i)
                return answer
        return self.queue.pop(0) if self.queue else ""

    def write(self, text):
        self.lines.append(str(text))


def qe(kind="SP", dim=3):
    sel = PartialSelection(code="qe", calc_type=kind, dimensionality=dim, extra={"method_class": "dft"})
    specs = tuple(s for s in schema.specs_for(sel) if s.key != "calc_type")
    return sel, specs, codes.get("qe").prompt_layout(sel)


def walk(kind, script, values=None, dim=3):
    sel, specs, layout = qe(kind, dim)
    typed = schema.ask(specs, sel, label="QE", values=values or {"method.functional": "PBE"}, read=script.read,
                       write=script.write, layout=layout)
    return typed, layout


def custom(layout, *more):
    rx = schema.layout_regexes("QE", layout)
    return [(rx["defaults"], "n")] + list(more)


def lines_before(script, rx):
    """The printed lines of the list asked at the first prompt matching ``rx``."""
    i = next(n for n, p in enumerate(script.prompts) if re.search(rx, p))
    return script.prompts[i]


# --- G1: merged controls numbered from 0, Custom… asks its keys, a grayed choice -----------------------------------

def test_g1_scf_tolerances_from_zero_and_custom():
    _, _, layout = qe("SP")
    rx = schema.layout_regexes("QE", layout)
    s = Script(answers=custom(layout, (rx["merged:scf.tolerances"], "4"),
                              (schema._regex(next(sp for sp in qe("SP")[1] if sp.key == "scf.energy_tol"), "QE"),
                               "1e-8")))
    typed, _ = walk("SP", s)
    # V2: INPUT_PW 7.5 conv_thr 1.D-6 Ry (https://www.quantum-espresso.org/Doc/INPUT_PW.html#conv_thr) × the SP
    # scf.energy_tol rows of deviations.py (Loose none, Standard 0.1, Tight 0.001, VeryTight 1e-5)
    i = s.lines.index("  0: Loose (1e-6 Ry)")
    assert s.lines[i:i + 5] == ["  0: Loose (1e-6 Ry)", "  1: Standard (1e-7 Ry)", "  2: Tight (1e-9 Ry)",
                                "  3: Very tight (1e-11 Ry)", "  4: Custom…"]
    assert any(p == "Select QE SCF tolerances (0-4) [Standard (1e-7 Ry)]: " for p in s.prompts)
    # the typed tolerance in Ry, stored in eV (1e-8 Ry × RY_TO_EV), the tier not typed
    assert typed["scf.energy_tol"] == pytest.approx(1e-8 * RY_TO_EV, rel=1e-12) and "scf.tier" not in typed


def test_g1_opt_convergence_lines():
    _, _, layout = qe("OPT")
    s = Script(answers=custom(layout))
    walk("OPT", s)
    # V2: INPUT_PW 7.5 forc_conv_thr 1.0D-3 Ry/bohr and etot_conv_thr 1.0D-4 Ry
    # (https://www.quantum-espresso.org/Doc/INPUT_PW.html#forc_conv_thr, #etot_conv_thr) × deviations.py's opt
    # tier rows; Tight forces 1e-3 × 0.3 = 3e-4 (round 52 Q4 (a), CODE_DEVIATIONS["qe"])
    i = s.lines.index("  0: Loose (forces 0.003 Ry/bohr, energy 0.001 Ry)")
    assert s.lines[i:i + 5] == ["  0: Loose (forces 0.003 Ry/bohr, energy 0.001 Ry)",
                                "  1: Standard (forces 0.001 Ry/bohr, energy 1e-4 Ry)",
                                "  2: Tight (forces 3e-4 Ry/bohr, energy 1e-5 Ry)",
                                "  3: Very tight (forces 1e-4 Ry/bohr, energy 1e-6 Ry)", "  4: Custom…"]


def test_g1_grayed_choice_reasks_with_its_reason():
    """A hybrid OPT (HSE06): "Atoms only" is the default, 2-4 grayed with the caption; 2 is asked again after the
    full reason (caps.R21)."""
    _, _, layout = qe("OPT")
    rx = schema.layout_regexes("QE", layout)
    s = Script(answers=custom(layout, (rx["merged:opt.what"], "2")))
    typed, _ = walk("OPT", s, values={"method.functional": "HSE06"})
    assert "  2: Cell and atoms (not available: hybrid stresses in Quantum ESPRESSO do not match the energy)" in s.lines
    assert "Cell and atoms is not available: " + caps.R21 in s.lines
    asked = [p for p in s.prompts if re.search(rx["merged:opt.what"], p)]
    assert len(asked) == 2 and asked[0] == "Select QE what to optimize (1-4) [Atoms only]: "
    assert "opt.cell_relax" not in typed


def test_g1_answer_rules_choose_custom_for_a_typed_tolerance():
    sel, specs, layout = qe("SP")
    rules = schema.tui_answer_rules(specs, {"scf.energy_tol": 1e-8 * RY_TO_EV}, label="QE", layout=layout)
    rx = schema.layout_regexes("QE", layout)
    assert {"match": rx["merged:scf.tolerances"], "choose": "Custom…"} in rules


# --- G2: a literal-default mirror reads as MACE's -------------------------------------------------------------------

def test_g2_mirror_default_lines():
    sel, specs, _ = qe("SP")
    form = schema.to_form_json(specs, sel)
    line = {f["key"]: f["default"]["line"] for f in form["fields"]}
    assert line["method.functional"] == "Default Hybrid 4 - HSE06 · MACE (pw.x: from the pseudopotentials)"
    assert line["method.dispersion"] == "Default 2 - D3(BJ) · MACE (pw.x: None)"
    by_key = {s.key: s for s in specs}
    r = schema.resolve_default(by_key["method.functional"], code="qe", selection=sel)
    assert (r.value, r.origin, r.note) == ("HSE06", "manual", "")          # the stored default is untouched


# --- G3: aliases accepted, never listed -----------------------------------------------------------------------------

def test_g3_aliases_taken_not_listed():
    sel, specs, _ = qe("SP")
    by_key = {s.key: s for s in specs}
    diag = by_key["qe.diagonalization"]
    assert "ParO" not in diag.choices and not any("same as" in lab for lab in diag.choice_labels)
    assert schema.coerce(diag, "ParO", source="cli") == "paro"
    assert schema.coerce(diag, "rmm-paro", source="plan") == "rmm-davidson"
    assert schema.coerce(by_key["qe.smearing"], "cold", source="gui") == "marzari-vanderbilt"
    with pytest.raises(ValueError):
        schema.coerce(diag, "nonsense", source="cli")


# --- G4: a value the writer resolves, shown before it is written ---------------------------------------------------

def test_g4_pseudo_family_from_the_site(monkeypatch):
    from mace.codes.qe import pseudo
    monkeypatch.setattr(pseudo, "site_values", lambda: {"default_pseudo_family": "pseudodojo-nc-sr-pbe-0.5"})
    sel, specs, _ = qe("SP")
    form = schema.to_form_json(specs, sel)
    (f,) = [f for f in form["fields"] if f["key"] == "qe.pseudo_family"]
    assert f["default"]["line"] == "Default PseudoDojo 1 - PBE v0.5 · from your site settings"
    # U8 (carry c4b3): the form selects the display policy's value; nothing is stored (origin none, resolved None)
    assert f["default"]["value"] == "pseudodojo-nc-sr-pbe-0.5" and f["default"]["origin"] == "none"
    r = schema.resolve_default({s.key: s for s in specs}["qe.pseudo_family"], code="qe", selection=sel)
    assert r.value is None


def test_g4_hybrid_opt_default_atoms_only():
    _, _, layout = qe("OPT")
    rx = schema.layout_regexes("QE", layout)
    s = Script(answers=custom(layout))
    walk("OPT", s, values={"method.functional": "HSE06"})
    assert "Select QE what to optimize (1-4) [Atoms only]: " in s.prompts


# --- G5: the periodicity line ---------------------------------------------------------------------------------------

def test_g5_periodicity_line():
    sel, specs, _ = qe("SP", 3)
    spec = next(s for s in specs if s.key == "qe.periodicity")
    choices = schema._offered_choices(spec, {}, None)
    r = schema.ResolvedDefault(3, "policy")
    line = labels.default_line(spec, r, None, "qe", choices=choices, policy="qe_periodicity:detected", detected=2)
    assert line == "Default 1 - 3D · your dimensionality answer (detected 2D)"          # issue 20
    same = labels.default_line(spec, r, None, "qe", choices=choices, policy="qe_periodicity:detected", detected=3)
    assert same == "Default 1 - 3D · detected from the structure"                     # U-032 (a)


# --- G6: a spec neither drawn nor asked -----------------------------------------------------------------------------

def test_g6_threebody_not_asked_but_taken():
    sel, specs, layout = qe("SP")
    steps = schema._layout_steps(specs, layout)
    assert not [s for s in steps if len(s) > 1 and s[1] == "qe.dftd3_threebody"]
    assert layout.section_of["qe.dftd3_threebody"] in layout.hidden_sections
    values, refused = schema.validate(specs, {"qe.dftd3_threebody": True, "method.dispersion": "D3BJ"}, sel)
    assert values["qe.dftd3_threebody"] is True and not refused


# --- G7, G9: the method type question ------------------------------------------------------------------------------

def test_g7_g9_method_type_question():
    _, _, layout = qe("SP")
    rx = schema.layout_regexes("QE", layout)
    s = Script(answers=custom(layout, (rx["display:method.type"], "1")))
    typed, _ = walk("SP", s)
    i = s.lines.index("  1: Hartree-Fock (HF) (not available: Quantum ESPRESSO runs DFT only in this release)")
    assert s.lines[i:i + 3] == ["  1: Hartree-Fock (HF) (not available: Quantum ESPRESSO runs DFT only in this release)",
                                "  2: Density Functional Theory (DFT)", "  3: Post-HF (not available: later)"]
    asked = [p for p in s.prompts if re.search(rx["display:method.type"], p)]
    assert asked == ["Select QE method type (1-3) [Density Functional Theory (DFT)]: "] * 2
    assert "Hartree-Fock (HF) is not available: " + caps.R6 in s.lines
    assert "method.type" not in typed
    assert labels.select_text("SCF tolerances") == "SCF tolerances"
    assert labels.select_text("Functional") == "functional"


# --- G8: converted display values to 5 significant digits ----------------------------------------------------------

def test_g8_display_rounding():
    sel, specs, _ = qe("SP")
    spec = next(s for s in specs if s.key == "qe.float_smearing")
    # V2: the stored 0.068028 eV / 13.605693122994 eV per Ry = 0.00499997 Ry, shown as 0.005 Ry
    assert labels.fmt_value(spec, 0.068028, "qe") == "0.005 Ry"
    assert schema._parse_answer(spec, "0.005", [], "qe") == pytest.approx(0.005 * RY_TO_EV, rel=1e-15)


# --- G10: an unset optional value says what the code does ----------------------------------------------------------

def test_g10_not_set_bracket():
    sel, specs, _ = qe("SP")
    spec = next(s for s in specs if s.key == "qe.nbnd")
    assert schema._prompt(spec, "QE", None) == "QE number of bands [Not set: pw.x chooses]: "
    assert "[]" not in schema._prompt(next(s for s in specs if s.key == "qe.mixing_beta"), "QE", None)
    disk = next(s for s in specs if s.key == "qe.disk_io")
    # V2: qe/write.py writes disk_io 'low' when it is not set (val("qe.disk_io", "low"))
    assert schema._prompt(disk, "QE", None, schema._offered_choices(disk, {}, None)) == \
        "Select QE disk I/O (1-6) [Not set: MACE writes Low]: "
    # G8 in the bracket too: the stored 0.068028 eV reads 0.005 Ry
    smear = next(s for s in specs if s.key == "qe.float_smearing")
    assert schema._prompt(smear, "QE", 0.068028) == "QE smearing for a floating moment (Ry) [0.005]: "


def test_g10_grouped_list_without_a_default(monkeypatch):
    """No pseudo family resolves (``pseudo.derive`` raises R10): Enter at both questions records nothing and the
    list's bracket says Not set (the row ``qe/defaults.py`` NOT_SET["qe.pseudo_family"], from ``pseudo.derive``)."""
    from mace.codes.qe import pseudo

    def none(*a, **k):
        raise RuntimeError("nothing installed")
    monkeypatch.setattr(pseudo, "derive", none)
    _, _, layout = qe("SP")
    s = Script(answers=custom(layout))
    typed, _ = walk("SP", s)
    assert "Select QE pseudopotentials (1-3) [Not set: none available (the run is refused)]: " in s.prompts
    assert "qe.pseudo_family" not in typed
