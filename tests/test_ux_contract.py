"""The shared presentation core of QE and LAMMPS setup (UX-1, UX set beside W20; UX_AUDIT_QE_LAMMPS.md §3).

Every expected text below is copied from the UX-1 brief's tables (``briefs/UX/UX-1.md`` §1), never from the
program's output; every number carries where it comes from (VERIFY_RULES V2).
"""
import json
import types
from pathlib import Path

import pytest

from mace.codes import labels, schema
from mace.core.options import Deviation, ManualDefault, OptionSpec, ResolvedDefault
from mace.core.refusal import Choice
from mace.core.selection import OfferContext, PartialSelection

DATA = Path(__file__).parent / "data" / "ux"
FAKE = "fakeux"
CLASS = {"qe": "dft", "lammps": "forcefield"}
CASES = [("qe", k, d) for k in ("SP", "OPT") for d in (3, 2, 1, 0)] + [
    ("lammps", k, d) for k in ("SP", "OPT", "MD") for d in (3, 2, 1, 0)]
FORBIDDEN = ("computed when not set", "(none)", "MACE's choice: MACE's choice", "the code's manual")


def _sel(code, kind, d):
    return PartialSelection(code=code, calc_type=kind, dimensionality=d, extra={"method_class": CLASS[code]})


def _fake_defaults(monkeypatch, **tables):
    """``mace.codes.fakeux.defaults`` as labels.py reads it: ``PROGRAM`` pw.x and the given module tables."""
    mod = types.SimpleNamespace(PROGRAM="pw.x", **tables)
    real = labels._defaults_module
    monkeypatch.setattr(labels, "_defaults_module", lambda code: mod if code == FAKE else real(code))
    return mod


# --- (a) labels and the R2 shape rule ---------------------------------------------------------------------------------

#: UX-1 §1.1, copied
LABEL_TABLE = {
    "scf.tier": "SCF tolerances", "scf.energy_tol": "SCF energy tolerance", "scf.max_cycles": "SCF max cycles",
    "scf.smearing": "Smearing", "scf.smearing_width": "Smearing width", "spin.polarized": "Spin polarized",
    "spin.lock": "Locked spin difference (nα − nβ)", "spin.initial_moment": "Starting magnetization",
    "kmesh.grid": "k-point mesh", "kmesh.spacing": "k spacing", "opt.tier": "Convergence",
    "opt.grad_rms_tol": "Force tolerance (RMS)", "opt.energy_tol": "Energy tolerance",
    "opt.max_steps": "Max optimization steps", "opt.cell_relax": "Relax the cell",
    "opt.trust_radius_max": "Max ionic step", "min.force_tol": "Force tolerance", "min.force_norm": "Force norm",
    "min.max_steps": "Max optimization steps", "min.energy_tol": "Energy tolerance", "min.algorithm": "Minimizer",
    "md.temperature": "Temperature", "md.timestep": "Time step", "md.steps": "Steps", "md.thermostat": "Thermostat",
    "md.friction": "Damping time", "md.seed": "Random seed", "md.velocity_init": "Initial velocities",
    "md.frame_stride": "Save every", "md.analysis.mser_batch": "MSER batch size",
    "md.analysis.mser_min_batches": "Fewest batches for equilibration",
}


def _r2(text):
    """README R2 (UX-1 §1.1): <= 40 characters, a capital or a leading vdW / k-point / "k ", no backtick, no unit."""
    assert len(text) <= 40, text
    assert text[0].isupper() or text.startswith(("vdW", "k-point", "k ")), text
    assert "`" not in text, text
    for unit in ("(eV", "(Ry", "(Å", "(K)", "(fs", "(ps", "(GPa", "(kbar", "(bohr"):
        assert unit not in text, text


def test_label_table_is_the_brief_table():
    assert {k: v[0] for k, v in labels.LABELS.items()} == LABEL_TABLE
    assert labels.LABELS["opt.grad_rms_tol"][1] == {"qe": "Force tolerance (largest component)"}
    assert labels.METHOD_TYPE_LABEL == "Method type"
    for text in list(LABEL_TABLE.values()) + ["Force tolerance (largest component)"]:
        _r2(text)


@pytest.mark.parametrize("code,kind,d", CASES)
def test_every_generic_spec_has_a_label_row(code, kind, d):
    for spec in schema.specs_for(_sel(code, kind, d)):
        if spec.scope != "generic":
            continue
        assert spec.key in labels.LABELS, "%s has no labels.py row (no fallback to its meaning)" % spec.key
        want = labels.LABELS[spec.key][1].get(code, labels.LABELS[spec.key][0])
        assert schema._text(spec, code) == want
        _r2(want)


def test_labels_py_wins_over_a_calculations_label():
    spec = next(s for s in schema.specs_for(_sel("qe", "SP", 3)) if s.key == "scf.tier")
    assert spec.label == "SCF tolerance tier"          # mace/calculations/sp.py's own
    assert schema._text(spec, "qe") == "SCF tolerances"
    own = OptionSpec(key="qe.ecutrho", type="float", label="Charge-density cutoff", scope="code")
    assert labels.label(own, "qe") == "Charge-density cutoff"


def test_help_line(monkeypatch):
    _fake_defaults(monkeypatch)
    spec = OptionSpec(key="opt.grad_rms_tol", type="float", help="force convergence threshold")
    assert labels.help_line(spec, FAKE, "forc_conv_thr") == "force convergence threshold · pw.x: forc_conv_thr"
    assert labels.help_line(spec, FAKE, "") == "force convergence threshold"
    assert labels.help_line(spec, None, "forc_conv_thr") == "force convergence threshold"


# --- (k) numbers and display units ------------------------------------------------------------------------------------

@pytest.mark.parametrize("value,text", [
    (0, "0"), (300, "300"), (0.0, "0"),
    (0.001, "0.001"), (0.02, "0.02"), (12.5, "12.5"), (298.15, "298.15"), (300.0, "300"),   # .6g, 1e-3 <= |v| < 1e6
    (3e-4, "3e-4"), (1e-5, "1e-5"), (2.5e-4, "2.5e-4"), (1e-11, "1e-11"), (1e6, "1e6"),     # mantissa e exponent
])
def test_fmt_num(value, text):
    assert labels.fmt_num(value) == text


def test_fmt_value_triple_and_unit():
    spec = OptionSpec(key="kmesh.grid", type="triple_i")
    assert labels.fmt_value(spec, (12, 12, 12), None) == "12 × 12 × 12"
    stress = OptionSpec(key="x.stress", type="float", units="kbar", scope="code")
    assert labels.fmt_value(stress, 0.5, None) == "0.5 kbar"


# 1 Ry/bohr in eV/Å: 13.605693122994 / 0.529177210903 (CODATA 2018; mace/codes/qe/write.py's conversion), so
# forc_conv_thr = 0.001 Ry/bohr (tests/data/qe/golden_inputs/pa_relax/job.pwi) is 0.001 * 25.71103373816... eV/Å
RY_BOHR = 13.605693122994 / 0.529177210903


def _ry_bohr_module(monkeypatch):
    du = labels.DisplayUnit("Ry/bohr", lambda x: x / RY_BOHR, lambda x: x * RY_BOHR)
    return _fake_defaults(monkeypatch, DISPLAY_UNITS={"opt.grad_rms_tol": du})


def test_display_unit_round_trip(monkeypatch):
    _ry_bohr_module(monkeypatch)
    monkeypatch.setattr(schema, "_code_for", lambda label: FAKE)
    spec = OptionSpec(key="opt.grad_rms_tol", type="float", units="eV/Å", scope="generic")
    canonical = 0.02571103373816294          # 0.001 Ry/bohr in eV/Å (hand calculation above)
    assert labels.fmt_num(labels.to_display(spec, canonical, FAKE)) == "0.001"
    assert schema._prompt(spec, "FAKE", canonical) == "FAKE Force tolerance (RMS) (Ry/bohr) [0.001]: "
    typed = schema._parse_answer(spec, "0.001", (), FAKE)
    assert abs(typed - canonical) <= 1e-15
    rules = schema.tui_answer_rules((spec,), {"opt.grad_rms_tol": canonical}, label="FAKE")
    assert abs(float(rules[0]["answer"]) - 0.001) <= 1e-15


# --- (b) the default line ---------------------------------------------------------------------------------------------

def _spec(key, type_, units=None, **kw):
    return OptionSpec(key=key, type=type_, units=units, scope="code", **kw)


def test_default_line_forms(monkeypatch):
    _fake_defaults(monkeypatch, MANUAL_RULES={"method.functional": "from the pseudopotentials"},
                   NOT_SET={"qe.ecfixed": "no modified functional"})
    line = labels.default_line
    # INPUT_PW 7.5, press_conv_thr https://www.quantum-espresso.org/Doc/INPUT_PW.html#press_conv_thr: 0.5D0 Kbar
    stress = _spec("opt.stress_tol", "float", "kbar")
    assert line(stress, ResolvedDefault(0.5, "manual"), ManualDefault(0.5, "kbar", "press_conv_thr", "x"),
                FAKE) == "Default 0.5 kbar · pw.x default"
    # INPUT_PW 7.5, electron_maxstep https://www.quantum-espresso.org/Doc/INPUT_PW.html#electron_maxstep: 100;
    # MACE's 300 is round 52 Q3 (b)
    cycles = _spec("scf.max_cycles", "int")
    assert line(cycles, ResolvedDefault(300, "deviation"), ManualDefault(100, None, "electron_maxstep", "x"),
                FAKE) == "Default 300 · MACE (pw.x: 100)"
    # INPUT_PW 7.5, degauss https://www.quantum-espresso.org/Doc/INPUT_PW.html#degauss: 0.D0 Ry
    width = _spec("scf.smearing_width", "float", "Ry")
    assert line(width, ResolvedDefault(0.02, "deviation"), ManualDefault(0.0, "Ry", "degauss", "x"),
                FAKE) == "Default 0.02 Ry · MACE (pw.x: 0 Ry)"
    disp = _spec("method.dispersion", "choice", choices=("none", "D3BJ"), choice_labels=("None", "D3(BJ)"))
    shown = [Choice("none", "None", True), Choice("D3BJ", "D3(BJ)", True)]
    assert line(disp, ResolvedDefault("D3BJ", "deviation"), ManualDefault("none", None, "vdw_corr", "x"), FAKE,
                choices=shown) == "Default 2 - D3(BJ) · MACE (pw.x: None)"
    smear = _spec("scf.smearing", "bool")
    assert line(smear, ResolvedDefault(True, "deviation"), ManualDefault(False, None, "occupations", "x"),
                FAKE) == "Default Yes · MACE (pw.x: No)"
    hybrids = ("PBE0", "B3LYP", "HSEsol", "HSE06")
    func = _spec("method.functional", "choice", choices=("PBE",) + hybrids, choice_groups=(
        ("LDA/LSD Functionals", ()), ("GGA Functionals", ("PBE",)), ("meta-GGA Functionals", ()),
        ("Hybrid Functionals (including range-separated)", hybrids), ("Composite (3c)", ())))
    listed = [Choice(v, v, True) for v in ("PBE",) + hybrids]
    assert line(func, ResolvedDefault("HSE06", "deviation"), None, FAKE,
                choices=listed) == "Default Hybrid 4 - HSE06 · MACE (pw.x: from the pseudopotentials)"
    # deviations.py ff.vdw_cutoff (LAMMPS.md X19): 12.5 Å, no manual value
    cutoff = _spec("ff.vdw_cutoff", "float", "Å")
    assert line(cutoff, ResolvedDefault(12.5, "deviation"), None, FAKE) == "Default 12.5 Å · MACE"
    grid = _spec("kmesh.grid", "triple_i")
    assert line(grid, ResolvedDefault((12, 12, 12), "policy"), None, FAKE,
                policy="scf_density") == "Default 12 × 12 × 12 · from the structure"
    conv = _spec("scf.energy_tol", "float", "Ry")
    assert line(conv, ResolvedDefault(1e-7, "parent"), None, FAKE) == "Default 1e-7 Ry · from the parent"
    assert line(conv, ResolvedDefault(1e-7, "parent-mapped"), None, FAKE) == "Default 1e-7 Ry · from the parent"
    mix = _spec("x.mixing", "float")
    assert line(mix, ResolvedDefault(0.3, "user"), None, FAKE) == "Default 0.3 · yours"
    assert line(_spec("qe.ecfixed", "float"), ResolvedDefault(None, "none"), None,
                FAKE) == "Not set: no modified functional"
    assert line(_spec("qe.other", "float"), ResolvedDefault(None, "none"), None, FAKE) == "Not set: pw.x decides"


def test_default_line_code_less(monkeypatch):
    line = labels.default_line
    cutoff = _spec("x.cutoff", "float", "Å")
    assert line(cutoff, ResolvedDefault(12.5, "manual"), None, None) == "Default 12.5 Å"
    assert line(cutoff, ResolvedDefault(0.3, "user"), None, None) == "Default 0.3 Å · yours"
    assert line(cutoff, ResolvedDefault(None, "none"), None, None) == "Not set"
    monkeypatch.setitem(labels.BUILDER_NOT_SET, "x.cutoff", "the element's lattice constant")
    assert line(cutoff, ResolvedDefault(None, "none"), None, None) == "Not set: the element's lattice constant"


def test_group_short_and_policy_rows():
    assert labels.GROUP_SHORT == {
        "LDA/LSD Functionals": "LDA", "GGA Functionals": "GGA", "meta-GGA Functionals": "meta-GGA",
        "Hybrid Functionals (including range-separated)": "Hybrid", "Composite (3c)": "Composite (3c)",
        "Hartree-Fock Methods": "HF", "PseudoDojo (norm-conserving)": "PseudoDojo", "Your own": "Your own",
        "Installed from a tarball": "Installed"}               # CODE-OPTS: QE's tarball family group (FC3 #7)
    for _, glabel in labels.DFT_GROUPS + labels.HF_GROUPS:
        assert glabel in labels.GROUP_SHORT


# --- (c) no forbidden string; (d) the banner ---------------------------------------------------------------------------

def _layout(code, sel):
    from mace import codes
    make = getattr(codes.get(code), "prompt_layout", None)
    return make(sel) if make is not None else None


@pytest.mark.parametrize("code,kind,d", [c for c in CASES if c[2] in (3, 2)])
def test_no_forbidden_text(code, kind, d):
    sel = _sel(code, kind, d)
    specs = schema.specs_for(sel)
    form = schema.to_form_json(specs, sel)
    lines = [f["default"]["line"] for f in form["fields"]]
    lines += schema.banner_lines(specs, sel, label=code.upper(), layout=_layout(code, sel))
    for line in lines:
        for bad in FORBIDDEN:
            assert bad not in line, line
        assert not line.startswith("Default  "), line
    by_origin = {f["key"]: f["default"]["origin"] for f in form["fields"]}
    for f in form["fields"]:
        origin = by_origin[f["key"]]
        assert f["default"]["line"] and "· %s" % origin not in f["default"]["line"], f


def test_banner_lists_only_what_mace_sets():
    sel = _sel("qe", "OPT", 3)
    specs = tuple(s for s in schema.specs_for(sel) if s.key != "calc_type")
    layout = _layout("qe", sel)
    out = schema.banner_lines(specs, sel, label="QE", layout=layout)
    resolved, _ = schema.validate_with_origins(specs, {}, sel, source="plan")
    assert out[0] == "QE settings MACE sets or you changed:"
    sections = dict(schema._layout_sections(layout))
    by_label = {schema._text(s, "qe"): (s.key,) for s in specs}
    by_label.update({m.text: m.keys for m in layout.merged})      # FIX-W20: a merged question by its own label
    for line in out[1:]:
        if not line.startswith("    "):
            assert line.startswith("  ") and line.endswith(":") and line.strip()[:-1] in sections.values(), line
            continue
        name = line.strip().split(": ", 1)[0]
        # or an unset key the writer still writes, by the code's display policy (U-308)
        current = {k: r.value for k, r in resolved.items()}
        assert any(k in resolved and resolved[k].origin in ("deviation", "policy", "parent", "parent-mapped", "user")
                   or k in resolved and resolved[k].value is None
                   and schema._shown_unset(next(s for s in specs if s.key == k), sel, current, None) is not None
                   for k in by_label[name]), line
        assert "pw.x default" not in line
    with_user = schema.banner_lines(specs, sel, label="QE", layout=layout, values={"scf.max_cycles": 77})
    assert "    SCF max cycles: 77 · yours" in with_user


def test_banner_without_mace_values():
    spec = OptionSpec(key="x.a", type="float", default=1.0, scope="builder")
    assert schema.banner_lines((spec,), PartialSelection(), label="Builder") == [
        "Builder uses the code's own defaults for every setting."]


# --- (e) gates and form sections --------------------------------------------------------------------------------------

def test_gate_texts():
    assert schema._section_gate_prompt("QE", "Spin and occupations") == \
        "QE Spin and occupations advanced settings? [y/N] "
    assert schema._section_gate_prompt("LAMMPS", "") == "LAMMPS advanced settings? [y/N] "
    assert schema._gate_prompt("QE") == "QE advanced settings? [y/N] "
    import re
    assert re.search(schema._gate_regex("LAMMPS"), "x\nLAMMPS advanced settings? [y/N] ")
    sel = _sel("qe", "OPT", 3)
    rx = schema.layout_regexes("QE", _layout("qe", sel))
    assert re.search(rx["expert:method"], "QE Method advanced settings? [y/N] ")         # UX-2 §1 sections


def test_form_sections_keep_an_advanced_row_in_its_section():
    specs = (OptionSpec(key="shape.size", type="float", default=1.0, scope="builder", section="shape"),
             OptionSpec(key="shape.tol", type="float", default=0.1, scope="builder", section="shape",
                        advanced=True),
             OptionSpec(key="shape.extra_cut", type="float", default=2.0, scope="builder", section="extra_cut",
                        advanced=True))
    form = schema.to_form_json(specs, PartialSelection(), host="builder")
    assert form["sections"] == [{"id": "shape", "label": "Shape"}, {"id": "extra_cut", "label": "Extra cut"}]
    assert [f["section"] for f in form["fields"]] == ["shape", "shape", "extra_cut"]
    loose = specs + (OptionSpec(key="loose.x", type="float", default=2.0, scope="builder", advanced=True),)
    form = schema.to_form_json(loose, PartialSelection(), host="builder")
    assert form["sections"][-1] == schema.EXPERT_SECTION and form["fields"][-1]["section"] == "expert"
    f = form["fields"][0]
    assert f["default"]["line"] == "Default 1" and f["default"]["display"] == "1"
    assert form["values_display"] == {"shape.size": "1", "shape.tol": "0.1", "shape.extra_cut": "2", "loose.x": "2"}


# --- (f) numbers of every list ----------------------------------------------------------------------------------------

def test_choice_numbers():
    tier = OptionSpec(key="scf.tier", type="choice", choices=("Loose", "Standard", "Tight", "VeryTight"),
                      default="Standard", scope="builder")
    assert labels.choice_numbers(tier) == [0, 1, 2, 3]      # CRYSTAL's d12_constants.py "0: Loose ..."
    plain = OptionSpec(key="x.c", type="choice", choices=("a", "b", "c"), default="a", scope="builder")
    assert labels.choice_numbers(plain) == [1, 2, 3]
    grouped = OptionSpec(key="x.g", type="choice", choices=("a", "b", "c"), default="a", scope="builder",
                         choice_groups=(("G1", ("a", "b")), ("G2", ("c",))))
    assert labels.choice_numbers(grouped) == [1, 2, 1]
    with pytest.raises(ValueError):
        OptionSpec(key="x.h", type="choice", choices=("a", "b"), default="a", scope="builder",
                   choice_groups=(("G1", ("a",)),))
    back = OptionSpec.from_dict(grouped.to_dict())
    assert back.choice_groups == grouped.choice_groups
    assert "choice_groups" not in plain.to_dict()


@pytest.mark.parametrize("code,kind,d", [c for c in CASES if c[2] == 3])
def test_cli_and_form_numbers_agree(code, kind, d):
    sel = _sel(code, kind, d)
    specs = schema.specs_for(sel)
    form = {f["key"]: f for f in schema.to_form_json(specs, sel)["fields"]}
    for spec in specs:
        f = form[spec.key]
        if not f["choices"]:
            continue
        listed = [Choice.from_dict({k: v for k, v in c.items() if k != "num"}) for c in f["choices"]]
        if len(spec.choice_groups) < 2:          # a grouped list repeats its numbers per group (UX-2's functionals)
            assert [c["num"] for c in f["choices"]] == list(schema._numbered(spec, listed))
        assert [c["num"] for c in f["choices"]] == labels.choice_numbers(spec, listed)


# --- (g) the grouped walk ---------------------------------------------------------------------------------------------

HYB = "Hybrid Functionals (including range-separated)"


def _functional_spec():
    return OptionSpec(key="fx.functional", type="choice", label="Functional", default="PBE", scope="builder",
                      choices=("PBE", "PBEsol", "SCAN", "HSE06", "B3LYP"),
                      choice_groups=(("GGA Functionals", ("PBE", "PBEsol")), ("meta-GGA Functionals", ("SCAN",)),
                                     (HYB, ("HSE06", "B3LYP")), ("Composite (3c)", ())))


def _run(specs, answers):
    said, asked = [], []
    queue = list(answers)

    def read(prompt):
        asked.append(prompt)
        return queue.pop(0)

    typed = schema.ask(specs, PartialSelection(), label="Builder", read=read, write=said.append)
    assert not queue
    return typed, said, asked


def test_grouped_walk_by_number(monkeypatch):
    monkeypatch.setattr(labels, "SHORT_REASONS", {("", "fx.functional", "group:3C"): "none in this code"})
    typed, said, asked = _run((_functional_spec(),), ["4", "3", "2"])
    assert typed == {"fx.functional": "B3LYP"}
    assert said[1:5] == ["  1: GGA Functionals", "  2: meta-GGA Functionals", "  3: " + HYB,
                         "  4: Composite (3c) (not available: none in this code)"]
    assert asked[0] == "Select Builder functional category (1-4) [GGA Functionals]: "
    assert "Composite (3c) is not available: none in this code" in said
    assert said[-2:] == ["  1: HSE06", "  2: B3LYP"]
    assert asked[-1] == "Select Builder functional (1-2) [HSE06]: "


def test_grouped_walk_by_label_and_value():
    assert _run((_functional_spec(),), [HYB.lower(), "hse06"])[0] == {"fx.functional": "HSE06"}
    assert _run((_functional_spec(),), ["SCAN"])[0] == {"fx.functional": "SCAN"}
    assert _run((_functional_spec(),), ["", ""])[0] == {}
    assert _run((_functional_spec(),), ["1", "2"])[0] == {"fx.functional": "PBEsol"}


def test_one_group_heading():
    spec = OptionSpec(key="fx.ff", type="choice", label="Force field", default="UFF4MOF", scope="builder",
                      choices=("UFF4MOF", "UFF"), choice_groups=(("Classical force fields", ("UFF4MOF", "UFF")),))
    typed, said, asked = _run((spec,), ["2"])
    assert typed == {"fx.ff": "UFF"}
    assert said[1:4] == ["  Classical force fields:", "  1: UFF4MOF", "  2: UFF"]
    assert asked == ["Select Builder force field (1-2) [UFF4MOF]: "]


def test_method_tables():
    # README rule 3 (rounds 53, 58, 59), copied from UX-1 §1.9
    assert labels.METHOD_TYPES == (("HF", "Hartree-Fock (HF)"), ("DFT", "Density Functional Theory (DFT)"),
                                   ("POSTHF", "Post-HF"))
    assert labels.DFT_GROUPS == (("LDA", "LDA/LSD Functionals"), ("GGA", "GGA Functionals"),
                                 ("MGGA", "meta-GGA Functionals"),
                                 ("HYBRID", "Hybrid Functionals (including range-separated)"),
                                 ("3C", "Composite (3c)"))
    assert labels.HF_GROUPS == (("HF", "Hartree-Fock Methods"), ("3C", "Composite (3c)"))
    assert labels.NONLOCAL_VDW_SUFFIX == " (nonlocal vdW)"


# --- (h) a grayed choice ----------------------------------------------------------------------------------------------

def test_grayed_choice_caption_and_reask():
    spec = OptionSpec(key="ensemble", type="choice", choices=("nvt", "nve"), default="nvt", scope="builder")
    reason = "NVE in LAMMPS arrives in MACE 1.2.0"
    listed = [Choice("nvt", "NVT (canonical)", True),
              Choice("nve", "NVE (microcanonical)", False, reason=reason, short="arrives in MACE 1.2.0", later=True)]
    assert schema._list_lines(spec, listed, "LAMMPS") == [
        "  1: NVT (canonical)", "  2: NVE (microcanonical) (not available: arrives in MACE 1.2.0)"]
    with pytest.raises(ValueError) as exc:
        schema._parse_answer(spec, "2", listed)
    assert str(exc.value) == "NVE (microcanonical) is not available: " + reason
    with pytest.raises(ValueError):
        schema._parse_answer(spec, "nve", listed)
    d = listed[1].to_dict()
    assert d["short"] == "arrives in MACE 1.2.0" and d["later"] is True
    assert Choice.from_dict(d) == listed[1]


def test_axis_choices_carry_captions():
    from mace.codes import base
    sel = PartialSelection(code="lammps", calc_type="MD", dimensionality=3, extra={"method_class": "forcefield"})
    by_value = {c.value: c for c in base.options(sel, ctx=OfferContext())["ensemble"]}
    assert by_value["nve"].short == "arrives in the MACE 1.2.0 full release"
    assert by_value["muvt"].short == "later (GCMC or hybrid GCMC + MD)"
    assert by_value["osmotic"].short == "later"
    # later = Refusal.category == "not_yet" (UX-1 §1.8); at the base every qe/lammps axis refusal is "unsupported"
    # (the capabilities tables write "arrives in MACE 1.2.1" with status unsupported), so no axis value is later yet
    assert not any(c.later for c in by_value.values())
    qe = PartialSelection(code="qe", calc_type="SP", dimensionality=0, extra={"method_class": "dft"})
    zero = {c.value: c for c in base.options(qe, ctx=OfferContext())["dimensionality"]}[0]
    # "we should support whatever QE actually supports" (Marcus Djokic, 2026-11-14): 0D offered, no caption
    assert zero.offered and zero.short == "" and zero.reason == ""


#: the captions orchestrator decision 1 on UX-1's stops gives: each value's full refusal reason shortened, its meaning
#: kept (V2: the reasons are qe/capabilities.py ``not_run_kind`` "QE does not run ELASTIC (it runs: SP, OPT)" and R5
#: "3c composites need CRYSTAL's Gaussian basis; not available in QE"; lammps/capabilities.py RL2 "MACE runs UFF in
#: LAMMPS without charges: EQeq charges run only through mace calc" and RL3 "GFN-FF runs through xtb (mace calc), not
#: through LAMMPS")
DECISION_1_CAPTIONS = {
    **{("qe", "calc_type", v): "Quantum ESPRESSO does not run " + v
       for v in ("CHARGE+POTENTIAL", "CPHF", "ELASTIC", "EOS", "MD", "ORBITALS", "QHA", "TAU", "TRANSPORT")},
    **{("qe", "method", v): "3c composites need CRYSTAL's Gaussian basis"
       for v in ("B973C", "HF3C", "HFSOL3C", "HSE3C", "HSESOL3C", "PBEH3C", "PBESOL03C")},
    ("lammps", "method", "EQeq"): "EQeq charges run only through mace calc",
    ("lammps", "method", "GFN-FF"): "runs through xtb (mace calc), not through LAMMPS",
}


def test_every_not_offered_axis_value_has_a_caption():
    missing = set()
    for code, kind, d in CASES:
        for axis, chs in __import__("mace.codes.base", fromlist=["options"]).options(
                _sel(code, kind, d), ctx=OfferContext()).items():
            if axis == "code":
                continue
            for c in chs:
                if not c.offered:
                    if (code, axis, c.value) in labels.SHORT_REASONS:
                        assert len(labels.SHORT_REASONS[(code, axis, c.value)]) <= 80
                        assert c.short == labels.SHORT_REASONS[(code, axis, c.value)]
                    else:
                        missing.add((code, axis, c.value))
    assert missing == set()
    for key, text in DECISION_1_CAPTIONS.items():
        assert labels.SHORT_REASONS[key] == text, key


# --- (i) ensemble, dimensionality and method labels -------------------------------------------------------------------

#: UX-1 §1.9 (D2), copied
ENSEMBLE_TABLE = {"nve": "NVE (microcanonical)", "nvt": "NVT (canonical)", "npt": "NPT (isothermal-isobaric)",
                  "nph": "NPH (isoenthalpic-isobaric)", "muvt": "μVT (grand canonical)", "osmotic": "NμPT (osmotic)"}


def test_ensemble_labels_and_reasons():
    from mace.codes import base
    from mace.core import dynamics
    assert dynamics.ENSEMBLE_LABELS == ENSEMBLE_TABLE
    assert list(dynamics.ENSEMBLE_LABELS) == list(dynamics.ENSEMBLES)
    assert dynamics.ENSEMBLE_LATER == frozenset({"muvt", "osmotic"})
    sel = _sel("lammps", "MD", 3)
    listed = base.options(sel, ctx=OfferContext())["ensemble"]
    assert [(c.value, c.label) for c in listed] == list(ENSEMBLE_TABLE.items())
    assert [c.value for c in listed if c.offered] == ["nvt"]
    from mace.codes import cli
    reason = cli.axis_refusal("lammps", "MD", "ensemble", "muvt", method_class="forcefield", dimensionality=3)
    assert reason is not None and "the μVT (grand canonical) ensemble" in reason
    assert "NVT (canonical)" in reason              # the listing names the ensembles it runs by the same labels


def test_dimensionality_labels():
    # UX-1 §1.9 (R7, Q-UX2), copied
    assert dict(labels.DIMENSIONALITY_LABELS) == {3: "3D (bulk)", 2: "2D (slab)", 1: "1D (polymer)", 0: "0D (molecule)"}
    assert labels.dimensionality_label(2, 2) == "2D (slab) (detected)"
    assert labels.dimensionality_label(3, 2) == "3D (bulk)"


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_method_candidates_by_name_of_the_selected_code(code):
    from mace import codes
    from mace.codes import base
    listed = base.options(_sel(code, "SP", 3), ctx=OfferContext())["method"]
    assert listed and all(c.label == c.value for c in listed)       # the name alone, no "(dft)" (issue 7)
    caps = codes.get(code).capabilities
    own = {n for ms in caps.models.values() for n in tuple(ms.names) + tuple(ms.refused)} | set(caps.functionals)
    assert {c.value for c in listed} <= own                       # the selected code's methods only (CRT-UX m18)


def test_axis_rows_of_the_force_field():
    from mace.codes import base
    sel = _sel("lammps", "MD", 3)
    menus = {a: [c.to_dict() for c in cs] for a, cs in base.options(sel.without("method_class"), ctx=OfferContext()).items()
             if a in ("code", "calc_type", "method", "ensemble", "dimensionality")}
    form = schema.to_form_json(schema.specs_for(sel), sel, axes=menus)
    # UX-1 §1.10, copied
    (row,) = form["axis_rows"]
    assert (row["axis"], row["section"], row["label"]) == ("method", "method", "Force field")
    assert row["groups"] == [{"label": "Classical force fields", "values": ["UFF4MOF", "UFF"]}]
    assert [(c["num"], c["value"], c["offered"]) for c in row["choices"]] == [(1, "UFF4MOF", True), (2, "UFF", True)]
    assert row["default"] == {"line": "Default 1 - UFF4MOF · MACE"}
    qe = _sel("qe", "SP", 3)
    assert "axis_rows" not in schema.to_form_json(schema.specs_for(qe), qe, axes={"method": []})


# --- (i), (j) the CLI's axis questions --------------------------------------------------------------------------------

def _cli():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    import test_cli_code_qe as tq
    return tq


def test_lammps_md_axis_questions(tmp_path):
    tq = _cli()
    import test_codes_lammps_write as plb
    work = tmp_path / "w"
    work.mkdir()
    tq.p1_cif(plb.STRUCTURES["hBN"](), work / "hBN.cif")
    # Enter at the dimensionality, the ensemble and the force field, keep the defaults, no save
    proc = tq.mace(tq.child_env(tmp_path), "convert", "--code", "lammps", "--calc-type", "MD", "hBN.cif", cwd=work,
                   stdin="\n\n\ny\nn\n")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    out = proc.stdout
    # UX-1 §1.9, §1.10, §1.8 (captions), copied
    for line in ("  1: 3D (bulk)", "  2: 2D (slab) (detected)", "  3: 1D (polymer)", "  4: 0D (molecule)",
                 "Select LAMMPS dimensionality (1-4) [2D (slab) (detected)]: ",
                 "  1: NVE (microcanonical) (not available: arrives in the MACE 1.2.0 full release)", "  2: NVT (canonical)",
                 "  3: NPT (isothermal-isobaric) (not available: arrives in the MACE 1.2.0 full release)",
                 "  4: NPH (isoenthalpic-isobaric) (not available: arrives in the MACE 1.2.0 full release)",
                 "  5: μVT (grand canonical) (not available: later (GCMC or hybrid GCMC + MD))",
                 "  6: NμPT (osmotic) (not available: later)",
                 "Select LAMMPS ensemble (1-6) [NVT (canonical)]: ",
                 "  Classical force fields:", "  1: UFF4MOF", "  2: UFF",
                 "Select LAMMPS force field (1-2) [UFF4MOF]: "):
        assert line in out, line
    order = [out.index(t) for t in ("Select LAMMPS dimensionality", "Select LAMMPS ensemble",
                                    "Select LAMMPS force field")]
    assert order == sorted(order)


def test_a_grayed_ensemble_is_refused_with_its_reason(tmp_path):
    tq = _cli()
    import test_codes_lammps_write as plb
    work = tmp_path / "w"
    work.mkdir()
    tq.p1_cif(plb.STRUCTURES["hBN"](), work / "hBN.cif")
    proc = tq.mace(tq.child_env(tmp_path), "convert", "--code", "lammps", "--calc-type", "MD", "--dimensionality", "2",
                   "hBN.cif", cwd=work, stdin="5\n2\n\ny\nn\n")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "μVT (grand canonical) is not available: LAMMPS does not run the μVT (grand canonical) ensemble" in proc.stdout


def test_qe_0d_offered_at_the_dimensionality_question(tmp_path):
    # "we should support whatever QE actually supports" (Marcus Djokic, 2026-11-14): 0D is listed with no caption and
    # detected, and the flow goes on past the question
    tq = _cli()
    import shutil
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(tq.EC_CIF, work / "EC.cif")
    proc = tq.mace(tq.child_env(tmp_path, tq.user_site(tmp_path)), "convert", "--code", "qe", "EC.cif", cwd=work,
                   stdin="\n\n\n")
    assert "  4: 0D (molecule) (detected)\n" in proc.stdout, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "not available" not in proc.stdout.partition("Select QE dimensionality")[0]
    assert "Select QE dimensionality (1-4) [0D (molecule) (detected)]: " in proc.stdout
    assert "QE 0D runs" not in proc.stderr
    flag = tq.mace(tq.child_env(tmp_path, tq.user_site(tmp_path)), "convert", "--code", "qe", "--dimensionality", "0",
                   "EC.cif", cwd=work, stdin="\n\n\n")
    assert "Select QE dimensionality" not in flag.stdout, flag.stdout[-2000:] + flag.stderr[-2000:]


# --- (n) the --code help ----------------------------------------------------------------------------------------------

def test_code_help_groups_and_metavars(tmp_path):
    tq = _cli()
    from mace import codes
    proc = tq.mace(tq.child_env(tmp_path), "convert", "--code", "qe", "--help", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr[-2000:]
    text = proc.stdout
    assert "--k-spacing SPACING" in text                          # UX-1 §1.10 (issue 41), copied
    sel = PartialSelection(code="qe", calc_type="OPT", extra={"method_class": "dft"})
    layout = codes.get("qe").prompt_layout(sel)
    titles = [ln[:-1] for ln in text.splitlines() if ln.endswith(":") and not ln.startswith(" ")]
    sections = [lab for _, lab in schema._layout_sections(layout)]
    shown = [t for t in titles if t in sections]
    assert shown and shown == [t for t in sections if t in shown]  # one group per section, in the layout's order
    assert "Expert settings" not in text and "Advanced settings" not in text


# --- (m) label parity with CRYSTAL's pane (README rule 8) -------------------------------------------------------------

#: gui/setup.py FIELDS id -> the generic key with the same concept (UX-1 §2 (m))
PARITY = {"tolerance": "scf.tier", "maxcycle": "scf.max_cycles", "smearing": "scf.smearing",
          "smear_width": "scf.smearing_width", "spin": "spin.polarized", "opt_convergence": "opt.tier"}


def test_label_parity_with_crystal():
    from mace.gui import setup
    by_id = {f.id: f for f in setup.FIELDS}
    for fid, key in PARITY.items():
        crystal = by_id[fid].label
        if key in labels.LABEL_EXCEPTIONS:
            assert labels.LABEL_EXCEPTIONS[key][:2] == ("crystal", crystal), key
        else:
            assert crystal == labels.LABELS[key][0], (fid, crystal)
    assert by_id["method"].label == labels.METHOD_TYPE_LABEL          # "Method type" (UX-CRY)
    assert "k-points and SCF" in {f.section for f in setup.FIELDS if f.id in PARITY}
    assert labels.LABELS["kmesh.grid"][0] == "k-point mesh"
    panel = (Path(setup.__file__).parent / "static" / "js" / "setup" / "panel.js").read_text(encoding="utf-8")
    assert '<span class="su-ro-l">k-point mesh</span>' in panel


def test_crystals_printed_method_lines_are_labels_tables(tmp_path):
    """``mace convert`` (cif2d12) prints the method types and the DFT categories with labels.py's texts (UX-CRY §2;
    no import between d12_interactive and labels.py, CODES L6), Post-HF with its caption."""
    import subprocess
    import sys
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    root = Path(__file__).resolve().parents[1]
    cif = Path(__file__).parent / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif"
    (tmp_path / "cif").mkdir()
    (tmp_path / "cif" / cif.name).write_bytes(cif.read_bytes())
    site = tmp_path / "site.toml"
    site.write_text("")
    env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
    env.update(HOME=str(tmp_path), MACE_SITE_CONFIG=str(site))
    # defaults n, Enter up to the method question, then HF (1): the HF category list; a second run takes DFT (2)
    # (CRY-KW1: two Enters more, at "Target pressure (GPa, 0 = none) [0]" and "Keep some atoms fixed (FRAGMENT)?")
    stdin = "\n".join(["n"] + [""] * 8 + ["1", "", ""] + [""] * 80) + "\n"
    p = subprocess.run([sys.executable, str(root / "mace_cli"), "convert", "--no-banner", "--cif_dir", "cif",
                        "--output_dir", "out"], cwd=str(tmp_path), env=env, input=stdin, capture_output=True,
                       text=True, timeout=300)
    lines = p.stdout.splitlines()
    k = lines.index("Select method type:")
    caption = labels.SHORT_REASONS[("crystal", "method_type", "POSTHF")]
    want = ["%d. %s" % (i, t) + (" (not available: %s)" % caption if v == "POSTHF" else "")
            for i, (v, t) in enumerate(labels.METHOD_TYPES, 1)]
    assert lines[k + 1:k + 4] == want
    k = lines.index("Available Hartree-Fock categories:")
    assert [x for x in lines[k + 1:k + 5] if x[:1].isdigit()] == ["%d. %s" % (i, t) for i, (_, t) in
                                                                   enumerate(labels.HF_GROUPS, 1)]
    stdin = "\n".join(["n"] + [""] * 8 + ["2"] + [""] * 80) + "\n"
    p = subprocess.run([sys.executable, str(root / "mace_cli"), "convert", "--no-banner", "--cif_dir", "cif",
                        "--output_dir", "out2"], cwd=str(tmp_path), env=env, input=stdin, capture_output=True,
                       text=True, timeout=300)
    lines = p.stdout.splitlines()
    k = lines.index("Available functional categories:")
    assert [x for x in lines[k + 1:k + 16] if x[:1].isdigit()] == ["%d. %s" % (i, t) for i, (_, t) in
                                                                    enumerate(labels.DFT_GROUPS, 1)]
    assert [k for k, _ in labels.DFT_GROUPS] == ["LDA", "GGA", "MGGA", "HYBRID", "3C"]


# --- S1 and the answer driver (orchestrator decision 3 on UX-1's stops) ----------------------------------------------

def test_the_driver_gets_crystals_regexes_only_for_crystal_commands():
    root = Path(schema.__file__).resolve().parents[1]
    users = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.py")
                   if "driver_argv(" in p.read_text(encoding="utf-8") and p.name != "clirun.py")
    assert users == ["gui/code_setup.py", "gui/setup.py"]
    text = (root / "gui" / "setup.py").read_text(encoding="utf-8")
    body = text[text.index("\ndef ask("):]
    body = body[:body.index("\ndef ", 1)]
    assert text.count("driver_argv(") == 1 and "driver_argv(" in body and "known_questions(st.mode)" in body
    assert (root / "gui" / "code_setup.py").read_text(encoding="utf-8").count("driver_argv(") == 1
    from mace.gui import setup
    for mode in setup.MODES:
        st = types.SimpleNamespace(mode=mode, out_rel="a.cif", input_rel="a.out", calc="SP")
        args = setup.ask_args(st, Path("a.json"), Path("out"))
        assert "--code" not in args, (mode, args)


def test_s1_skips_a_match_inside_another_codes_words(monkeypatch):
    import re
    from mace import codes
    sel = _sel("qe", "SP", 3)
    specs = schema.specs_for(sel)
    layout = codes.get("qe").prompt_layout(sel)
    smear = r"Smearing width \(eV\)"                          # gui/setup.py's TRANSPORT regex
    monkeypatch.setattr(schema, "_CRYSTAL_REGEXES", [(smear, re.compile(smear, re.I | re.S))])
    schema._collision_check(specs, "QE", layout)             # after the code's prefix: skipped
    with pytest.raises(ValueError, match="^S1: "):
        schema._collision_check(specs, "CRYSTAL", layout)    # CRYSTAL's own label: strict
    prefix = r"(^|\n)QE Smearing"
    monkeypatch.setattr(schema, "_CRYSTAL_REGEXES", [(prefix, re.compile(prefix, re.I | re.S))])
    with pytest.raises(ValueError, match="^S1: "):
        schema._collision_check(specs, "QE", layout)         # a match that takes in the prefix: strict


# --- (l) stored defaults unchanged ------------------------------------------------------------------------------------

def test_resolved_defaults_equal_the_base():
    base = json.loads((DATA / "resolved_base.json").read_text(encoding="utf-8"))
    for code, kind, d in CASES:
        sel = _sel(code, kind, d)
        resolved, _ = schema.validate_with_origins(schema.specs_for(sel), {}, sel, source="plan")
        now = {k: {"value": schema._thaw(r.value), "origin": r.origin, "note": r.note}
               for k, r in sorted(resolved.items())}
        assert now == base["%s|%s|%d" % (code, kind, d)], (code, kind, d)


# --- (o) code-scoped deviation rows -----------------------------------------------------------------------------------

def test_code_rows_beat_generic_rows(monkeypatch):
    from mace.calculations import deviations
    assert set(deviations.CODE_DEVIATIONS) == {"qe", "lammps"}       # UX-2 §2: QE's Q3 and Q4 rows; LMP-SET1: LAMMPS's tiers
    mine = Deviation(setting="scf.max_cycles", calc_kind="*", tier="*", kind="mace_choice", value=300,
                     reason="test row", source="test")
    monkeypatch.setattr(deviations, "CODE_DEVIATIONS", {"qe": (mine,)})
    generic = deviations.deviation_for("scf.max_cycles", "SP", "Standard")
    assert generic is not None and generic is not mine
    assert deviations.deviation_for("scf.max_cycles", "SP", "Standard", code="qe") is mine
    assert deviations.deviation_for("scf.max_cycles", "SP", "Standard", code="lammps") is generic
