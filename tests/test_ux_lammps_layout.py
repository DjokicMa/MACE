"""LAMMPS setup in CRYSTAL23's layout (UX-3 §1; UX_AUDIT_QE_LAMMPS.md §3.2, §4): the sections, the Basic and
Advanced rows of every key, the labels, the default and "Not set" lines, the damping time in fs and the force-norm
list. Every expected text is copied from the brief's §1 tables, never from the program's output.

V2 for the numbers: ``mace/calculations/deviations.py`` rows ``ff.vdw_cutoff`` 12.5 Å, ``ff.vdw_switch_width`` 1.5 Å,
``min.force_tol`` 0.02 eV/Å, ``min.max_steps`` 500, ``min.energy_tol`` 0.0, ``lammps.box_relax_pressure_tol`` 0.05 GPa,
``md.temperature`` 298.15 K, ``md.steps`` 1000, ``md.friction`` 0.01 1/fs, ``md.frame_stride`` 10,
``md.analysis.mser_batch`` 5, ``md.analysis.mser_min_batches`` 4; https://docs.lammps.org/timestep.html (units metal:
0.001 ps = 1 fs) and https://docs.lammps.org/min_modify.html (norm = two by default).
"""
import re

import pytest

from mace import codes
from mace.codes import labels, schema
from mace.core.selection import PartialSelection

FF = {"method_class": "forcefield"}

#: UX-3 §1, copied: section id -> label
SECTIONS = [("structure", "Structure"), ("method", "Method"), ("optimization", "Optimization"),
            ("md", "Molecular dynamics")]

#: UX-3 §1, copied: (section, key, label, advanced) in surface order
ROWS = [
    ("structure", "lammps.supercell", "Supercell", True),
    ("structure", "lammps.supercell_stretch", "Supercell bond stretch", True),
    ("structure", "lammps.box_margin", "Vacuum", True),
    ("method", "lammps.vdw_cutoff", "vdW cutoff", True),
    ("method", "lammps.vdw_switch_width", "vdW switching width", True),
    ("optimization", "min.algorithm", "Minimizer", False),
    ("optimization", "min.force_tol", "Force tolerance", False),
    ("optimization", "min.force_norm", "Force norm", False),
    ("optimization", "min.max_steps", "Max optimization steps", False),
    ("optimization", "min.energy_tol", "Energy tolerance", False),
    ("optimization", "lammps.box_relax_pressure", "Box pressure target", True),
    ("optimization", "lammps.box_relax_pressure_tol", "Box pressure tolerance", True),
    ("optimization", "lammps.maxeval", "Max force evaluations", True),
    ("optimization", "lammps.min_dump_every", "Save path every", True),
    ("md", "md.temperature", "Temperature", False),
    ("md", "md.timestep", "Time step", False),
    ("md", "md.steps", "Steps", False),
    ("md", "md.thermostat", "Thermostat", False),
    ("md", "md.friction", "Damping time", False),
    ("md", "md.velocity_init", "Initial velocities", False),
    ("md", "md.seed", "Random seed", False),
    ("md", "md.frame_stride", "Save every", False),
    ("md", "md.analysis.mser_batch", "MSER batch size", True),
    ("md", "md.analysis.mser_min_batches", "Fewest batches for equilibration", True),
]

#: UX-3 §1, copied: key -> the unit each surface shows
UNITS = {"lammps.box_margin": "Å", "lammps.vdw_cutoff": "Å", "lammps.vdw_switch_width": "Å",
         "min.force_tol": "eV/Å", "lammps.box_relax_pressure": "GPa", "lammps.box_relax_pressure_tol": "GPa",
         "lammps.min_dump_every": "iterations", "md.temperature": "K", "md.timestep": "fs", "md.friction": "fs",
         "md.frame_stride": "steps"}                      # "(steps)": UX-3 §1, orchestrator decision 3

#: UX-3 §1, copied: key -> the default line
LINES = {
    "lammps.supercell": "Not set: the smallest the force field's bonded terms need",
    "lammps.supercell_stretch": "Not set: 1.1",
    "lammps.vdw_cutoff": "Default 12.5 Å · MACE",                       # deviations ff.vdw_cutoff 12.5
    "lammps.vdw_switch_width": "Default 1.5 Å · MACE",                  # deviations ff.vdw_switch_width 1.5
    "min.force_tol": "Default 0.02 eV/Å · MACE",                        # deviations min.force_tol 0.02
    "min.algorithm": "Default 1 - Conjugate gradient (cg) · LAMMPS default",   # min_style: Default min_style cg
    "min.force_norm": "Default 1 - Whole-system 2-norm · LAMMPS default",   # min_modify: norm = two
    "min.max_steps": "Default 500 · MACE",                              # deviations min.max_steps 500
    "min.energy_tol": "Default 0 · MACE",                               # deviations min.energy_tol 0.0
    "lammps.box_relax_pressure": "Not set: 0 GPa",
    "lammps.box_relax_pressure_tol": "Default 0.05 GPa · MACE",         # deviations 0.05 GPa
    "lammps.maxeval": "Not set: 10 × max steps",
    "lammps.min_dump_every": "Not set: about 50 frames",
    "md.temperature": "Default 298.15 K · MACE",                        # deviations md.temperature 298.15
    "md.timestep": "Default 1 fs · LAMMPS default",                     # timestep: metal 0.001 ps = 1 fs
    "md.steps": "Default 1000 · MACE",                                  # deviations md.steps 1000
    "md.thermostat": "Default 1 - Langevin (stochastic) · MACE",        # deviations md.thermostat langevin (D35)
    "md.friction": "Default 100 fs · MACE",                             # 1/γ = 1/(0.01 fs⁻¹) = 100 fs
    # deviations md.velocity_init maxwell-boltzmann; https://docs.lammps.org/velocity.html "dist = uniform"
    "md.velocity_init": "Default 1 - Maxwell-Boltzmann (gaussian) · MACE (LAMMPS: Uniform)",
    "md.seed": "Not set: a new seed, recorded in the run",
    # deviations md.frame_stride 10; brief §1 "Default 10 · MACE" with the unit "(steps)" of decision 3, which the
    # default line shows as it shows every unit ("Default 298.15 K · MACE")
    "md.frame_stride": "Default 10 steps · MACE",
    "md.analysis.mser_batch": "Default 5 · MACE",                       # deviations mser_batch 5
    "md.analysis.mser_min_batches": "Default 4 · MACE",                 # deviations mser_min_batches 4
}


def _sel(kind, d=3):
    return PartialSelection(code="lammps", calc_type=kind, dimensionality=d, extra=dict(FF))


def _layout(sel):
    return codes.get("lammps").prompt_layout(sel)


@pytest.mark.parametrize("kind", ["SP", "OPT", "MD"])
@pytest.mark.parametrize("d", [3, 2, 1, 0])
def test_sections_and_basic_advanced_of_every_key(kind, d):
    sel = _sel(kind, d)
    specs = schema.specs_for(sel)
    layout = _layout(sel)
    assert list(layout.sections) == SECTIONS
    by_key = {s.key: s for s in specs}
    rows = [r for r in ROWS if r[1] in by_key]
    assert [k for k in layout.order if k in by_key and k not in ("lammps.box_relax", "opt.cell_relax")] == \
        [r[1] for r in rows]
    for sec, key, text, advanced in rows:
        assert layout.section_of[key] == sec, key
        assert bool(layout.advanced.get(key, by_key[key].advanced)) is advanced, key
        assert schema._text(by_key[key], "lammps") == text, key
    assert all(layout.section_of.get(k) for k in by_key), "a key outside the four sections"
    if kind == "OPT":
        m, conv = layout.merged          # LMP-SET1: What to optimize, then Convergence (round 70 Q6a)
        assert conv.id == "min.convergence"
        assert (m.id, m.text, m.section, m.keys) == ("lammps.box_relax", "What to optimize", "optimization",
                                                    ("lammps.box_relax",))
        assert [lab for lab, _ in m.choices(3)] == ["Atoms only", "Cell and atoms"]
        assert [lab for lab, _ in m.choices(2)] == ["Atoms only", "In-plane cell and atoms"]
        assert m.current(3, {"lammps.box_relax": False}) == "Atoms only"
    else:
        assert layout.merged == ()


@pytest.mark.parametrize("kind", ["SP", "OPT", "MD"])
def test_units(kind):
    for spec in schema.specs_for(_sel(kind, 2)):
        assert labels.display_unit_text(spec, "lammps") == UNITS.get(spec.key), spec.key


@pytest.mark.parametrize("kind,d", [("OPT", 3), ("OPT", 2), ("MD", 3), ("MD", 2), ("SP", 2)])
def test_default_lines(kind, d):
    sel = _sel(kind, d)
    specs = schema.specs_for(sel)
    values = {"lammps.box_relax": True} if kind == "OPT" else {}
    form = schema.to_form_json(specs, sel, values=values)
    lines = {f["key"]: f["default"]["line"] for f in form["fields"]}
    for key, line in LINES.items():
        if key in lines:
            assert lines[key] == line, key
    if d == 2:
        assert lines["lammps.box_margin"] == "Not set: vdW cutoff + 2 Å"
    assert labels.program("lammps") == "LAMMPS"


def test_damping_time_is_shown_in_fs():
    """UX-1 §1.3: shown 100 fs for the canonical γ 0.01 fs⁻¹ (1/0.01 = 100); typed 200 fs stores 1/200 = 0.005."""
    sel = _sel("MD")
    specs = schema.specs_for(sel)
    spec = next(s for s in specs if s.key == "md.friction")
    assert labels.to_display(spec, 0.01, "lammps") == 100.0
    assert labels.from_display(spec, 200.0, "lammps") == 0.005
    assert labels.from_display(spec, 100.0, "lammps") == 0.01
    form = schema.to_form_json(specs, sel)
    field = next(f for f in form["fields"] if f["key"] == "md.friction")
    assert field["units"] == "fs" and field["default"]["value"] == 0.01      # the stored γ is unchanged
    assert form["values_display"]["md.friction"] == "100"
    resolved, _ = schema.validate_with_origins(specs, {}, sel)
    assert (resolved["md.friction"].value, resolved["md.friction"].origin) == (0.01, "deviation")
    with pytest.raises(ValueError):
        labels.from_display(spec, 0.0, "lammps")


def test_force_norm_list():
    """UX-3 §1: the tuple reordered so LAMMPS's default (two) is 1; the values unchanged."""
    spec = next(s for s in schema.specs_for(_sel("OPT")) if s.key == "min.force_norm")
    assert spec.choices == ("two", "max", "inf")
    assert spec.choice_labels == ("Whole-system 2-norm", "Largest atom force", "Largest component")
    assert labels.choice_numbers(spec) == [1, 2, 3]
    listed = schema._offered_choices(spec, {}, None)
    for n, value in ((1, "two"), (2, "max"), (3, "inf")):
        assert schema._parse_answer(spec, str(n), listed, "lammps") == value
        assert schema._parse_answer(spec, value, listed, "lammps") == value


def test_cli_section_gates():
    sel = _sel("MD")
    layout = _layout(sel)
    rx = schema.layout_regexes("LAMMPS", layout)
    for sec, text in SECTIONS:
        assert re.search(rx["expert:" + sec], "x\nLAMMPS %s advanced settings? [y/N] " % text), sec


#: UX-3 §1, copied: key -> (values, labels) in list order, the default first; decision 1: static lists equal to
#: LAMMPS's tables (``lammps/capabilities.py``: ``record()``'s thermostats table ``:140``, VELOCITY_DISTRIBUTIONS ``:49``,
#: MINIMIZERS ``:50``)
LISTS = {
    "md.thermostat": (("langevin", "nose-hoover"), ("Langevin (stochastic)", "Nosé-Hoover")),
    "md.velocity_init": (("maxwell-boltzmann", "uniform"), ("Maxwell-Boltzmann (gaussian)", "Uniform")),
    "min.algorithm": (("cg", "sd"), ("Conjugate gradient (cg)", "Steepest descent (sd)")),
}


def _generic(key):
    from mace.calculations import md, opt
    return next(s for s in md.option_specs() + opt.option_specs() if s.key == key)


def test_the_lists_equal_lammps_capability_tables():
    """Decision 1 (A2): one static list per spec, so a LAMMPS table that drifts from it fails here."""
    from mace.codes.lammps import capabilities as caps
    tables = {"md.thermostat": tuple(caps.record("native").thermostats),
              "md.velocity_init": tuple(caps.VELOCITY_DISTRIBUTIONS), "min.algorithm": tuple(caps.MINIMIZERS)}
    for key, (values, texts) in LISTS.items():
        spec = _generic(key)
        assert spec.type == "choice", key
        assert spec.choices == values == tables[key], key
        assert spec.choice_labels == texts, key


@pytest.mark.parametrize("key", sorted(LISTS))
def test_the_lists_on_every_surface(key):
    """README §3: each choice takes its number and its ASCII value; the CLI's list, the form's and the MCP enum are
    the same values in the same order (round 67 parity)."""
    values, texts = LISTS[key]
    kind = "OPT" if key.startswith("min.") else "MD"
    sel = _sel(kind)
    specs = schema.specs_for(sel)
    spec = next(s for s in specs if s.key == key)
    listed = schema._offered_choices(spec, {}, None)
    assert [c.label for c in listed] == list(texts)
    assert labels.choice_numbers(spec) == [1, 2]
    for n, value in enumerate(values, 1):
        assert schema._parse_answer(spec, str(n), listed, "lammps") == value
        assert schema._parse_answer(spec, value, listed, "lammps") == value
    form = schema.to_form_json(specs, sel)
    field = next(f for f in form["fields"] if f["key"] == key)
    assert [c["value"] for c in field["choices"]] == list(values)
    assert [c["label"] for c in field["choices"]] == list(texts)
    assert [c["num"] for c in field["choices"]] == [1, 2]


def test_frame_stride_in_steps():
    """Decision 3: "(steps)" is display only; a whole number stays the int it was, a fraction is refused with the int
    codec's own words, and the stored value is unchanged."""
    sel = _sel("MD")
    specs = schema.specs_for(sel)
    spec = next(s for s in specs if s.key == "md.frame_stride")
    assert spec.units is None and spec.type == "int"
    assert labels.to_display(spec, 10, "lammps") == 10
    listed = []
    assert schema._parse_answer(spec, "20", listed, "lammps") == 20
    with pytest.raises(ValueError, match="must be an integer"):
        schema._parse_answer(spec, "10.5", listed, "lammps")
    resolved, _ = schema.validate_with_origins(specs, {}, sel)
    assert resolved["md.frame_stride"].value == 10
