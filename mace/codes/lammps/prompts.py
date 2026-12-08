"""LAMMPS's prompt layout (QL-H1b; LAMMPS.md LK39, LC8; round 27 item 4, ruling 9; UX-3 §1).

CRYSTAL23's layout (UX contract §3.2): the sections Structure, Method, Optimization (OPT) and Molecular dynamics (MD),
each with its Basic rows and its own Advanced gate ("LAMMPS <Section> advanced settings?"). The force field is the
Method section's Basic row as the method axis (UX-1's ``axis_rows``), asked before the defaults, so a section with
only Advanced rows (Structure, and Method on the CLI) shows only its gate. The defaults banner and "keep these default
settings?" apply (Yes asks nothing more). An OPT asks C5 (``lammps.box_relax``) as the one "What to optimize" choice
with ``relax_label``'s texts capitalized ("Atoms only", "Cell and atoms", "In-plane cell and atoms" on a slab);
``opt.cell_relax`` is never asked for LAMMPS (its gate hides it for a force field). An OPT asks the force tolerance as
the "Convergence" list (round 70 Q6a), the tiers from 0 setting ``min.force_tol`` to their resolved values, or
``Custom…`` asking ``min.force_tol`` and ``min.energy_tol``.
"""
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from mace.codes import schema as _schema
from mace.codes.lammps.schema import magnetic_specs, relax_label
from mace.core.calc_types import base_kind

SECTIONS: Tuple[Tuple[str, str], ...] = (("structure", "Structure"), ("method", "Method"),
                                         ("optimization", "Optimization"), ("md", "Molecular dynamics"))

#: section id -> its keys in surface order (UX-3 §1); ``specs_for`` lists only the keys of the selected kind
KEYS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("structure", ("lammps.supercell", "lammps.supercell_stretch", "lammps.box_margin")),
    ("method", ("lammps.vdw_cutoff", "lammps.vdw_switch_width")),
    ("optimization", ("lammps.box_relax", "opt.cell_relax", "min.algorithm", "min.force_tol", "min.force_norm",
                      "min.max_steps", "min.energy_tol", "lammps.box_relax_pressure",
                      "lammps.box_relax_pressure_tol", "lammps.maxeval", "lammps.min_dump_every")),
    ("md", ("md.temperature", "md.timestep", "md.steps", "md.thermostat", "md.friction", "md.velocity_init",
            "md.seed", "md.frame_stride", "md.analysis.mser_batch", "md.analysis.mser_min_batches")),
)

#: the Advanced rows among the generic specs (each ``lammps.*`` spec carries its own ``advanced`` flag)
ADVANCED = {"md.analysis.mser_batch": True, "md.analysis.mser_min_batches": True}


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def box_choices(dimensionality: Optional[int]) -> Sequence[Tuple[str, Mapping[str, Any]]]:
    return [(_cap(relax_label(False, dimensionality)), {"lammps.box_relax": False}),
            (_cap(relax_label(True, dimensionality)), {"lammps.box_relax": True})]


def box_current(dimensionality: Optional[int], values: Mapping[str, Any]) -> str:
    return _cap(relax_label(bool(values.get("lammps.box_relax")), dimensionality))


WHAT_TO_OPTIMIZE = _schema.MergedQuestion("lammps.box_relax", "What to optimize", "optimization",
                                          ("lammps.box_relax",), box_choices, box_current)

CUSTOM = "Custom…"
#: the tier choices' labels (the tiers of the deviation rows -> text, as QE and CRYSTAL name them; UX item 28)
TIER_TEXT = {"Loose": "Loose", "Standard": "Standard", "Tight": "Tight", "VeryTight": "Very tight"}
#: the Convergence list's keys (its place is the first's) and the word before each value in a choice's label
CONVERGENCE_KEYS = ("min.force_tol", "min.energy_tol")
CONVERGENCE_WORDS = {"min.force_tol": "forces", "min.energy_tol": "energy"}
#: a question with options: ``merged_default`` over a list of ``MergedChoice``s
_LISTED = _schema.MergedQuestion("", "", "", (), lambda d: (), lambda d, v: "", options=lambda v, c: ())


def _resolved(selection, ctx, key, tier):
    """``key``'s spec and its default in ``tier`` (``resolve_default`` over the deviation rows: no number here)."""
    spec = next((s for s in _schema.specs_for(selection, ctx=ctx) if s.key == key), None)
    if spec is None:
        return None, None
    return spec, _schema.resolve_default(spec, code="lammps", selection=selection, tier=tier, ctx=ctx).value


def _shown(spec, value) -> str:
    from mace.codes import labels
    return labels.fmt_value(spec, value, "lammps")


def _convergence_options(selection):
    """The tiers, each setting and labeled by the keys whose value differs between the tiers (the force tolerance;
    the energy tolerance is 0 in every tier), then ``Custom…``, which asks both keys and names the resolved values
    when they match no tier (a parent's or a flag's: "Custom… (forces 0.013 eV/Å)")."""
    def options(values: Mapping[str, Any], ctx: Any) -> List[_schema.MergedChoice]:
        found = {t: {k: _resolved(selection, ctx, k, t) for k in CONVERGENCE_KEYS} for t in TIER_TEXT}
        shown = {t: {k: _shown(s, v) for k, (s, v) in f.items() if s and v is not None} for t, f in found.items()}
        differ = ([k for k in CONVERGENCE_KEYS if len({shown[t].get(k) for t in TIER_TEXT}) > 1]
                  or list(CONVERGENCE_KEYS))
        out = []
        for t, text in TIER_TEXT.items():
            parts = ["%s %s" % (CONVERGENCE_WORDS[k], shown[t][k]) for k in differ if k in shown[t]]
            out.append(_schema.MergedChoice("%s (%s)" % (text, ", ".join(parts)) if parts else text,
                                            {k: v for k, (s, v) in found[t].items() if s and k in differ},
                                            match={k: v for k, (s, v) in found[t].items() if s}, name=text))
        current = {k: values.get(k) for k in CONVERGENCE_KEYS if values.get(k) is not None}
        label = CUSTOM
        if current and not any(all(_schema._same(current.get(k), v) for k, v in o.match.items()) for o in out):
            std = found["Standard"]
            parts = ["%s %s" % (CONVERGENCE_WORDS[k], _shown(std[k][0], v)) for k, v in current.items()
                     if std[k][0] is not None and (k in differ or not _schema._same(v, std[k][1]))]
            label = "%s (%s)" % (CUSTOM, ", ".join(parts)) if parts else CUSTOM
        out.append(_schema.MergedChoice(label, {}, asks=CONVERGENCE_KEYS, name=CUSTOM))
        return out
    return options


def convergence(selection) -> _schema.MergedQuestion:
    """The OPT "Convergence" list (round 70 Q6a; UX contract §3.0 R2-R4): 0 Loose, 1 Standard, 2 Tight, 3 Very tight,
    4 Custom…, numbered from 0 as CRYSTAL and QE number their tiers."""
    options = _convergence_options(selection)
    return _schema.MergedQuestion(
        "min.convergence", "Convergence", "optimization", CONVERGENCE_KEYS,
        lambda dim: [(o.label, dict(o.values)) for o in options({}, None)],
        lambda dim, values: _schema.merged_default(_LISTED, dim, values, options(values, None)).label,
        options=options, start=0)


def layout(selection) -> _schema.PromptLayout:
    opt = base_kind(selection.calc_type) == "OPT"
    # the grayed Magnetic order row in the section its spec names (Method, where QE places it too), outside ``order``
    return _schema.PromptLayout(
        sections=SECTIONS, section_of={**{s.key: s.section for s in magnetic_specs()},
                                       **{key: sec for sec, keys in KEYS for key in keys}},
        order=tuple(key for _, keys in KEYS for key in keys), advanced=dict(ADVANCED),
        merged=(WHAT_TO_OPTIMIZE, convergence(selection)) if opt else ())
