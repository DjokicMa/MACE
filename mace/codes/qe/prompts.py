"""QE's prompt layout (QL-H1b; QE_PARITY.md §3.2, QC5, QC17; round 27 item 4, ruling 9; UX-2 §1).

``layout(selection)`` arranges QE's specs for ``mace.codes.schema.ask``: the sections of ``schema.SECTIONS`` with the
surface order and Basic/Advanced rows of ``schema.CATALOG`` (``ADVANCED`` over them; UX-2 §1, CRYSTAL23's layout);
"keep these default settings?" Yes asks nothing more (U-313, round 228 item 12 b: the banner names the family the
writer uses, ``shown_family``; its question is asked after "n"). The merged controls (G1) each set several keys from
one list, as CRYSTAL asks them:

- **What to optimize** (OPT): ``opt.cell_relax``, ``qe.cell_only`` and ``qe.cell_dofree`` as one choice whose labels
  name what moves (QC17; ``qe.cell_dofree`` keeps every other value under the Optimization section's Advanced rows,
  "Cell freedom", and a resolved value none of the choices sets reads "Other (set under Advanced: Cell freedom)");
  with a hybrid functional the writer's policy (``write._hybrid``: QE's hybrid stress does not match the energy)
  makes "Atoms only" the default and grays the cell choices (G4);
- **Wavefunction cutoff**: the family's three cutoff hints (``qe.cutoff_hint``, each with its value in Ry from the
  family manifest's hints for the structure's elements, × 2 Ha -> Ry as the writer computes it) or ``Custom…``
  (``qe.ecutwfc``);
- **k-point mesh**: automatic from the cell (``kmesh.grid``'s policy), from a k spacing (``kmesh.spacing``) or a
  custom mesh (``kmesh.grid``);
- **SCF tolerances** and **Convergence**: the tiers numbered from 0 (each with its resolved tolerances) or
  ``Custom…`` (the tolerance keys).

The method type (rounds 53, 58, 59; G9) is a display question before the functional (``schema.method_types()``), never
recorded. ``qe.dftd3_threebody`` sits in the hidden ``schema.MIRROR_SECTION`` (G6): the ``-3B`` dispersion names
set it (step 0), so it is neither drawn nor asked; its flag and options-file key still work.
"""
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from mace.codes import schema as _schema
from mace.codes.qe import schema
from mace.core.calc_types import base_kind
from mace.core.options import field, not_

ATOMS_ONLY = "Atoms only"
CELL_ONLY = "Cell only"
#: the choice listed only when the resolved values match none of the others (UX-2 §1)
OTHER = "Other (set under Advanced: Cell freedom)"
#: the "cell and atoms" choice of each dimensionality (``cell_dofree`` all, 2Dxy, x)
CELL_AND_ATOMS = {3: "all", 2: "2Dxy", 1: "x"}
#: that choice's label (UX-2 §1; "Cell freedom" keeps INPUT_PW's own wording of each value)
CELL_AND_ATOMS_LABELS = {3: "Cell and atoms", 2: "In-plane cell and atoms", 1: "Chain length and atoms"}
CUSTOM = "Custom…"
#: the tier choices' labels (``scf.tier``/``opt.tier`` values -> text; UX-2 §1)
TIER_TEXT = {"Loose": "Loose", "Standard": "Standard", "Tight": "Tight", "VeryTight": "Very tight"}
TIERS = tuple(TIER_TEXT)
#: the cutoff hints (``qe.cutoff_hint`` values) in list order
HINTS = ("hint:low", "hint:normal", "hint:high")
#: the caption of a cutoff hint a folder without a manifest cannot give
NO_HINTS = "the folder's files match no family manifest"
#: the caption of a cell choice a hybrid OPT cannot take (``labels.POLICY_TEXT["qe_opt:atoms_only"]``)
HYBRID_ATOMS_ONLY = "hybrid stresses in Quantum ESPRESSO do not match the energy"
#: the note of a molecule's one "What to optimize" choice (U-032 c)
NO_CELL = "a molecule has no cell to relax"
#: a key no resolved values hold: a choice whose match names it is never the default
NEVER = "opt.what:never"


def opt_choices(dimensionality: Optional[int]) -> Sequence[Tuple[str, Mapping[str, Any]]]:
    """QC17's choices by dimensionality (None: as 3D): (label, typed values)."""
    d = 3 if dimensionality is None else dimensionality
    out = [(ATOMS_ONLY, {"opt.cell_relax": False})]
    if d in CELL_AND_ATOMS:
        dofree = CELL_AND_ATOMS[d]
        out.append((CELL_AND_ATOMS_LABELS[d], {"opt.cell_relax": True, "qe.cell_dofree": dofree}))
    if d == 3:
        out.append((CELL_ONLY, {"opt.cell_relax": True, "qe.cell_only": True}))
        out.append((schema._DOFREE_LABELS["shape"], {"opt.cell_relax": True, "qe.cell_dofree": "shape"}))
    return out


def opt_current(dimensionality: Optional[int], values: Mapping[str, Any]) -> str:
    """The label of the resolved values (what the run optimizes when Enter keeps it); ``OTHER`` when they match none
    of ``opt_choices``."""
    d = 3 if dimensionality is None else dimensionality
    if values.get("opt.cell_relax") is False or d not in CELL_AND_ATOMS:
        return ATOMS_ONLY
    if values.get("qe.cell_only"):
        return CELL_ONLY
    dofree = values.get("qe.cell_dofree") or CELL_AND_ATOMS[d]
    listed = {vals.get("qe.cell_dofree"): lab for lab, vals in opt_choices(d) if "qe.cell_dofree" in vals}
    return listed.get(dofree, OTHER)


def _hybrid(functional: Any) -> bool:
    """The writer's own test (``write._hybrid``) on the named functional."""
    if not functional:
        return False
    from mace import methods
    from mace.codes.qe import write
    try:
        return write._hybrid(methods.descriptor(str(functional)))
    except Exception:  # boundary: an unknown name is no hybrid here; validate refuses it
        return str(functional) in schema.HYBRIDS


def _opt_options(selection):
    d = selection.dimensionality

    def options(values: Mapping[str, Any], ctx: Any) -> List[_schema.MergedChoice]:
        from mace.codes.qe import capabilities as caps
        hybrid = _hybrid(values.get("method.functional"))
        current = ATOMS_ONLY if hybrid else opt_current(d, values)
        out = []
        for label, vals in opt_choices(d):
            # the default is the one opt_current names (an empty match); the others never match
            match = {} if label == current else {NEVER: True}
            if hybrid and vals.get("opt.cell_relax"):
                out.append(_schema.MergedChoice(label, vals, match=match, offered=False, reason=caps.R21,
                                                short=HYBRID_ATOMS_ONLY))
            elif d is not None and d not in CELL_AND_ATOMS:
                # a molecule's one choice: no cell to relax, whatever the functional (U-032 c)
                out.append(_schema.MergedChoice(label, vals, match=match, note=NO_CELL))
            else:
                # a hybrid's "Atoms only" is the writer's policy where it grays a cell choice: its default line and
                # the banner name why
                note = HYBRID_ATOMS_ONLY if hybrid and label == ATOMS_ONLY else ""
                out.append(_schema.MergedChoice(label, vals, match=match, note=note))
        if current == OTHER:
            out.append(_schema.MergedChoice(OTHER, {}, match={}))
        return out
    return options


def _generic(selection, ctx, key):
    for s in _schema.specs_for(selection, ctx=ctx):
        if s.key == key:
            return s
    return None


def _resolved(selection, ctx, key, tier=None):
    spec = _generic(selection, ctx, key)
    if spec is None:
        return None, None
    return spec, _schema.resolve_default(spec, code="qe", selection=selection, tier=tier, ctx=ctx).value


def _shown(spec, value) -> str:
    from mace.codes import labels
    return labels.fmt_value(spec, value, "qe")


def _tier_options(selection, tier_key, keys, names):
    """The tier choices of ``keys`` (``names``: key -> the word before its value, "" for none): each labeled by the
    members whose value differs between the tiers (UX-4b carry (2): a member equal in every tier says nothing about
    the tier), all of them when none differs."""
    def options(values: Mapping[str, Any], ctx: Any) -> List[_schema.MergedChoice]:
        found = {t: {k: _resolved(selection, ctx, k, t) for k in keys} for t in TIERS}
        shown = {t: {k: _shown(s, v) for k, (s, v) in f.items() if s} for t, f in found.items()}
        differ = [k for k in keys if len({shown[t].get(k) for t in TIERS}) > 1] or list(keys)
        out = []
        for t in TIERS:
            parts = [("%s %s" % (names[k], shown[t][k])).strip() for k in differ if k in shown[t]]
            label = "%s (%s)" % (TIER_TEXT[t], ", ".join(parts)) if parts else TIER_TEXT[t]
            out.append(_schema.MergedChoice(label, {tier_key: t}, name=TIER_TEXT[t],
                                            match={tier_key: t, **{k: v for k, (s, v) in found[t].items() if s}}))
        out.append(_schema.MergedChoice(CUSTOM, {}, asks=tuple(keys), name=CUSTOM))
        return out
    return options


def _structure_elements(ctx) -> List[str]:
    structure = getattr(ctx, "structure", None)
    if structure is None:
        return []
    from mace.codes.qe import write
    out: List[str] = []
    for z in structure.numbers:
        if write._symbol(z) not in out:
            out.append(write._symbol(z))
    return out


def family_hints(family: Optional[str], elements: Sequence[str]) -> Optional[Mapping[str, float]]:
    """``{hint value: ecutwfc in Ry}`` of a bundled or installed family for ``elements`` (the writer's
    ``2 × max(hints[el][level])``, Ha -> Ry), else None (your own folder, no structure, an element missing)."""
    if not family or not elements:
        return None
    from mace.codes.qe import pseudo
    man = pseudo.manifest_of(family) or pseudo.bundled_manifest(family)
    table = (man or {}).get("elements") or {}
    try:
        return {h: 2.0 * max(float(table[el]["hints"][h.split(":", 1)[1]]) for el in elements) for h in HINTS}
    except (KeyError, TypeError, ValueError):
        return None


def shown_family(selection, values: Mapping[str, Any], ctx: Any):
    """G4's display policy of ``qe.pseudo_family``: the family the writer would use (``pseudo.derive``) and how."""
    from mace.codes.qe import pseudo
    try:
        family, how = pseudo.derive(None, values.get("method.functional"))
    except Exception:  # boundary: nothing installed; the line says Not set and the writer refuses (R10)
        return None
    return family, "qe_pseudo:" + how


#: the source of the starting magnetization a structure's moments give (U-312)
FROM_MOMENTS = "from the file's moments"


def _signed(v: float) -> str:
    if abs(v) < 5e-4:
        return "0"
    return ("+" if v > 0 else "−") + "%.3g" % abs(v)


def shown_moments(selection, values: Mapping[str, Any], ctx: Any) -> Optional[str]:
    """The banner's Starting magnetization when the structure carries moments (a magnetic CIF): each species the
    writer writes with its fraction, ``Ni1 +0.106, Ni2 −0.106, O 0 · from the file's moments`` (``write.py``: moment
    / the pseudopotential's valence, species by ``species_labels``), not the uniform value the input does not hold.
    None (the key's own line) without a structure, without moments, without spin, with a spin lock or a per-element
    or per-site value, or when the family's valences are not known here."""
    structure = getattr(ctx, "structure", None)
    if (structure is None or values.get("spin.polarized") is False or values.get("spin.lock") is not None
            or values.get("qe.starting_magnetization")):
        return None
    from mace.codes.qe import pseudo, write
    magmoms = list(getattr(structure, "magmoms", ()) or ())
    if not any(abs(m) >= write.MOMENT_KNOWN for m in magmoms):
        return None
    family = values.get("qe.pseudo_family") or (shown_family(selection, values, ctx) or (None,))[0]
    try:
        man = (pseudo.manifest_of(family) or pseudo.bundled_manifest(family)) if family else None
        table = (man or {}).get("elements") or {}
        _, species = write.species_labels(structure.numbers, magmoms)
        parts = ["%s %s" % (lab, _signed(write._clip(m / float(table[el]["z_valence"])))) for lab, el, m in species]
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    return "%s · %s" % (", ".join(parts), FROM_MOMENTS)


def shown_isolated(selection, values: Mapping[str, Any], ctx: Any):
    """G4's display policy of ``qe.assume_isolated``: what the writer writes when it is not set (``write.py``: '2D'
    for a written 2D cell, 'martyna-tuckerman' for 0D, nothing else)."""
    d = values.get("qe.periodicity")
    d = selection.dimensionality if d is None else d
    found = {2: "2D", 0: "martyna-tuckerman"}.get(d)
    return (found, "qe_isolated:structure") if found else None


def shown_cell(selection, values: Mapping[str, Any], ctx: Any):
    """G4's display policy of ``qe.cell``: the primitive cell the writer writes for a 3D structure when it is not
    set (``write._cell_3d``); None for a 2D, 1D or 0D structure, whose box is built (``NOT_SET`` says so)."""
    d = getattr(getattr(ctx, "structure", None), "periodicity", None)
    d = selection.dimensionality if d is None else d
    return ("primitive", "qe_cell:3d") if d in (3, None) else None


def _cutoff_options(selection):
    def options(values: Mapping[str, Any], ctx: Any) -> List[_schema.MergedChoice]:
        family = values.get("qe.pseudo_family") or (shown_family(selection, values, ctx) or (None,))[0]
        hints = family_hints(family, _structure_elements(ctx))
        labels = dict(zip(HINTS, schema._BY_KEY["qe.cutoff_hint"].choice_labels))
        out = []
        typed = values.get("qe.ecutwfc")
        for h in HINTS:
            label = labels[h] if hints is None else "%s (%s Ry)" % (labels[h], _fmt(hints[h]))
            offered = hints is not None or family != schema.PSEUDO_FAMILIES[-1]
            # a cutoff equal to the hint's (a parent's, which its writer recorded beside the hint) is that choice:
            # picking it writes the same ecutwfc (LMP-SET1's rule for a parent's tier, R4)
            same = hints is not None and typed is not None and _schema._same(typed, hints[h])
            out.append(_schema.MergedChoice(label, {"qe.cutoff_hint": h}, name=labels[h],
                                            match={"qe.ecutwfc": typed} if same else
                                            {"qe.cutoff_hint": h, "qe.ecutwfc": None}, offered=offered,
                                            reason="" if offered else NO_HINTS, short="" if offered else NO_HINTS))
        out.append(_schema.MergedChoice(CUSTOM, {}, asks=("qe.ecutwfc",), name=CUSTOM))
        return out
    return options


def _fmt(v) -> str:
    from mace.codes import labels
    return labels.fmt_num(v)


def _written_grid(selection, grid, values: Mapping[str, Any], ctx: Any):
    """The mesh the writer writes for the density rule's ``grid`` on a 3D structure: the writer's own mapping
    (``write.symmetric_scf_grid``) on the cell it writes, as ``write.write_input`` calls it, so the label names the
    mesh the input gets (diamond's primitive cell: 16 × 16 × 16, where the rule gives 16 × 16 × 12 on the conventional
    axes). Site keys of the moment map type the structure first, as the writer does (``write._site_typed``), and the
    rule's grid is that structure's. ``grid`` itself for any other structure, or when the cell cannot be built
    here."""
    structure = getattr(ctx, "structure", None)
    if grid is None or structure is None or getattr(structure, "periodicity", None) != 3:
        return grid
    from mace.codes.qe import write
    mag = values.get("qe.starting_magnetization") if values.get("spin.polarized", True) is not False else None
    sites = write.site_keyed(structure, mag)[0] if mag else {}
    if sites:                                        # the cell the site keys give, as the writer types it (A4)
        import dataclasses
        structure = write._site_typed(structure, sites)
        grid = _resolved(selection, dataclasses.replace(ctx, structure=structure), "kmesh.grid")[1]
        if grid is None:
            return grid
    symprec = float(values.get("qe.symprec") or write.SYMPREC)
    form = values.get("qe.cell")
    if base_kind(selection.calc_type or "") == "OPT" and values.get("qe.fixed_atoms"):
        form = "input"                               # the writer keeps the user's cell for fixed atoms (R36b)
    try:
        cell = write._cell_3d(structure, form, symprec)
        on = values.get("qe.symmetry") != "off"
        rotations = write._rotations(cell.lattice, cell.fractions, write._types(cell.numbers, cell.magmoms)[0],
                                     symprec) if on else []
        conventional = write._is_conventional_basis(cell.lattice, cell.structure((True, True, True)), symprec)
        written, _ = write.symmetric_scf_grid(grid, conventional, rotations)
    except (ImportError, ValueError):                # no spglib, or a cell spglib refuses: the rule's own grid
        return grid
    return tuple(written)


def _kmesh_options(selection):
    def options(values: Mapping[str, Any], ctx: Any) -> List[_schema.MergedChoice]:
        _, auto = _resolved(selection, ctx, "kmesh.grid")
        shown = _written_grid(selection, auto, values, ctx)
        label = "Automatic from the cell" if shown is None else "Automatic from the cell (%s)" % " × ".join(
            str(n) for n in shown)
        # without the structure (the form's labels-only ``current``) the automatic mesh is not known: no spacing
        # stands for it (a custom grid needs the structure to be told from it)
        match = {"kmesh.spacing": None} if ctx is None else {"kmesh.grid": auto, "kmesh.spacing": None}
        return [_schema.MergedChoice(label, {}, name="Automatic from the cell", match=match),
                _schema.MergedChoice("From a k spacing…", {}, asks=("kmesh.spacing",), name="From a k spacing…"),
                _schema.MergedChoice("Custom mesh…", {}, asks=("kmesh.grid",), name="Custom mesh…")]
    return options


def _plain(options):
    """A merged question's ``choices(dim)`` for the surfaces that read only labels and values (the form)."""
    return lambda dim: [(o.label, dict(o.values)) for o in options({}, None)]


def _current(options):
    return lambda dim, values: _schema.merged_default(_DUMMY, dim, values, options(values, None)).label


_DUMMY = _schema.MergedQuestion("", "", "", (), lambda d: (), lambda d, v: "", options=lambda v, c: ())


def _merged(id, text, section, keys, options, start=1):
    return _schema.MergedQuestion(id, text, section, keys, _plain(options), _current(options), options=options,
                                  start=start)


#: keys asked behind their section's Advanced gate whatever ``schema.CATALOG`` says: the periodic dimensionality
#: written is the dimensionality question ``mace convert`` asks first, so the Structure section asks it again only on
#: request (QE_PARITY.md §3.2 step 1: one dimensionality question; REV-W18 finding 5)
ADVANCED = {"qe.periodicity": True}

WHAT_TO_OPTIMIZE = _schema.MergedQuestion("opt.what", "What to optimize", "optimization",
                                          ("opt.cell_relax", "qe.cell_only", "qe.cell_dofree"), opt_choices,
                                          opt_current)
#: the method type (G9): a display question before the functional, never recorded
METHOD_TYPE = _schema.DisplayQuestion("method.type", "Method type", "method", "method.functional",
                                      lambda: schema.method_types(), "DFT")
#: keys no surface draws or asks (G6, R10): the -3B dispersion names set the three-body term
HIDDEN = {"qe.dftd3_threebody": schema.MIRROR_SECTION}
#: the cell-relaxation rows a hybrid OPT never uses: the writer runs it as atoms only (``write.py``
#: ``NOTE_HYBRID_ATOMS_ONLY``, R21), so What to optimize says "Atoms only" and these are not asked
CELL_ROWS = ("qe.press_conv_thr", "qe.cell_dofree", "qe.cell_dynamics", "qe.cell_factor", "qe.wmass", "qe.press")
#: keys asked, listed in the banner and drawn only when the ``When`` holds on the resolved values (FIX-W20, UX-2
#: carries (i) and (ii)): the smearing width only with smearing on, the cell rows not under a hybrid functional.
#: Display only (``PromptLayout.ask_when``): each value still resolves and is recorded, so no written input moves
ASK_WHEN = {"scf.smearing_width": field("scf.smearing").true(),
            **{key: not_(schema._HYBRID) for key in CELL_ROWS},
            # the starting moments come from the ordering's magnetic CIF once Magnetic order is set (MAG-SPEC §4.1)
            **{key: not_(field("magnetic.order").set())
               for key in ("spin.initial_moment", "qe.starting_magnetization")}}


def layout(selection) -> _schema.PromptLayout:
    section_of = {key: sec for sec, key, _ in schema.CATALOG}
    section_of.update({s.key: s.section for s in schema.KEY_SPECS})
    section_of.update(HIDDEN)
    opt = base_kind(selection.calc_type) == "OPT"
    merged = [_merged("basis.cutoff", "Wavefunction cutoff", "method", ("qe.cutoff_hint", "qe.ecutwfc"),
                      _cutoff_options(selection)),
              _merged("kmesh", "k-point mesh", "kpoints_scf", ("kmesh.grid", "kmesh.spacing"),
                      _kmesh_options(selection)),
              _merged("scf.tolerances", "SCF tolerances", "kpoints_scf", ("scf.tier", "scf.energy_tol"),
                      _tier_options(selection, "scf.tier", ("scf.energy_tol",), {"scf.energy_tol": ""}), start=0)]
    if opt:
        what = WHAT_TO_OPTIMIZE
        merged += [_schema.MergedQuestion(what.id, what.text, what.section, what.keys, what.choices, what.current,
                                          options=_opt_options(selection)),
                   _merged("opt.convergence", "Convergence", "optimization",
                           ("opt.tier", "opt.grad_rms_tol", "opt.energy_tol"),
                           _tier_options(selection, "opt.tier", ("opt.grad_rms_tol", "opt.energy_tol"),
                                         {"opt.grad_rms_tol": "forces", "opt.energy_tol": "energy"}),
                           start=0)]
    return _schema.PromptLayout(
        sections=schema.SECTIONS, section_of=section_of, order=tuple(key for _, key, _ in schema.CATALOG),
        advanced={**{key: adv for _, key, adv in schema.CATALOG}, **ADVANCED}, yes_keys=(),
        merged=tuple(merged), hidden_sections=(schema.MIRROR_SECTION,), questions=(METHOD_TYPE,), ask_when=ASK_WHEN,
        banner_text={"spin.initial_moment": shown_moments})
