"""The shared presentation texts of the generated setup surfaces (QE, LAMMPS; UX contract §3, UX-1 §1).

One table per concept, read by the CLI questions, the banner, ``--help``, the GUI form JSON and MCP, so every surface
shows the same label, number and default line:

- ``LABELS``: the label of each generic key (one label per concept across codes, CRYSTAL's text where its pane has the
  concept); ``label(spec, code)`` wins over a label set in ``mace.calculations``; a code-specific spec keeps its own.
- ``fmt_num``: the one number format; ``display_units(code)``: a code's display units (``DISPLAY_UNITS`` of
  ``mace.codes.<code>.defaults``), which never reach an options file, a plan, a sidecar or the database.
- ``default_line``: the one line under a field that says what the default is and where it comes from (display only:
  the stored ``ResolvedDefault`` note is untouched).
- ``choice_numbers``: the number of each choice of a list (tiers from 0, every other list from 1, restarting per group).
- the method-type and functional-group tables (rounds 53, 58, 59) and the short captions of values a code does not
  offer (``SHORT_REASONS``; the full ``Refusal.reason`` stays what a refusal shows).

Module level: stdlib only. ``mace.codes.<code>.defaults`` is imported inside the functions that read it (lazy), so
importing this module imports no backend and adds nothing to MACE's startup imports.
"""
import dataclasses
import importlib
import math
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["LABELS", "METHOD_TYPE_LABEL", "SECTION_LABELS", "LABEL_EXCEPTIONS", "GROUP_SHORT", "POLICY_TEXT",
           "BUILDER_NOT_SET", "SHORT_REASONS", "METHOD_TYPES", "DFT_GROUPS", "HF_GROUPS", "NONLOCAL_VDW_SUFFIX",
           "TIER_KEYS", "DisplayUnit", "label", "help_line", "section_label", "program", "display_units", "fmt_num",
           "fmt_value", "to_display", "from_display", "display_unit_text", "default_line", "choice_numbers",
           "group_label_of", "DIMENSIONALITY_LABELS", "DETECTED", "MODEL_ROWS", "dimensionality_label", "axis_rows",
           "metavar", "alias_of", "POLICY_DETECTED", "select_text",
           "not_set_text", "SHOWN_DIGITS"]

#: key -> (label, {code: override}) (UX-1 §1.1; README rule 8)
LABELS: Mapping[str, Tuple[str, Mapping[str, str]]] = MappingProxyType({
    "scf.tier": ("SCF tolerances", {}),
    "scf.energy_tol": ("SCF energy tolerance", {}),
    "scf.max_cycles": ("SCF max cycles", {}),
    "scf.smearing": ("Smearing", {}),
    "scf.smearing_width": ("Smearing width", {}),
    "spin.polarized": ("Spin polarized", {}),
    "spin.lock": ("Locked spin difference (nα − nβ)", {}),
    "spin.initial_moment": ("Starting magnetization", {}),
    "kmesh.grid": ("k-point mesh", {}),
    "kmesh.spacing": ("k spacing", {}),
    "opt.tier": ("Convergence", {}),
    "opt.grad_rms_tol": ("Force tolerance (RMS)", {"qe": "Force tolerance (largest component)"}),
    "opt.energy_tol": ("Energy tolerance", {}),
    "opt.max_steps": ("Max optimization steps", {}),
    "opt.cell_relax": ("Relax the cell", {}),
    "opt.trust_radius_max": ("Max ionic step", {}),
    "min.force_tol": ("Force tolerance", {}),
    "min.force_norm": ("Force norm", {}),
    "min.max_steps": ("Max optimization steps", {}),
    "min.energy_tol": ("Energy tolerance", {}),
    "min.algorithm": ("Minimizer", {}),
    "md.temperature": ("Temperature", {}),
    "md.timestep": ("Time step", {}),
    "md.steps": ("Steps", {}),
    "md.thermostat": ("Thermostat", {}),
    "md.friction": ("Damping time", {}),
    "md.seed": ("Random seed", {}),
    "md.velocity_init": ("Initial velocities", {}),
    "md.frame_stride": ("Save every", {}),
    "md.analysis.mser_batch": ("MSER batch size", {}),
    "md.analysis.mser_min_batches": ("Fewest batches for equilibration", {}),
})
METHOD_TYPE_LABEL = "Method type"
#: section id -> label; a section without a row reads ``id.replace("_", " ").capitalize()`` (UX-BLD1 appends rows)
SECTION_LABELS: Dict[str, str] = {
    # the Builder's (UX-BLD1 §1.1)
    "embedding": "3D embedding",
    "new_fragment": "New fragment",
}
#: key -> (code, that code's own text, why the texts differ) (README rule 8's one listed exception)
LABEL_EXCEPTIONS: Mapping[str, Tuple[str, str, str]] = MappingProxyType({
    "scf.smearing": ("crystal", "Fermi smearing",
                     "CRYSTAL's SMEAR is Fermi-Dirac only; Quantum ESPRESSO's switch turns on any of four smearing "
                     "types"),
})
#: a group label -> its short form in a default line (``Default Hybrid 4 - HSE06``)
GROUP_SHORT: Mapping[str, str] = MappingProxyType({
    "LDA/LSD Functionals": "LDA", "GGA Functionals": "GGA", "meta-GGA Functionals": "meta-GGA",
    "Hybrid Functionals (including range-separated)": "Hybrid", "Composite (3c)": "Composite (3c)",
    "Hartree-Fock Methods": "HF", "PseudoDojo (norm-conserving)": "PseudoDojo", "Your own": "Your own",
    "Installed from a tarball": "Installed",
})
#: a policy (``core.kmesh`` names, ``random_recorded`` and ``<prefix>:<name>`` value policies) -> the text after
#: ``Default <v> · `` (UX-1 §1.4 "other policies")
POLICY_TEXT: Mapping[str, str] = MappingProxyType({
    "scf_density": "from the structure",
    "transport_spacing": "from the structure",
    "dftb": "from the structure",
    "inheritance": "from the parent",
    "parent_is": "from the parent",
    "random_recorded": "a new seed, recorded in the run",       # = the field's Not set text (REV-b 36, U10)
    "qe_periodicity:detected": "your dimensionality answer",
    "qe_cell_dofree:dimension": "from the structure",
    # display policies (G4: a value the writer resolves, shown before it is written; never stored)
    "qe_pseudo:site": "from your site settings",
    "qe_pseudo:functional": "MACE's default for the functional",       # brief: "the first installed" (see derive)
    "qe_pseudo:user folder": "your own folder",
    "qe_opt:atoms_only": "hybrid stresses in Quantum ESPRESSO do not match the energy",
    "qe_isolated:structure": "from the structure",
    "qe_cell:3d": "MACE",                                        # write.py _cell_3d: primitive unless set
})
#: key -> a value flag's ``--help`` metavar where the label's last word is not what is typed (REV-b 39)
METAVARS: Mapping[str, str] = MappingProxyType({"md.analysis.mser_min_batches": "BATCHES",
                                               "qe.starting_magnetization": "M", "qe.london_c6": "C6", "qe.disk_io": "LEVEL",
                                               "qe.pseudo_family": "FAMILY"})
#: display units that name a count: the metavar of a flag shown in one is that unit (``STEPS``, ``ITERATIONS``)
COUNT_UNITS = frozenset({"steps", "iterations"})
#: the policies whose default line adds `` (detected <n>D)`` when the shown dimensionality differs from the
#: structure's (G5; issue 20: ``Default 1 - 3D · your dimensionality answer (detected 2D)``)
POLICY_DETECTED = frozenset({"qe_periodicity:detected"})
#: key -> the text after ``Not set: `` in a code-less form (the Builder; UX-BLD1 fills it)
BUILDER_NOT_SET: Dict[str, str] = {
    # PB-C2
    "insert.pore": "the largest pore",
    "stack.top": "a copy of this structure (a homobilayer)",
    # UX-BLD1 §1.2; with an element chosen, builder_routes._form names ASE's value (``reference_lattice_text``)
    "wulff.lattice": "ASE's reference value for the element",
    "cluster.lattice": "ASE's reference value for the element",
    "groups.symprec": "0.1 Å for a molecule, 0.001 Å for a periodic structure",
    "wulff.e100": "the {100} family left out",
    "wulff.e110": "the {110} family left out",
    "wulff.e111": "the {111} family left out",
    "file.record": "the first record",
    "perceive.charge": "the structure's charge",
    # a twisted bilayer's top layer: the open structure again (BUILDER_UX_AUDIT B8)
    "moire.top": "a copy of this structure (a homobilayer)",
    # PB-E3
    "pyxtal.thickness": "PyXtal chooses it from the cell volume",
    # PB-E2b
    "subst.with": "no element (vacancies only)",
    # PB-N4
    "carve.site": "atom 1",
    "compose.replace": "every atom",
    "orderings.replace": "every atom",
    # PB-C1
    "crystal.b": "the crystal system's value, where it fixes one",
    "crystal.c": "the crystal system's value, where it fixes one",
    "crystal.alpha": "the crystal system's value, where it fixes one",
    "crystal.beta": "the crystal system's value, where it fixes one",
    "crystal.gamma": "the crystal system's value, where it fixes one",
    "crystal.as_group": "the chosen space group",
    # PB-C1c
    "reduce.repeat": "no repeat",
    # the dialog adds `` (last: <seed>)`` after a preview drew one
    "seed": "random",
}
#: (code, axis or key, value) -> the short caption of a value the code does not offer (``group:<id>`` for a group);
#: a display text only, the full ``Refusal.reason`` stays what a refusal shows (README D6); an "arrives in MACE" caption
#: names its code's ``capabilities.RELEASE`` (FREQ; round 206 "11c") or ``FULL_RELEASE`` (the ensembles, BAND, DOSS; rounds 342, 347)
SHORT_REASONS: Mapping[Tuple[str, str, Any], str] = MappingProxyType({
    ("lammps", "ensemble", "nve"): "arrives in the MACE 1.2.0 full release",
    ("lammps", "ensemble", "npt"): "arrives in the MACE 1.2.0 full release",
    ("lammps", "ensemble", "nph"): "arrives in the MACE 1.2.0 full release",
    ("lammps", "ensemble", "muvt"): "later (GCMC or hybrid GCMC + MD)",
    ("lammps", "ensemble", "osmotic"): "later",
    ("qe", "method_type", "HF"): "Quantum ESPRESSO runs DFT only in this release",
    ("qe", "method_type", "POSTHF"): "later",
    ("crystal", "method_type", "POSTHF"): "later",
    ("qe", "method.functional", "group:3C"): "none in Quantum ESPRESSO",
    ("qe", "calc_type", "BAND"): "arrives in the MACE 1.2.0 full release",
    ("qe", "calc_type", "DOSS"): "arrives in the MACE 1.2.0 full release",
    ("qe", "calc_type", "FREQ"): "arrives in MACE 1.2.1",
    # each the value's full refusal reason shortened, its meaning kept
    **{("qe", "calc_type", k): "Quantum ESPRESSO does not run %s" % k
       for k in ("CHARGE+POTENTIAL", "COOP", "CPHF", "ELASTIC", "EOS", "MD", "ORBITALS", "QHA", "TAU", "TRANSPORT",
                 "XFAC", "SPOLBP")},
    **{("qe", "method", n): "3c composites need CRYSTAL's Gaussian basis"
       for n in ("B973C", "HF3C", "HFSOL3C", "HSE3C", "HSESOL3C", "PBEH3C", "PBESOL03C")},
    ("lammps", "method", "EQeq"): "EQeq charges run only through mace calc",
    ("lammps", "method", "GFN-FF"): "runs through xtb (mace calc), not through LAMMPS",
})
#: the dimensionality list (UX-1 §1.9, R7): value -> label, listed 3, 2, 1, 0; the detected one gains DETECTED
DIMENSIONALITY_LABELS: Mapping[int, str] = MappingProxyType({3: "3D (bulk)", 2: "2D (slab)", 1: "1D (polymer)",
                                                             0: "0D (molecule)"})
DETECTED = " (detected)"
#: a code whose method axis is its model (LAMMPS): method class -> (the form row's label, the list's one group)
MODEL_ROWS: Mapping[str, Tuple[str, str]] = MappingProxyType({"forcefield": ("Force field", "Classical force fields")})
#: the method types and functional groups (rounds 53, 58, 59; README rule 3): fixed for every code, in this order
METHOD_TYPES: Tuple[Tuple[str, str], ...] = (("HF", "Hartree-Fock (HF)"), ("DFT", "Density Functional Theory (DFT)"),
                                             ("POSTHF", "Post-HF"))
DFT_GROUPS: Tuple[Tuple[str, str], ...] = (("LDA", "LDA/LSD Functionals"), ("GGA", "GGA Functionals"),
                                           ("MGGA", "meta-GGA Functionals"),
                                           ("HYBRID", "Hybrid Functionals (including range-separated)"),
                                           ("3C", "Composite (3c)"))
HF_GROUPS: Tuple[Tuple[str, str], ...] = (("HF", "Hartree-Fock Methods"), ("3C", "Composite (3c)"))
NONLOCAL_VDW_SUFFIX = " (nonlocal vdW)"
#: the tier lists, numbered from 0 as CRYSTAL numbers its tolerance tiers (``d12_constants.py`` "0: Loose")
TIER_KEYS = frozenset({"scf.tier", "opt.tier"})
#: the significant digits of a number shown in a display unit converted from MACE's canonical unit (G8: the stored
#: 0.068028 eV reads 0.005 Ry, not 0.00499997 Ry); a typed value is converted exactly
SHOWN_DIGITS = 5
def alias_of(key: str, value: Any, code: Optional[str] = None) -> Any:
    """The canonical value an alias of the choice ``key`` names (any case for a text), else None (G3: spellings a
    choice takes on input, flag, options file or typed answer, and never lists): the ``CHOICE_ALIASES`` table (key ->
    {alias: canonical}) of ``mace.codes.<code>.defaults``, ``code`` defaulting to the key's prefix (``qe.smearing``)."""
    if code is None:
        code = key.split(".", 1)[0] if "." in key else None
    table = _table(code, "CHOICE_ALIASES").get(key) or {}
    if value in table:
        return table[value]
    if isinstance(value, str):
        low = value.lower()
        for alias, canonical in table.items():
            if isinstance(alias, str) and alias.lower() == low:
                return canonical
    return None


def select_text(text: str) -> str:
    """A label as it reads after ``Select <CODE> `` (G7: ``Select QE method type``): the first letter in lower case,
    unless the first word is an abbreviation (a second capital: ``SCF tolerances``, ``BFGS history``)."""
    first = text.split(" ", 1)[0]
    if not first or not first[0].isupper() or any(c.isupper() for c in first[1:]):
        return text
    return text[0].lower() + text[1:]

@dataclasses.dataclass(frozen=True)
class DisplayUnit:
    """How a code shows one key: ``units`` on every surface, ``to_display(canonical)`` and ``from_display(shown)``."""
    units: str
    to_display: Callable[[float], float]
    from_display: Callable[[float], float]


# --- the code's module tables (mace.codes.<code>.defaults, read lazily) ---------------------------------------------

def _defaults_module(code: Optional[str]) -> Any:
    if not code:
        return None
    try:
        return importlib.import_module("mace.codes.%s.defaults" % code)
    except ImportError:
        return None


def _code_label(code: str) -> str:
    try:
        from mace import codes
        return codes.entry(code).label
    except Exception:  # boundary: an unregistered name still gets a text
        return code


def program(code: Optional[str]) -> str:
    """The program a code's manual rows name (``PROGRAM`` of ``<code>.defaults``: ``pw.x``), else the code's label."""
    if not code:
        return ""
    return getattr(_defaults_module(code), "PROGRAM", None) or _code_label(code)


def _table(code: Optional[str], name: str) -> Mapping[Any, Any]:
    return getattr(_defaults_module(code), name, None) or {}


def display_units(code: Optional[str]) -> Mapping[str, DisplayUnit]:
    """``DISPLAY_UNITS`` of ``mace.codes.<code>.defaults`` (key -> ``DisplayUnit``); {} for none."""
    return _table(code, "DISPLAY_UNITS")


# --- labels and help -------------------------------------------------------------------------------------------------

def label(spec: Any, code: Optional[str] = None) -> str:
    """A spec's label: the ``LABELS`` row of a generic key (the code's override first), else the spec's own label,
    prompt, help or key (a code-specific spec keeps its own label)."""
    row = LABELS.get(spec.key)
    if row is not None:
        text, overrides = row
        return overrides.get(code or "", text)
    return spec.prompt or spec.label or spec.help or spec.key


def help_line(spec: Any, code: Optional[str] = None, native_key: str = "") -> str:
    """The meaning (the code's ``HELP`` row where it shows the value as something else, REV-b 39), plus
    `` · <prog>: <native_key>`` when the code's manual names the key (UX-1 §1.2)."""
    text = (_table(code, "HELP").get(spec.key) if code else None) or spec.help or spec.label or spec.key
    if code and native_key:
        return "%s · %s: %s" % (text, program(code), native_key)
    return text


def section_label(section_id: str) -> str:
    return SECTION_LABELS.get(section_id) or section_id.replace("_", " ").capitalize()


def metavar(spec: Any, code: Optional[str] = None) -> str:
    """A value flag's metavar in ``--help``: the label's last word in upper case, parentheses left out
    (``--k-spacing SPACING``, issue 41); a count shown in a unit word reads as that unit (``--md-frame-stride
    STEPS``), and ``METAVARS`` names the rest whose last word is not what is typed (FIX-W20, REV-b 39)."""
    import re
    if spec.key in METAVARS:
        return METAVARS[spec.key]
    unit = _unit_of(spec, code)
    if unit in COUNT_UNITS:
        return unit.upper()
    words = [w for w in re.findall(r"[A-Za-z0-9_]+", re.sub(r"\([^)]*\)", " ", label(spec, code)))
             if re.search("[A-Za-z]", w)]
    return words[-1].upper() if words else "VALUE"


def dimensionality_label(value: int, detected: Optional[int] = None) -> str:
    """``3D (bulk)``; the detected one followed by `` (detected)`` (UX-1 §1.9)."""
    text = DIMENSIONALITY_LABELS.get(value, "%dD" % value)
    return text + DETECTED if detected is not None and value == detected else text


# --- numbers ---------------------------------------------------------------------------------------------------------

def fmt_num(v: Any) -> str:
    """The one number format (UX-1 §1.3, README D7): an int as its digits; a float with 1e-3 <= |v| < 1e6 as
    ``format(v, ".6g")``; any other float as ``<mantissa>e<exponent>`` (``3e-4``, ``1e-11``, ``1e6``)."""
    if type(v) is bool or not isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if v == 0:
        return "0"
    if not math.isfinite(v):
        return str(v)
    if 1e-3 <= abs(v) < 1e6:
        return format(v, ".6g")
    m, e = format(v, ".5e").split("e")
    m = m.rstrip("0").rstrip(".")
    return "%se%d" % (m, int(e))


def _unit_of(spec: Any, code: Optional[str]) -> Optional[str]:
    du = display_units(code).get(spec.key)
    return du.units if du is not None else spec.units


def display_unit_text(spec: Any, code: Optional[str]) -> Optional[str]:
    """The unit a surface shows for ``spec`` (the code's display unit, else ``spec.units``)."""
    return _unit_of(spec, code)


def _map_numbers(value: Any, fn: Callable[[float], float]) -> Any:
    if type(value) is bool or isinstance(value, str) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(_map_numbers(v, fn) for v in value)
    if isinstance(value, (int, float)):
        return fn(float(value))
    return value


def _round_shown(v: float) -> float:
    return float("%.*g" % (SHOWN_DIGITS, v))


def shown_number(spec: Any, value: Any, code: Optional[str]) -> Any:
    """``to_display`` for a display surface: a converted number rounded to ``SHOWN_DIGITS`` significant digits (G8;
    display only; ``to_display`` stays exact for an answer typed back)."""
    du = display_units(code).get(spec.key)
    if du is None:
        return value
    return _map_numbers(value, lambda v: _round_shown(du.to_display(v)))


def to_display(spec: Any, value: Any, code: Optional[str]) -> Any:
    """A canonical value in the code's display unit (the value itself when the code has no display unit for it)."""
    du = display_units(code).get(spec.key)
    return value if du is None else _map_numbers(value, du.to_display)


def from_display(spec: Any, value: Any, code: Optional[str]) -> Any:
    """A value typed in the display unit, back in the canonical unit (an int spec stays an int when it was one)."""
    du = display_units(code).get(spec.key)
    return value if du is None else _map_numbers(value, du.from_display)


def fmt_value(spec: Any, value: Any, code: Optional[str], *, choices: Sequence[Any] = (),
              with_unit: bool = True) -> str:
    """``value`` (canonical) as a surface shows it: display unit, ``fmt_num``, ``a × b × c``, ``Yes``/``No``, a
    choice as ``<n> - <label>`` (``<GROUP_SHORT> <n> - <label>`` in a list of >= 2 groups)."""
    if spec.type == "bool" or type(value) is bool:
        return "Yes" if value else "No"
    if spec.type in ("choice", "dynamic_choice") and choices:
        return _choice_text(spec, value, choices)
    shown = shown_number(spec, value, code)
    if isinstance(shown, (list, tuple)) and shown and all(isinstance(v, (int, float)) for v in shown):
        text = " × ".join(fmt_num(v) for v in shown)
    elif isinstance(shown, (int, float)):
        text = fmt_num(shown)
    else:
        text = str(shown)
    unit = _unit_of(spec, code) if with_unit else None
    return "%s %s" % (text, unit) if unit else text


# --- numbered and grouped lists (UX-1 §1.7) --------------------------------------------------------------------------

def _value_of(ch: Any) -> Any:
    return ch.value if hasattr(ch, "value") else ch


def _label_of(ch: Any) -> str:
    return ch.label if hasattr(ch, "label") else str(ch)


def choice_numbers(spec: Any, values: Optional[Sequence[Any]] = None) -> List[int]:
    """The number of each choice of ``spec`` (``values``: the listed values in order, else ``spec.choices``): a
    tier list from 0, a list of >= 2 groups from 1 inside each group, any other list from 1. The CLI and the form
    both read it."""
    values = list(spec.choices) if values is None else [_value_of(v) for v in values]
    groups = getattr(spec, "choice_groups", ()) or ()
    if len(groups) >= 2:
        out = []
        for v in values:
            for _, members in groups:
                if v in members:
                    out.append(1 + [m for m in members if m in values].index(v))
                    break
            else:
                out.append(0)
        return out
    start = 0 if spec.key in TIER_KEYS else 1
    return list(range(start, start + len(values)))


def group_label_of(spec: Any, value: Any) -> Optional[str]:
    for glabel, members in getattr(spec, "choice_groups", ()) or ():
        if value in members:
            return glabel
    return None


def _choice_text(spec: Any, value: Any, choices: Sequence[Any]) -> str:
    values = [_value_of(c) for c in choices]
    if value not in values:
        return str(value)
    i = values.index(value)
    n = choice_numbers(spec, values)[i]
    text = "%d - %s" % (n, _label_of(choices[i]))
    groups = getattr(spec, "choice_groups", ()) or ()
    if len(groups) >= 2:
        glabel = group_label_of(spec, value)
        if glabel is not None:
            text = "%s %s" % (GROUP_SHORT[glabel], text)
    return text


# --- the default line (UX-1 §1.4) ------------------------------------------------------------------------------------

def _manual_shown(spec: Any, manual: Any, code: Optional[str], choices: Sequence[Any]) -> str:
    """The manual's value as the line shows it: a choice or bool by its label alone, a number in the display unit."""
    value = manual.value
    if spec.type == "bool" or type(value) is bool:
        return "Yes" if value else "No"
    if spec.type in ("choice", "dynamic_choice"):
        for ch in choices:
            if _value_of(ch) == value:
                return _label_of(ch)
        return str(value).capitalize() if isinstance(value, str) else str(value)
    try:
        from mace.codes import schema
        canonical = schema._to_spec_units(value, manual.units, spec.units)
    except (ValueError, ImportError):
        return "%s %s" % (fmt_num(value), manual.units) if manual.units else fmt_num(value)
    return fmt_value(spec, canonical, code)


def not_set_text(spec: Any, code: Optional[str]) -> str:
    """``Not set: <what the code does>`` of an unset optional field (contract R4; the code's ``NOT_SET`` row)."""
    if not code:
        text = BUILDER_NOT_SET.get(spec.key)
        return "Not set: %s" % text if text else "Not set"
    text = _table(code, "NOT_SET").get(spec.key)
    return "Not set: %s" % (text or "%s decides" % program(code))


def unset_toggle(spec: Any, code: Optional[str]) -> Optional[bool]:
    """The value the code uses for an unset toggle (its ``UNSET_TOGGLES`` row), else None (U6)."""
    value = _table(code, "UNSET_TOGGLES").get(spec.key) if code else None
    return value if isinstance(value, bool) else None


def default_line(spec: Any, resolved: Any, manual: Any = None, code: Optional[str] = None, *,
                 choices: Sequence[Any] = (), policy: Optional[str] = None, detected: Optional[int] = None) -> str:
    """The default line of one field (display only; ``resolved`` is the stored ``ResolvedDefault``, untouched).

    ``manual``: the code's ``ManualDefault`` for the spec's setting (None when it has none); ``choices``: the listed
    ``Choice``s of a choice field; ``policy``: the policy name that resolved the value (origin ``policy``);
    ``detected``: the structure's periodicity, for a ``POLICY_DETECTED`` policy."""
    value, origin = resolved.value, resolved.origin
    if value is None:
        return not_set_text(spec, code)
    shown = fmt_value(spec, value, code, choices=choices)
    if not code:
        return "Default %s · yours" % shown if origin == "user" else "Default %s" % shown
    prog = program(code)
    if origin == "user":
        return "Default %s · yours" % shown
    if origin in ("parent", "parent-mapped"):
        return "Default %s · from the parent" % shown
    if origin == "policy":
        text = POLICY_TEXT.get(policy or "")
        if text and policy in POLICY_DETECTED and detected is not None:
            text = "detected from the structure" if detected == value else text + " (detected %dD)" % detected
        return "Default %s · %s" % (shown, text) if text else "Default %s" % shown
    if origin == "deviation":
        rule = _table(code, "MANUAL_RULES").get(spec.key)
        if rule:
            return "Default %s · MACE (%s: %s)" % (shown, prog, rule)
        if manual is not None and not _no_manual(manual):
            return "Default %s · MACE (%s: %s)" % (shown, prog, _manual_shown(spec, manual, code, choices))
        return "Default %s · MACE" % shown
    rule = _table(code, "MANUAL_RULES").get(spec.key)
    if rule:                                    # the manual has no plain value: the value shown is MACE's pick
        return "Default %s · MACE (%s: %s)" % (shown, prog, rule)
    return "Default %s · %s default" % (shown, prog)


def _no_manual(manual: Any) -> bool:
    from mace.core.options import NO_MANUAL_DEFAULT
    return manual.value is NO_MANUAL_DEFAULT


# --- the axis rows of a form (UX-1 §1.10, CRT-UX M1) -----------------------------------------------------------------

def _model_names(code: str, method_class: Optional[str]) -> Tuple[Optional[str], Tuple[str, ...]]:
    """(class, names) of a code whose method axis is its model: the class given, else its first supported one."""
    try:
        from mace import codes
        caps = codes.get(code).capabilities
    except Exception:  # boundary: an unloadable code has no axis row
        return None, ()
    if method_class is None:
        method_class = next((c for c, row in caps.method_classes.items() if row[0] == "supported"), None)
    support = caps.models.get(method_class) if method_class else None
    return method_class, (tuple(support.names) if support is not None else ())


def axis_rows(selection: Any, choices: Sequence[Any]) -> List[Dict[str, Any]]:
    """The form's rows for an axis that is not a spec: a code whose method is its model (LAMMPS's force field) gets
    one ``method`` row with the CLI's list (the model's names in order, one group), each choice numbered, and the
    default line of its first name (MACE's pick, ``cli._models``). ``choices``: the method axis's ``Choice``s (or
    their dicts) from ``base.options``; [] for any other code."""
    code = getattr(selection, "code", None)
    if not code:
        return []
    cls, names = _model_names(code, (getattr(selection, "extra", None) or {}).get("method_class"))
    row = MODEL_ROWS.get(cls or "")
    if row is None or not names:
        return []
    by_value = {}
    for ch in choices:
        d = dict(ch) if isinstance(ch, Mapping) else ch.to_dict()
        by_value.setdefault(d["value"], d)
    listed = []
    for n, name in enumerate(names, 1):
        d = dict(by_value.get(name) or {"value": name, "label": name, "offered": True, "reason": "",
                                        "status": "supported", "note": "", "short": "", "later": False})
        d["num"] = n
        listed.append(d)
    out = {"axis": "method", "section": "method", "label": row[0],
           "groups": [{"label": row[1], "values": list(names)}], "choices": listed,
           "default": {"line": "Default 1 - %s · MACE" % names[0]}}
    help_text = _table(code, "MODEL_HELP").get(cls or "")
    if help_text:                               # the row's help line, as a field's (REV-b 39: readable, no key words)
        out["help"] = help_text
    return [out]


# --- the Builder's form tables (UX-BLD1 §1.2; append-only, read by mace.gui.builder_routes._form) --------------------

#: key -> the quick picks of a triple field, in order (a click fills the three boxes); BUILDER_UX_AUDIT.md §4.0 B7
BUILDER_PRESETS: Mapping[str, Tuple[Tuple[int, int, int], ...]] = MappingProxyType({
    "wire.direction": ((0, 0, 1), (1, 1, 0), (1, 1, 1)),
})
#: (key, value) -> the title of a choice drawn as a short segment (the long name the label leaves out)
BUILDER_CHOICE_TITLES: Mapping[Tuple[str, Any], str] = MappingProxyType({
    ("wulff.structure", "fcc"): "Face-centered cubic",
    ("wulff.structure", "bcc"): "Body-centered cubic",
    ("wulff.structure", "sc"): "Simple cubic",
})
