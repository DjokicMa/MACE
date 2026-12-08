"""The one declaration of the nine Magnetic order options (MAG-SPEC §4.1, §6.1; CM-15).

``FIELDS`` holds them as plain records, in the SPEC's order; every surface is built from it: Quantum ESPRESSO's
catalog through ``option_specs`` (its flags, option-file keys, MCP names and form fields), CRYSTAL's flags through
``mace.magnetic.cli.add_arguments``, CRYSTAL's form through ``mace.magnetic.form``. ``Field.default`` is None for
every field: no value is stored until the user sets one ("Not set" stores no key).

``shown`` is the SPEC's "Shown when" as a small tuple, ``(field, op, value)`` on another field of this set
(``("order", "in", ("antiferromagnetic", "ferrimagnetic"))``), or None (always shown); ``option_specs`` turns it
into a ``When``. ``EXTRA_ORDER_VALUES`` are values of ``--magnetic-order`` on the command line only, never stored.
``codes`` names the codes a field is for (None: every code); Hold the starting net spin is CRYSTAL's only.

Standard library only at import; ``mace.core.options`` is imported inside ``option_specs``.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Optional, Sequence, Tuple

__all__ = ["Field", "FIELDS", "ORDER_VALUES", "EXTRA_ORDER_VALUES", "LOCK_CYCLES", "field", "option_specs"]

#: the stored values of Magnetic order, in the SPEC's order ("Not set" stores no key)
ORDER_VALUES = ("nonmagnetic", "ferromagnetic", "antiferromagnetic", "ferrimagnetic", "custom")
#: values of ``--magnetic-order`` on the command line only (never stored)
EXTRA_ORDER_VALUES = ("not-set", "ask")

_SET = ("ferromagnetic", "antiferromagnetic", "ferrimagnetic", "custom")
#: SCF cycles CRYSTAL holds the starting net spin of an ordering with a net moment (SPINLOCK), unless set
LOCK_CYCLES = 10


@dataclasses.dataclass(frozen=True)
class Field:
    """One option of the set: its key, type (``mace.core.options.TYPES``, or ``orderings``), label, choices with
    their labels, default (None: no value stored), units, tier, flag, one-line help and when it is shown."""
    key: str
    type: str
    label: str
    choices: Tuple[str, ...] = ()
    choice_labels: Tuple[str, ...] = ()
    default: Any = None
    units: Optional[str] = None
    advanced: bool = False
    cli_flag: str = ""
    help: str = ""
    shown: Optional[Tuple[str, str, Any]] = None
    codes: Optional[Tuple[str, ...]] = None


FIELDS: Tuple[Field, ...] = (
    Field("magnetic.order", "choice", "Magnetic order", ORDER_VALUES,
          ("Nonmagnetic", "Ferromagnetic", "Antiferromagnetic", "Ferrimagnetic", "Custom"),
          cli_flag="--magnetic-order", help="starting spin pattern; not-set writes today's input"),
    Field("magnetic.cell", "choice", "Search in", ("this", "2x", "4x", "supercell"),
          ("This cell", "Cells up to 2× the primitive cell", "Cells up to 4× the primitive cell", "A supercell…"),
          cli_flag="--magnetic-cell", help="where to search: this, 2x, 4x or supercell (default: this)",
          shown=("order", "in", ("antiferromagnetic", "ferrimagnetic", "custom"))),
    Field("magnetic.supercell", "matrix3i", "Supercell", cli_flag="--magnetic-supercell",
          help="the supercell searched: A,B,C or nine integers", shown=("cell", "eq", "supercell")),
    Field("magnetic.pick", "orderings", "Orderings", cli_flag="--magnetic-pick",
          help="orderings to write: ids, numbers, all or first:N",
          shown=("order", "in", ("antiferromagnetic", "ferrimagnetic"))),
    Field("magnetic.with_fm", "bool", "Also write the ferromagnetic state", cli_flag="--magnetic-with-fm",
          help="also write the ferromagnetic state",
          shown=("order", "in", ("antiferromagnetic", "ferrimagnetic", "custom"))),
    Field("magnetic.with_nm", "bool", "Also write the nonmagnetic calculation", cli_flag="--magnetic-with-nm",
          help="also write the nonmagnetic calculation", shown=("order", "in", _SET)),
    Field("magnetic.moments", "site_map", "Starting moments", units="μB", advanced=True,
          cli_flag="--magnetic-moment", help="starting moment in μB: El=MUB, Site=MUB or N=MUB",
          shown=("order", "in", _SET)),
    Field("magnetic.symprec", "float", "Symmetry tolerance", units="Å", advanced=True,
          cli_flag="--magnetic-symprec", help="symmetry tolerance of the search in Å (default: 1e-5)",
          shown=("order", "in", _SET)),
    Field("magnetic.lock_cycles", "int", "Hold the starting net spin", units="SCF cycles", advanced=True,
          cli_flag="--magnetic-lock-cycles", help="CRYSTAL: cycles to hold the net spin (10; 0: off)",
          shown=("order", "in", _SET), codes=("crystal",)),
)

_BY_KEY = {f.key: f for f in FIELDS}


def field(key: str) -> Field:
    """The record of ``key`` (``magnetic.order`` ...)."""
    return _BY_KEY[key]


def _when(shown: Optional[Tuple[str, str, Any]]):
    if shown is None:
        return None
    from mace.core.options import When
    name, op, value = shown
    return When(op, "field:magnetic." + name, tuple(value) if isinstance(value, (list, tuple)) else value)


def option_specs(code: str, *, skip: Sequence[str] = ()) -> tuple:
    """The ``OptionSpec`` of every field of ``FIELDS`` for ``code`` but those in ``skip`` and those of other codes
    (scope and section "method", no default): CRYSTAL's and Quantum ESPRESSO's are the same but Hold the starting
    net spin, CRYSTAL's. ``magnetic.pick`` has the type ``orderings``, which ``mace.core.options.TYPES`` holds once
    MAG-d adds it."""
    from mace.core.options import OptionSpec
    out = []
    for f in FIELDS:
        if f.key in skip or (f.codes is not None and code not in f.codes):
            continue
        out.append(OptionSpec(key=f.key, type=f.type, default=None, choices=f.choices, units=f.units,
                              scope="method", visible_when=_when(f.shown), help=f.help, cli_flag=f.cli_flag,
                              label=f.label, section="method", choice_labels=f.choice_labels,
                              advanced=f.advanced))
    return tuple(out)
