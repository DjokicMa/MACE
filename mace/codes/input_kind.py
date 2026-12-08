"""The calculation kind of another code's input, or why MACE does not run it.

``backend.calc_kind_of_input`` is ``None`` for an input MACE does not set up (QE's ``calculation = 'nscf'``,
``'bands'``, ``'md'``, ``'vc-md'``; a LAMMPS script with no run or minimize MACE writes). The four places that read an
input's kind (``mace submit``, ``mace run``, the callback's ``register_run`` and LAMMPS's job sizing) refuse such an
input with its reason; before, each took it for an SP and ran it.

The reason is the code's own: the refusal text of the code's schema row for an assignment the input makes
(``key_refusal(key, value)``, a backend member found by name, for a value of a key the code otherwise takes: QE's
NOT_YET for ``calculation = 'nscf'``), else NOT_RUN with the kinds the code runs. Nothing here names a code.
"""
import re
from pathlib import Path
from typing import Any, Optional, Tuple

# a namelist-style assignment, ``key = 'value'`` or ``key = value`` (the value without quotes)
_ASSIGNMENT = re.compile(r"""(?m)^\s*([A-Za-z_][A-Za-z0-9_]*(?:\(\d+\))?)\s*=\s*['"]?([^'",\s/]+)""")


def _supported(backend: Any) -> Tuple[str, ...]:
    return tuple(k for k, row in backend.capabilities.calc_kinds.items() if row[0] == "supported")


def kind_or_refusal(backend: Any, inp: Path, text: str) -> Tuple[Optional[str], Optional[str]]:
    """``(kind, None)`` for an input whose kind the backend reads, else ``(None, reason)``."""
    kind = backend.calc_kind_of_input(Path(inp), text)
    if kind is not None:
        return kind, None
    refuse = getattr(backend, "key_refusal", None)
    if refuse is not None:
        for key, value in _ASSIGNMENT.findall(text or ""):
            if refuse(key, None):               # a key the code's writer sets itself is not about the kind
                continue
            reason = next((r for r in (refuse(key, v) for v in (value, value.lower())) if r), None)
            if reason:
                return None, reason
    from mace.codes.base import _product
    from mace.core.refusal import NOT_RUN
    label = (_product(backend) if getattr(backend, "label", None) else None) or getattr(backend, "name", "this code")
    return None, NOT_RUN.format(code=label, what="the calculation of %s" % Path(inp).name,
                                listing=", ".join(_supported(backend)) or "none")
