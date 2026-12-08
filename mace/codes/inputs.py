"""The inputs of the codes other than the default one in a folder: the rule ``mace submit <folder>`` applies.

``code_input_files(folder)`` lists the files of ``folder`` that carry the input suffix of a code other than the
default one (each backend's ``capabilities.input_suffixes``; ``.d12``/``.d3`` are left to CRYSTAL's route) and that
the code claims by content (``backend.claims_input`` over the first ``codes.INPUT_TEXT_CAP`` characters), sorted by
name: a QE ``.pwi``, a LAMMPS ``.lmp``, never a job log or a backup copy of an input. ``claimed_input(path)`` is
the content claim alone. GUI Submit, Run on This Node and MCP ``job_submit`` select a folder's inputs with it.

Module level: the standard library and the registry only (``mace.codes`` imports no backend); a folder that holds
no other file than ``.d12``/``.d3`` decks loads no code.
"""
import os
from pathlib import Path
from typing import Any, List, Optional

from mace import codes

__all__ = ["DECK_SUFFIXES", "other_codes", "claimed_input", "code_input_files"]

#: the default code's own deck suffixes (CRYSTAL's route takes them)
DECK_SUFFIXES = (".d12", ".d3")


def other_codes() -> List[Any]:
    """The backends of the registered codes other than the default one that load here, in registration order."""
    default = codes.code_or_default(None)
    out = []
    for name in codes.names():
        if name == default:
            continue
        try:
            out.append(codes.get(name))
        except codes.CodeUnavailable:
            continue
    return out


def claimed_input(path: Any, backends: Optional[List[Any]] = None) -> Optional[Any]:
    """The backend of the code other than the default one that claims the file ``path`` by its content, else None."""
    path = Path(path)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read(codes.INPUT_TEXT_CAP)
    except OSError:
        return None
    for backend in other_codes() if backends is None else backends:
        if backend.claims_input(path, text):
            return backend
    return None


def code_input_files(folder: Any) -> List[Path]:
    """The files of ``folder`` with the input suffix of a code other than the default one that the code claims by
    content, sorted by name (``mace submit <folder>``'s rule)."""
    folder = Path(folder)
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    candidates = [n for n in names if Path(n).suffix not in DECK_SUFFIXES and (folder / n).is_file()]
    if not candidates:
        return []
    backends = other_codes()
    suffixes = set()
    for backend in backends:
        suffixes.update(backend.capabilities.input_suffixes.values())
    suffixes -= set(DECK_SUFFIXES)
    return [folder / n for n in candidates
            if Path(n).suffix in suffixes and claimed_input(folder / n, backends) is not None]
