"""Symbolic links in a project folder: a folder can come from anyone, with links that lead to the user's other files.

MACE replaces no file through a link (``stop``, in the words of MACE GUI's save, ``Root.check_write``), and knows a
database by the file in its own folder, never by what a link there leads to (``in_folder``). Standard library only."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

CONTEXT = ".mace_context_"      # a workflow's own folder in its project folder (mace.workflow.context)


class LinkInTheWay(ValueError):
    """The file to write is a symbolic link; the text says which."""


def refusal(path) -> Optional[str]:
    """Why MACE does not write ``path``, or None."""
    if not os.path.islink(path):
        return None
    shown = "".join(c if c.isprintable() else "?" for c in str(path))
    return f"{shown} is a symbolic link; not overwritten"


def stop(path) -> None:
    """Before ``path`` is written: raises LinkInTheWay when it is a link."""
    why = refusal(path)
    if why:
        raise LinkInTheWay(why)


def in_folder(path) -> Path:
    """The absolute path of a database (or plan): its project folder resolved, a link at the file itself or at its
    workflow's ``.mace_context_*`` folder kept."""
    p = Path(path)
    p = p if p.is_absolute() else Path.cwd() / p
    folder = p.parent
    if folder.name.startswith(CONTEXT):
        return folder.parent.resolve() / folder.name / p.name
    return folder.resolve() / p.name
