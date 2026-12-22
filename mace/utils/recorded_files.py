"""Whether a file that a materials database names may be opened.

The command line opens any path a database names: that is the choice of the person who runs it. MACE GUI opens only
what a path the page asks for could name (``mace.gui.roots.recorded``): the server sets that rule for each request
(``only``), and the readers of recorded paths outside ``mace/gui`` ask it (``may_open``) before they open one, so a
refused file counts as gone. A request's task keeps the rule: its thread runs in a copy of the request's context
(``mace.gui.tasks``), a job of the process pool gets ``rule()`` with its payload (``mace.gui.pool``), and a command
that reads recorded paths (``mace recover``, an extraction) gets the folder in ``ROOT_ENV``.
"""
from __future__ import annotations

import contextlib
import contextvars
import os
from pathlib import Path
from typing import Callable, Optional

_RULE: contextvars.ContextVar[Optional[Callable[[object], bool]]] = contextvars.ContextVar("mace_recorded_files",
                                                                                          default=None)


class InFolder:
    """The rule of the folder ``root`` MACE GUI has open (it can be sent to another process). ``also``: the private
    copy of it a preview works in."""

    def __init__(self, root, *also):
        self.root, self.also = root, also

    def __call__(self, path) -> bool:
        from mace.gui.roots import recorded
        # a relative path is one of the working folder, where its reader opens it
        path = path if os.path.isabs(path) else os.path.join(os.getcwd(), path)
        return any(recorded(r, path)[0] is not None for r in (self.root, *self.also))


@contextlib.contextmanager
def only(rule: Optional[Callable[[object], bool]]):
    """Within it ``may_open(path)`` is ``rule(path)`` (this thread, this request)."""
    token = _RULE.set(rule)
    try:
        yield
    finally:
        _RULE.reset(token)


def rule() -> Optional[Callable[[object], bool]]:
    """The rule in force here, or None."""
    return _RULE.get()


def may_open(path) -> bool:
    """True without a rule (the command line)."""
    asked = _RULE.get()
    return asked is None or asked(path)


#: the folder MACE GUI has open (and a preview's copy of it, one a line), in the environment of a command it starts that
#: reads recorded paths
ROOT_ENV = "MACE_RECORDED_ROOT"


def of_environment() -> Optional[InFolder]:
    """The rule of the folder ``ROOT_ENV`` names; the variable is dropped, so no job submitted from here inherits it.
    None without the variable (the command line)."""
    folders = (os.environ.pop(ROOT_ENV, None) or "").split("\n")
    return InFolder(*(Path(f).resolve() for f in folders)) if folders[0] else None


def from_environment() -> None:
    """Take that rule, if any, for the rest of this process."""
    _RULE.set(of_environment())
