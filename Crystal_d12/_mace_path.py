"""Find the MACE package for a script in Crystal_d12/ or Crystal_d3/ (imported for its effect).

The scripts import ``mace`` plainly (decision 24). An entry script imports this module first, before
any ``mace`` import, and it makes ``mace`` importable or stops:

1. ``mace`` is already imported and is MACE: nothing to do.
2. The first ``sys.path`` entry that holds a ``mace`` package is MACE: nothing to do. (Another package
   named ``mace``, such as mace-torch, falls through to 3, so MACE goes ahead of it.)
3. This file's folder's parent holds MACE (the repository layout): it goes first on ``sys.path``.
4. ``$MACE_HOME`` holds MACE (a copy of the script outside the install): it goes first on ``sys.path``.
5. Otherwise one line on stderr and exit status 2.

MACE is told apart by a file, ``mace/queue/manager.py`` (as mace/utils/install_home.py does), never by
importing it. Standard library only (os, sys). Crystal_d12/_mace_path.py and Crystal_d3/_mace_path.py
are the same file.
"""
import os
import sys

# An empty PYTHONPATH entry (a ":" at an end) is the folder at hand, whose files Python would import before its own.
if "" in (os.environ.get("PYTHONPATH") or "-").split(os.pathsep):
    _kept = [p for p in os.environ["PYTHONPATH"].split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(_kept)
    if os.getcwd() not in [os.path.dirname(os.path.realpath(__file__)), *map(os.path.abspath, _kept)]:
        sys.path[:] = [p for p in sys.path if p != os.getcwd()]

NOT_FOUND = "MACE package not found: run this script through 'mace', or set MACE_HOME to the MACE install"


def _has(root):
    return bool(root) and os.path.isfile(os.path.join(root, "mace", "queue", "manager.py"))


def _holds_package(entry):
    folder = os.path.join(entry or os.curdir, "mace")
    return os.path.isfile(os.path.join(folder, "__init__.py")) or os.path.isfile(folder + ".py")


def _find():
    loaded = sys.modules.get("mace")
    if loaded is not None:
        path = getattr(loaded, "__file__", None)
        if path and _has(os.path.dirname(os.path.dirname(os.path.abspath(path)))):
            return
        sys.stderr.write(NOT_FOUND + " (another package named mace is loaded)\n")
        sys.exit(2)
    for entry in sys.path:
        if isinstance(entry, str) and _holds_package(entry):
            if _has(entry or os.curdir):
                return
            break
    for root in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.environ.get("MACE_HOME")):
        if _has(root):
            sys.path.insert(0, os.path.abspath(root))
            return
    sys.stderr.write(NOT_FOUND + "\n")
    sys.exit(2)


_find()
