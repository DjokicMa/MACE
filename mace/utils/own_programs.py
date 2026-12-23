"""The programs MACE starts are its own, never files of the same name in a project folder.

A project folder can come from anyone. ``own_program`` is the path of a converter in this install, and
``module_argv`` runs one of MACE's modules in a folder without letting that folder's files (a ``json.py``, a
``mace/``) come first where Python looks for modules, as ``python -m`` does.
"""
import sys
from pathlib import Path
from typing import List

from mace.utils.install_home import INSTALL_ROOT

FOLDERS = {"CRYSTALOptToD12.py": "Crystal_d12", "NewCifToD12.py": "Crystal_d12", "d12creation.py": "Crystal_d12",
           "CRYSTALOptToD3.py": "Crystal_d3", "d3_interactive.py": "Crystal_d3", "d3_config.py": "Crystal_d3"}

#: a folder that holds no Python files of anyone but the administrator, for a child that needs no other one
NEUTRAL = "/"

_START = ("import sys; sys.path[:] = [sys.argv.pop(1)] + [p for p in sys.path if p]; import runpy; "
          "runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")
_SAID: set = set()


def own_program(name: str, folder) -> Path:
    """This install's ``name``; a file of that name in ``folder`` is not used, which one line says once."""
    other = Path(folder) / name
    own = INSTALL_ROOT / FOLDERS[name] / name
    if other.exists() and str(other) not in _SAID and not (own.exists() and other.samefile(own)):
        _SAID.add(str(other))
        print(f"MACE runs its own {name}; {other} is not used.", file=sys.stderr)
    return own


def module_argv(module: str, *args: str) -> List[str]:
    """``python -m module args`` of this install, whatever folder it starts in."""
    return [sys.executable, "-c", _START, str(INSTALL_ROOT), module, *args]
