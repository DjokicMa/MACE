"""The sentence for a Python package that is not installed: which one, for what, and how to get it.

``mace analyze``, the GUI's tasks, MCP and the Line drawing turn a failed import into it at their edge
(``missing_module``). A reader that is called from more than one place says itself what the package is for (``needs``).
Stdlib only.
"""
import importlib.util
import sys
from contextlib import contextmanager
from typing import Iterator, Optional

__all__ = ["MISSING_PACKAGE", "MISSING_PART", "PIP_NAMES", "MissingPackage", "missing_module", "needs"]

#: import name -> the name pip installs it by: the packages of requirements.txt and requirements-optional.txt
PIP_NAMES = {**{n: n for n in ("numpy", "matplotlib", "ase", "spglib", "seekpath", "rich", "pandas", "plotly", "scipy",
                               "kaleido", "phonopy", "openpyxl", "mcp", "rdkit", "pymatgen", "bsym", "icet", "pyxtal",
                               "pdbfixer", "openmm", "PeptideBuilder", "pdb2pqr", "propka")},
             "yaml": "pyyaml", "skimage": "scikit-image", "Bio": "biopython", "PIL": "Pillow"}

MISSING_PACKAGE = "{kind} needs the Python package {package} ({hint})"
#: a module of the standard library that is not there (_sqlite3, tkinter): pip has none of them
MISSING_PART = "{kind} needs {module}, a part of Python itself that this Python was installed without"


class MissingPackage(ModuleNotFoundError):
    """A package or a part of Python that is not there; the message is the sentence, ``name`` the module."""


def missing_module(exc: BaseException, what: str) -> Optional[str]:
    """The sentence for the import that failed (``what``: the subject, "mace analyze local"), or None for any other
    error: a module of MACE's own, one MACE does not know, or a part missing inside an installed package is a fault to
    show whole."""
    if isinstance(exc, MissingPackage):
        return str(exc)
    if not isinstance(exc, ModuleNotFoundError):
        return None
    package, inside, _ = (exc.name or "").partition(".")
    if inside and _installed(package):
        return None
    if package in sys.stdlib_module_names:
        return MISSING_PART.format(kind=what, module=package)
    if package not in PIP_NAMES:
        return None
    return MISSING_PACKAGE.format(kind=what, package=PIP_NAMES[package], hint=f"pip install {PIP_NAMES[package]}")


def _installed(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


@contextmanager
def needs(what: str) -> Iterator[None]:
    """Wrap the lazy import of a package: missing, it raises ``MissingPackage`` with the sentence for ``what``."""
    try:
        yield
    except ModuleNotFoundError as exc:
        why = missing_module(exc, what)
        if why is None:
            raise
        raise MissingPackage(why, name=exc.name.partition(".")[0]) from None
