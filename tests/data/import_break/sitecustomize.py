"""A broken package for the BK82 tests (``tests/test_fix_p3f_builder.py``): with this folder on PYTHONPATH, Python
imports this module at startup, and for a top-level name listed in ``MACE_TEST_BREAK`` (comma-separated) every import
finds a spec whose loader raises ``ImportError("broken wheel")``, as an installed but broken wheel does. The probes
(``importlib.util.find_spec``) still find the package, so only the import itself fails."""
import importlib.abc
import importlib.machinery
import os
import sys

_BREAK = frozenset(n for n in os.environ.get("MACE_TEST_BREAK", "").split(",") if n)


class _Broken(importlib.abc.Loader):
    def create_module(self, spec):
        raise ImportError("broken wheel")

    def exec_module(self, module):
        pass


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in _BREAK:
            return importlib.machinery.ModuleSpec(name, _Broken())
        return None


if _BREAK:
    sys.meta_path.insert(0, _Finder())
