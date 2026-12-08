"""Import rules of ``mace/codes`` (CODES contract §1 L1-L3, §6).

Subprocesses run from the repository root with ``PYTHONPATH`` pointing at it and nothing else
(``minimal_env``), so an import-order bug that a unit import hides shows up here: ``mace.codes``
and ``mace.codes.base`` before ``pandas`` (the pyarrow crash class), every ``mace.core`` module before
``pandas`` (CORE §14), ``mace --help`` loading no ``mace.codes``/``mace.methods``/``mace.core`` (L2), and
static scans of what ``mace/codes`` and ``mace/core`` may import (L1, L3/R19).
"""
import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from helpers import REPO_ROOT, minimal_env

TIMEOUT = 120


def _run(args, **kw):
    return subprocess.run([sys.executable] + list(args), cwd=str(REPO_ROOT),
                          env=minimal_env(PYTHONPATH=str(REPO_ROOT)), capture_output=True, text=True,
                          timeout=TIMEOUT, **kw)


def _py(code):
    return _run(["-c", textwrap.dedent(code)])


def _importtime_names(stderr):
    out = []
    for line in stderr.splitlines():
        if line.startswith("import time:"):
            parts = line.split("|")
            if len(parts) == 3:
                out.append(parts[2].strip())
    return out


def test_l2_help_loads_no_codes_methods_or_core():
    proc = _run(["-X", "importtime", str(REPO_ROOT / "mace_cli"), "--help"])
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = _importtime_names(proc.stderr)
    assert loaded, "no -X importtime output"
    bad = [n for n in loaded if n.split(".")[:2] in (["mace", "codes"], ["mace", "methods"], ["mace", "core"])]
    assert not bad, bad


def test_codes_then_pandas():
    pytest.importorskip("pandas")
    proc = _py("""
        import mace.codes, mace.codes.base
        import pandas
        pandas.DataFrame({"a": [1]}).to_dict()
        print("OK")
    """)
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr[-2000:]


def _core_modules():
    return sorted("mace.core." + p.stem for p in (REPO_ROOT / "mace" / "core").glob("*.py") if p.stem != "__init__")


@pytest.mark.parametrize("module", _core_modules())
def test_core_module_then_pandas(module):
    pytest.importorskip("pandas")
    proc = _py("import %s\nimport pandas\nprint('OK')\n" % module)
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr[-2000:]


# --- static scans -------------------------------------------------------------------------------------

# mace/codes/<dir>/ may import mace.calculators inside functions; lammps since 2026-11-04 (PL-A; CODES §1 L3,
# LAMMPS.md O2: the UFF typing modules uff_typing, uff_params and uff, imported only in function bodies)
_CALCULATOR_OK = ("xtb", "mlip", "ase", "lammps")
_RESERVED = ("Backend", "Capabilities", "RunRef")  # mace/calculators/base.py names (L3)


def _module_of(path, root=REPO_ROOT):
    parts = list(Path(path).relative_to(root).with_suffix("").parts)
    is_pkg = parts[-1] == "__init__"
    return ".".join(parts[:-1] if is_pkg else parts), is_pkg


def _imported(node, module, is_pkg):
    """Absolute module names an import node names (relative ones resolved)."""
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    if node.level:
        pkg = module.split(".") if is_pkg else module.split(".")[:-1]
        pkg = pkg[:len(pkg) - node.level + 1]
        stem = ".".join(pkg + ([node.module] if node.module else []))
    else:
        stem = node.module or ""
    return [stem] + ["%s.%s" % (stem, a.name) for a in node.names]


def _scan(source, module, is_pkg, rel_dir):
    """R19/L3 problems of one ``mace/codes`` module."""
    problems = []
    tree = ast.parse(source)

    def walk(node, in_function):
        for child in ast.iter_child_nodes(node):
            fn = in_function or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                names = _imported(child, module, is_pkg)
                if any(n == "mace.calculators" or n.startswith("mace.calculators.") for n in names):
                    if not (in_function and rel_dir in _CALCULATOR_OK):
                        problems.append("line %d imports mace.calculators" % child.lineno)
                for a in child.names:
                    if (a.asname or a.name.split(".")[-1]) in _RESERVED:
                        problems.append("line %d binds %s" % (child.lineno, a.asname or a.name))
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and child.name in _RESERVED:
                problems.append("line %d defines %s" % (child.lineno, child.name))
            if isinstance(child, (ast.Assign, ast.AnnAssign)) and not in_function:
                targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                for t in targets:
                    if isinstance(t, ast.Name) and t.id in _RESERVED:
                        problems.append("line %d defines %s" % (child.lineno, t.id))
            walk(child, fn)

    walk(tree, False)
    return problems


def _codes_files():
    return sorted((REPO_ROOT / "mace" / "codes").rglob("*.py"))


def test_codes_files_exist():
    assert {p.name for p in _codes_files()} >= {"__init__.py", "base.py"}


@pytest.mark.parametrize("path", _codes_files(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_r19_l3_static_scan(path):
    module, is_pkg = _module_of(path)
    rel = path.relative_to(REPO_ROOT / "mace" / "codes").parts
    rel_dir = rel[0] if len(rel) > 1 else ""
    assert _scan(path.read_text(), module, is_pkg, rel_dir) == []


@pytest.mark.parametrize("source,rel_dir,module,bad", [
    ("import mace.calculators.base\n", "xtb", "mace.codes.xtb.backend", True),
    ("def f():\n    import mace.calculators.base\n", "xtb", "mace.codes.xtb.backend", False),
    ("def f():\n    from mace.calculators import xtb\n", "crystal", "mace.codes.crystal.backend", True),
    ("def f():\n    from ...calculators import base\n", "mlip", "mace.codes.mlip.backend", False),
    ("from ...calculators import base\n", "mlip", "mace.codes.mlip.backend", True),
    ("from mace.calculators.base import Capabilities as Caps\n", "ase", "mace.codes.ase.backend", True),
    ("class Backend:\n    pass\n", "qe", "mace.codes.qe.backend", True),
    ("RunRef = None\n", "", "mace.codes.base", True),
    ("from mace.core.run import RunHandle\nclass CrystalBackend:\n    pass\n", "crystal", "mace.codes.crystal.backend",
     False),
])
def test_static_scan_finds_violations(source, rel_dir, module, bad):
    assert bool(_scan(source, module, False, rel_dir)) is bad


def test_l1_core_never_imports_codes():
    bad = []
    for path in sorted((REPO_ROOT / "mace" / "core").rglob("*.py")):
        module, is_pkg = _module_of(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for n in _imported(node, module, is_pkg):
                    if n == "mace.codes" or n.startswith("mace.codes."):
                        bad.append("%s:%d %s" % (path.relative_to(REPO_ROOT), node.lineno, n))
    assert not bad, bad
