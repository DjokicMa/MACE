"""Two layering moves of MACE 1.1.7: ``mace.gui.clean`` now lives in ``mace.preopt.clean`` (the old path is a
shim that is the moved module itself), and ``d12_atoms`` with its helpers and ``_covalent`` live in
``mace.preopt.structure_util`` (``mace.gui.structures`` re-exports every name)."""
import ast
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

TIMEOUT = 300

MOVED_NAMES = (
    "cellpar_to_cell", "_TWO_ORIGINS", "_RHOMBOHEDRAL", "_deck_spacegroup", "external_keyword",
    "_missing_external_message", "OpenInstead", "d12_atoms", "_LOW_GROUP_WORD", "_LOW_GROUP_KEY",
    "_low_dim_deck_atoms", "_block_structure", "_PYYKKO_HEAVY", "_covalent",
)
FUNCTIONS_AND_CLASSES = ("cellpar_to_cell", "_deck_spacegroup", "external_keyword", "_missing_external_message",
                         "OpenInstead", "d12_atoms", "_low_dim_deck_atoms", "_block_structure", "_covalent")

# the (module, name) pairs the product code reads through an old path at the wave's base (81e78b0b)
PRODUCT_PAIRS = """
mace.gui.clean:NOTHING
mace.gui.clean:NothingToClean
mace.gui.clean:check_bonds_held
mace.gui.clean:clean
mace.gui.clean:held_bonds
mace.gui.clean:periodic_mask
mace.gui.structures:OpenInstead
mace.gui.structures:_block_structure
mace.gui.structures:_covalent
mace.gui.structures:d12_atoms
""".split()

# _covalent([1, 6, 92, 292, 97]) and d12_atoms(dia_opt.d12) as mace.gui.structures gave them at the base
COVALENT_EXPECTED = [0.31, 0.76, 1.96, 1.96, 1.68]
DIA_OPT = (8, 227)


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR", "MACE_HOME")}
    env.update(extra)
    return env


def _code(code, cwd):
    r = subprocess.run([sys.executable, "-c", code], cwd=str(cwd), env=_env(), stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=TIMEOUT)
    assert r.returncode == 0, r.stderr[-2500:]
    return r.stdout.strip().splitlines()


# --- 1. identity of the moved clean module, both import orders ----------------------------------------
@pytest.mark.parametrize("order", ["old_first", "new_first"])
def test_old_clean_path_is_the_moved_module(order):
    first = ("import mace.gui.clean as a; import mace.preopt.clean as b" if order == "old_first"
             else "import mace.preopt.clean as b; import mace.gui.clean as a")
    code = (f"{first}\nassert a is b, (a, b)\n"
            "from mace.gui import clean as c\nassert c is b\n"
            "from mace.preopt import clean as d\nassert d is b\nprint('ok')")
    assert _code(code, REPO_ROOT) == ["ok"]


# --- 2. the re-exports are the same objects ------------------------------------------------------------
def test_structures_reexports_the_moved_names():
    from mace.gui import structures
    from mace.preopt import structure_util
    assert len(MOVED_NAMES) == 14
    for n in MOVED_NAMES:
        assert getattr(structures, n) is getattr(structure_util, n), n
    for n in FUNCTIONS_AND_CLASSES:
        assert getattr(structure_util, n).__module__ == "mace.preopt.structure_util", n


def _top_level_names(path):
    names = set()
    for n in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names.update(t.id for t in n.targets if isinstance(t, ast.Name))
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            names.add(n.target.id)
    return names


def test_structures_no_longer_defines_the_moved_names():
    assert not set(MOVED_NAMES) & _top_level_names(REPO_ROOT / "mace" / "gui" / "structures.py")
    assert set(MOVED_NAMES) <= _top_level_names(REPO_ROOT / "mace" / "preopt" / "structure_util.py")


# --- 3. every name used through an old path resolves ---------------------------------------------------
def _files(roots):
    for r in roots:
        p = REPO_ROOT / r
        if r.endswith("**"):
            yield from sorted((REPO_ROOT / r[:-3]).rglob("*.py"))
        elif p.is_dir():
            yield from sorted(p.glob("*.py"))
        elif p.is_file():
            yield p


def _scan(paths):
    """{(module, name): occurrences} for ``mace.gui.clean`` (every name) and ``mace.gui.structures``
    (the moved names only): ``from <old> import X``, and ``<alias>.X`` for a module bound by
    ``from mace.gui import clean|structures [as alias]``, ``import <old> as alias`` or, inside mace/gui,
    ``from . import clean|structures [as alias]``; ``from .clean|.structures import X`` inside mace/gui."""
    old = {"clean": "mace.gui.clean", "structures": "mace.gui.structures"}
    old_dotted = set(old.values())
    pairs = {}

    def keep(mod, name):
        return mod == "mace.gui.clean" or name in MOVED_NAMES

    def add(mod, name):
        if keep(mod, name):
            pairs[(mod, name)] = pairs.get((mod, name), 0) + 1

    for f in paths:
        try:
            tree = ast.parse(f.read_text(errors="replace"))
        except SyntaxError:
            continue
        inside_gui = REPO_ROOT / "mace" / "gui" in f.parents
        alias = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                if n.level == 0 and n.module in old_dotted:
                    for a in n.names:
                        if a.name != "*":
                            add(n.module, a.name)
                elif n.level == 0 and n.module == "mace.gui":
                    for a in n.names:
                        if a.name in old:
                            alias.setdefault(a.asname or a.name, old[a.name])
                elif inside_gui and n.level == 1 and n.module is None:
                    for a in n.names:
                        if a.name in old:
                            alias.setdefault(a.asname or a.name, old[a.name])
                elif inside_gui and n.level == 1 and n.module in old:
                    for a in n.names:
                        if a.name != "*":
                            add(old[n.module], a.name)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.asname and a.name in old_dotted:
                        alias.setdefault(a.asname, a.name)
        if alias:
            for n in ast.walk(tree):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias:
                    add(alias[n.value.id], n.attr)
    return pairs


def test_every_name_read_through_an_old_path_resolves():
    prod = _scan(_files(["mace/**", "Crystal_d12", "Crystal_d3", "Plotting", "mace_cli"]))
    tst = _scan(f for f in _files(["tests/**"]) if "frozen" not in f.parts)
    distinct = set(prod) | set(tst)
    print(f"old-path names: {len(distinct)} distinct pairs, {sum(prod.values()) + sum(tst.values())} "
          f"occurrences, {len(prod)} product pairs ({sum(prod.values())} occurrences)")
    assert len(distinct) >= 15
    assert sorted(f"{m}:{n}" for m, n in prod) == sorted(PRODUCT_PAIRS)
    missing = [f"{m}.{n}" for m, n in sorted(distinct) if not hasattr(importlib.import_module(m), n)]
    assert not missing, missing


# --- 4. a patch through the old path reaches the one module --------------------------------------------
def test_patches_through_the_old_clean_path_reach_the_moved_module(monkeypatch):
    import mace.gui.clean as gui_clean
    import mace.preopt.clean as moved_clean
    assert gui_clean is moved_clean
    monkeypatch.setitem(gui_clean.ADAPTERS, "zz_test", len)
    assert moved_clean.ADAPTERS["zz_test"] is len
    monkeypatch.setattr("mace.gui.clean.K_REP", 4.0)
    assert moved_clean.K_REP == 4.0


# --- 5. structure_util alone ---------------------------------------------------------------------------
def test_structure_util_alone_loads_no_gui():
    code = ("import sys\nimport mace.preopt.structure_util\n"
            "assert not any(m == 'mace.gui' or m.startswith('mace.gui.') for m in sys.modules), "
            "[m for m in sys.modules if m.startswith('mace.gui')]\nprint('ok')")
    assert _code(code, REPO_ROOT) == ["ok"]


def test_structure_util_alone_reads_a_deck_like_the_gui():
    pytest.importorskip("ase")
    deck = REPO_ROOT / "tests" / "data" / "existing_calcs" / "dia_opt.d12"
    code = ("import sys\nfrom pathlib import Path\nfrom mace.preopt import structure_util as u\n"
            f"atoms, sg = u.d12_atoms(Path({str(deck)!r}))\n"
            "assert not any(m == 'mace.gui' or m.startswith('mace.gui.') for m in sys.modules)\n"
            "print(len(atoms), sg); print(u._covalent([1, 6, 92, 292, 97]).tolist())")
    lines = _code(code, REPO_ROOT)
    assert lines[0] == f"{DIA_OPT[0]} {DIA_OPT[1]}"
    assert lines[1] == repr(COVALENT_EXPECTED)
    code = ("from pathlib import Path\nfrom mace.gui import structures as S\n"
            f"atoms, sg = S.d12_atoms(Path({str(deck)!r}))\nprint(len(atoms), sg)")
    assert _code(code, REPO_ROOT) == [lines[0]]


def test_moved_modules_import_without_ase():
    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'ase' or name.startswith('ase.'):\n"
        "            raise ImportError('blocked: ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import mace.gui.server, mace.gui.clean, mace.preopt.clean, mace.preopt.structure_util\n"
        "assert not any(m == 'ase' or m.startswith('ase.') for m in sys.modules)\nprint('ok')")
    assert _code(code, REPO_ROOT) == ["ok"]


# --- 6. no dependency on the GUI in the other direction --------------------------------------------------
def test_structure_util_imports_nothing_from_the_gui():
    tree = ast.parse((REPO_ROOT / "mace" / "preopt" / "structure_util.py").read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            assert n.level == 0 and not (n.module or "").startswith("mace.gui"), ast.dump(n)
            assert not (n.module == "mace" and any(a.name == "gui" for a in n.names))
        elif isinstance(n, ast.Import):
            assert not any(a.name.startswith("mace.gui") for a in n.names)
