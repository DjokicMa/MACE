"""Cross-contamination ratchet: code-specific logic stays inside mace/codes (CODES L1, L5, B1; CORE C1, C2, I1).

All rules are static (`ast` over the product files); the one subprocess is rule 1d. Product scope:
mace/**, Crystal_d12/**, Crystal_d3/**, Plotting/** and mace_cli, minus __pycache__ and
mace/gui/static/vendor/. `tests/` is not scanned. MACE_XCONTAM_ROOT points the scan at another tree
(the growth check runs it on a scratch copy).

Rules
  0  every file parses; the scan is not vacuous
  1  no `code == "..."` / `backend == "..."` comparison outside mace/codes (per-file baseline below)
  1b no per-code dispatch table (a literal holding two real code names) outside mace/codes, except the one
     named in ALLOWED_TABLES (CODE_TOKENS in mace/core/naming.py)
  1c no comparison with another code's name ("qe", "lammps", "fake*") outside mace/codes
  1d mace.codes.names(include_dev=False) stays inside REAL_CODE_NAMES
  2  mace/core imports only mace.core, mace.constants and the stdlib (one lazy allowance, ase in to_ase/from_ase)
  3  no CRYSTAL literal (SLAB, POLYMER, ...) anywhere in mace/core except the DIM_LABELS line
  4  nothing in mace/core calls the vacuum detector
  5  a facet method is called only behind its has_facet / require_facet check
  6  no guarded `mace` import under Crystal_d12/ or Crystal_d3/ (every .py, Archived and RCSR included):
     no `try` whose body imports mace (decision 24; PS-A's "assertion 5"); the scripts import mace plainly
     and the entry scripts find it through _mace_path.py
     (P3M-B: also under mace/codes/crystal/d12/ and d3/, where a guarded sibling import of the package is not a hit)
  7  no product import of the old folders outside the stand-ins (the P3M exit): no import of a moved stem or of
     Crystal_d12/Crystal_d3, no sys.path mutation of an old folder, no import_module of one; no baseline

Not checked here: "Crystal_d12 runs without mace" (dropped by decision 24; rule 6 is its inverse; the launch
conditions are tests/test_ps_bootstrap.py), the module-level import-alone rule (tests/test_startup_imports.py,
CODES L6) and the R19 calculator-import rule (tests/test_codes_import_order.py).
"""
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("MACE_XCONTAM_ROOT") or Path(__file__).resolve().parents[1]).resolve()

PRODUCT_DIRS = ("mace", "Crystal_d12", "Crystal_d3", "Plotting")
PRODUCT_FILES = ("mace_cli",)
SKIP_PREFIXES = ("mace/gui/static/vendor/",)

REAL_CODE_NAMES = ("crystal", "qe", "lammps")
FOREIGN_CODE_NAMES = ("qe", "lammps", "fake", "fake_md", "fake_mc", "fake_py")
CODE_NAME = re.compile(
    r"^(?:(?:parent|child|run|calc|target|source|job|step|row|this|other|default)_)?"
    r"(?:code|backend)(?:_name|_id)?$")
COMPARE_OPS = (ast.Eq, ast.NotEq, ast.In, ast.NotIn, ast.Is, ast.IsNot)

# Rule 1 baseline at c2060029: calculator, MLIP-model and plotting "backend" comparisons, none a code
# (CODES §6 code_for_backend). Lower is fine and printed; higher fails. Never raised without the orchestrator.
GRANDFATHERED_CODE_COMPARES = {
    "mace/calculators/tasks.py": 2,
    "mace/gui/calc_routes.py": 4,
    "mace/methods/__init__.py": 2,
    "mace/plotting/bandos_cli.py": 1,
    "mace/preopt/mlip_cli.py": 2,
    "mace/preopt/mlip_worker.py": 4,
}

# gaps' numpy import (the computation detect reads) is function-local: CORE C1 (contracts/CORE.md) forbids numpy
# only at import time, and the gap computation must stay bit-for-bit equal to preopt.core._gaps.
ALLOWED_LAZY = {("mace/core/identity.py", "material_id_from_file", "mace.database.materials"),
                ("mace/core/dimensionality.py", "gaps", "numpy")}
# Rule 1b's one named exemption (CRT-B(W15) ruling 1, option (a)): the code name -> file-name token table,
# so names parse without importing a backend (CORE §13.3). Only a module-level `NAME = {...}` dict literal
# with this exact path and target; any literal nested in it, or the same table elsewhere, is still a hit.
# LMP-SET1 (CRT-P1 decisions, stop 1 (a)): the per-code deviation rows, `CODE_DEVIATIONS = MappingProxyType({...})`.
ALLOWED_TABLES = {("mace/core/naming.py", "CODE_TOKENS"), ("mace/calculations/deviations.py", "CODE_DEVIATIONS")}
ASE_FUNCTIONS = ("to_ase", "from_ase")
C2_STRINGS = ("SLAB", "POLYMER", "MOLECULE", "SHRINK", "GUESSP", ".d12", ".f9")

DISTINCT = {"kmesh_of": "electronic", "fermi": "electronic", "intent_from_input": "electronic",
            "stage_restart": "electronic", "md_intent_from_input": "dynamics", "trajectory_of": "dynamics",
            "thermo_series": "dynamics", "parameter_files": "forcefield", "script_for": "python_driven"}
GENERIC = {"frame": "dynamics", "assign_types": "forcefield", "environment": "python_driven"}
BACKEND_NAMES = {"backend", "b", "be", "child", "child_backend", "parent_backend", "code_backend"}
BACKEND_GETTERS = ("get", "for_output", "for_input")


# --- shared helpers ------------------------------------------------------------------------------

def _under_codes(rel):
    return rel.startswith("mace/codes/")


def _under_core(rel):
    return rel.startswith("mace/core/")


def _is_str(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _str_values(node):
    """The str constants of a str constant or of a tuple/list/set made only of them, else None."""
    if _is_str(node):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)) and node.elts and all(_is_str(e) for e in node.elts):
        return [e.value for e in node.elts]
    return None


def _terminal_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and _is_str(node.slice):
        return node.slice.value
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
            and node.args and _is_str(node.args[0])):
        return node.args[0].value
    return None


def _text(node):
    return ast.unparse(node)


def _operands(node):
    return [node.left] + list(node.comparators)


# --- rule hits: pure functions (relpath, source) -> [(line, text)] --------------------------------

def hits_rule1(rel, source):
    if _under_codes(rel):
        return []
    out = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Compare) or not any(isinstance(o, COMPARE_OPS) for o in node.ops):
            continue
        ops = _operands(node)
        named = any(CODE_NAME.match(_terminal_name(o) or "") for o in ops)
        if named and any(_str_values(o) is not None for o in ops):
            out.append((node.lineno, _text(node)))
    return sorted(out)


def _allowed_tables(rel, tree):
    """ids of the module-level dict literals ALLOWED_TABLES exempts in this file (exact path and target), the literal
    also when it is the one argument of ``MappingProxyType({...})`` and when the assignment is annotated."""
    out = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "MappingProxyType"
                and len(value.args) == 1 and not value.keywords):
            value = value.args[0]
        if isinstance(target, ast.Name) and isinstance(value, ast.Dict) and (rel, target.id) in ALLOWED_TABLES:
            out.add(id(value))
    return out


def hits_rule1b(rel, source):
    if _under_codes(rel):
        return []
    out = []
    tree = ast.parse(source)
    allowed = _allowed_tables(rel, tree)
    for node in ast.walk(tree):
        if id(node) in allowed:
            continue
        if isinstance(node, ast.Dict):
            elts = [k for k in node.keys if k is not None]
        elif isinstance(node, (ast.Set, ast.List, ast.Tuple)):
            elts = node.elts
        else:
            continue
        names = {e.value for e in elts if _is_str(e) and e.value in REAL_CODE_NAMES}
        if len(names) >= 2:
            out.append((node.lineno, _text(node)))
    return sorted(out)


def hits_rule1c(rel, source):
    if _under_codes(rel):
        return []
    out = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Compare):
            continue
        for o in _operands(node):
            vals = _str_values(o)
            if vals and any(v in FOREIGN_CODE_NAMES for v in vals):
                out.append((node.lineno, _text(node)))
                break
    return sorted(out)


class _ImportScan(ast.NodeVisitor):
    def __init__(self):
        self.stack, self.found, self.calls = [], [], []   # found: (node, module, enclosing function, line)

    def _func(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _func

    def visit_Import(self, node):
        for alias in node.names:
            self.found.append((node, alias.name, self.stack[-1] if self.stack else None, node.lineno))

    def visit_ImportFrom(self, node):
        func = self.stack[-1] if self.stack else None
        if node.level:
            self.found.append((node, "." * node.level + (node.module or ""), func, node.lineno))
        elif node.module == "mace":      # `from mace import core` names a submodule
            for alias in node.names:
                self.found.append((node, "mace." + alias.name, func, node.lineno))
        else:
            self.found.append((node, node.module or "", func, node.lineno))

    def visit_Call(self, node):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
        if name in ("import_module", "__import__") and node.args and _is_str(node.args[0]):
            self.calls.append((node.lineno, _text(node)))
        self.generic_visit(node)


def hits_rule2(rel, source):
    if not _under_core(rel):
        return []
    scan = _ImportScan()
    scan.visit(ast.parse(source))
    out = list(scan.calls)
    for node, module, func, line in scan.found:
        text = _text(node)
        if module.startswith("."):
            level = len(module) - len(module.lstrip("."))
            pkg = rel.split("/")[:-1]
            base = pkg[:len(pkg) - (level - 1)] if level > 1 else pkg
            if base[:2] != ["mace", "core"]:
                out.append((line, text))
            continue
        root = module.split(".")[0]
        if root in sys.stdlib_module_names or root == "__future__":
            continue
        if module in ("mace.core", "mace.constants") or module.startswith("mace.core."):
            continue
        if (rel, func, module) in ALLOWED_LAZY:
            continue
        if root == "ase" and rel == "mace/core/structure.py" and func in ASE_FUNCTIONS:
            continue
        out.append((line, text))
    return sorted(set(out))


def hits_rule3(rel, source):
    if not _under_core(rel):
        return []
    out = []
    for n, line in enumerate(source.splitlines(), 1):
        if any(s in line for s in C2_STRINGS):
            if not (rel == "mace/core/dimensionality.py" and line.startswith("DIM_LABELS = ")):
                out.append((n, line.strip()))
    return out


def hits_rule4(rel, source):
    if not _under_core(rel):
        return []
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            f = node.func
            if (isinstance(f, ast.Name) and f.id == "detect") or (isinstance(f, ast.Attribute) and f.attr == "detect"):
                out.append((node.lineno, _text(node)))
    return sorted(out)


# rule 5 --------------------------------------------------------------------------------------

def _facet_call(node, name, receiver, facet):
    """True for has_facet/require_facet-style call `<name>(X, "facet")` with unparse(X) == receiver."""
    if not isinstance(node, ast.Call) or len(node.args) < 2:
        return False
    f = node.func
    fname = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
    return (fname == name and _text(node.args[0]) == receiver
            and isinstance(node.args[1], ast.Constant) and node.args[1].value == facet)


def _test_has(test, receiver, facet):
    return any(_facet_call(n, "has_facet", receiver, facet) for n in ast.walk(test))


def _negated_has(test, receiver, facet):
    return (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
            and _facet_call(test.operand, "has_facet", receiver, facet))


def _is_guarded(call, parents, receiver, facet):
    child, func_node = call, None
    while child in parents:
        p = parents[child]
        if isinstance(p, ast.ClassDef):
            break
        if isinstance(p, ast.If) and any(c is child for c in p.body) and _test_has(p.test, receiver, facet):
            return True
        if isinstance(p, ast.IfExp) and p.body is child and _test_has(p.test, receiver, facet):
            return True
        for field in ("body", "orelse", "finalbody"):
            block = getattr(p, field, None)
            if isinstance(block, list) and any(c is child for c in block):
                for stmt in block[:next(i for i, c in enumerate(block) if c is child)]:
                    if (isinstance(stmt, ast.If) and _negated_has(stmt.test, receiver, facet) and stmt.body
                            and isinstance(stmt.body[-1], (ast.Return, ast.Raise, ast.Continue, ast.Break))):
                        return True
        if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            func_node = p
            break
        child = p
    scope = func_node
    if scope is None:
        return False
    for n in ast.walk(scope):
        if getattr(n, "lineno", call.lineno) >= call.lineno:
            continue
        if _facet_call(n, "require_facet", receiver, facet):
            return True
        if (isinstance(n, ast.Assign) and any(_text(t) == receiver for t in n.targets)
                and isinstance(n.value, ast.Call)):
            v = n.value
            fname = v.func.attr if isinstance(v.func, ast.Attribute) else getattr(v.func, "id", None)
            if (fname == "require_facet" and len(v.args) >= 2 and isinstance(v.args[1], ast.Constant)
                    and v.args[1].value == facet):
                return True
    return False


def facet_calls(rel, source):
    """Every facet call of a file as (line, text, guarded)."""
    tree = ast.parse(source)
    parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        name, recv = node.func.attr, node.func.value
        if isinstance(recv, ast.Name) and recv.id in ("self", "cls"):
            continue
        if name in DISTINCT:
            facet = DISTINCT[name]
        elif name in GENERIC:
            f = recv.func if isinstance(recv, ast.Call) else None
            fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if not ((isinstance(recv, ast.Name) and recv.id in BACKEND_NAMES) or fname in BACKEND_GETTERS):
                continue
            facet = GENERIC[name]
        else:
            continue
        out.append((node.lineno, _text(node), _is_guarded(node, parents, _text(recv), facet) or _b6a(rel, node)))
    return sorted(out)


def _b6a(rel, call):
    """CODES section 4 B6a: CRYSTAL's stage_restart called with the workflow engine's EngineStep, in the
    engine itself (B1 and B3 do not apply to that path). That path never reads ``capabilities`` (so no
    has_facet check), and EngineStep stays inside CRYSTAL. The same call anywhere else is checked."""
    first = call.args[0] if call.args else None
    fn = first.func if isinstance(first, ast.Call) else None
    return (rel == "mace/workflow/engine.py" and call.func.attr == "stage_restart"
            and (getattr(fn, "id", None) or getattr(fn, "attr", None)) == "EngineStep")


def hits_rule5(rel, source):
    return [(line, text) for line, text, guarded in facet_calls(rel, source) if not guarded]


# rule 6 --------------------------------------------------------------------------------------

def _imports_mace(node):
    if isinstance(node, ast.Import):
        return any(a.name == "mace" or a.name.startswith("mace.") for a in node.names)
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return node.module == "mace" or node.module.startswith("mace.")
    return False


RULE6_SCOPE = ("Crystal_d12/", "Crystal_d3/", "mace/codes/crystal/d12/", "mace/codes/crystal/d3/")
MOVED_PACKAGES = ("mace.codes.crystal.d12", "mace.codes.crystal.d3")


def _is_sibling(name):
    return any(name == p or name.startswith(p + ".") for p in MOVED_PACKAGES)


def _imports_sibling_only(node):
    """An import of moved-package modules only (a sibling import inside the package)."""
    if isinstance(node, ast.Import):
        return all(_is_sibling(a.name) for a in node.names)
    return isinstance(node, ast.ImportFrom) and node.level == 0 and bool(node.module) and _is_sibling(node.module)


def hits_rule6(rel, source):
    if not rel.startswith(RULE6_SCOPE):
        return []
    package = rel.startswith(RULE6_SCOPE[2:])
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())):
            sub = next((s for stmt in node.body for s in ast.walk(stmt)
                        if _imports_mace(s) and not (package and _imports_sibling_only(s))), None)
            if sub is not None:
                out.append((node.lineno, "try: " + _text(sub)))
    return sorted(out)


# rule 7 --------------------------------------------------------------------------------------

OLD_FOLDERS = ("Crystal_d12", "Crystal_d3")


def _stand_in_stems():
    """{stem: 'd12' | 'd3'}: the moved modules, read from the stand-ins in the old folders (never typed)."""
    out = {}
    for folder in OLD_FOLDERS:
        for p in sorted((ROOT / folder).glob("*.py")):
            if p.stem != "_mace_path":
                out[p.stem] = folder[len("Crystal_"):]
    return out


def _package_form(name, stems):
    head, _, rest = name.partition(".")
    if head in OLD_FOLDERS:
        return "mace.codes.crystal.%s%s" % (head[len("Crystal_"):], "." + rest if rest else "")
    return "mace.codes.crystal.%s.%s" % (stems[head], name)


def _names_old(name, stems):
    head = name.split(".")[0]
    return head in stems or head in OLD_FOLDERS


def _has_old_folder(value):
    return isinstance(value, str) and any(f in value for f in OLD_FOLDERS)


def _scope_nodes(scope):
    """The nodes of a module or function body, not descending into nested functions or classes."""
    todo = list(scope.body)
    while todo:
        node = todo.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                todo.append(child)


def _is_sys_path(node):
    return (isinstance(node, ast.Attribute) and node.attr == "path" and isinstance(node.value, ast.Name)
            and node.value.id in ("sys", "_sys"))


def _sys_path_mutation(node):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("insert", "append", "extend") and _is_sys_path(node.func.value)):
        return True
    if isinstance(node, (ast.Assign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return any(_is_sys_path(t.value if isinstance(t, ast.Subscript) else t) for t in targets)
    return False


def hits_rule7(rel, source, stems=None):
    """No product import of the old folders outside the stand-ins (the P3M exit): (i) a level-0 import of a
    moved stem or of Crystal_d12/Crystal_d3; (ii) a sys.path mutation (insert, append, extend, assignment)
    whose argument holds an old-folder string, directly or through a variable of its scope (a function body,
    or the module body), a loop variable, or a module-level variable bound to one; docstrings never count, and
    an unrelated old-folder string elsewhere in the scope does not make the repository root's insert a hit;
    (iii) import_module/__import__/importorskip with such a constant name."""
    if rel.startswith(("Crystal_d12/", "Crystal_d3/")):
        return []
    stems = _stand_in_stems() if stems is None else stems
    tree = ast.parse(source)
    out = []
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        elif (isinstance(node, ast.Call) and node.args and _is_str(node.args[0])
              and (getattr(node.func, "attr", None) or getattr(node.func, "id", None))
              in ("import_module", "__import__", "importorskip")):
            names = [node.args[0].value]
        for name in names:
            if _names_old(name, stems):
                out.append((node.lineno, "%s  (use %s)" % (_text(node), _package_form(name, stems))))
    module_vars = _tainted(list(_scope_nodes(tree)), set())
    for scope in [tree] + [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        nodes = list(_scope_nodes(scope))
        names = module_vars | _tainted(nodes, module_vars)
        for n in nodes:
            if _sys_path_mutation(n) and _holds_old(n.args if isinstance(n, ast.Call) else [n.value], names):
                out.append((n.lineno, "%s  (import from mace.codes.crystal.d12/.d3 instead)" % _text(n)))
    return sorted(set(out))


def _holds_old(exprs, names):
    return any((_is_str(n) and _has_old_folder(n.value)) or (isinstance(n, ast.Name) and n.id in names)
               for e in exprs for n in ast.walk(e))


def _tainted(nodes, known):
    """Names bound in these nodes (assignments, for targets) to a value holding an old-folder string or an
    already tainted name, to a fixpoint."""
    binds = []
    for n in nodes:
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and n.value is not None:
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            binds.append((targets, n.value))
        elif isinstance(n, (ast.For, ast.AsyncFor)):
            binds.append(([n.target], n.iter))
    out = set()
    while True:
        new = {t.id for targets, value in binds if _holds_old([value], known | out)
               for tgt in targets for t in ast.walk(tgt) if isinstance(t, ast.Name)} - out
        if not new:
            return out
        out |= new


# --- scan of the tree ----------------------------------------------------------------------------

def _product_files():
    files = []
    for d in PRODUCT_DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            rel = p.relative_to(ROOT).as_posix()
            if "__pycache__" in p.parts or any(rel.startswith(s) for s in SKIP_PREFIXES):
                continue
            files.append(rel)
    files += [f for f in PRODUCT_FILES if (ROOT / f).is_file()]
    return sorted(files)


_SOURCES = {}


def _sources():
    if not _SOURCES:
        for rel in _product_files():
            _SOURCES[rel] = (ROOT / rel).read_text(encoding="utf-8")
    return _SOURCES


def _scan(rule):
    """{rel: [(line, text)]} for the files with hits."""
    found = {}
    for rel, src in _sources().items():
        try:
            hits = rule(rel, src)
        except SyntaxError:
            continue          # reported by rule 0
        if hits:
            found[rel] = hits
    return found


def _fmt(found):
    return "\n".join("  %s:%d  %s" % (rel, line, text) for rel, hits in sorted(found.items()) for line, text in hits)


# --- tests ---------------------------------------------------------------------------------------

SYNTHETIC = [
    # (rule function, relpath, source, expected hit count)
    (hits_rule1, "mace/x.py", 'if code == "qe":\n    pass\n', 1),
    (hits_rule1, "mace/x.py", 'if row["code"] in ("qe", "lammps"):\n    pass\n', 1),
    (hits_rule1, "mace/x.py", 'if spec.backend != "x":\n    pass\n', 1),
    (hits_rule1, "mace/x.py", 'if "crystal" == parent_code:\n    pass\n', 1),
    (hits_rule1, "mace/x.py", 'if r.get("code") == "qe":\n    pass\n', 1),
    (hits_rule1, "mace/x.py", 'if exit_code == "0":\n    pass\n', 0),
    (hits_rule1, "mace/x.py", 'if mode == "crystal":\n    pass\n', 0),
    (hits_rule1, "mace/x.py", 'if getattr(x, "code") == "qe":\n    pass\n', 0),
    (hits_rule1, "mace/codes/qe/x.py", 'if code == "qe":\n    pass\n', 0),
    (hits_rule1b, "mace/x.py", 'T = {"crystal": a, "qe": b}\n', 1),
    (hits_rule1b, "mace/x.py", 'T = ("qe", "lammps")\n', 1),
    (hits_rule1b, "mace/x.py", 'T = {"crystal": a}\n', 0),
    (hits_rule1b, "mace/codes/x.py", 'T = ("qe", "lammps")\n', 0),
    (hits_rule1b, "mace/core/naming.py", 'CODE_TOKENS = {"crystal": "crys", "qe": "qe", "lammps": "lmp"}\n', 0),
    (hits_rule1b, "mace/core/naming.py", 'OTHER = {"crystal": "crys", "qe": "qe"}\n', 1),
    (hits_rule1b, "mace/core/naming.py", 'CODE_TOKENS = {"crystal": ("qe", "lammps")}\n', 1),
    (hits_rule1b, "mace/core/naming.py", 'def f():\n    CODE_TOKENS = {"crystal": 1, "qe": 2}\n', 1),
    (hits_rule1b, "mace/core/naming.py", 'X = CODE_TOKENS = {"crystal": 1, "qe": 2}\n', 1),
    (hits_rule1b, "mace/core/run.py", 'CODE_TOKENS = {"crystal": "crys", "qe": "qe"}\n', 1),
    (hits_rule1b, "mace/x.py", 'CODE_TOKENS = {"crystal": "crys", "qe": "qe"}\n', 1),
    (hits_rule1b, "mace/calculations/deviations.py",
     'CODE_DEVIATIONS: M = MappingProxyType({"qe": (a,), "lammps": (b,)})\n', 0),
    (hits_rule1b, "mace/calculations/deviations.py",
     'CODE_DEVIATIONS = MappingProxyType({"qe": ("qe", "lammps")})\n', 1),
    (hits_rule1b, "mace/calculations/deviations.py", 'OTHER = MappingProxyType({"qe": a, "lammps": b})\n', 1),
    (hits_rule1b, "mace/calculations/opt.py", 'CODE_DEVIATIONS = MappingProxyType({"qe": a, "lammps": b})\n', 1),
    (hits_rule1c, "mace/x.py", 'if name == "lammps":\n    pass\n', 1),
    (hits_rule1c, "mace/x.py", 'if x in ("fake", "y"):\n    pass\n', 1),
    (hits_rule1c, "mace/x.py", 'if mode == "crystal":\n    pass\n', 0),
    (hits_rule1c, "mace/codes/x.py", 'if name == "qe":\n    pass\n', 0),
    (hits_rule2, "mace/core/x.py", "import mace.codes\n", 1),
    (hits_rule2, "mace/core/x.py", "def f():\n    from mace.codes.base import X\n", 1),
    (hits_rule2, "mace/core/x.py", "from ..codes import x\n", 1),
    (hits_rule2, "mace/core/x.py", "def f():\n    import numpy\n", 1),
    (hits_rule2, "mace/core/x.py", "import Crystal_d12\n", 1),
    (hits_rule2, "mace/core/x.py", "def foo():\n    import ase\n", 1),
    (hits_rule2, "mace/core/x.py", 'import importlib\nimportlib.import_module("mace.codes")\n', 1),
    (hits_rule2, "mace/core/structure.py", "def to_ase():\n    import ase\n", 0),
    (hits_rule2, "mace/core/identity.py",
     "def material_id_from_file():\n    from mace.database.materials import f\n", 0),
    (hits_rule2, "mace/core/identity.py", "def other():\n    from mace.database.materials import f\n", 1),
    (hits_rule2, "mace/core/x.py", "def material_id_from_file():\n    from mace.database.materials import f\n", 1),
    (hits_rule2, "mace/core/x.py", "from .units import X\n", 0),
    (hits_rule2, "mace/core/x.py", "import json\n", 0),
    (hits_rule2, "mace/core/x.py", "from mace.constants import X\nfrom mace.core.units import Y\n", 0),
    (hits_rule3, "mace/core/x.py", "# a SLAB note\n", 1),
    (hits_rule3, "mace/core/x.py", 'x = ".d12"\n', 1),
    (hits_rule3, "mace/core/dimensionality.py", 'DIM_LABELS = ("SLAB",)\n', 0),
    (hits_rule3, "mace/core/units.py", 'DIM_LABELS = ("SLAB",)\n', 1),
    (hits_rule4, "mace/core/x.py", "detect(cell, pos)\n", 1),
    (hits_rule4, "mace/core/x.py", "dimensionality.detect(c, p)\n", 1),
    (hits_rule4, "mace/core/x.py", "def detect(cell, positions):\n    return 0\n", 0),
    (hits_rule5, "mace/x.py", "def f(backend, run):\n    return backend.fermi(run)\n", 1),
    (hits_rule5, "mace/x.py", 'def f(p):\n    return get("qe").kmesh_of(p)\n', 1),
    (hits_rule5, "mace/x.py", "def f(backend, run):\n    return backend.frame(run, 0)\n", 1),
    (hits_rule5, "mace/x.py",
     'def f(b, r):\n    if has_facet(b, "electronic"):\n        pass\n    else:\n        b.fermi(r)\n', 1),
    (hits_rule5, "mace/x.py", 'def f(b, r):\n    if has_facet(b, "dynamics"):\n        b.fermi(r)\n', 1),
    (hits_rule5, "mace/x.py", 'def f(backend, r):\n    if has_facet(backend, "electronic"):\n        backend.fermi(r)\n', 0),
    (hits_rule5, "mace/x.py",
     'def f(b, r, inp):\n    if inp is not None and has_facet(b, "electronic"):\n        b.fermi(r)\n', 0),
    (hits_rule5, "mace/x.py", 'def f(b, r):\n    require_facet(b, "electronic")\n    b.fermi(r)\n', 0),
    (hits_rule5, "mace/x.py", 'def f(b, r):\n    b = require_facet(get("x"), "electronic")\n    b.fermi(r)\n', 0),
    (hits_rule5, "mace/x.py",
     'def f(b, r):\n    if not has_facet(b, "electronic"):\n        return None\n    return b.fermi(r)\n', 0),
    (hits_rule5, "mace/x.py", 'def f(b, r):\n    return b.fermi(r) if has_facet(b, "electronic") else None\n', 0),
    (hits_rule5, "mace/x.py", "class C:\n    def f(self, p):\n        return self.kmesh_of(p)\n", 0),
    (hits_rule5, "mace/x.py", "def f(idx):\n    return idx.frame(3)\n", 0),
    (hits_rule5, "mace/x.py", "def f(backend, s):\n    return backend.stage_restart(s, None, None, None)\n", 1),
    (hits_rule5, "mace/workflow/engine.py",
     'def f(backend, s):\n    return backend.stage_restart(EngineStep("guessp", s, "SP"), None, None, None, kind="guessp")\n', 0),
    # B6a covers the engine only: the same call elsewhere (a backend a registry may choose) needs its guard
    (hits_rule5, "mace/x.py",
     'def f(backend, s):\n    return backend.stage_restart(EngineStep("guessp", s, "SP"), None, None, None, kind="guessp")\n', 1),
    (hits_rule5, "mace/workflow/other.py",
     'def f(backend, s):\n    return backend.stage_restart(EngineStep("guessp", s, "SP"), None, None, None, kind="guessp")\n', 1),
    (hits_rule6, "Crystal_d12/x.py", "try:\n    from mace.utils import ui\nexcept Exception:\n    ui = None\n", 1),
    (hits_rule6, "Crystal_d3/x.py", "def f():\n    try:\n        import mace.orbitals\n    except ImportError:\n        pass\n", 1),
    (hits_rule6, "Crystal_d3/Archived/a/x.py", "try:\n    x = 1\n    from mace import constants\nfinally:\n    pass\n", 1),
    (hits_rule6, "Crystal_d12/x.py", "from mace.utils import ui\n", 0),
    (hits_rule6, "Crystal_d12/x.py", "from mace.utils import site\ntry:\n    site.load()\nexcept Exception:\n    pass\n", 0),
    (hits_rule6, "Crystal_d12/x.py", "try:\n    import mace_config\nexcept ImportError:\n    pass\n", 0),
    (hits_rule6, "Crystal_d12/x.py", "try:\n    import spglib\nexcept ImportError:\n    spglib = None\n", 0),
    (hits_rule6, "mace/x.py", "try:\n    from mace.utils import ui\nexcept Exception:\n    ui = None\n", 0),
    # P3M-B: the package is in scope; a guarded sibling import there is not a hit, a guarded mace import is
    (hits_rule6, "mace/codes/crystal/d12/x.py", "try:\n    from mace.codes.crystal.d3.d3_kpoints import BAND_PATHS\nexcept ImportError:\n    BAND_PATHS = {}\n", 0),
    (hits_rule6, "mace/codes/crystal/d3/x.py", "try:\n    from mace.utils import ui\nexcept Exception:\n    ui = None\n", 1),
    (hits_rule6, "mace/x.py", "try:\n    from mace.codes.crystal.d3.d3_kpoints import BAND_PATHS\nexcept ImportError:\n    BAND_PATHS = {}\n", 0),
    # rule 7: (i) imports of a moved stem or an old folder, the dotted forms included
    (hits_rule7, "mace/x.py", "import d12_constants as C\n", 1),
    (hits_rule7, "mace/x.py", "def f():\n    from d12_parsers import CrystalInputParser\n", 1),
    (hits_rule7, "mace/x.py", "from Crystal_d3 import d3_bz\n", 1),
    (hits_rule7, "mace/x.py", "import Crystal_d3.d3_kpoints as k\n", 1),
    (hits_rule7, "mace/x.py", "from mace.codes.crystal.d12 import d12_constants\nimport mace.codes.crystal.d3.d3_bz\n", 0),
    (hits_rule7, "Crystal_d12/x.py", "import d12_constants\nimport sys\nsys.path.insert(0, 'Crystal_d12')\n", 0),
    # (ii) sys.path mutations of an old folder: a literal, a loop over the two literals, a module-level folder
    # variable, a slice assignment; an entry-script path and a docstring are not hits
    (hits_rule7, "mace/x.py", "import sys\ndef f():\n    sys.path.insert(0, '/r/Crystal_d12')\n", 1),
    (hits_rule7, "mace/x.py", "import sys\nfor d in ('Crystal_d12', 'Crystal_d3'):\n    sys.path.insert(0, d)\n", 1),
    (hits_rule7, "mace/x.py", "import sys\nfrom pathlib import Path\n_D3 = Path(__file__).parent / 'Crystal_d3'\n\n\n"
     "def f():\n    if str(_D3) not in sys.path:\n        sys.path.insert(0, str(_D3))\n", 1),
    (hits_rule7, "mace/x.py", "import sys\ndef f():\n    sys.path[:0] = ['/r/Crystal_d3']\n", 1),
    (hits_rule7, "mace/x.py", "from pathlib import Path\ndef f():\n    return Path('r') / 'Crystal_d12' / 'NewCifToD12.py'\n", 0),
    (hits_rule7, "mace/x.py", "import sys\ndef f():\n    \"\"\"Puts the repository root (not Crystal_d12) on sys.path.\"\"\"\n"
     "    sys.path.insert(0, '/repo')\n", 0),
    # the reading's limit (REV-W20a 11, kept as expected 0): an old folder held by an attribute or returned by a
    # call in another scope is not followed; the static count at 92f0f5dd is 0 and no product code does this
    (hits_rule7, "mace/x.py", "import sys\nclass A:\n    def __init__(self):\n        self._d12 = '/r/Crystal_d12'\n"
     "    def f(self):\n        sys.path.insert(0, self._d12)\n", 0),
    (hits_rule7, "mace/x.py", "import sys\ndef _crystal_d12():\n    return '/r/Crystal_d12'\n\n\n"
     "def f():\n    sys.path.insert(0, _crystal_d12())\n", 0),
    # (iii) string import targets
    (hits_rule7, "mace/x.py", "import importlib\nC = importlib.import_module('d3_config')\n", 1),
    (hits_rule7, "mace/x.py", "C = __import__('Crystal_d12.d12_constants')\n", 1),
    (hits_rule7, "mace/x.py", "import pytest\nbz = pytest.importorskip('mace.codes.crystal.d3.d3_bz')\n", 0),
]


@pytest.mark.parametrize("rule,rel,source,expected", SYNTHETIC,
                         ids=lambda v: v.__name__ if callable(v) else None)
def test_rules_on_synthetic_sources(rule, rel, source, expected):
    assert len(rule(rel, source)) == expected, (rule.__name__, rel, source, rule(rel, source))


def test_scope_parses_and_is_not_vacuous():
    files = _product_files()
    bad = []
    for rel in files:
        try:
            ast.parse(_sources()[rel], filename=rel)
        except SyntaxError as exc:
            bad.append("%s: %s" % (rel, exc))
    assert not bad, bad
    core = [r for r in files if _under_core(r)]
    guarded = sum(1 for rel, src in _sources().items() for _l, _t, g in facet_calls(rel, src) if g)
    print("xcontam scope: %d product files, %d under mace/core, %d guarded facet calls"
          % (len(files), len(core), guarded))
    assert len(files) >= 450
    assert len(core) >= 15
    assert guarded >= 3


def test_no_code_branch_outside_codes():
    found = _scan(hits_rule1)
    over = {}
    for rel, hits in found.items():
        base = GRANDFATHERED_CODE_COMPARES.get(rel, 0)
        if len(hits) > base:
            over[rel] = hits
        elif len(hits) < base:
            print("can tighten: %s %d/%d" % (rel, len(hits), base))
    assert not over, (
        "code/backend comparison outside mace/codes grew (baseline per file in GRANDFATHERED_CODE_COMPARES); "
        "use a capability lookup or a backend method (CODES L5):\n" + _fmt(over)
        + "\ncounts: " + json.dumps({r: len(h) for r, h in sorted(found.items())}))


def test_no_dispatch_table_or_foreign_code_name_outside_codes():
    tables, foreign = _scan(hits_rule1b), _scan(hits_rule1c)
    assert not tables, "per-code dispatch table outside mace/codes (CODES L5):\n" + _fmt(tables)
    assert not foreign, "comparison with another code's name outside mace/codes (CODES L5):\n" + _fmt(foreign)


def test_real_code_names_cover_the_registry():
    env = {k: v for k, v in os.environ.items() if k != "MACE_DEV_FAKE_CODES"}
    cmd = ("import sys, json; sys.path.insert(0, %r); import mace.codes as c; "
           "print(json.dumps(c.names(include_dev=False)))" % str(ROOT))
    res = subprocess.run([sys.executable, "-I", "-B", "-c", cmd], cwd=str(ROOT), env=env,
                         capture_output=True, text=True, check=True, timeout=180)
    names = json.loads(res.stdout.strip().splitlines()[-1])
    extra = set(names) - set(REAL_CODE_NAMES)
    assert not extra, "a new real code registered: add %s to REAL_CODE_NAMES" % sorted(extra)


def test_core_imports():
    found = _scan(hits_rule2)
    assert not found, ("mace/core may import only mace.core, mace.constants and the stdlib "
                       "(CODES L1, CORE C1/C2):\n" + _fmt(found))


def test_core_has_no_crystal_literals():
    found = _scan(hits_rule3)
    assert not found, "CRYSTAL literal inside mace/core (CORE C2):\n" + _fmt(found)


def test_core_never_calls_detect():
    found = _scan(hits_rule4)
    assert not found, "mace/core calls the vacuum detector (CORE I1):\n" + _fmt(found)


def test_facet_calls_are_guarded():
    found = _scan(hits_rule5)
    assert not found, ("facet method called without its facet check: check has_facet(backend, \"<facet>\") "
                       "first, or use the code's own module function (CODES B1):\n" + _fmt(found))


def test_no_guarded_mace_import_in_the_crystal_scripts():
    scope = [rel for rel in _product_files() if rel.startswith(("Crystal_d12/", "Crystal_d3/"))]
    assert len(scope) >= 34, scope   # (2026-11-04, P3M-A: the old folders hold the 32 stand-ins and two `_mace_path.py`; P3M-B (W20) extends rule 6 to the package, CRT-W16b N1)
    package = [rel for rel in _product_files() if rel.startswith(RULE6_SCOPE[2:])]
    assert len(package) >= 41, package   # the moved package's .py files (RCSR included), P3M-B (W20)
    found = _scan(hits_rule6)
    assert not found, ("guarded mace import under Crystal_d12/, Crystal_d3/ or the moved package (decision 24): import "
                       "mace plainly; an entry script finds it through `import _mace_path`:\n" + _fmt(found))
    siblings = sum(1 for rel in package for node in ast.walk(ast.parse(_sources()[rel])) if isinstance(node, ast.Try)
                   and any(_imports_mace(s) and _imports_sibling_only(s) for st in node.body for s in ast.walk(st)))
    print("rule 6: %d stand-in files, %d package files, %d guarded sibling imports exempt" % (
        len(scope), len(package), siblings))


def test_no_product_import_of_the_old_folders():
    """Rule 7, the P3M exit (P3M-B, W20): no grandfathered entries."""
    stems = _stand_in_stems()
    assert len(stems) >= 32, stems
    scope = [rel for rel in _product_files() if not rel.startswith(("Crystal_d12/", "Crystal_d3/"))]
    found = {}
    for rel in scope:
        try:
            hits = hits_rule7(rel, _sources()[rel], stems)
        except SyntaxError:
            continue          # reported by rule 0
        if hits:
            found[rel] = hits
    print("rule 7: %d product files outside the stand-ins, %d moved stems" % (len(scope), len(stems)))
    assert not found, ("product import of the old folders Crystal_d12/ or Crystal_d3/ (they hold only the stand-ins "
                       "until after MACE 1.2.0): import the module from its package, mace.codes.crystal.d12 or "
                       ".d3, and put no old folder on sys.path:\n" + _fmt(found))


def test_baseline_is_well_formed():
    keys = list(GRANDFATHERED_CODE_COMPARES)
    assert keys == sorted(keys)
    for k, v in GRANDFATHERED_CODE_COMPARES.items():
        assert k.endswith(".py") and "\\" not in k, k
        assert k.split("/")[0] in PRODUCT_DIRS, k
        assert not any(k.startswith(s) for s in SKIP_PREFIXES) and not _under_codes(k), k
        assert isinstance(v, int) and not isinstance(v, bool) and v > 0, (k, v)
