"""P4-F: the planner's SLURM script and resource questions live in planner_resources.py (1.1.7).

The fifteen moved definitions are pinned by hash against planner.py at the base commit named in
tests/data/planner_resources_split.json; every old name must keep resolving from mace.workflow.planner.
"""
import ast
import builtins
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PIN = json.loads((REPO / "tests" / "data" / "planner_resources_split.json").read_text(encoding="utf-8"))
DEFS = PIN["definitions"]
RES_PATH = REPO / "mace" / "workflow" / "planner_resources.py"
PLANNER_PATH = REPO / "mace" / "workflow" / "planner.py"

METHODS = [n for n, d in DEFS.items() if d["kind"] == "method"]
FUNCTIONS = [n for n, d in DEFS.items() if d["kind"] == "function"]


def _res_slices():
    """name -> exact text of the definition's lines in planner_resources.py."""
    src = RES_PATH.read_text(encoding="utf-8")
    lines = src.split("\n")
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "PlannerResourcesMixin":
            for m in node.body:
                if isinstance(m, ast.FunctionDef):
                    out[m.name] = ("method", m)
        elif isinstance(node, ast.FunctionDef):
            out[node.name] = ("function", node)
    return {k: (kind, "\n".join(lines[n.lineno - 1:n.end_lineno]), n.end_lineno - n.lineno + 1)
            for k, (kind, n) in out.items()}


@pytest.mark.parametrize("name", list(DEFS))
def test_body_identical_to_base(name):
    got = _res_slices()
    assert name in got, name
    kind, text, count = got[name]
    assert kind == DEFS[name]["kind"]
    assert count == DEFS[name]["lines"]
    assert hashlib.sha256(text.encode()).hexdigest() == DEFS[name]["sha256"]


def test_gone_from_planner_and_reimported():
    tree = ast.parse(PLANNER_PATH.read_text(encoding="utf-8"))
    defined = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            defined.add(node.name)
        elif isinstance(node, ast.ClassDef) and node.name == "WorkflowPlanner":
            defined.update(m.name for m in node.body if isinstance(m, ast.FunctionDef))
    assert not (defined & set(DEFS))
    imports = [n for n in tree.body if isinstance(n, ast.ImportFrom)
               and n.module == "mace.workflow.planner_resources"]
    assert len(imports) == 1 and imports[0].level == 0


def test_old_names_still_resolve():
    from mace.workflow import planner, planner_resources
    assert planner.WorkflowPlanner.__mro__ == (planner.WorkflowPlanner,
                                              planner_resources.PlannerResourcesMixin, object)
    for name in METHODS:
        assert name not in planner.WorkflowPlanner.__dict__
        assert (getattr(planner.WorkflowPlanner, name)
                is planner_resources.PlannerResourcesMixin.__dict__[name])
    for name in FUNCTIONS:
        assert getattr(planner, name) is getattr(planner_resources, name)


def test_no_unbound_name_in_moved_bodies():
    from mace.workflow import planner_resources
    tree = ast.parse(RES_PATH.read_text(encoding="utf-8"))
    known = set(vars(planner_resources)) | set(dir(builtins))
    bad = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.Lambda)):
            continue
        bound = {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)}
        for x in ast.walk(fn):
            if isinstance(x, ast.Name) and isinstance(x.ctx, (ast.Store, ast.Del)):
                bound.add(x.id)
            elif isinstance(x, (ast.Import, ast.ImportFrom)):
                bound.update((a.asname or a.name).split(".")[0] for a in x.names)
            elif isinstance(x, ast.ExceptHandler) and x.name:
                bound.add(x.name)
            elif isinstance(x, ast.FunctionDef):
                bound.add(x.name)
        for x in ast.walk(fn):
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) \
                    and x.id not in bound and x.id not in known:
                bad.append((getattr(fn, "name", "<lambda>"), x.id))
    assert not bad, bad


def test_imports_alone_without_the_planner():
    code = ("import sys; sys.path.insert(0, %r); import mace.workflow.planner_resources; "
            "print('mace.workflow.planner' in sys.modules)" % str(REPO))
    r = subprocess.run([sys.executable, "-I", "-c", code], cwd=str(REPO), capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"
