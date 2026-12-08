"""Ratchet: no test may read beside its own ``tmp_path``.

pytest gives each test one folder (``tmp_path``) inside a shared basetemp. A test
that reads that folder's parent, pytest's basetemp, or a glob across basetemp
sees other tests' folders, so its result depends on what ran before it (and, under
xdist, on what runs beside it).

The scan reads test code only, with the stdlib ``ast``. ``ALLOWED`` holds today's
three cases, keyed by ``(relpath, function, kind)`` and counted, so only a new hit
fails and an entry that no longer matches must be removed.

What the ratchet cannot see:
* Product code that looks beside a run's folder (the case behind commit 43b3bec6)
  is caught only when tests nest their runs (the ``isolated_dir`` fixture).
* ``tmp_path_factory.mktemp(...)`` results: their ``.parent`` is basetemp itself,
  and the scan does not treat them as tmp names.
* Any alias it cannot see through: attributes (``self.tmp``), function returns,
  tuple unpacking, and names bound outside the function that uses them.
"""
import ast
from collections import Counter
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SELF_REL = "tests/test_tmp_isolation.py"
SKIP_DIRS = {"data", "fixtures", "__pycache__"}

TMP_PARAMS = {"tmp_path", "tmpdir"}
# Built by concatenation so this file holds neither marker as one constant.
BASETEMP_MARKERS = ("pytest-" + "of-", "popen-" + "gw")

ALLOWED = {
    ("tests/conftest.py", "_history_store_in_tmp", "basetemp"): "GUI File History dir per worker (conftest.py:204)",
    ("tests/test_db_concurrency.py", "one_case_at_a_time", "basetemp"): "cross-worker lock in basetemp's parent (:53-60)",
    ("tests/test_queue_budget_fullscale.py", "test_thousand_materials_against_1040", "tmp_parent"): "opt-in report file (:108)",
}


def _is_tmp_name(node, names):
    return isinstance(node, ast.Name) and node.id in names


def _tmp_alias_source(value, names):
    """True when ``value`` is a tmp name, ``Path(tmp)`` or ``tmp.resolve()``."""
    if _is_tmp_name(value, names):
        return True
    if isinstance(value, ast.Call):
        f = value.func
        if (isinstance(f, ast.Name) and f.id == "Path" and len(value.args) == 1
                and not value.keywords and _is_tmp_name(value.args[0], names)):
            return True
        if (isinstance(f, ast.Attribute) and f.attr in ("resolve", "absolute")
                and _is_tmp_name(f.value, names)):
            return True
    return False


def _is_dotdot(node):
    return (isinstance(node, ast.Constant) and isinstance(node.value, str)
            and node.value.startswith(".."))


def _call_name(func):
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


class _Scanner(ast.NodeVisitor):
    def __init__(self, relpath):
        self.relpath = relpath
        self.hits = []
        self.stack = []
        self.tmp_names = [set()]

    def _hit(self, kind, node):
        fn = self.stack[-1] if self.stack else "<module>"
        self.hits.append((self.relpath, fn, kind, node.lineno))

    def _visit_function(self, node):
        names = {a.arg for a in (node.args.posonlyargs + node.args.args
                                 + node.args.kwonlyargs) if a.arg in TMP_PARAMS}
        # Aliases bound by direct assignment anywhere in this function's own body.
        changed = True
        assigns = [n for n in self._own_nodes(node) if isinstance(n, ast.Assign)]
        while changed:
            changed = False
            for a in assigns:
                if _tmp_alias_source(a.value, names):
                    for t in a.targets:
                        if isinstance(t, ast.Name) and t.id not in names:
                            names.add(t.id)
                            changed = True
        self.stack.append(node.name)
        self.tmp_names.append(names)
        self.generic_visit(node)
        self.tmp_names.pop()
        self.stack.pop()

    @staticmethod
    def _own_nodes(fn):
        """Nodes of ``fn`` excluding nested function bodies."""
        todo = list(ast.iter_child_nodes(fn))
        while todo:
            n = todo.pop()
            yield n
            if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                todo.extend(ast.iter_child_nodes(n))

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function

    def visit_Attribute(self, node):
        names = self.tmp_names[-1]
        if node.attr in ("parent", "parents", "dirpath") and _is_tmp_name(node.value, names):
            self._hit("tmp_parent", node)
        self.generic_visit(node)

    def visit_BinOp(self, node):
        if (isinstance(node.op, ast.Div) and _is_tmp_name(node.left, self.tmp_names[-1])
                and _is_dotdot(node.right)):
            self._hit("tmp_parent", node)
        self.generic_visit(node)

    def visit_Call(self, node):
        names = self.tmp_names[-1]
        name = _call_name(node.func)
        if name == "getbasetemp" and isinstance(node.func, ast.Attribute):
            self._hit("basetemp", node)
        elif name == "dirname" and node.args and _is_tmp_name(node.args[0], names):
            self._hit("tmp_parent", node)
        elif (name in ("join", "Path") and len(node.args) >= 2
                and _is_tmp_name(node.args[0], names)
                and any(_is_dotdot(a) for a in node.args[1:])):
            self._hit("tmp_parent", node)
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and any(m in node.value for m in BASETEMP_MARKERS):
            self._hit("basetemp_glob", node)


def scan_source(source, relpath="<snippet>"):
    sc = _Scanner(relpath)
    sc.visit(ast.parse(source))
    return sc.hits


def _test_files():
    for p in sorted(TESTS_DIR.rglob("*.py")):
        rel = p.relative_to(TESTS_DIR)
        if SKIP_DIRS & set(rel.parts[:-1]):
            continue
        yield p


def scan_tree():
    hits, unparsed = [], []
    for p in _test_files():
        rel = p.relative_to(REPO_ROOT).as_posix()
        try:
            hits += scan_source(p.read_text(encoding="utf-8"), rel)
        except (SyntaxError, ValueError, UnicodeDecodeError) as exc:
            unparsed.append("%s (%s)" % (rel, exc))
    return hits, unparsed


def _counts(hits):
    return Counter((h[0], h[1], h[2]) for h in hits)


def test_no_new_reads_beside_tmp_path():
    hits, unparsed = scan_tree()
    assert not unparsed, "test files that do not parse: " + ", ".join(unparsed)
    seen = Counter()
    bad = []
    for h in hits:
        key = h[:3]
        seen[key] += 1
        if seen[key] > (1 if key in ALLOWED else 0):
            bad.append("%s:%d %s (in %s)" % (h[0], h[3], h[2], h[1]))
    assert not bad, (
        "tests read beside their tmp_path (other tests' folders):\n  "
        + "\n  ".join(bad)
        + "\nFix: use the `isolated_dir` fixture or `tmp_path_factory.mktemp`.")


def test_allowed_entries_still_exist():
    hits, _ = scan_tree()
    counts = _counts(hits)
    gone = [k for k in ALLOWED if counts.get(k, 0) == 0]
    assert not gone, "no longer found, remove from ALLOWED: %r" % (gone,)


FLAGGED = {
    "tmp_parent": [
        "def t(tmp_path):\n    tmp_path.parent\n",
        "def t(tmp_path):\n    tmp_path.parents[1]\n",
        "def t(tmpdir):\n    tmpdir.dirpath()\n",
        "def t(tmp_path):\n    tmp_path / '..' / 'x'\n",
        "def t(tmp_path):\n    import os\n    os.path.dirname(tmp_path)\n",
        "def t(tmp_path):\n    import os\n    os.path.join(tmp_path, '..')\n",
        "def t(tmp_path):\n    Path(tmp_path, '..')\n",
        "def t(tmp_path):\n    run = tmp_path\n    run.parent\n",
        "def t(tmp_path):\n    run = Path(tmp_path)\n    run.parent\n",
        "def t(tmp_path):\n    run = tmp_path.resolve()\n    run.parent\n",
    ],
    "basetemp": [
        "def t(tmp_path_factory):\n    tmp_path_factory.getbasetemp()\n",
        "def t(request):\n    request.config._tmp_path_factory.getbasetemp()\n",
    ],
    "basetemp_glob": [
        "def t():\n    glob('/x/%s*')\n" % BASETEMP_MARKERS[0],
        "def t():\n    glob('/x/%s0')\n" % BASETEMP_MARKERS[1],
    ],
}
CLEAN = [
    "def t(tmp_path):\n    tmp_path / 'a'\n",
    "def t(tmp_path):\n    (tmp_path / 'run').parent\n",
    "def t(tmp_path):\n    x = tmp_path / 'run'\n    x.parent\n",
    "def t():\n    Path(__file__).parent\n",
    "def t():\n    REPO_ROOT.parent\n",
    "def t(tmp_path_factory):\n    tmp_path_factory.mktemp('x')\n",
    "def t(other):\n    other.parent\n",
]


def test_scanner_flags_each_kind():
    for kind, snippets in FLAGGED.items():
        for src in snippets:
            kinds = [h[2] for h in scan_source(src)]
            assert kind in kinds, "not flagged as %s: %r (got %r)" % (kind, src, kinds)
    for src in CLEAN:
        assert scan_source(src) == [], "wrongly flagged: %r" % src


def test_scan_reports_function_name_and_module_level():
    hits = scan_source("def t(tmp_path):\n    tmp_path.parent\n")
    assert [(h[1], h[2], h[3]) for h in hits] == [("t", "tmp_parent", 2)]
    hits = scan_source("import pytest\nx = '%s'\n" % BASETEMP_MARKERS[0])
    assert [(h[1], h[2]) for h in hits] == [("<module>", "basetemp_glob")]


def test_scan_of_this_file_is_clean():
    hits, _ = scan_tree()
    assert [h for h in hits if h[0] == SELF_REL] == []
    assert SELF_REL in {p.relative_to(REPO_ROOT).as_posix() for p in _test_files()}
