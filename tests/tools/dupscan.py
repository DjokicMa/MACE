#!/usr/bin/env python3
"""Duplicate-code sweep for MACE (1.1.7 P0 item 15). Development tool, not shipped, not collected by pytest.

Stdlib only (ast, tokenize, json, re). One process. Reports locations, never sources.

    python tests/tools/dupscan.py [--out DIR] [--min-stmts 8] [--jaccard 0.8] [--selftest]

--out defaults to $MACE_DUPSCAN_OUT; one of the two is required for a scan.

Passes: exact, near, same_name, tables, reread, js_twins, ratchets (see the P0-D15a brief).
Output: dupscan.json and dupscan.txt in --out (deterministic: no timestamps, sorted keys).
"""
import argparse
import ast
import bisect
import copy
import json
import keyword
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import tokenize
import zlib
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_ENV = "MACE_DUPSCAN_OUT"
SCOPE_DIRS = ["mace", "Crystal_d12", "Crystal_d3", "Plotting"]
SCOPE_EXTRA = ["mace_cli"]
VENDOR_PREFIX = "mace/gui/static/vendor/"
SKIP_NAMES = {"main", "run", "wrapper", "inner", "decorator", "parse_args", "_main"}
REREAD_PARAMS = ("content", "text", "lines", "data")
TOP_N = 200
SHINGLE = 5
FREQ_CAP = 0.02


# ---------------------------------------------------------------- scope

def scope_files():
    """Sorted repo-relative paths of the scanned Python files."""
    out = []
    for d in SCOPE_DIRS:
        for p in sorted((REPO / d).rglob("*.py")):
            rel = p.relative_to(REPO).as_posix()
            if "__pycache__" in rel or rel.startswith(VENDOR_PREFIX):
                continue
            out.append(rel)
    for f in SCOPE_EXTRA:
        if (REPO / f).is_file():
            out.append(f)
    return out


def js_files():
    out = []
    base = REPO / "mace" / "gui" / "static"
    if base.is_dir():
        for p in sorted(base.rglob("*.js")):
            rel = p.relative_to(REPO).as_posix()
            if rel.startswith(VENDOR_PREFIX) or "/vendor/" in rel or "node_modules" in rel:
                continue
            out.append(rel)
    return out


def package_of(rel):
    parts = rel.split("/")
    if parts[0] == "mace" and len(parts) > 2:
        return "mace/" + parts[1]
    return parts[0] if len(parts) > 1 else "(root)"


def read_text(rel):
    return (REPO / rel).read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------- parsing

class Func:
    __slots__ = ("file", "line", "end", "qualname", "name", "node", "cls", "bases", "stmts",
                 "top", "shingles", "id")

    def member(self):
        return {"file": self.file, "line": self.line, "qualname": self.qualname, "stmts": self.stmts}


def count_stmts(body):
    return sum(isinstance(n, ast.stmt) for s in body for n in ast.walk(s))


def base_names(cls_node):
    out = set()
    for b in cls_node.bases:
        if isinstance(b, ast.Name):
            out.add(b.id)
        elif isinstance(b, ast.Attribute):
            out.add(b.attr)
    return out


def drop_doc(body):
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[1:]
    return body


def collect_funcs(rel, tree, funcs):
    def visit(body, prefix, cls_node):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                f = Func()
                f.file, f.line, f.end = rel, node.lineno, node.end_lineno
                f.qualname = prefix + node.name
                f.name = node.name
                f.node = node
                f.cls = cls_node.name if cls_node is not None else None
                f.bases = base_names(cls_node) if cls_node is not None else set()
                f.stmts = count_stmts(node.body)
                f.top = len(drop_doc(node.body))
                f.shingles = None
                f.id = len(funcs)
                funcs.append(f)
            elif isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".", node)
            elif isinstance(node, (ast.If, ast.Try)):
                for sub in (node.body, getattr(node, "orelse", []), getattr(node, "finalbody", [])):
                    visit(sub, prefix, cls_node)
                for h in getattr(node, "handlers", []):
                    visit(h.body, prefix, cls_node)
    visit(tree.body, "", None)


# ---------------------------------------------------------------- exact normalization

class Normalizer(ast.NodeTransformer):
    def __init__(self, local_names):
        self.locals = set(local_names)
        self.map = {}

    def _n(self, name):
        if name not in self.map:
            self.map[name] = "_v%d" % len(self.map)
        return self.map[name]

    def visit_Name(self, node):
        if node.id in self.locals:
            node.id = self._n(node.id)
        return node

    def visit_arg(self, node):
        self.locals.add(node.arg)
        node.arg = self._n(node.arg)
        node.annotation = None
        return node

    def visit_ExceptHandler(self, node):
        if node.name:
            self.locals.add(node.name)
            node.name = self._n(node.name)
        self.generic_visit(node)
        return node

    def visit_Constant(self, node):
        return ast.Constant(value=type(node.value).__name__)


def exact_hash(func):
    node = copy.deepcopy(func.node)
    declared = set()
    local = set()
    for n in ast.walk(node):
        if isinstance(n, (ast.Global, ast.Nonlocal)):
            declared.update(n.names)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            local.add(n.id)
    local -= declared
    node.name = "_f"
    node.decorator_list = []
    node.returns = None
    node.body = drop_doc(node.body)
    node = Normalizer(local).visit(node)
    return zlib.crc32(ast.dump(node, annotate_fields=False).encode("utf-8")) ^ \
        (zlib.adler32(ast.dump(node, annotate_fields=False).encode("utf-8")) << 32)


# ---------------------------------------------------------------- tokens and shingles

_FSTART = getattr(tokenize, "FSTRING_START", None)
_FMID = getattr(tokenize, "FSTRING_MIDDLE", None)
_FEND = getattr(tokenize, "FSTRING_END", None)
_SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
         tokenize.ENDMARKER, tokenize.ENCODING}


def file_tokens(text):
    """List of (line, class) for the whole file."""
    toks = []
    lines = iter(text.splitlines(keepends=True))
    for t in tokenize.generate_tokens(lambda: next(lines, "")):
        tt = t.type
        if tt in _SKIP or tt == _FMID or tt == _FEND:
            continue
        if tt == tokenize.NAME:
            c = t.string if keyword.iskeyword(t.string) else "N"
        elif tt == tokenize.STRING or (_FSTART is not None and tt == _FSTART):
            c = "S"
        elif tt == tokenize.NUMBER:
            c = "0"
        elif tt == tokenize.OP:
            c = t.string
        else:
            continue
        toks.append((t.start[0], c))
    return toks


def make_shingles(classes):
    if len(classes) < SHINGLE:
        return frozenset()
    return frozenset(zlib.crc32(" ".join(classes[i:i + SHINGLE]).encode()) for i in range(len(classes) - SHINGLE + 1))


def jaccard(a, b):
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def groups(self):
        g = defaultdict(list)
        for x in list(self.p):
            g[self.find(x)].append(x)
        return list(g.values())


# ---------------------------------------------------------------- cluster output helpers

def sort_key_members(m):
    return (m["file"], m["line"], m["qualname"])


def finish_clusters(clusters):
    """Sort members; sort clusters by size x packages spanned, then first member."""
    for c in clusters:
        c["members"].sort(key=sort_key_members)
        pk = sorted({package_of(m["file"]) for m in c["members"]})
        c["packages"] = pk
        c["size"] = len(c["members"])
        c["rank"] = c["size"] * len(pk)
    clusters.sort(key=lambda c: (-c["rank"], sort_key_members(c["members"][0])))
    return clusters


# ---------------------------------------------------------------- the passes

def pass_exact(funcs):
    groups = defaultdict(list)
    for f in funcs:
        if f.top >= 3:
            groups[exact_hash(f)].append(f)
    clusters, exact_of = [], {}
    for h, fs in groups.items():
        if len(fs) < 2:
            continue
        for f in fs:
            exact_of[f.id] = h
        clusters.append({"members": [f.member() for f in fs]})
    return finish_clusters(clusters), exact_of


def pass_near(funcs, exact_of, min_stmts, thr):
    cand = [f for f in funcs if f.stmts >= min_stmts and f.shingles]
    n_cand = len(cand)
    freq = defaultdict(int)
    for f in cand:
        for s in f.shingles:
            freq[s] += 1
    cap = max(2, int(FREQ_CAP * n_cand))
    order = sorted(cand, key=lambda f: (len(f.shingles), f.file, f.line))
    index = defaultdict(list)
    uf = UnionFind()
    edges = {}
    for f in order:
        sh = f.shingles
        n = len(sh)
        ranked = sorted(sh, key=lambda s: (freq[s], s))
        plen = n - math.ceil(thr * n) + 1
        seen = set()
        for s in ranked[:plen]:
            if freq[s] > cap:
                continue
            for g in index.get(s, ()):
                if g.id in seen:
                    continue
                seen.add(g.id)
                if len(g.shingles) < thr * n:
                    continue
                if f.id in exact_of and exact_of.get(g.id) == exact_of[f.id]:
                    continue
                j = jaccard(sh, g.shingles)
                if j >= thr:
                    uf.union(f.id, g.id)
                    edges[(g.id, f.id)] = j
        for s in ranked[:plen]:
            if freq[s] <= cap:
                index[s].append(f)
    by_id = {f.id: f for f in funcs}
    clusters = []
    for ids in uf.groups():
        if len(ids) < 2:
            continue
        s = set(ids)
        js = [j for (a, b), j in edges.items() if a in s]
        clusters.append({"members": [by_id[i].member() for i in ids],
                         "jaccard_min": round(min(js), 4), "jaccard_max": round(max(js), 4)})
    return finish_clusters(clusters)


def same_hierarchy(a, b):
    if a.cls is None or b.cls is None:
        return False
    if a.cls == b.cls or a.cls in b.bases or b.cls in a.bases:
        return True
    return bool(a.bases & b.bases)


def pass_same_name(funcs):
    by_name = defaultdict(list)
    for f in funcs:
        if f.name in SKIP_NAMES or (f.name.startswith("__") and f.name.endswith("__")):
            continue
        if f.stmts >= 5 and f.shingles is not None:
            by_name[f.name].append(f)
    clusters = []
    for name, fs in by_name.items():
        if len({f.file for f in fs}) < 2:
            continue
        used, pairs = {}, []
        for i in range(len(fs)):
            for k in range(i + 1, len(fs)):
                a, b = fs[i], fs[k]
                if a.file == b.file or same_hierarchy(a, b):
                    continue
                used[a.id] = a
                used[b.id] = b
                pairs.append((a, b, jaccard(a.shingles, b.shingles)))
        if not pairs:
            continue
        mem = sorted(used.values(), key=lambda f: (f.file, f.line, f.qualname))
        pos = {f.id: i for i, f in enumerate(mem)}
        pl = sorted(([pos[a.id], pos[b.id], round(j, 4)] for a, b, j in pairs), key=lambda p: (-p[2], p[0], p[1]))
        clusters.append({"name": name, "members": [f.member() for f in mem],
                         "jaccard_max": pl[0][2], "jaccard_min": pl[-1][2], "pairs": pl[:50]})
    return finish_clusters(clusters)


def str_const(n):
    return isinstance(n, ast.Constant) and isinstance(n.value, str)


def table_elements(value):
    """Set of str elements if value is a literal table, else None."""
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) \
            and value.func.id in ("frozenset", "set", "tuple", "list") and len(value.args) == 1 and not value.keywords:
        value = value.args[0]
    if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        if value.elts and all(str_const(e) for e in value.elts):
            els = {e.value for e in value.elts}
            return els if len(els) >= 3 else None
    elif isinstance(value, ast.Dict):
        if not all(k is not None and str_const(k) for k in value.keys):
            return None
        els = {k.value for k in value.keys}
        return els if len(els) >= 3 else None
    return None


TRY_NODES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def collect_tables(rel, tree, tables):
    def visit(body, prefix):
        for node in body:
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            elif isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".")
                continue
            elif isinstance(node, TRY_NODES):
                visit(node.body, prefix)
                for handler in node.handlers:
                    visit(handler.body, prefix)
                visit(node.orelse, prefix)
                visit(node.finalbody, prefix)
                continue
            elif isinstance(node, ast.If):
                visit(node.body, prefix)
                visit(node.orelse, prefix)
                continue
            else:
                continue
            els = table_elements(value)
            if els is None:
                continue
            for t in targets:
                if isinstance(t, ast.Name):
                    tables.append({"file": rel, "line": node.lineno, "qualname": prefix + t.id,
                                   "stmts": len(els), "elements": els})
    visit(tree.body, "")


def pass_tables(tables, thr=0.6):
    exact = defaultdict(list)
    for t in tables:
        exact[frozenset(t["elements"])].append(t)

    def mem(t):
        return {"file": t["file"], "line": t["line"], "qualname": t["qualname"], "stmts": t["stmts"]}

    ex_clusters = []
    for els, ts in exact.items():
        if len(ts) >= 2:
            ex_clusters.append({"members": [mem(t) for t in ts], "n_elements": len(els),
                                "elements": sorted(els)[:40]})
    sets = sorted(exact.keys(), key=lambda s: (len(s), sorted(s)))
    idx = defaultdict(list)
    for i, s in enumerate(sets):
        for e in s:
            idx[e].append(i)
    uf = UnionFind()
    near_edge = set()
    for i, s in enumerate(sets):
        cnt = defaultdict(int)
        for e in s:
            for k in idx[e]:
                if k > i:
                    cnt[k] += 1
        for k, c in cnt.items():
            o = sets[k]
            if c / (len(s) + len(o) - c) >= thr:
                uf.union(i, k)
                near_edge.add(i)
                near_edge.add(k)
    near_clusters = []
    for ids in uf.groups():
        if len(ids) < 2:
            continue
        ts = [t for i in ids for t in exact[sets[i]]]
        allel = sorted(set().union(*[sets[i] for i in ids]))
        near_clusters.append({"members": [mem(t) for t in ts], "n_distinct_sets": len(ids),
                              "n_elements_union": len(allel), "elements": allel[:40]})
    return finish_clusters(ex_clusters), finish_clusters(near_clusters)


def pass_reread(funcs, trees):
    defs = defaultdict(list)
    for f in funcs:
        a = f.node.args
        pos = [x.arg for x in a.posonlyargs + a.args]
        defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
        for i, (p, d) in enumerate(zip(pos, defaults)):
            if p in REREAD_PARAMS and isinstance(d, ast.Constant) and d.value is None:
                defs[f.name].append((f, p, i, pos))
        for p, d in zip(a.kwonlyargs, a.kw_defaults):
            if p.arg in REREAD_PARAMS and isinstance(d, ast.Constant) and d.value is None:
                defs[f.name].append((f, p.arg, None, pos))
    omit, passes = defaultdict(list), defaultdict(int)
    for rel, tree in trees:
        stack = []

        def walk(node, qual):
            for ch in ast.iter_child_nodes(node):
                q = qual
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    q = (qual + "." if qual else "") + ch.name
                if isinstance(ch, ast.Call):
                    fn = ch.func
                    name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
                    is_attr = isinstance(fn, ast.Attribute)
                    if name in defs:
                        starred = any(isinstance(x, ast.Starred) for x in ch.args) or \
                            any(k.arg is None for k in ch.keywords)
                        kws = {k.arg for k in ch.keywords}
                        for (f, p, i, pos) in defs[name]:
                            key = (f.id, p)
                            if starred:
                                continue
                            skip = 1 if (is_attr and pos and pos[0] in ("self", "cls")) else 0
                            has = p in kws or (i is not None and len(ch.args) > i - skip)
                            if has:
                                passes[key] += 1
                            else:
                                omit[key].append({"file": rel, "line": ch.lineno, "qualname": qual or "<module>",
                                                  "stmts": 0})
                walk(ch, q)
        walk(tree, "")
    out = []
    n_defs = {n: len(v) for n, v in defs.items()}
    for name, lst in defs.items():
        for (f, p, i, pos) in lst:
            sites = omit.get((f.id, p), [])
            if not sites:
                continue
            sites.sort(key=sort_key_members)
            out.append({"function": f.member(), "param": p, "index": i, "calls_omitting": sites,
                        "n_omitting": len(sites), "n_passing": passes.get((f.id, p), 0),
                        "defs_with_name": n_defs[name]})
    out.sort(key=lambda e: (-e["n_omitting"], sort_key_members(e["function"])))
    return out


# ---------------------------------------------------------------- Python <-> JS twins

TWIN_PATTERNS = [
    ("bond_tolerance", re.compile(r"\b1\.15\b|\b1\.2\b"), re.compile(r"bond", re.I)),
    ("hartree_to_ev", re.compile(r"27\.21\d"), None),
    ("bohr_to_angstrom", re.compile(r"0\.52917\d*|0\.5291\d*"), None),
    ("dimensionality_label", re.compile(r"\b(SLAB|POLYMER|MOLECULE)\b|['\"][0-3]D['\"]|\b[0-3]D\b"), None),
    ("kpath_label", re.compile(r"\bGAMMA\b|Γ"), None),
]


def pass_js_twins(py_files, js):
    out = {name: [] for name, _, _ in TWIN_PATTERNS}
    for rel in sorted(py_files + js):
        try:
            lines = read_text(rel).splitlines()
        except OSError:
            continue
        for name, rx, ctx in TWIN_PATTERNS:
            for i, line in enumerate(lines):
                if not rx.search(line):
                    continue
                if ctx is not None and not any(ctx.search(x) for x in lines[max(0, i - 2):i + 3]):
                    continue
                out[name].append({"file": rel, "line": i + 1, "lang": "js" if rel.endswith(".js") else "py"})
    return out


# ---------------------------------------------------------------- ratchets

def handler_is_exception(t):
    if t is None:
        return False
    if isinstance(t, ast.Name):
        return t.id == "Exception"
    if isinstance(t, ast.Attribute):
        return t.attr == "Exception"
    if isinstance(t, ast.Tuple):
        return any(handler_is_exception(e) for e in t.elts)
    return False


def count_ratchets(trees, sleep_trees):
    per_file = {}
    for rel, tree in trees:
        ex = bare = 0
        for n in ast.walk(tree):
            if isinstance(n, ast.ExceptHandler):
                if n.type is None:
                    bare += 1
                elif handler_is_exception(n.type):
                    ex += 1
        if ex or bare:
            per_file[rel] = {"except_exception": ex, "bare_except": bare}
    per_folder = defaultdict(lambda: {"except_exception": 0, "bare_except": 0})
    for rel, c in per_file.items():
        top = rel.split("/")[0] if "/" in rel else "(root)"
        for k, v in c.items():
            per_folder[top][k] += v
    sleeps = {}
    for rel, tree in sleep_trees:
        n = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if (isinstance(fn, ast.Name) and fn.id == "sleep") or \
                        (isinstance(fn, ast.Attribute) and fn.attr == "sleep"):
                    n += 1
        if n:
            sleeps[rel] = n
    mace_only = {k: sum(c[k] for r, c in per_file.items() if r.startswith("mace/"))
                 for k in ("except_exception", "bare_except")}
    return {
        "except_exception_total": sum(c["except_exception"] for c in per_file.values()),
        "bare_except_total": sum(c["bare_except"] for c in per_file.values()),
        "mace_only": mace_only,
        "sleep_calls_tests_gui_total": sum(sleeps.values()),
        "references": {"blueprint": [627, 21, 979], "grep_at_bbf7f2de_mace": [625, 21, 979]},
        "per_folder": dict(sorted(per_folder.items())),
        "per_file": dict(sorted(per_file.items())),
        "sleep_per_file": dict(sorted(sleeps.items())),
    }


# ---------------------------------------------------------------- driver

def git_head():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def scan(min_stmts, thr):
    t0 = time.time()
    files = scope_files()
    failures, trees, funcs, tables, lines_by_dir = [], [], [], [], defaultdict(int)
    toks_by_file = {}
    for rel in files:
        text = read_text(rel)
        lines_by_dir[package_of(rel).split("/")[0]] += text.count("\n")
        try:
            tree = ast.parse(text, filename=rel)
        except (SyntaxError, ValueError) as e:
            failures.append({"file": rel, "error": type(e).__name__})
            continue
        trees.append((rel, tree))
        start = len(funcs)
        collect_funcs(rel, tree, funcs)
        collect_tables(rel, tree, tables)
        if len(funcs) > start:
            try:
                toks = file_tokens(text)
            except (tokenize.TokenError, IndentationError, SyntaxError) as e:
                failures.append({"file": rel, "error": "tokenize " + type(e).__name__})
                toks = []
            lines = [t[0] for t in toks]
            classes = [t[1] for t in toks]
            for f in funcs[start:]:
                if f.stmts >= 5:
                    lo = bisect.bisect_left(lines, f.line)
                    hi = bisect.bisect_right(lines, f.end)
                    f.shingles = make_shingles(classes[lo:hi])
    sys.stderr.write("parsed %d files, %d functions, %.1fs\n" % (len(files), len(funcs), time.time() - t0))

    exact, exact_of = pass_exact(funcs)
    sys.stderr.write("exact %d clusters, %.1fs\n" % (len(exact), time.time() - t0))
    near = pass_near(funcs, exact_of, min_stmts, thr)
    sys.stderr.write("near %d clusters, %.1fs\n" % (len(near), time.time() - t0))
    same = pass_same_name(funcs)
    tab_exact, tab_near = pass_tables(tables)
    reread = pass_reread(funcs, trees)
    js = js_files()
    twins = pass_js_twins(files, js)
    sleep_trees = []
    for p in sorted((REPO / "tests" / "gui").rglob("*.py")) if (REPO / "tests" / "gui").is_dir() else []:
        try:
            sleep_trees.append((p.relative_to(REPO).as_posix(), ast.parse(p.read_text(encoding="utf-8"))))
        except (SyntaxError, ValueError):
            pass
    ratchets = count_ratchets(trees, sleep_trees)
    sys.stderr.write("done %.1fs\n" % (time.time() - t0))
    return {
        "commit": git_head(),
        "scope": {"files": len(files), "functions": len(funcs), "js_files": len(js),
                  "lines_by_folder": dict(sorted(lines_by_dir.items())),
                  "min_stmts": min_stmts, "jaccard": thr, "parse_failures": failures},
        "exact": exact, "near": near, "same_name": same,
        "tables": {"identical": tab_exact, "near": tab_near},
        "reread": reread, "js_twins": twins, "ratchets": ratchets,
    }


def render_text(res):
    L = ["dupscan at %s" % res["commit"], "scope: %s" % json.dumps(res["scope"], sort_keys=True), ""]

    def clusters(title, cs, extra=None):
        L.append("== %s (%d clusters, top %d) ==" % (title, len(cs), TOP_N))
        for i, c in enumerate(cs[:TOP_N], 1):
            hdr = "#%d size=%d packages=%d rank=%d" % (i, c["size"], len(c["packages"]), c["rank"])
            if "name" in c:
                hdr += " name=%s" % c["name"]
            if "jaccard_min" in c:
                hdr += " jaccard=%s..%s" % (c["jaccard_min"], c["jaccard_max"])
            if "n_elements" in c:
                hdr += " elements=%d" % c["n_elements"]
            if "n_distinct_sets" in c:
                hdr += " distinct_sets=%d" % c["n_distinct_sets"]
            L.append(hdr)
            for m in c["members"]:
                L.append("  %s:%d %s (%d)" % (m["file"], m["line"], m["qualname"], m["stmts"]))
        L.append("")

    clusters("exact", res["exact"])
    clusters("near", res["near"])
    clusters("same_name", res["same_name"])
    clusters("tables identical", res["tables"]["identical"])
    clusters("tables near", res["tables"]["near"])
    L.append("== reread (%d functions, top %d) ==" % (len(res["reread"]), TOP_N))
    for e in res["reread"][:TOP_N]:
        f = e["function"]
        L.append("%s:%d %s param=%s omitted=%d passed=%d defs_with_name=%d" % (
            f["file"], f["line"], f["qualname"], e["param"], e["n_omitting"], e["n_passing"], e["defs_with_name"]))
        for m in e["calls_omitting"][:25]:
            L.append("  omits at %s:%d in %s" % (m["file"], m["line"], m["qualname"]))
    L.append("")
    L.append("== js_twins ==")
    for name, hits in res["js_twins"].items():
        L.append("%s: %d hits" % (name, len(hits)))
        for h in hits[:TOP_N]:
            L.append("  %s:%d (%s)" % (h["file"], h["line"], h["lang"]))
    L.append("")
    r = res["ratchets"]
    L.append("== ratchets ==")
    L.append("except Exception: %d, bare except: %d, sleep calls in tests/gui: %d" % (
        r["except_exception_total"], r["bare_except_total"], r["sleep_calls_tests_gui_total"]))
    L.append("mace/ only: %s; references %s" % (json.dumps(r["mace_only"], sort_keys=True), json.dumps(r["references"])))
    L.append("per folder: %s" % json.dumps(r["per_folder"], sort_keys=True))
    return "\n".join(L) + "\n"


def write_outputs(res, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dupscan.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "dupscan.txt").write_text(render_text(res), encoding="utf-8")


# ---------------------------------------------------------------- selftest

def selftest(args):
    fails = []

    def check(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    tmp = Path(tempfile.mkdtemp(prefix="dupscan-selftest-"))
    try:
        res = scan(args.min_stmts, args.jaccard)
        write_outputs(res, tmp / "a")
        write_outputs(scan(args.min_stmts, args.jaccard), tmp / "b")
        check(not res["scope"]["parse_failures"], "every file in scope parses (%s)" % res["scope"]["parse_failures"])
        same = all((tmp / "a" / n).read_bytes() == (tmp / "b" / n).read_bytes() for n in ("dupscan.json", "dupscan.txt"))
        check(same, "two runs give identical dupscan.json and dupscan.txt")

        def has(cluster, f, q):
            return any(m["file"] == f and m["qualname"] == q for m in cluster["members"])

        ident = res["tables"]["identical"]
        for f, q in (("mace/workflow/common/constants.py", "D3_CALC_TYPES"), ("mace/workflow/spec.py", "D3_TYPES"),
                     ("mace/submission/site.py", "PROP_TYPES"), ("mace/codes/crystal/detect.py", "PROPERTY_CALC_TYPES"),
                     ("mace/workflow/common/constants.py", "D12_CALC_TYPES"), ("mace/submission/site.py", "SCF_TYPES")):
            check(not any(has(c, f, q) for c in ident), "D1 resolved: %s:%s is in no identical-table cluster" % (f, q))
        sq = [c for c in res["same_name"] if c["name"] == "parse_squeue"]
        check(any(has(c, "mace/cluster/reader.py", "parse_squeue") and has(c, "mace/gui/jobs.py", "parse_squeue")
                  for c in sq), "D9 same-name pair parse_squeue (reader.py, gui/jobs.py)")
        rr = [e for e in res["reread"] if e["function"]["file"] == "mace/codes/crystal/formula_extractor.py"
              and e["function"]["qualname"] == "extract_space_group_from_output" and e["param"] == "content"]
        sites = [m for e in rr for m in e["calls_omitting"] if m["file"] == "mace/codes/crystal/properties/extractor.py"]
        check(len(sites) >= 2, "D17 extract_space_group_from_output omits content at >= 2 sites in property_extractor.py (%d)"
              % len(sites))
    finally:
        for p in sorted(tmp.rglob("*"), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()
        tmp.rmdir()
    print("selftest %s" % ("PASSED" if not fails else "FAILED (%d)" % len(fails)))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "dupscan").splitlines()[0])
    ap.add_argument("--out", default=os.environ.get(OUT_ENV) or None,
                    help="output folder (default: $%s)" % OUT_ENV)
    ap.add_argument("--min-stmts", type=int, default=8)
    ap.add_argument("--jaccard", type=float, default=0.8)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    try:
        os.nice(10)
    except (OSError, AttributeError):
        pass
    if args.selftest:
        return selftest(args)
    if not args.out:
        ap.error("give --out DIR or set %s" % OUT_ENV)
    res = scan(args.min_stmts, args.jaccard)
    write_outputs(res, args.out)
    import resource
    sys.stderr.write("peak RSS %d MB\n" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))
    return 1 if res["scope"]["parse_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
