"""Code-health ratchet: broad and bare exception handlers in product code and
``sleep(`` calls under ``tests/gui`` may never grow.

Counts are per file against ``tests/data/health_baseline.json``.  A handler whose
``except`` line carries ``# boundary: <reason>`` is a recorded boundary and is
never counted.  ``mace/core``, ``mace/codes`` and ``mace/methods`` are strict:
any new handler there must be marked.  Files that W9 moves are declared as
``groups`` and compared by their sum.

Regenerate (only possible when no count grows):
``MACE_REGEN_HEALTH_BASELINE=1 python -m pytest tests/test_health_ratchet.py``.
``MACE_HEALTH_ROOT`` points the scan at another tree (used to prove the ratchet
goes red on a scratch copy).
"""
import ast
import io
import json
import os
import re
import tokenize
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("MACE_HEALTH_ROOT") or REPO)
BASELINE = REPO / "tests" / "data" / "health_baseline.json"
REGEN_ENV = "MACE_REGEN_HEALTH_BASELINE"

PRODUCT_DIRS = ["mace", "Crystal_d12", "Crystal_d3", "Plotting"]
PRODUCT_FILES = ["mace_cli"]
SKIP_PREFIX = "mace/gui/static/vendor/"
SLEEP_DIR = "tests/gui"
MARKER = re.compile(r"#\s*boundary:\s*\S")
DEFAULT_STRICT = ["mace/core/", "mace/codes/", "mace/methods/"]


# ---------------------------------------------------------------- counting

def _is_broad(t):
    if t is None:
        return False
    if isinstance(t, ast.Name):
        return t.id == "Exception"
    if isinstance(t, ast.Attribute):
        return t.attr == "Exception"
    if isinstance(t, ast.Tuple):
        return any(_is_broad(e) for e in t.elts)
    return False


def _comment_lines(src):
    """Line numbers whose own comment matches the boundary marker."""
    out = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT and MARKER.search(tok.string):
                out.add(tok.start[0])
    except (tokenize.TokenError, IndentationError):
        pass
    return out


def handlers_in(tree, src):
    """Return (unmarked broad line numbers, unmarked bare line numbers)."""
    marked = _comment_lines(src)
    broad, bare = [], []
    for n in ast.walk(tree):
        if isinstance(n, ast.ExceptHandler) and n.lineno not in marked:
            if n.type is None:
                bare.append(n.lineno)
            elif _is_broad(n.type):
                broad.append(n.lineno)
    return sorted(broad), sorted(bare)


def sleeps_in(tree):
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if (isinstance(fn, ast.Name) and fn.id == "sleep") or \
                    (isinstance(fn, ast.Attribute) and fn.attr == "sleep"):
                n += 1
    return n


def _product_files(root):
    files = []
    for d in PRODUCT_DIRS:
        for p in (root / d).rglob("*.py"):
            rel = p.relative_to(root).as_posix()
            if "__pycache__" in p.parts or rel.startswith(SKIP_PREFIX):
                continue
            files.append(rel)
    for f in PRODUCT_FILES:
        if (root / f).is_file():
            files.append(f)
    return sorted(files)


def scan(root):
    """Scan the tree; returns a dict with per-file lines and sleep counts."""
    broad, bare, sleep = {}, {}, {}
    errors = []
    files = _product_files(root)
    for rel in files:
        src = (root / rel).read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as e:
            errors.append(f"{rel}: {e}")
            continue
        b, c = handlers_in(tree, src)
        if b:
            broad[rel] = b
        if c:
            bare[rel] = c
    sleep_files = sorted(
        p.relative_to(root).as_posix() for p in (root / SLEEP_DIR).rglob("*.py")
        if "__pycache__" not in p.parts) if (root / SLEEP_DIR).is_dir() else []
    for rel in sleep_files:
        src = (root / rel).read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as e:
            errors.append(f"{rel}: {e}")
            continue
        n = sleeps_in(tree)
        if n:
            sleep[rel] = n
    return {"files": len(files), "broad": broad, "bare": bare, "sleep": sleep,
            "errors": errors}


def _load_baseline():
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def _counts(lines_map):
    return {k: (len(v) if isinstance(v, list) else v) for k, v in lines_map.items()}


def _units(base, kind):
    """Comparison units: each group (summed) and each ungrouped file."""
    grouped = {m for g in base.get("groups", []) for m in g}
    units = [(" + ".join(g), list(g)) for g in base.get("groups", [])]
    return units, grouped


def find_growth(base, cur, kind):
    """List growth messages for kind in broad, bare, sleep (cur[kind] maps
    file -> lines or count; base[kind] maps file -> count)."""
    bmap = base.get(kind, {})
    cmap = _counts(cur[kind])
    units, grouped = _units(base, kind)
    problems = []
    for name, members in units:
        now = sum(cmap.get(m, 0) for m in members)
        was = sum(bmap.get(m, 0) for m in members)
        if now > was:
            problems.append(_msg(kind, name, now, was, cur[kind], members))
    for f in sorted(cmap):
        if f in grouped:
            continue
        if cmap[f] > bmap.get(f, 0):
            problems.append(_msg(kind, f, cmap[f], bmap.get(f, 0), cur[kind], [f]))
    tot_now, tot_was = sum(cmap.values()), base.get("totals", {}).get(kind, 0)
    if tot_now > tot_was:
        problems.append(f"{kind} total grew: {tot_now} > {tot_was}")
    return problems


def _msg(kind, name, now, was, lines_map, members):
    where = ""
    if kind != "sleep":
        ln = {m: lines_map[m] for m in members if m in lines_map}
        where = f"; unmarked at lines {ln}"
    return f"{kind}: {name}: {now} now vs {was} baseline{where}"


def tighten_notes(base, cur):
    notes = []
    for kind in ("broad", "bare", "sleep"):
        cmap = _counts(cur[kind])
        for f, was in sorted(base.get(kind, {}).items()):
            now = cmap.get(f, 0)
            if now < was:
                notes.append(f"can tighten: {f} {kind} {now}/{was}")
    return notes


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def tree_scan():
    return scan(ROOT)


@pytest.fixture(scope="module")
def baseline(tree_scan):
    if os.environ.get(REGEN_ENV):
        _regenerate(tree_scan)
    return _load_baseline()


def _regenerate(cur):
    if BASELINE.exists():
        old = _load_baseline()
    else:
        old = {}
    base_for_check = old or {"broad": {}, "bare": {}, "sleep": {}, "totals": {},
                             "groups": []}
    if old:
        problems = []
        for kind in ("broad", "bare", "sleep"):
            problems += find_growth(base_for_check, cur, kind)
        if problems:
            pytest.fail("refusing to regenerate, counts grew (fix the code; a growth "
                        "is never baselined):\n" + "\n".join(problems), pytrace=False)
    broad, bare, sleep = (dict(sorted(_counts(cur[k]).items()))
                          for k in ("broad", "bare", "sleep"))
    commit = old.get("commit", "")
    if not commit:
        import subprocess
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
                                capture_output=True).stdout.strip()
    out = {
        "commit": commit,
        "scope": {"product": PRODUCT_DIRS + PRODUCT_FILES, "skip": [SKIP_PREFIX],
                  "sleep": SLEEP_DIR},
        "marker": MARKER.pattern,
        "strict_dirs": old.get("strict_dirs", DEFAULT_STRICT),
        "groups": old.get("groups", []),
        "totals": {"broad": sum(broad.values()), "bare": sum(bare.values()),
                   "sleep": sum(sleep.values())},
        "broad": broad, "bare": bare, "sleep": sleep,
    }
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"NOTE: regenerated {BASELINE} (totals {out['totals']})")


# ---------------------------------------------------------------- tests

def test_marker_and_handler_rules():
    def count(body):
        src = "try:\n    pass\n" + body + "\n    pass\n"
        return tuple(len(x) for x in handlers_in(ast.parse(src), src))

    assert count("except Exception:") == (1, 0)
    assert count("except Exception as e:") == (1, 0)
    assert count("except (ValueError, Exception):") == (1, 0)
    assert count("except builtins.Exception:") == (1, 0)
    assert count("except:") == (0, 1)
    assert count("except ValueError:") == (0, 0)
    assert count("except BaseException:") == (0, 0)
    assert count("except Exception:  # boundary: recorded") == (0, 0)
    assert count("except:  # boundary: total recognition, CODES 4 B2") == (0, 0)
    assert count("except Exception:  # boundary:") == (1, 0)
    assert count("except Exception:  # boundary:   ") == (1, 0)
    src = "try:\n    pass\n# boundary: recorded\nexcept Exception:\n    pass\n"
    assert handlers_in(ast.parse(src), src) == ([4], [])
    src = "try:\n    pass\nexcept Exception:\n    x = '# boundary: no'\n"
    assert handlers_in(ast.parse(src), src) == ([3], [])


def test_scope_parses_and_is_not_vacuous(tree_scan):
    assert not tree_scan["errors"], "files that do not parse:\n" + "\n".join(
        tree_scan["errors"])
    nb = sum(len(v) for v in tree_scan["broad"].values())
    ns = sum(tree_scan["sleep"].values())
    print(f"files {tree_scan['files']}, broad {nb}, "
          f"bare {sum(len(v) for v in tree_scan['bare'].values())}, sleep {ns}")
    if ROOT != REPO:
        return
    assert tree_scan["files"] >= 400
    assert nb >= 700
    assert ns >= 900


def test_broad_and_bare_never_grow(tree_scan, baseline):
    problems = find_growth(baseline, tree_scan, "broad") + \
        find_growth(baseline, tree_scan, "bare")
    for note in tighten_notes(baseline, tree_scan):
        print(note)
    assert not problems, (
        "unmarked broad/bare handlers grew; narrow the exception type or mark the "
        "boundary with '# boundary: <why>' on the except line:\n" + "\n".join(problems))


def test_core_codes_methods_only_marked(tree_scan, baseline):
    strict = tuple(baseline["strict_dirs"])
    problems, debt = [], []
    bmap, rmap = baseline["broad"], baseline["bare"]
    cb, cr = _counts(tree_scan["broad"]), _counts(tree_scan["bare"])
    grouped = {m for g in baseline.get("groups", []) for m in g}
    for f in sorted(set(cb) | set(cr)):
        if not f.startswith(strict):
            continue
        debt.append((f, cb.get(f, 0), cr.get(f, 0)))
        if f in grouped:
            continue
        if cb.get(f, 0) > bmap.get(f, 0) or cr.get(f, 0) > rmap.get(f, 0):
            problems.append(
                f"{f}: broad {cb.get(f, 0)}/{bmap.get(f, 0)}, bare "
                f"{cr.get(f, 0)}/{rmap.get(f, 0)}; lines "
                f"{tree_scan['broad'].get(f, [])} {tree_scan['bare'].get(f, [])}")
    print("grandfathered debt in strict dirs (file, broad, bare):")
    for f, b, c in debt:
        print(f"  {f}  {b}  {c}")
    assert not problems, (
        "new handlers in mace/core, mace/codes, mace/methods must be marked "
        "'# boundary: <why>':\n" + "\n".join(problems))


def test_gui_test_sleeps_never_grow(tree_scan, baseline):
    problems = find_growth(baseline, tree_scan, "sleep")
    assert not problems, "sleep( grew under tests/gui:\n" + "\n".join(problems)


def test_baseline_is_well_formed():
    base = _load_baseline()
    for key in ("commit", "scope", "marker", "strict_dirs", "groups", "totals",
                "broad", "bare", "sleep"):
        assert key in base, key
    assert re.fullmatch(r"[0-9a-f]{40}", base["commit"])
    roots = tuple(d + "/" for d in PRODUCT_DIRS) + tuple(PRODUCT_FILES)
    for g in base["groups"]:
        for m in g:
            assert m.startswith(roots) or m in PRODUCT_FILES, m
    for kind in ("broad", "bare", "sleep"):
        assert list(base[kind]) == sorted(base[kind]), kind
        assert all(isinstance(v, int) and v > 0 for v in base[kind].values())
        assert base["totals"][kind] == sum(base[kind].values()), kind
