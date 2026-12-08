"""PF-4: the GUI's Explorer listing (GuiState.list_files) walks folders faster and lists the same files.

The listing feeds the GUI's file tree and every "Add ..." picker. Its walk was rewritten for speed
only (one os.scandir per folder, a realpath check per folder instead of a resolve per file), so a
difference in order, in a key, in the cap or in the root-escape check would change what the GUI shows
or lets a user open.

The method as it was before PF-4 is kept below as a private reference copy, verbatim (never loaded
from git history: CI's clone is shallow); its two relative imports are written as absolute imports,
the first edit; the second (FIX-P456f) adds LIV-SPEC D5's data-file rule, the product's own
``filekind.beside_input``, so this file no longer checks that rule (tests/test_fix_p456f_listing.py
pins it with hand-written lists). The product must give what the copy gives: the same result (by == and by json.dumps,
so key order is pinned), the same names noted for redaction and the same files opened, or the same
exception type and message. Synthetic trees cover the edge cases (hidden and credential names, case
ties, cubes, fort.25 files, symlinks, depth, permissions, the cap, odd names, a simulated Windows
junction); the repo's example suite, tests/data and, when it is bound, the test/ corpus cover real
folders. Timings are printed, never asserted.
"""
import builtins
import io
import json
import os
import pathlib
import shutil
import statistics
import sys
import time

import pytest

from conftest import REPO_ROOT
from helpers import CORPUS
from mace.gui import server
from mace.gui.server import (Any, Dict, GuiState, List, MAX_DEPTH, MAX_FILES, Path,  # noqa: F401
                             _SKIP_DIRS, classify, filekind)

_THIS = sys.modules[__name__]


# ---------------------------------------------------------------- reference copy (before PF-4)
def _legacy_list_files(self) -> Dict[str, Any]:
    from mace.gui import roots as gui_roots
    from mace.examples_suite import hydrate_for_root     # the bundled example suite: unpack on first listing
    hydrate_for_root(self.root)
    files: List[Dict[str, Any]] = []
    truncated = False

    def walk(d: Path, depth: int):
        nonlocal truncated
        try:
            entries = sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except OSError:
            return
        names = {p.name for p in entries}
        for p in entries:
            if len(files) >= MAX_FILES:
                truncated = True
                return
            if p.name.startswith(".") or p.name in _SKIP_DIRS:
                continue
            if gui_roots.credential_component((p.name,)):
                continue                  # hidden for safety (id_rsa, *_history, ...)
            try:
                if p.is_dir():
                    if depth < MAX_DEPTH and not p.is_symlink():
                        walk(p, depth + 1)
                    continue
                kind = classify(p.name) or filekind.beside_input(p.name, names)
                if not kind:
                    continue
                # a .DAT named like a cube is listed only when it has a cube header
                if kind == "cube" and p.name.upper().endswith(".DAT") and not filekind.cube_header_ok(p):
                    continue
                resolved = p.resolve()
                if resolved != self.root and self.root not in resolved.parents:
                    continue
                st = p.stat()
                sub = filekind.f25_sub(p) if kind == "f25" else ""
                # a phonon run's band or DOS fort.25 (Add Phonon DOS… / Add Phonon Bands… list only these)
                phonon = sub in ("BAND", "DOSS") and filekind.f25_phonon(p)
            except OSError:
                continue
            files.append({"path": p.relative_to(self.root).as_posix(),
                          "name": p.name, "kind": kind, "size": st.st_size,
                          "mtime": st.st_mtime, "mtime_ns": str(int(st.st_mtime_ns)),
                          **({"sub": sub} if sub else {}), **({"domain": "phonon"} if phonon else {})})

    walk(self.root, 0)
    self.note_names(*(f["path"] for f in files[:2000]))
    return {"root": str(self.root), "files": files, "truncated": truncated}


class _State:
    """The few GuiState attributes list_files reads (GuiState itself starts watchers and writes history)."""
    note_names = GuiState.note_names
    list_files = GuiState.list_files
    legacy = _legacy_list_files

    def __init__(self, root):
        self.root = Path(root).resolve()          # as Served does
        self.names_seen = set()


# ---------------------------------------------------------------- comparison
def _outcome(root, method, spy_resolve=False):
    """(outcome, names noted, files opened), and the paths Path.resolve was called on when spied."""
    state = _State(root)
    opened, resolved = [], []
    real_open, real_resolve = builtins.open, pathlib.Path.resolve

    def spy_open(file, *a, **k):
        fh = real_open(file, *a, **k)
        opened.append(file if isinstance(file, int) else os.fspath(file))
        return fh

    def spy(self, *a, **k):
        resolved.append(str(self))
        return real_resolve(self, *a, **k)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(builtins, "open", spy_open)
        m.setattr(io, "open", spy_open)
        if spy_resolve:
            m.setattr(pathlib.Path, "resolve", spy)
        try:
            res = getattr(state, method)()
            # "unreached" (the folders a capped walk did not reach) is newer than the copy; its own API test checks it
            if method == "list_files":
                res = {k: v for k, v in res.items() if k != "unreached"}
            out = ("ok", res, json.dumps(res))
        except Exception as e:
            out = ("raised", type(e), str(e))
    resolved = [r for r in resolved if r != str(state.root)]     # hydrate_for_root resolves a suite root
    return (out, sorted(state.names_seen), opened), resolved


def _compare(root):
    """The legacy and product outcomes for ROOT, asserted equal; returns (outcome, product resolve calls)."""
    try:
        _State(root).list_files()                 # warm-up: hydrate_for_root runs once per process
    except Exception:
        pass
    legacy, _ = _outcome(root, "legacy")
    product, resolved = _outcome(root, "list_files", spy_resolve=True)
    assert product == legacy
    return product[0], resolved


def _patch(monkeypatch, name, value):
    monkeypatch.setattr(server, name, value)
    monkeypatch.setattr(_THIS, name, value)


def _w(p: Path, text: str = "x\n") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


CUBE = "cube\ncomment\n 2 0.0 0.0 0.0\n 3 0.1 0.0 0.0\n 3 0.0 0.1 0.0\n 3 0.0 0.0 0.1\n 6 0.0 0.0 0.0 0.0\n" \
       + " 1.0" * 27 + "\n"
NOT_CUBE = "SPIN DENSITY\nnot a cube header\n1 2\n3\n4\n5\n6\n7\n"


# ---------------------------------------------------------------- synthetic trees
def _hidden_skip_credentials(root, outside):
    _w(root / "ok.out")
    _w(root / ".hidden.out")
    _w(root / ".hid" / "a.out")
    for name in sorted(_SKIP_DIRS):
        _w(root / name / "a.out")
    _w(root / "sub" / "node_modules")             # a file with a skipped folder's name
    for rel in ("id_rsa", ".env", ".ssh/id_ed25519", ".aws/credentials", "projA/keys/id_ed25519",
                "projA/.env", "projA/x.cif", "x_history", ".bash_history"):
        _w(root / rel)


def _ties_mixed_kinds(root, outside):
    for rel in ("A.out", "a.out", "B.out", "b/c.d12", "a.Out/x.cif", "notes.txt", "README", "foo",
                "x.d12", "x.cif", "x.db", "x.xyz", "x.d3", "Z.CUBE", "y.log", "b/B.out", "b/a.OUT"):
        _w(root / rel)


def _cube_dat(root, outside):
    _w(root / "good_DENS_CUBE.DAT", CUBE)
    _w(root / "bad_POT_CUBE.DAT", NOT_CUBE)
    _w(root / "empty_SPIN_CUBE.DAT", "")
    _w(root / "plain.CUBE", NOT_CUBE)             # a .cube is listed by name
    _w(root / "sub" / "x.CUBE.DAT", CUBE)


def _f25(root, outside):
    for f in sorted((REPO_ROOT / "tests" / "data" / "f25").iterdir()):
        shutil.copy2(f, root / f.name)
    for f in sorted((REPO_ROOT / "examples" / "suite").glob("*/*/PHONON_*/*.f25")):
        d = root / f.parent.parent.name / f.parent.name
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, d / f.name)
    _w(root / "fort.25", "not an f25\n")


def _symlinks(root, outside):
    _w(root / "in.out")
    _w(root / "sub" / "deep.out")
    _w(outside / "o.out")
    _w(outside / "od" / "x.out")
    os.symlink(root / "in.out", root / "link_in.out")
    os.symlink("in.out", root / "rel_in.out")
    os.symlink(outside / "o.out", root / "link_out.out")
    os.symlink(root / "sub", root / "dlink_in")
    os.symlink(root / "sub", root / "dlink_in.out")   # a folder link with a listed name
    os.symlink(outside / "od", root / "dlink_out")
    os.symlink(root / "nowhere.out", root / "broken.out")
    os.symlink(outside / "nowhere", root / "broken_out.out")
    os.symlink("loop.txt", root / "loop.txt")         # a self-loop with an unlisted name


def _symlink_loop_listed(root, outside):
    _w(root / "a.out")
    _w(root / "z.out")
    os.symlink("loop.out", root / "loop.out")


def _symlink_loop_unlisted(root, outside):
    _w(root / "a.out")
    os.symlink("loop.txt", root / "loop.txt")         # unlisted (.xyz is a listed kind: such a loop raises)
    os.symlink("loop2", root / "loop2")
    _w(root / "sub" / "b.out")
    os.symlink("dloop", root / "sub" / "dloop")


def _depth(root, outside):
    d = root
    for i in range(MAX_DEPTH + 3):
        _w(d / f"f{i}.out")
        d = d / f"d{i}"


def _depth_patched(root, outside):
    _depth(root, outside)


def _odd_names(root, outside):
    _w(root / "a\\b.out")
    _w(root / "sp ace.out")
    _w(root / "ünï.out")
    if sys.platform.startswith("linux"):
        with open(os.path.join(os.fsencode(root), b"x\xff.out"), "w") as fh:
            fh.write("x\n")
        os.mkdir(os.path.join(os.fsencode(root), b"d\xfe"))
        with open(os.path.join(os.fsencode(root), b"d\xfe", b"y.out"), "w") as fh:
            fh.write("x\n")


def _perm_000_dir(root, outside):
    _w(root / "a.out")
    _w(root / "locked" / "b.out")
    (root / "locked").chmod(0o000)
    return [root / "locked"]


def _perm_444_dir(root, outside):
    _w(root / "a.out")
    _w(root / "ro" / "c_DENS_CUBE.DAT", CUBE)
    _w(root / "ro" / "b.out")
    _w(root / "ro" / "sub" / "d.out")
    (root / "ro").chmod(0o444)
    return [root / "ro"]


def _perm_444_symlink(root, outside):
    _w(root / "a.out")
    _w(root / "ro" / "b.out")
    os.symlink(root / "a.out", root / "ro" / "link.out")
    (root / "ro").chmod(0o444)
    return [root / "ro"]


def _perm_000_file(root, outside):
    _w(root / "a.out")
    _w(root / "locked.out").chmod(0o000)
    _w(root / "locked_DENS_CUBE.DAT", CUBE).chmod(0o000)
    _w(root / "locked.f25", "x\n").chmod(0o000)
    return [root / "locked.out", root / "locked_DENS_CUBE.DAT", root / "locked.f25"]


TREES = {f.__name__.lstrip("_"): f for f in (
    _hidden_skip_credentials, _ties_mixed_kinds, _cube_dat, _f25, _symlinks, _symlink_loop_listed,
    _symlink_loop_unlisted, _depth, _depth_patched, _odd_names, _perm_000_dir, _perm_444_dir,
    _perm_444_symlink, _perm_000_file)}
WITH_SYMLINKS = {"symlinks", "symlink_loop_listed", "symlink_loop_unlisted", "perm_444_symlink"}
MAY_RAISE = {"symlink_loop_listed"}           # RuntimeError on 3.11/3.12 from both walks (backlog), skipped on 3.13


@pytest.mark.parametrize("case", sorted(TREES))
def test_synthetic_tree(case, isolated_dir, monkeypatch):
    if case.startswith("perm_") and hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("permission bits do not bind root")
    if case.startswith("perm_") and os.name == "nt":
        pytest.skip("POSIX permission bits")
    if (case in WITH_SYMLINKS) and os.name == "nt":
        pytest.skip("symlinks need privileges on Windows")
    root, outside = isolated_dir / "root", isolated_dir / "outside"
    root.mkdir()
    outside.mkdir()
    if case == "depth_patched":
        _patch(monkeypatch, "MAX_DEPTH", 1)
    restore = TREES[case](root, outside) or []
    try:
        out, resolved = _compare(root)
    finally:
        for p in restore:
            p.chmod(0o755 if p.is_dir() else 0o644)
    if case not in MAY_RAISE:
        assert out[0] == "ok", out
    if case not in WITH_SYMLINKS:
        assert resolved == [], resolved           # no per-file resolve over a symlink-free tree


@pytest.mark.parametrize("cap", (1, 3, 5))
@pytest.mark.parametrize("shape", ("in_subfolder", "before_hidden", "before_credential", "at_last", "one_past"))
def test_cap(shape, cap, isolated_dir, monkeypatch):
    _patch(monkeypatch, "MAX_FILES", cap)
    root = isolated_dir / "root"
    root.mkdir()
    if shape == "in_subfolder":                   # reached on a file in a subfolder, more after it
        for i in range(cap + 1):
            _w(root / "sub" / f"s{i}.out")
        _w(root / "zz.out")
    elif shape in ("before_hidden", "before_credential"):     # the only entry after the cap is skipped
        for i in range(cap):
            _w(root / f"f{i}.out")
        _w(root / ("node_modules" if shape == "before_hidden" else "id_rsa"))   # (a dot name sorts first)
    elif shape == "at_last":                      # exactly at the last file: not truncated
        for i in range(cap):
            _w(root / f"f{i}.out")
    else:
        for i in range(cap + 1):
            _w(root / f"f{i}.out")
    out, resolved = _compare(root)
    assert out[0] == "ok" and len(out[1]["files"]) == cap
    assert out[1]["truncated"] is (shape != "at_last")
    assert resolved == []


def test_cap_real(isolated_dir):
    root = isolated_dir / "root"
    for k, n in enumerate((1334, 1334, 1333)):
        d = root / f"f{k}"
        d.mkdir(parents=True)
        for i in range(n):
            (d / f"{i:04d}.out").touch()
    out, _ = _compare(root)
    assert out[0] == "ok" and out[1]["truncated"] is True and len(out[1]["files"]) == MAX_FILES == 4000


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_root_through_a_symlink(isolated_dir):
    real = isolated_dir / "real"
    _ties_mixed_kinds(real, None)
    _w(real / "sub" / "x.out")
    link = isolated_dir / "link"
    os.symlink(real, link)
    out, resolved = _compare(link)
    assert out[0] == "ok" and out[1]["root"] == str(real.resolve()) and out[1]["files"]
    assert resolved == []


def test_simulated_junction(isolated_dir, monkeypatch):
    """The per-folder realpath gate: a folder whose real path is not its own path (a Windows junction,
    or a rename during the walk) falls back to the per-file escape check. ROOT/j maps outside the root
    (its files are dropped), ROOT/k maps to a folder inside it (its files are kept)."""
    root, outside = isolated_dir / "root", isolated_dir / "outside"
    names = ("a.out", "b.d12", "sub/c.out", "notes.txt")
    for base in (root / "j", root / "k", root / "kreal", outside / "jx"):
        for rel in names:
            _w(base / rel)
    _w(root / "top.out")
    root = root.resolve()
    clean, resolved = _compare(root)              # unpatched: no resolve at all
    assert resolved == [] and {"j/a.out", "k/a.out"} <= {f["path"] for f in clean[1]["files"]}

    maps = ((str(root / "j"), str(outside.resolve() / "jx")), (str(root / "k"), str(root / "kreal")))
    real = os.path.realpath

    def fake(path, *a, **k):
        s = os.fspath(path)
        for pre, target in maps:
            if s == pre or s.startswith(pre + os.sep):
                return target + s[len(pre):]
        return real(path, *a, **k)
    monkeypatch.setattr(os.path, "realpath", fake)
    out, resolved = _compare(root)
    paths = [f["path"] for f in out[1]["files"]]
    assert not any(p.startswith("j/") for p in paths) and {"k/a.out", "k/b.d12", "k/sub/c.out"} <= set(paths)
    listed = sorted(str(root / d / rel) for d in ("j", "k") for rel in names if classify(rel.rsplit("/", 1)[-1]))
    assert sorted(resolved) == listed             # one resolve per listed-kind file under j and k, none else


# ---------------------------------------------------------------- repo data
def test_example_suite_copy(isolated_dir):
    from mace.examples_suite import copy_suite
    ex = copy_suite(isolated_dir / "ex", hydrated=True)
    out, resolved = _compare(ex)
    assert out[0] == "ok" and len(out[1]["files"]) > 50 and resolved == []
    assert any(f.get("domain") == "phonon" for f in out[1]["files"])


def test_tests_data_copy(isolated_dir):
    dst = isolated_dir / "data"
    shutil.copytree(REPO_ROOT / "tests" / "data", dst, symlinks=True)
    out, _ = _compare(dst)
    assert out[0] == "ok" and out[1]["files"]


# ---------------------------------------------------------------- the test/ corpus (read-only)
def _corpus_or_skip() -> Path:
    import conftest
    conftest.corpus_guard("*")
    if not CORPUS.is_dir() or not any(CORPUS.glob("*/*.out")):
        pytest.skip("the test/ corpus is not bound")
    return CORPUS.resolve()


@pytest.mark.parametrize("sub", ("root", "BAND", "SP", "FREQ", "ECH3POT3"))
def test_corpus(sub):
    corpus = _corpus_or_skip()
    d = corpus if sub == "root" else corpus / sub
    if not d.is_dir():
        pytest.skip(f"test/{sub} is not in the corpus")
    out, _ = _compare(d)
    assert out[0] == "ok"
    res = out[1]
    print(f"\n{sub}: {len(res['files'])} files, truncated={res['truncated']}")
    if sub == "root":
        assert res["truncated"] is True and len(res["files"]) == MAX_FILES


# ---------------------------------------------------------------- timings (printed only)
def _median(root, method, n=5):
    times = []
    for _ in range(n):
        st = _State(root)
        t = time.perf_counter()
        getattr(st, method)()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


@pytest.mark.skipif(os.environ.get("MACE_PERF_TIMINGS") != "1", reason="timings only print with MACE_PERF_TIMINGS=1")
def test_print_timings(isolated_dir, capsys):
    from mace.examples_suite import copy_suite
    roots = [("example suite copy", copy_suite(isolated_dir / "ex", hydrated=True))]
    if CORPUS.is_dir() and any(CORPUS.glob("*/*.out")):
        roots = [("test/ (capped)", CORPUS.resolve()), ("test/BAND", CORPUS.resolve() / "BAND")] + roots
    rows = []
    for name, root in roots:
        _State(root).list_files()                 # warm-up (hydrate_for_root, the page cache)
        _State(root).legacy()
        n = len(_State(root).list_files()["files"])
        rows.append(f"  {name}: {n} files, legacy {_median(root, 'legacy'):.4f} s, "
                    f"new {_median(root, 'list_files'):.4f} s")
    with capsys.disabled():
        print("\nPF-4 timings, median of 5:\n" + "\n".join(rows))
