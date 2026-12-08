"""The import-order crash class closed for ``mace build`` (BUILDER BK50; gate B12): a pymatgen kind and the
materials database meet in one process without an ``ArrowKeyError``, on the CLI, MCP and the GUI pool, each in a
fresh ``mace_cli`` child (the class: ``import mace.database`` and then pandas crashed in pyarrow until
``mace/database/__init__.py`` imported pyarrow first; ``tests/test_pyarrow_import_order.py`` pins that guard).

Each case proves the order it claims instead of trusting the route. Every child runs with
``PYTHONPROFILEIMPORTTIME=1`` (``-X importtime`` as a variable, so pool workers inherit it) and one folder alone on
its ``PYTHONPATH`` that holds the ``sitecustomize.py`` below (``LOGGER``): it sends each process's stderr, and with
it the import-time lines, to ``<pid>.log`` with the process's argv on the first line (a forked child starts its own
file and lists the modules it inherited). The logs are read with item 14's ``parse_importtime``
(``tests/test_startup_imports.py``) per process, and a module's place is the first line of its import's subtree.

The cases, all on ``surface.interface`` (pymatgen; the suite's graphene and h-BN layers, PB-T1's recipe
``builder/surfaces/graphene-hbn-interface``):

7. CLI ``build run ... --save``: one process imports pymatgen (and pandas, where pymatgen pulls it in) and then
   ``mace.database.materials`` (``store._database``, BK50);
8. CLI ``build run ... --material ID``: BK50 met by construction on this route. The material is read through
   ``store._ReadOnlyDb`` (``sqlite3`` only), so no process of the run imports ``mace.database``; the case pins
   that, and a change that makes the reader open the database must turn it into an order case;
9. MCP, one ``mace mcp`` child per order: ``builder_run`` of surface.interface then ``builder_save`` (pymatgen first),
   and ``builder_save`` of another build, ``builder_show`` of that material, then ``builder_run`` of surface.interface and
   ``builder_save`` (``mace.database.materials`` first, then pymatgen: the order the crash class needs); and, with
   pandas itself (PyXtal imports it; the pymatgen of the interface does not), ``builder_save`` then
   ``builder_generate_pyxtal``: ``mace.database.materials`` first, then pandas, in one server process;
10. the GUI pool through a real ``mace gui`` child (no browser): ``POST builder/run/surface.interface`` then
   ``POST builder/save``. BK50 met by construction on this route: the kind runs in a spawned pool worker that
   imports pymatgen and never the database, and the server saves with ``mace.database`` and never imports
   pymatgen or pandas; the case pins both halves (no PB-N1a or PB-E2b GUI case saved a pymatgen kind's result).

Every case: exit 0 (HTTP 200, or 202 and then the task's result), no "Traceback" and no ``ArrowKeyError`` in any
process's log or the server's output, and the saved row read back with ``sqlite3`` (the standard library) in this
process. Sources of the expected values (V2): the material id is the one the
route answered; the record's ``parent`` is the material the run read (``mace.builder.record``); the tool and route
names come from ``mace.builder.mcp.tool_name`` and the kind's id; status codes are HTTP semantics.
"""
import collections
import importlib.util
import json
import queue
import shutil
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

_spec = importlib.util.spec_from_file_location("_bld_order_startup_harness",
                                               REPO_ROOT / "tests" / "test_startup_imports.py")
_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_harness)

GUI_TESTS = REPO_ROOT / "tests" / "gui"
KIND = "surface.interface"
LAYERS = REPO_ROOT / "examples" / "suite" / "builder" / "surfaces" / "graphene-hbn-interface"
SUBSTRATE, FILM = "graphene.extxyz", "hBN.extxyz"
HEAVY, DB = "pymatgen", "mace.database.materials"
BAD = ("Traceback", "ArrowKeyError")

LOGGER = '''"""Test-only (tests/test_bld_import_order.py): each process's stderr into MACE_TEST_IMPORT_LOG/<pid>.log."""
import os
import sys

_DIR = os.environ.get("MACE_TEST_IMPORT_LOG")
_HERE = os.path.dirname(os.path.abspath(__file__))


def _redirect(inherited):
    fd = os.open(os.path.join(_DIR, "%d.log" % os.getpid()), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.write(fd, ("# argv %r\\n" % (sys.argv,)).encode("utf-8"))
    for name in inherited:
        os.write(fd, ("# inherited %s\\n" % name).encode("utf-8"))
    os.dup2(fd, 2)
    os.close(fd)


if _DIR:
    _redirect(())
    os.register_at_fork(after_in_child=lambda: _redirect(sorted(sys.modules)))


def _load_prior():
    import importlib.machinery
    import importlib.util
    rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is not None and spec.loader is not None:
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


_load_prior()
'''

Proc = collections.namedtuple("Proc", "argv text place")


def _needs():
    pytest.importorskip("pymatgen")
    pytest.importorskip("ase")


@pytest.fixture(scope="module")
def logger(tmp_path_factory):
    d = tmp_path_factory.mktemp("bld_order_site")
    (d / "sitecustomize.py").write_text(LOGGER, encoding="utf-8")
    return d


def _env(tmp, logger, logs, **extra):
    logs.mkdir(parents=True, exist_ok=True)
    env = mace_env(tmp, MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_CONFIG_DIR=str(tmp / "cfg"),
                   XDG_DATA_HOME=str(tmp / "xdgd"), PYTHONPATH=str(logger), MACE_TEST_IMPORT_LOG=str(logs),
                   PYTHONPROFILEIMPORTTIME="1")
    env.pop("MP_API_KEY", None)
    env.update(extra)
    return env


def _plain_env(tmp):
    return mace_env(tmp, MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_CONFIG_DIR=str(tmp / "cfg"),
                    XDG_DATA_HOME=str(tmp / "xdgd"))


def _layers(root):
    root.mkdir(parents=True, exist_ok=True)
    for name in (SUBSTRATE, FILM):
        shutil.copyfile(LAYERS / name, root / name)
    return root


def _mace(cwd, env, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]], cwd=str(cwd),
                          env=env, text=True, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)


def _place(entries):
    """{module: the index of the first line of its first import's subtree} (importtime prints a child first)."""
    out = {}
    for i, (name, level) in enumerate(entries):
        if name in out:
            continue
        j = i
        while j > 0 and entries[j - 1][1] > level:
            j -= 1
        out[name] = j
    return out


def _procs(logs):
    procs = []
    for f in sorted(logs.glob("*.log")):
        text = f.read_text(encoding="utf-8", errors="replace")
        first = text.splitlines()[0] if text else ""
        assert first.startswith("# argv "), (f.name, first)
        place = {line.split()[-1]: -1 for line in text.splitlines() if line.startswith("# inherited ")}
        place.update({k: v for k, v in _place(_harness.parse_importtime(text)).items() if k not in place})
        procs.append(Proc(first[len("# argv "):], text, place))
    assert procs, f"no process log in {logs}"
    return procs


def _clean(procs, *more):
    for p in procs:
        for bad in BAD:
            assert bad not in p.text, (p.argv, p.text[p.text.find(bad) - 2000:][:4000])
    for text in more:
        for bad in BAD:
            assert bad not in text, text[-4000:]


def _holding(procs, *names):
    return [p for p in procs if all(n in p.place for n in names)]


def _assert_order(proc, first, then):
    """``first`` is imported before ``then`` in that one process."""
    assert proc.place[first] < proc.place[then], (proc.argv, first, proc.place[first], then, proc.place[then])


def _row(db, mid):
    con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    try:
        return con.execute("SELECT material_id, formula FROM materials WHERE material_id = ?", (mid,)).fetchone()
    finally:
        con.close()


def _saved_id(stdout):
    line = next(line for line in stdout.splitlines() if line.startswith("Saved "))
    return line.split()[1]


# --- 7. CLI: run, then save -------------------------------------------------------------------------------------

def test_cli_run_then_save_in_one_process(tmp_path, logger):
    _needs()
    root, logs = _layers(tmp_path / "root"), tmp_path / "logs"
    db = root / "materials.db"
    r = _mace(root, _env(tmp_path, logger, logs), "build", "run", KIND, "--input", SUBSTRATE, "--interface-film", FILM,
              "--save", "--db", db, "--no-input")
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    procs = _procs(logs)
    _clean(procs, r.stdout)
    both = _holding(procs, HEAVY, DB)
    assert len(both) == 1 and "build" in both[0].argv, [p.argv for p in procs]
    _assert_order(both[0], HEAVY, DB)
    if "pandas" in both[0].place:
        _assert_order(both[0], "pandas", DB)
    mid = _saved_id(r.stdout)
    assert _row(db, mid) is not None and _row(db, mid)[0] == mid


# --- 8. CLI: a saved material, then the run ----------------------------------------------------------------------

def test_cli_material_then_run(tmp_path, logger):
    """BK50 met by construction: ``--material`` reads through ``store._ReadOnlyDb`` (``sqlite3``), so the run's
    process imports pymatgen and never ``mace.database`` (the two import lists are the evidence)."""
    _needs()
    root, logs = _layers(tmp_path / "root"), tmp_path / "logs"
    db = root / "materials.db"
    first = _mace(root, _plain_env(tmp_path), "build", "run", KIND, "--input", SUBSTRATE, "--interface-film", FILM,
                  "--save", "--db", db, "--no-input")
    assert first.returncode == 0, (first.stdout[-2000:], first.stderr[-2000:])
    mid = _saved_id(first.stdout)
    r = _mace(root, _env(tmp_path, logger, logs), "build", "run", KIND, "--material", mid, "--interface-film", FILM,
              "--db", db, "--no-input", "--out", "on_material.extxyz")
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    procs = _procs(logs)
    _clean(procs, r.stdout)
    assert [p for p in procs if HEAVY in p.place], [p.argv for p in procs]
    assert not [p.argv for p in procs if "mace.database" in p.place]
    side = json.loads((root / "on_material.build.json").read_text(encoding="utf-8"))
    assert side["record"]["parent"] == mid                      # the material was read from the database


# --- 9. MCP: both orders, each in one server process -------------------------------------------------------------

class _Mcp:
    """``mace_cli mcp --root ROOT --transport builtin`` over stdio (the client of ``tests/test_mcp_server.py``)."""

    def __init__(self, root, env):
        self.proc = subprocess.Popen([sys.executable, str(MACE_CLI), "mcp", "--root", str(root), "--transport",
                                      "builtin"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, cwd=str(root), env=env, text=True)
        self.lines, self.n = queue.Queue(), 0
        threading.Thread(target=self._read, daemon=True).start()
        self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                    "clientInfo": {"name": "pytest", "version": "1"}})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def _send(self, msg):
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def request(self, method, params):
        self.n += 1
        self._send({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params})
        while True:
            line = self.lines.get(timeout=600)
            assert line is not None, "the MCP server closed stdout"
            got = json.loads(line)
            if got.get("id") == self.n:
                return got

    def call(self, name, args):
        got = self.request("tools/call", {"name": name, "arguments": args})
        assert "result" in got, got
        res = got["result"]
        assert not res.get("isError"), (name, res)
        return res.get("structuredContent", res)

    def close(self):
        self.proc.stdin.close()
        return self.proc.wait(timeout=60)


def _tool():
    return "builder_run"


def test_mcp_both_orders_in_one_process(tmp_path, logger):
    _needs()
    tool, film = _tool(), {"path": FILM}
    # run, then save: pymatgen first
    root, logs = _layers(tmp_path / "a" / "root"), tmp_path / "a" / "logs"
    srv = _Mcp(root, _env(tmp_path / "a", logger, logs))
    srv.call(tool, {"kind": KIND, "path": SUBSTRATE, "settings": {"interface_film": film}, "output": "first.extxyz"})
    saved = srv.call("builder_save", {"path": "first.extxyz"})
    assert srv.close() == 0
    procs = _procs(logs)
    _clean(procs)
    both = _holding(procs, HEAVY, DB)
    assert len(both) == 1 and "mcp" in both[0].argv, [p.argv for p in procs]
    _assert_order(both[0], HEAVY, DB)
    assert _row(root / "materials.db", saved["material_id"]) is not None
    # the database first (save another build, show that material), then the pymatgen kind and its save
    root, logs = _layers(tmp_path / "b" / "root"), tmp_path / "b" / "logs"
    tube = _mace(root, _plain_env(tmp_path / "b"), "build", "run", "nano.tube", "--tube-n", "4", "--no-input", "--out",
                 "tube.extxyz")
    assert tube.returncode == 0, tube.stderr[-2000:]
    srv = _Mcp(root, _env(tmp_path / "b", logger, logs))
    other = srv.call("builder_save", {"path": "tube.extxyz"})
    shown = srv.call("builder_show", {"target": other["material_id"]})
    assert shown["rows"], shown
    srv.call(tool, {"kind": KIND, "path": SUBSTRATE, "settings": {"interface_film": film}, "output": "second.extxyz"})
    after = srv.call("builder_save", {"path": "second.extxyz"})
    assert srv.close() == 0
    procs = _procs(logs)
    _clean(procs)
    both = _holding(procs, HEAVY, DB)
    assert len(both) == 1 and "mcp" in both[0].argv, [p.argv for p in procs]
    _assert_order(both[0], DB, HEAVY)
    if "pandas" in both[0].place:
        _assert_order(both[0], DB, "pandas")
    db = root / "materials.db"
    assert _row(db, other["material_id"]) is not None and _row(db, after["material_id"]) is not None


def test_mcp_database_then_pandas_in_one_process(tmp_path, logger):
    """The crash class's own order with pandas itself: ``builder_save`` opens the database, then PyXtal (which
    imports pandas; pymatgen's interface path does not) runs generate.pyxtal through ``builder_run`` in the same
    server."""
    pytest.importorskip("pyxtal")
    pytest.importorskip("ase")
    tool = "builder_run"
    root, logs = tmp_path / "root", tmp_path / "logs"
    root.mkdir()
    tube = _mace(root, _plain_env(tmp_path), "build", "run", "nano.tube", "--tube-n", "4", "--no-input", "--out",
                 "tube.extxyz")
    assert tube.returncode == 0, tube.stderr[-2000:]
    srv = _Mcp(root, _env(tmp_path, logger, logs))
    saved = srv.call("builder_save", {"path": "tube.extxyz"})
    job = srv.call(tool, {"kind": "generate.pyxtal", "settings": {"pyxtal_group": 225, "pyxtal_species": {"Na": 4, "Cl": 4},
                                                                  "pyxtal_count": 1, "seed": 1}, "out": "pyxtal"})
    assert srv.close() == 0
    assert job and (root / "pyxtal").is_dir(), job
    procs = _procs(logs)
    _clean(procs)
    both = _holding(procs, "pandas", DB)
    assert len(both) == 1 and "mcp" in both[0].argv, [(p.argv, "pandas" in p.place, DB in p.place) for p in procs]
    _assert_order(both[0], DB, "pandas")
    assert _row(root / "materials.db", saved["material_id"]) is not None


# --- 10. the GUI pool: run, then save ----------------------------------------------------------------------------

def test_gui_pool_run_then_save(tmp_path, logger, monkeypatch):
    """BK50 met by construction: the pool worker imports pymatgen and never ``mace.database``; the server saves
    with ``mace.database`` and never imports pymatgen or pandas."""
    _needs()
    monkeypatch.syspath_prepend(str(GUI_TESTS))
    import guiharness as H
    import p4util as U
    root, logs = _layers(tmp_path / "root"), tmp_path / "logs"
    seed = _mace(root, _plain_env(tmp_path), "build", "run", "nano.tube", "--tube-n", "4", "--save", "--db",
                 "materials.db", "--no-input")                  # the database the Build tab saves into exists
    assert seed.returncode == 0, seed.stderr[-2000:]
    env = _env(tmp_path, logger, logs)
    extra = {k: env[k] for k in ("HOME", "PYTHONPATH", "MACE_TEST_IMPORT_LOG", "PYTHONPROFILEIMPORTTIME",
                                 "MACE_SITE_CONFIG", "MACE_CONFIG_DIR", "XDG_DATA_HOME")}
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="1", **extra)
    try:
        st, _, r = U.post(base, f"api/builder/run/{KIND}", {"source": {"path": SUBSTRATE},
                                                             "params": {"interface.film": {"path": FILM}}})
        if st == 202:
            tid, t0 = r["task"]["id"], time.time()
            while True:
                st, _, r = U.req(base, f"api/tasks/{tid}/result")
                if st == 200 or time.time() - t0 > 300:
                    break
                time.sleep(0.2)
        assert st == 200 and "session" in r, (st, r)
        st, _, saved = U.post(base, "api/builder/save", {"source": {"session": r["session"]["session"]},
                                                        "db": "materials.db"})
        assert st == 200, saved
    finally:
        proc.terminate()
        out = proc.communicate(timeout=30)[0] or ""
    procs = _procs(logs)
    _clean(procs, out)
    assert not _holding(procs, HEAVY, DB), [p.argv for p in _holding(procs, HEAVY, DB)]
    workers = [p for p in procs if HEAVY in p.place]
    servers = [p for p in procs if DB in p.place]
    assert len(workers) == 1 and "--multiprocessing-fork" in workers[0].argv, [p.argv for p in procs]
    assert not [p for p in workers if "mace.database" in p.place]
    assert len(servers) == 1 and "gui" in servers[0].argv, [p.argv for p in procs]
    assert "pandas" not in servers[0].place and HEAVY not in servers[0].place
    assert _row(root / "materials.db", saved["material_id"]) is not None
