"""PF-5: ase.db is imported when a database first uses its structure store, not when
mace.database.materials is imported.

ase.db (with ase.io, ase.spacegroup and scipy) took about 0.15-0.3 s of every command that
imports the database package, `mace status` and the queue callback among them, although only
backup_database reads the structure store. HAS_ASE keeps its meaning and the warning keeps its
text, stream, count and position for every supported install: both are compared here with the
expression the module used before (`from ase.db import connect; from ase import Atoms`). The one
difference, a broken install where ase imports but ase.db does not, is pinned below.

Every check runs in a fresh subprocess (the real invocation path: `python -c`, `mace_cli` and the
queue manager script), with ase blocked in several ways. Timings print with MACE_PERF_TIMINGS=1,
never asserted.
"""
import importlib.util
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MACE_CLI = REPO_ROOT / "mace_cli"
MANAGER = REPO_ROOT / "mace" / "queue" / "manager.py"
TIMEOUT = 120
WARNING = "Warning: ASE not available. Structure storage will be limited."
# whether this interpreter has ase at all (find_spec of a top-level name imports nothing)
ASE_INSTALLED = importlib.util.find_spec("ase") is not None
PANDAS_PYARROW = (importlib.util.find_spec("pandas") is not None
                  and importlib.util.find_spec("pyarrow") is not None)
needs_ase = pytest.mark.skipif(not ASE_INSTALLED, reason="ase is not installed")

# Recorded on the product before PF-5. mace_cli puts mace/ on sys.path, so `mace status` loads
# the module twice (database.materials, then mace.database.materials through
# materials_contextual) and prints the warning once per copy.
WARNINGS_PER_PATH = {"direct": 1, "status": 2, "callback": 1}
# backup_database in a fresh folder: an empty structure store is falsy (len 0), so only the
# materials backup is written; the len() call itself creates s.db.
BACKUP_SET_WITH_ASE = {"b/", "b/materials_backup_<ts>.db", "m.db", "s.db"}
BACKUP_SET_WITHOUT_ASE = {"b/", "b/materials_backup_<ts>.db", "m.db"}


def _finder(condition):
    return ("import sys\n"
            "class _Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if %s:\n"
            "            raise ImportError('blocked: ' + name, name=name)\n"
            "sys.meta_path.insert(0, _Block())\n" % condition)


BLOCKERS = {
    "none": "",
    "ase": _finder("name == 'ase' or name.startswith('ase.')"),
    "ase_db": _finder("name == 'ase.db' or name.startswith('ase.db.')"),
    "ase_none": "import sys\nsys.modules['ase'] = None\n",
}
SCIPY_BLOCK = _finder("name == 'scipy' or name.startswith('scipy.')")
# the expression the module used before PF-5
TODAY_EXPRESSION = ("try:\n"
                    "    from ase.db import connect\n"
                    "    from ase import Atoms\n"
                    "    print('HAS_ASE', True)\n"
                    "except ImportError:\n"
                    "    print('HAS_ASE', False)\n")
PRELOAD = ("try:\n"
           "    import pyarrow\n"
           "except Exception:\n"
           "    pass\n"
           "import ase.db\n")


def _ase_missing(blocker):
    return blocker != "none" or not ASE_INSTALLED


def make_env(tmp_path, pythonpath=None):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    env.update({
        "HOME": str(home),
        "MACE_SITE_GROUP_CONFIG": "none",
        "MACE_GUI_UPDATE_CHECK": "0",
        "MACE_QUEUE_STATE_DIR": str(tmp_path / "q"),
        "COLORTERM": "truecolor",
    })
    if pythonpath:
        env["PYTHONPATH"] = str(pythonpath)
    return env


def _child(tmp_path, code, *args, prefix=""):
    """`python -c` with the repository on sys.path and `prefix` run first."""
    cwd = tmp_path / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    head = "import sys\nsys.path.insert(0, %r)\n" % str(REPO_ROOT)
    return subprocess.run([sys.executable, "-c", prefix + head + code] + [str(a) for a in args],
                          cwd=str(cwd), env=make_env(tmp_path), capture_output=True, text=True,
                          timeout=TIMEOUT)


def _site_dir(tmp_path, name, text):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "sitecustomize.py").write_text(text)
    return d


def _make_materials_db(tmp_path, folder):
    run = _child(tmp_path, "from mace.database.materials import MaterialDatabase\n"
                           "MaterialDatabase(sys.argv[1], ase_db_path=sys.argv[2])\n",
                 folder / "materials.db", tmp_path / "unused_structures.db")
    assert run.returncode == 0, run.stderr


def _run_command(kind, root, site=None, importtime=False):
    """`mace status` (in an empty folder or one with a materials.db) or the queue callback,
    from a fresh state under `root` (home, queue state and run folder are new)."""
    if root.exists():
        shutil.rmtree(root)
    cwd = root / "cwd"
    cwd.mkdir(parents=True)
    if kind == "status_db":
        _make_materials_db(root, cwd)               # (by the MACE of the same user)
    flags = ["-X", "importtime"] if importtime else []
    if kind == "callback":
        # the job scripts export PYTHONPATH=$MACE_SUBMIT_HOME before running manager.py
        path = os.pathsep.join(str(p) for p in (site, REPO_ROOT) if p)
        args = [sys.executable] + flags + [str(MANAGER), "--callback-mode", "completion"]
    else:
        path = str(site) if site else None
        args = [sys.executable] + flags + [str(MACE_CLI), "status"]
    env = make_env(root, pythonpath=path)
    if kind == "callback":
        # RECORDED's callback text is a machine's with no scheduler at all (it predates MACE's local queue): no
        # SLURM tools and no local queue, whose folder this case puts below a file, where none can be made (common
        # §5.3 b: else `auto` takes the local queue wherever its folder can be made)
        (root / "no-queue-here").write_text("")
        env["MACE_LOCAL_QUEUE_DIR"] = str(root / "no-queue-here" / "queue")
    proc = subprocess.run(args, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=TIMEOUT)
    return proc, cwd


def _importtime_names(stderr):
    names = []
    for line in stderr.splitlines():
        if line.startswith("import time:"):
            parts = line.split("|")
            if len(parts) == 3:
                names.append(parts[2].strip())
    return names


def _lines(text):
    return text.splitlines()


def _tagged(stdout):
    """The lines a child printed with a leading "@ " (MaterialDatabase prints its own)."""
    return [line[2:] for line in stdout.splitlines() if line.startswith("@ ")]


# ---------------------------------------------------------------- HAS_ASE and the warning

@pytest.mark.parametrize("blocker", sorted(BLOCKERS))
def test_has_ase_equals_the_expression_before(tmp_path, blocker):
    new = _child(tmp_path, "import mace.database.materials as m\nprint('HAS_ASE', m.HAS_ASE)\n",
                 prefix=BLOCKERS[blocker])
    old = _child(tmp_path, TODAY_EXPRESSION, prefix=BLOCKERS[blocker])
    assert new.returncode == 0 and old.returncode == 0, new.stderr + old.stderr
    assert new.stdout.split()[-2:] == old.stdout.split(), (new.stdout, old.stdout)
    want = "False" if _ase_missing(blocker) else "True"
    assert old.stdout.split() == ["HAS_ASE", want]


@pytest.mark.parametrize("blocker", sorted(BLOCKERS))
def test_warning_position_direct_import(tmp_path, blocker):
    run = _child(tmp_path, "print('a', file=sys.stderr)\nimport mace.database.materials\n"
                           "print('b', file=sys.stderr)\n", prefix=BLOCKERS[blocker])
    assert run.returncode == 0, run.stderr
    middle = [WARNING] * WARNINGS_PER_PATH["direct"] if _ase_missing(blocker) else []
    assert _lines(run.stderr) == ["a"] + middle + ["b"]


@pytest.mark.parametrize("kind", ["status", "callback"])
@pytest.mark.parametrize("blocker", sorted(BLOCKERS))
def test_warning_position_commands(tmp_path, kind, blocker):
    site = _site_dir(tmp_path, "site", BLOCKERS[blocker]) if blocker != "none" else None
    proc, _ = _run_command(kind, tmp_path / "run", site=site)
    assert proc.returncode == 0, proc.stderr[-2000:]
    n = WARNINGS_PER_PATH[kind] if _ase_missing(blocker) else 0
    lines = _lines(proc.stderr)
    assert lines[:n] == [WARNING] * n, proc.stderr
    assert WARNING not in lines[n:], proc.stderr


# ---------------------------------------------------------------- lazy

@needs_ase
def test_lazy_direct(tmp_path):
    code = ("import mace.database\n"
            "from mace.database.materials import MaterialDatabase\n"
            "db = MaterialDatabase(sys.argv[1], ase_db_path=sys.argv[2])\n"
            "print('@', sorted(n for n in ('ase.db', 'ase.io', 'scipy') if n in sys.modules))\n"
            "db.ase_db\n"
            "print('@', 'ase.db' in sys.modules)\n")
    run = _child(tmp_path, code, tmp_path / "m.db", tmp_path / "s.db")
    assert run.returncode == 0, run.stderr
    assert _tagged(run.stdout) == ["[]", "True"]


@needs_ase
@pytest.mark.parametrize("kind", ["status", "status_db", "callback"])
def test_lazy_commands(tmp_path, kind):
    proc, _ = _run_command(kind, tmp_path / "run", importtime=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    names = _importtime_names(proc.stderr)
    assert "mace.database.materials" in names or "database.materials" in names
    loaded = [n for n in names if n == "ase.db" or n.startswith("ase.db.")]
    assert not loaded, loaded


# ---------------------------------------------------------------- the object

_DESCRIBE = ("import json, os\n"
             "def desc(o):\n"
             "    if o is None:\n"
             "        return None\n"
             "    lock = o.lock\n"
             "    return [type(o).__module__ + '.' + type(o).__qualname__, o.filename,\n"
             "            o.create_indices, o.serial, None if lock is None else lock.name]\n")


@needs_ase
def test_the_object(tmp_path):
    code = _DESCRIBE + (
        "import ase.db\n"
        "from mace.database.materials import MaterialDatabase\n"
        "d = sys.argv[1]\n"
        "s = os.path.join(d, 's.db')\n"
        "out = {}\n"
        "db = MaterialDatabase(os.path.join(d, 'm.db'), ase_db_path=s)\n"
        "out['file_after_construction'] = os.path.exists(s)\n"
        "out['got'] = desc(db.ase_db)\n"
        "out['file_after_read'] = os.path.exists(s)\n"
        "out['want'] = desc(ase.db.connect(s))\n"
        "db2 = MaterialDatabase(os.path.join(d, 'm2.db'), ase_db_path=s, auto_initialize=False)\n"
        "out['not_initialized'] = db2.ase_db is None\n"
        "db2._ensure_initialized()\n"
        "out['ensured'] = desc(db2.ase_db)\n"
        "def err(f):\n"
        "    try:\n"
        "        f()\n"
        "    except ValueError as e:\n"
        "        return str(e)\n"
        "    return None\n"
        "bare = os.path.join(d, 's')\n"
        "out['want_err'] = err(lambda: ase.db.connect(bare))\n"
        "out['got_err'] = err(lambda: MaterialDatabase(os.path.join(d, 'm3.db'), ase_db_path=bare))\n"
        "out['json_before'] = 'ase.db.jsondb' in sys.modules\n"
        "dbj = MaterialDatabase(os.path.join(d, 'm4.db'), ase_db_path=os.path.join(d, 's.json'))\n"
        "out['json_at_construction'] = 'ase.db.jsondb' in sys.modules\n"
        "out['json'] = desc(dbj.ase_db)\n"
        "out['file_at_end'] = os.path.exists(s)\n"
        "print(json.dumps(out))\n")
    d = tmp_path / "d"
    d.mkdir()
    run = _child(tmp_path, code, d)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout.splitlines()[-1])
    assert out["got"] == out["want"] and out["want"][0] == "ase.db.sqlite.SQLite3Database"
    assert out["ensured"] == out["want"] and out["not_initialized"]
    assert not out["file_after_construction"] and not out["file_after_read"] and not out["file_at_end"]
    assert out["want_err"] and out["got_err"] == out["want_err"]
    assert not out["json_before"] and out["json_at_construction"]
    assert out["json"][0] == "ase.db.jsondb.JSONDatabase"
    assert out["json"][1] == str(d / "s.json")


@pytest.mark.parametrize("blocker", ["ase", "ase_db", "ase_none"])
def test_the_object_without_ase(tmp_path, blocker):
    code = ("from mace.database.materials import MaterialDatabase\n"
            "db = MaterialDatabase(sys.argv[1], ase_db_path=sys.argv[2])\n"
            "print('@', db.ase_db is None)\n")
    run = _child(tmp_path, code, tmp_path / "m.db", tmp_path / "s.db", prefix=BLOCKERS[blocker])
    assert run.returncode == 0, run.stderr
    assert _tagged(run.stdout) == ["True"]


@pytest.mark.parametrize("blocker", ["none", "ase"])
def test_backup_database_files(tmp_path, blocker):
    f = tmp_path / "f"
    f.mkdir()
    code = ("from mace.database.materials import MaterialDatabase\n"
            "d = sys.argv[1]\n"
            "MaterialDatabase(d + '/m.db', ase_db_path=d + '/s.db').backup_database(d + '/b')\n")
    run = _child(tmp_path, code, f, prefix=BLOCKERS[blocker])
    assert run.returncode == 0, run.stderr
    found = set()
    for p in f.rglob("*"):
        rel = p.relative_to(f).as_posix()
        if re.search(r"-(wal|shm|journal)$", rel):
            continue
        rel = re.sub(r"_\d{8}_\d{6}(_\d+)?\.db$", "_<ts>.db", rel)
        found.add(rel + "/" if p.is_dir() else rel)
    assert found == (BACKUP_SET_WITHOUT_ASE if _ase_missing(blocker) else BACKUP_SET_WITH_ASE)


@needs_ase
def test_thread_safety(tmp_path):
    code = ("import threading, time\n"
            "import ase.db\n"
            "from mace.database.materials import MaterialDatabase\n"
            "real = ase.db.connect\n"
            "calls = []\n"
            "def slow(*a, **k):\n"
            "    calls.append(1)\n"
            "    time.sleep(0.05)\n"
            "    return real(*a, **k)\n"
            "ase.db.connect = slow\n"
            "db = MaterialDatabase(sys.argv[1], ase_db_path=sys.argv[2])\n"
            "barrier = threading.Barrier(8)\n"
            "got = []\n"
            "def read():\n"
            "    barrier.wait()\n"
            "    got.append(db.ase_db)\n"
            "threads = [threading.Thread(target=read) for _ in range(8)]\n"
            "for t in threads:\n"
            "    t.start()\n"
            "for t in threads:\n"
            "    t.join()\n"
            "print('@', len(got), len(calls), got[0] is not None, all(o is got[0] for o in got))\n")
    run = _child(tmp_path, code, tmp_path / "m.db", tmp_path / "s.db")
    assert run.returncode == 0, run.stderr
    assert _tagged(run.stdout) == ["8 1 True True"]


@pytest.mark.parametrize("blocker", ["none", "ase"])
def test_module_getattr(tmp_path, blocker):
    if blocker == "none" and not ASE_INSTALLED:
        pytest.skip("ase is not installed")
    code = ("import mace.database.materials as m\n"
            "def attr(name):\n"
            "    try:\n"
            "        return getattr(m, name)\n"
            "    except AttributeError:\n"
            "        return 'AttributeError'\n"
            "connect, atoms, other = attr('ase_connect'), attr('Atoms'), attr('no_such_name')\n"
            "if m.HAS_ASE:\n"
            "    import ase, ase.db\n"
            "    print(connect is ase.db.connect, atoms is ase.Atoms, other)\n"
            "else:\n"
            "    print(connect, atoms, other)\n")
    run = _child(tmp_path, code, prefix=BLOCKERS[blocker])
    assert run.returncode == 0, run.stderr
    if blocker == "none":
        assert run.stdout.split() == ["True", "True", "AttributeError"]
    else:
        assert run.stdout.split() == ["AttributeError"] * 3


# ---------------------------------------------------------------- the one difference

@needs_ase
def test_broken_install_warns_at_first_use(tmp_path):
    """ase imports but ase.db does not (scipy missing). Before PF-5, HAS_ASE was False and the
    warning printed at import; now both happen when a database first uses its structure store.
    Not a supported install (requirements.txt installs scipy with ase)."""
    old = _child(tmp_path, TODAY_EXPRESSION, prefix=SCIPY_BLOCK)
    assert old.returncode == 0 and old.stdout.split() == ["HAS_ASE", "False"], old.stderr
    code = ("import mace.database.materials as m\n"
            "print('@ import', m.HAS_ASE)\n"
            "print('mark1', file=sys.stderr, flush=True)\n"
            "db = m.MaterialDatabase(sys.argv[1], ase_db_path=sys.argv[2])\n"
            "print('mark2', file=sys.stderr, flush=True)\n"
            "r = db.ase_db\n"
            "print('@ read', r is None, m.HAS_ASE)\n"
            "print('mark3', file=sys.stderr, flush=True)\n"
            "db2 = m.MaterialDatabase(sys.argv[3], ase_db_path=sys.argv[2])\n"
            "print('@ second', db2.ase_db is None)\n"
            "print('mark4', file=sys.stderr, flush=True)\n")
    run = _child(tmp_path, code, tmp_path / "m.db", tmp_path / "s.db", tmp_path / "m2.db",
                 prefix=SCIPY_BLOCK)
    assert run.returncode == 0, run.stderr
    assert _tagged(run.stdout) == ["import True", "read True False", "second True"]
    assert _lines(run.stderr) == ["mark1", "mark2", WARNING, "mark3", "mark4"]


# ---------------------------------------------------------------- the pyarrow order

_ORDERS = {
    "ase_db_then_pandas": ("import mace.database\n"
                           "from mace.database.materials import MaterialDatabase\n"
                           "MaterialDatabase(sys.argv[1], ase_db_path=sys.argv[2]).ase_db\n"
                           "import pandas\n"),
    "pandas_then_ase_db": ("import mace.database\n"
                           "import pandas\n"
                           "from mace.database.materials import MaterialDatabase\n"
                           "MaterialDatabase(sys.argv[1], ase_db_path=sys.argv[2]).ase_db\n"),
    # the way mace_cli imports it: the mace package first (it binds the stdlib queue, which
    # mace/queue would shadow), then mace/ on sys.path and database.materials_contextual
    "mace_cli_path": ("import mace\n"
                      "sys.path.insert(0, %r)\n"
                      "from database.materials_contextual import ContextualMaterialDatabase\n"
                      "ContextualMaterialDatabase(sys.argv[1], ase_db_path=sys.argv[2],\n"
                      "                           auto_detect_context=False).ase_db\n"
                      "import pandas\n" % str(REPO_ROOT / "mace")),
}


@pytest.mark.skipif(not PANDAS_PYARROW, reason="needs pandas and pyarrow")
@pytest.mark.parametrize("order", sorted(_ORDERS))
def test_pyarrow_order(tmp_path, order):
    code = _ORDERS[order] + "print('rows', len(pandas.DataFrame([{'a': 1}])))\n"
    run = _child(tmp_path, code, tmp_path / "m.db", tmp_path / "s.db")
    assert "ArrowKeyError" not in run.stderr, run.stderr
    assert run.returncode == 0, run.stderr
    assert _lines(run.stdout)[-1] == "rows 1"


# ---------------------------------------------------------------- same output with ase.db loaded

_TS = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")
# Recorded on the product before PF-5 (normalized; stderr was empty and rc 0 in each case). For
# `mace status` the text from its section heading on (the banner above it is compared between
# the two runs only); the callback's whole stdout, as printed without SLURM (squeue absent).
RECORDED = {
    "status": ("-- MACE Status " + "-" * 65 + "\n"
               "[i] No MACE database in <cwd> (nothing tracked here yet).\n"
               "[i] Workflow plans here: mace workflow --list\n"),
    "status_db": ("-- MACE Status " + "-" * 65 + "\n"
                  "[i] \n"
                  "Materials: 0\n"
                  "[i] Calculations: 0\n"),
    "callback": ("Error recovery enabled with max 3 attempts per job\n"
                 "Queue locking enabled - lock directory: <cwd>/.queue_locks\n"
                 "\n"
                 "=== Queue Manager Callback (completion) - <ts> ===\n"
                 "  SLURM not available - skipping queue status check\n"
                 "  Manual submission (no workflow plan) - status recorded, no follow-up jobs submitted.\n"
                 "MACE keeps at most 900 of your jobs queued (your SLURM limit could not be read; set [queue] "
                 "limit or budget in site.toml).\n"
                 "Database Stats: 0 materials, 0 calculations\n"
                 "=== Callback Complete ===\n"
                 "\n"),
}


def _normalized(text, cwd):
    for p in {str(cwd), os.path.realpath(str(cwd))}:
        text = text.replace(p, "<cwd>")
    return _TS.sub("<ts>", text)


@needs_ase
@pytest.mark.parametrize("kind", ["status", "status_db", "callback"])
def test_same_output_with_ase_db_preloaded(tmp_path, kind):
    results = []
    for name, text in (("plain", "pass\n"), ("preload", PRELOAD)):
        site = _site_dir(tmp_path, "site_" + name, text)
        proc, cwd = _run_command(kind, tmp_path / "run", site=site)
        results.append((proc.returncode, _normalized(proc.stdout, cwd), _normalized(proc.stderr, cwd)))
    assert results[0] == results[1]
    rc, stdout, stderr = results[0]
    assert rc == 0 and stderr == ""
    if kind != "callback":
        stdout = stdout[stdout.index("-- MACE Status "):]
    if kind != "callback" or shutil.which("squeue") is None:
        assert stdout == RECORDED[kind]


# ---------------------------------------------------------------- timings (printed only)

def _first_byte_and_total(args, cwd, env):
    t0 = time.perf_counter()
    proc = subprocess.Popen(args, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    proc.stdout.read(1)
    first = time.perf_counter() - t0
    proc.stdout.read()
    proc.wait(timeout=TIMEOUT)
    return first, time.perf_counter() - t0


@pytest.mark.skipif(os.environ.get("MACE_PERF_TIMINGS") != "1",
                    reason="timings only print with MACE_PERF_TIMINGS=1")
def test_print_timings(tmp_path, capsys):
    rows = []
    for kind in ("status", "status_db", "callback"):
        firsts, totals = [], []
        for i in range(5):
            root = tmp_path / ("%s_%d" % (kind, i))
            cwd = root / "cwd"
            cwd.mkdir(parents=True)
            if kind == "status_db":
                _make_materials_db(root, cwd)               # (by the MACE of the same user)
            if kind == "callback":
                args = [sys.executable, str(MANAGER), "--callback-mode", "completion"]
                env = make_env(root, pythonpath=REPO_ROOT)
            else:
                args = [sys.executable, str(MACE_CLI), "status"]
                env = make_env(root)
            first, total = _first_byte_and_total(args, cwd, env)
            firsts.append(first)
            totals.append(total)
        rows.append("%-10s total %6.0f ms  first byte %6.0f ms  (median of 5)"
                    % (kind, 1000 * statistics.median(totals), 1000 * statistics.median(firsts)))
    with capsys.disabled():
        print("\n[PF-5 timings]\n" + "\n".join(rows))
