"""Shared pytest fixtures and helpers for the MACE regression suite.

These tests verify the parsers/handlers against the REAL CRYSTAL outputs under
``test/`` (per project policy: no synthetic CRYSTAL output). That corpus is
~12 GB and gitignored, so it is present on developer machines but not in CI —
the data-dependent tests therefore ``skip`` cleanly when it is absent, while the
self-contained logic tests (recovery input editing, etc.) always run.
"""
import os
import queue  # noqa: F401 - the standard library's, cached before a test module puts mace/ on sys.path
import sys
from pathlib import Path

import pytest

# Some tests import code that lives in the read-only test/ corpus (e.g.
# test/AddedPlottingFunctionalty/subtract_cubes.py); importing it wrote a
# __pycache__/*.pyc into the corpus. No bytecode is written by the suite or
# by the subprocesses it starts.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

# CI terminals advertise no color depth (COLORTERM unset), so rich would
# auto-detect an 8-color system and downgrade palette hex colors — and since
# rich caches a Style's first-rendered ANSI codes globally, one downgraded
# render poisons later truecolor assertions. Pin the depth developers'
# terminals have so the UI tests' ANSI expectations are deterministic.
# (NO_COLOR-behavior tests are unaffected: NO_COLOR still overrides.)
os.environ.setdefault("COLORTERM", "truecolor")

# MACE GUI's background update check (update_gui.py) runs `mace update
# --check`, which fetches from the checkout's origin: never from a test's
# server (the update tests turn it on with their own checkout).
os.environ.setdefault("MACE_GUI_UPDATE_CHECK", "0")

# No group site settings (/etc/mace/site.toml, $XDG_CONFIG_DIRS/mace) of the
# machine the suite runs on reach a test or the subprocesses it starts; a
# test that wants a group file names it (mace/submission/site.py).
os.environ["MACE_SITE_GROUP_CONFIG"] = "none"
# No local job queue (scheduler backend none, P5-I): its folder is below os.devnull, which no one can write (root
# neither), so `auto` keeps the SLURM path on this machine as before; a test that wants the local queue opts in with
# its own MACE_LOCAL_QUEUE_DIR (MACE_TEST_LOCAL_QUEUE=1: the census of tests that would flip without this default).
if os.environ.get("MACE_TEST_LOCAL_QUEUE") != "1":
    os.environ["MACE_LOCAL_QUEUE_DIR"] = os.path.join(os.devnull, "mace-local-queue")
# No development fake codes from the shell: tests register them through tests/fake_code.py.
os.environ.pop("MACE_DEV_FAKE_CODES", None)

# A suite started in the background (`pytest &` from a script) inherits SIGINT
# ignored, and every subprocess it starts would too: Python then installs no
# KeyboardInterrupt handler, so the tests that stop a server or `mace gui
# connect` with Ctrl+C (SIGINT) would wait for a stop that never comes.
# Exec resets handled signals to their default but keeps ignored ones, so
# restoring the handler here gives every child the usual Ctrl+C.
import signal  # noqa: E402

if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
    signal.signal(signal.SIGINT, signal.default_int_handler)

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_DATA = REPO_ROOT / "test"

# Make the in-repo `mace` package importable without installation.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Crystal_d12/ and Crystal_d3/ hold the stand-ins of the moved modules until after MACE 1.2.0;
# tests of the old paths import through them (`import d12_constants`, `from d3_kpoints import ...`),
# so both folders stay on sys.path here. MACE's own code imports mace.codes.crystal.d12/.d3.
_CRYSTAL_D12 = REPO_ROOT / "Crystal_d12"
if _CRYSTAL_D12.is_dir() and str(_CRYSTAL_D12) not in sys.path:
    sys.path.insert(0, str(_CRYSTAL_D12))

_CRYSTAL_D3 = REPO_ROOT / "Crystal_d3"
if _CRYSTAL_D3.is_dir() and str(_CRYSTAL_D3) not in sys.path:
    sys.path.insert(0, str(_CRYSTAL_D3))


# A test marked guismoke runs in CI without the corpus: it must use repo data
# (examples/gui, tests/data, tests/fixtures) only. This flag is set while one runs.
_SMOKE = {"on": False}


@pytest.fixture(autouse=True)
def _guismoke_uses_repo_data_only(request):
    _SMOKE["on"] = request.node.get_closest_marker("guismoke") is not None
    yield
    _SMOKE["on"] = False


def _mace_variables():
    return {k: v for k, v in os.environ.items() if k.startswith("MACE_")}


# pytest orders a conftest's autouse fixtures of one scope by name: "_env_" comes before every other one here, so
# this one starts first and ends last, after each monkeypatch is undone
@pytest.fixture(autouse=True)
def _env_mace_variables_restored(request):
    """A test leaves the MACE_* variables of the process as it found them (F456-109: a test whose product code set
    MACE_DOS_TEMPERATURE_K left 1000.125 K to every later test and GUI server of its worker); the failure names the
    test, each variable and its value before and after. Module- and session-scoped fixtures set and restore theirs
    outside it. Enforced for the tests without the gui or guismoke marker (the suite the 2026-11-20 collector run
    covered); a browser test is not checked until a collector run over tests/gui gives its list."""
    if request.node.get_closest_marker("gui") or request.node.get_closest_marker("guismoke"):
        yield
        return
    before = _mace_variables()
    yield
    after = _mace_variables()
    moved = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    if moved:
        pytest.fail(f"{request.node.nodeid} left these MACE_* variables changed: "
                    + ", ".join(f"{k} ({before.get(k)!r} -> {after.get(k)!r})" for k in moved), pytrace=False)


def corpus_guard(pattern: str) -> None:
    """A guismoke test reading the test/ corpus is a test bug: fail it."""
    if _SMOKE["on"]:
        pytest.fail(f"a guismoke test must not read the test/ corpus ({pattern}); use examples/gui", pytrace=False)


def phonopy_set(cwd, out="parent.out", dim="2 2 2", output_dir=None, **flags):
    """``mace opt2d12 --out-file OUT --calc-type PHONOPY --non-interactive --dim ...`` in this
    process, in ``cwd`` (flags: amplitude, pm, cry_sym, keep_shrink, force). Returns
    (written, the set's folder or None); its report is on stdout, a refusal on stderr."""
    from mace.codes.crystal.d12 import CRYSTALOptToD12 as O
    from mace.codes.crystal.d12 import d12_calc_phonopy as PH
    import io
    old_cwd, old_requested, old_stdin = os.getcwd(), PH.REQUESTED, sys.stdin
    os.chdir(cwd)
    sys.stdin = io.StringIO("")          # no answers: the parent's settings, as from a shell
    try:
        PH.REQUESTED = {"dim": dim, **{k: v for k, v in flags.items() if v not in (None, False)}}
        d12 = os.path.splitext(out)[0] + ".d12"
        ok, _ = O.process_files(out, d12 if os.path.exists(d12) else None, non_interactive=True,
                                calc_type="PHONOPY", unattended=True, output_dir=output_dir)
        return ok, (Path(cwd) / O.LAST_RESULT["deck"]) if ok else None
    finally:
        PH.REQUESTED = old_requested
        sys.stdin = old_stdin
        os.chdir(old_cwd)


def find_data(pattern: str, must_contain: str = None) -> Path:
    """First ``test/`` file matching glob ``pattern`` (optionally whose text
    contains ``must_contain``), else ``pytest.skip``.

    Skips — rather than fails — when the gitignored ``test/`` corpus is missing,
    so the suite is safe to run in a data-less CI.
    """
    corpus_guard(pattern)
    if not TEST_DATA.is_dir():
        pytest.skip("test/ data corpus not present (gitignored, ~12GB)")
    matches = sorted(TEST_DATA.glob(pattern))
    for m in matches:
        if must_contain is None:
            return m
        try:
            if must_contain in m.read_text(errors="ignore"):
                return m
        except OSError:
            continue
    extra = f" containing {must_contain!r}" if must_contain else ""
    pytest.skip(f"no test/ file matching {pattern!r}{extra}")


@pytest.fixture(scope="session")
def extractor(tmp_path_factory):
    """A CrystalPropertyExtractor backed by a throwaway DB in tmp (so no
    materials.db is created in the repo)."""
    from mace.utils.property_extractor import CrystalPropertyExtractor
    db = tmp_path_factory.mktemp("db") / "throwaway.db"
    return CrystalPropertyExtractor(db_path=str(db))


def energy_props(extractor, path: Path) -> dict:
    """Combined energy + frequency properties for a CRYSTAL .out file."""
    content = Path(path).read_text(errors="ignore")
    return {
        **extractor._extract_energy_properties(content),
        **extractor._extract_frequency_properties(content),
    }


@pytest.fixture(scope="session")
def seekpath_path():
    """seekpath.get_path for a structure of a given space group and cell.

    Three general-position orbits of the group's first Hall setting (spglib
    database) in a cell built from (a, b, c, alpha, beta, gamma), so the
    structure has exactly that group. Skips without numpy/spglib/seekpath.
    """
    np = pytest.importorskip("numpy")
    spglib = pytest.importorskip("spglib")
    seekpath = pytest.importorskip("seekpath")
    first_hall = {}
    for hall in range(1, 531):
        first_hall.setdefault(spglib.get_spacegroup_type(hall).number, hall)

    def get_path(sg, cell_params):
        a, b, c, al, be, ga = cell_params
        al, be, ga = np.radians([al, be, ga])
        cx = c * np.cos(be)
        cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        lattice = np.array([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0],
                            [cx, cy, np.sqrt(c * c - cx * cx - cy * cy)]])
        sym = spglib.get_symmetry_from_database(first_hall[sg])
        pos, types = [], []
        for kind, x in enumerate(([0.1234, 0.2345, 0.3456], [0.4321, 0.0765, 0.2011],
                                  [0.3012, 0.4187, 0.0623])):
            orbit = []
            for rot, tr in zip(sym["rotations"], sym["translations"]):
                p = (rot @ np.array(x) + tr) % 1.0
                if not any(np.allclose((p - q + 0.5) % 1 - 0.5, 0, atol=1e-6) for q in orbit):
                    orbit.append(p)
            pos += orbit
            types += [kind + 1] * len(orbit)
        result = seekpath.get_path((lattice, pos, types), symprec=1e-4)
        assert result["spacegroup_number"] == sg, (sg, result["spacegroup_number"])
        return result

    return get_path


@pytest.fixture(autouse=True)
def _queue_state_in_tmp(tmp_path_factory, monkeypatch):
    """The queue budget's lock, ledger and registry of active workflows
    (mace/queue/budget.py) live in a temp dir of each test, never in ~ and
    never shared between tests (subprocesses inherit it)."""
    monkeypatch.setenv("MACE_QUEUE_STATE_DIR", str(tmp_path_factory.mktemp("queue_state")))


@pytest.fixture(autouse=True)
def _queue_databases_are_the_users_own(request, monkeypatch):
    """The databases tests build by hand count as made by the user's own MACE (mace/queue/trust.py), in this process:
    a MACE the test starts asks the real list (queue_budget_helpers.own). The tests of the list ask it here too."""
    if not request.path.name.startswith("test_queue_trust"):
        from mace.queue import trust
        monkeypatch.setattr(trust, "trusted", lambda *a, **kw: True)
        monkeypatch.setattr(trust, "own_workflow_folder", lambda *a, **kw: True)


@pytest.fixture(autouse=True)
def _history_store_in_tmp(tmp_path_factory, monkeypatch):
    """The GUI's File History (mace/gui/history.py) writes under
    XDG_STATE_HOME: in-process tests keep it in a temp dir, never in ~."""
    monkeypatch.setenv("MACE_GUI_HISTORY_DIR", str(tmp_path_factory.getbasetemp() / "gui_history"))


@pytest.fixture(autouse=True, scope="module")
def _history_root_per_module():
    """File History's served folder (mace.gui.history.configure) is one value per process: an in-process GuiState
    sets it to its test's folder, and the MCP context sets it only when it is unset (one served folder per real
    process). A test module gets back the value it started with, so the next module on the same worker (CI's
    --dist loadfile) never inherits another test's folder; module-scoped GUI states keep theirs for their module.
    Nothing is imported here."""
    mod = sys.modules.get("mace.gui.history")
    before = mod.root() if mod is not None else None
    yield
    mod = sys.modules.get("mace.gui.history")
    if mod is not None:
        mod.configure(before)


_QE_PSEUDO_ROOT = []      # the one tmp_path_factory.mktemp folder of this process


def _entries(root):
    """Every entry below root with its mtime, the root itself as "." (its mtime moves when an entry is made or removed
    in it, also one made and removed again); {} when root does not exist."""
    found = {}
    try:
        found["."] = os.lstat(root).st_mtime_ns
    except OSError:                    # no folder: nothing to list
        return found
    for folder, dirs, names in os.walk(root):
        for name in dirs + names:
            path = os.path.join(folder, name)
            try:
                found[os.path.relpath(path, root)] = os.lstat(path).st_mtime_ns
            except OSError:            # removed while it was listed
                pass
    return found


@pytest.fixture(autouse=True, scope="session")
def _qe_pseudo_root_for_the_session(tmp_path_factory):
    """QE's pseudopotential root (mace/codes/qe/pseudo.py: the bundled
    families unpack there on first use) is one folder per test process
    (made once with tmp_path_factory.mktemp), never
    ~/.local/share/mace/pseudo (subprocesses inherit it). It is set for the
    whole session, before any module- or session-scoped fixture is built; a
    test's own monkeypatch of it is undone to this value. The real data
    folder is listed when the session starts and when it ends: anything new,
    changed or removed there fails the run with its names (a test that moves
    HOME on purpose writes elsewhere); what was there and stays is not
    reported. A file rewritten with its mtime put back is not seen (that
    needs content hashes)."""
    user = Path.home() / ".local" / "share" / "mace" / "pseudo"
    before = _entries(user)
    if not _QE_PSEUDO_ROOT:
        _QE_PSEUDO_ROOT.append(tmp_path_factory.mktemp("qe_pseudo_root"))
    old = os.environ.get("MACE_QE_PSEUDO_ROOT")
    os.environ["MACE_QE_PSEUDO_ROOT"] = str(_QE_PSEUDO_ROOT[0])
    yield _QE_PSEUDO_ROOT[0]
    if old is None:
        os.environ.pop("MACE_QE_PSEUDO_ROOT", None)
    else:
        os.environ["MACE_QE_PSEUDO_ROOT"] = old
    after = _entries(user)
    made = sorted(k for k in after if k not in before)
    changed = sorted(k for k in after if k in before and before[k] != after[k])
    gone = sorted(k for k in before if k not in after)
    if made or changed or gone:
        why = {"new": "", "changed": " (an entry was made or removed in it)", "removed": ""}
        said = [f"{word}: {', '.join(f'the folder itself{why[word]}' if k == '.' else k for k in keys)}"
                for word, keys in (("new", made), ("changed", changed), ("removed", gone)) if keys]
        pytest.fail(f"tests wrote into ~/.local/share/mace/pseudo ({user}), by this session or by another process "
                    f"of this account: {'; '.join(said)}", pytrace=False)


# The browser profile of the user's GUI app window (mace/gui/appwindow.py): Chromium writes it while that window is
# open, whoever runs the tests
_USER_CACHE_SKIP = os.path.join("gui", "app-profile")


def _user_cache_entries(root):
    return {k for k in _entries(root) if k != "." and k != _USER_CACHE_SKIP and not k.startswith(_USER_CACHE_SKIP + os.sep)}


@pytest.fixture(autouse=True, scope="session")
def _user_cache_untouched(tmp_path_factory):
    """No test writes the user's real cache folder ($XDG_CACHE_HOME/mace, else ~/.cache/mace, as the session found
    it; F456-166: a cluster estimate's history index, GUI servers' session files and the cluster quota and own-jobs
    caches were written there). For the whole session XDG_CACHE_HOME is a folder of its own (one per test process,
    made once; subprocesses inherit it; a test's own monkeypatch of it is undone to this value), set before any
    module- or session-scoped fixture starts a server. The real folder is listed when the session starts and when it
    ends: an entry that is new or gone fails the run with its names (a test that points HOME or XDG_CACHE_HOME back
    at it on purpose writes elsewhere). An entry rewritten in place is not reported (the user's own MACE touches its
    lock files), nor is the GUI app window's browser profile."""
    user = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mace"
    before = _user_cache_entries(user)
    old = os.environ.get("XDG_CACHE_HOME")
    os.environ["XDG_CACHE_HOME"] = str(tmp_path_factory.mktemp("xdg_cache_session"))
    yield
    if old is None:
        os.environ.pop("XDG_CACHE_HOME", None)
    else:
        os.environ["XDG_CACHE_HOME"] = old
    after = _user_cache_entries(user)
    made, gone = sorted(after - before), sorted(before - after)
    if made or gone:
        said = [f"{word}: {', '.join(keys)}" for word, keys in (("new", made), ("removed", gone)) if keys]
        pytest.fail(f"tests wrote into the user's cache folder {user}, by this session or by another process of this "
                    f"account: {'; '.join(said)}", pytrace=False)


@pytest.fixture(autouse=True, scope="session")
def _no_session_bus_autolaunch():
    """Where no session bus is (wsbox, a CI runner), nothing a test starts autolaunches one: a browser, kaleido's
    Chromium or a GUI server would start `dbus-daemon --fork` and the gvfsd, portals and keyring it activates, which
    outlive the run and hold the account's threads (F456-109). A user's own session bus is kept."""
    if os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        yield
        return
    os.environ["DBUS_SESSION_BUS_ADDRESS"] = "disabled:"
    yield
    os.environ.pop("DBUS_SESSION_BUS_ADDRESS", None)


@pytest.fixture(autouse=True)
def _qe_pseudo_root_in_tmp(_qe_pseudo_root_for_the_session):
    """The unpacked folders of the session's QE root are read-only: after
    each test they are made writable again, so a plain rm -rf of the
    basetemp removes them (CI clean-up, the HPCC file quota)."""
    root = _qe_pseudo_root_for_the_session
    yield
    for folder, _, names in os.walk(root):
        os.chmod(folder, 0o755)
        for name in names:
            os.chmod(os.path.join(folder, name), 0o644)


# The site settings and the site record (mace/submission/site.py, mace/codes/versions.py: site_detected.json beside
# site.toml) of the real home never reach a test, and SLURM account detection is off unless a test asks for it
# (PX-ACCT, CRT B5): on an HPCC node the real sacctmgr answers with the account owner's associations.
_REAL_HOME = Path(os.path.expanduser("~"))
_REAL_RECORDS = [Path(os.environ["XDG_CONFIG_HOME"]) / "mace" / "site_detected.json"] \
    if os.environ.get("XDG_CONFIG_HOME") else []
_REAL_RECORDS.append(_REAL_HOME / ".config" / "mace" / "site_detected.json")


def _record_state(path):
    """The record's bytes, None when it is absent."""
    try:
        return path.read_bytes()
    except OSError:                    # absent or unreadable: compared as absent
        return None


@pytest.fixture(autouse=True, scope="session")
def _real_site_record_unchanged():
    """The real ~/.config/mace/site_detected.json (and $XDG_CONFIG_HOME's at the start) is the same when the
    session ends: absent stays absent, else the same bytes."""
    before = {p: _record_state(p) for p in _REAL_RECORDS}
    yield
    moved = [str(p) for p, b in before.items() if _record_state(p) != b]
    if moved:
        pytest.fail(f"tests wrote the real site record: {', '.join(moved)}", pytrace=False)


def _examples_state():
    """{path: bytes or None} of every file under examples/ that git reports changed, gone, untracked or ignored;
    None when git or a checkout is not there (a source archive: nothing to compare)."""
    import subprocess
    try:
        res = subprocess.run(["git", "status", "--porcelain", "-z", "--untracked-files=all", "--ignored", "--",
                              "examples"], cwd=str(REPO_ROOT), capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    state, skip = {}, False
    for field in res.stdout.decode("utf-8", "surrogateescape").split("\0"):
        if skip or not field:          # a rename's or copy's second field is its old path
            skip = False
            continue
        code, path = field[:2], field[3:]
        skip = "R" in code or "C" in code
        state[path] = _record_state(REPO_ROOT / path)
    return state


@pytest.fixture(autouse=True, scope="session")
def _examples_untouched():
    """No test leaves examples/ changed (FIXCI2 row 4): a tracked file rewritten or removed, or a file added there
    (an ignored one too), fails the run with its paths. Compared with what git reported when the session started, so
    a developer's own uncommitted changes there are not reported unless their bytes change. Without git (a source
    archive) nothing is checked."""
    before = _examples_state()
    yield
    after = _examples_state() if before is not None else None
    if after is None:
        return
    moved = sorted(p for p in set(before) | set(after) if before.get(p, 0) != after.get(p, 0))
    if moved:
        pytest.fail(f"tests left examples/ changed (by this session or by another process of this account): "
                    f"{', '.join(moved)}", pytrace=False)


@pytest.fixture(autouse=True, scope="session")
def _site_config_for_the_session(tmp_path_factory):
    """The same two rules for the whole session, before any module- or session-scoped fixture starts a server or a
    subprocess (a module's GUI server keeps the environment it started with): an empty session folder,
    MACE_ACCOUNT_DETECT=0. Each test then gets its own (_site_config_in_tmp)."""
    old = {k: os.environ.get(k) for k in ("XDG_CONFIG_HOME", "MACE_ACCOUNT_DETECT")}
    if not os.environ.get("MACE_SITE_CONFIG"):
        os.environ["XDG_CONFIG_HOME"] = str(tmp_path_factory.mktemp("site_config_session"))
    os.environ["MACE_ACCOUNT_DETECT"] = "0"
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(autouse=True)
def _site_config_in_tmp(request, tmp_path_factory, monkeypatch, _site_config_for_the_session):
    """(1) Unless the run names a site file (MACE_SITE_CONFIG), XDG_CONFIG_HOME points at an empty folder of this
    test (tmp_path_factory.mktemp, as the queue state's; a test that sets MACE_SITE_CONFIG or
    XDG_CONFIG_HOME itself, in os.environ or in a subprocess's env, wins over this one). (2) MACE_ACCOUNT_DETECT=0, unless the test
    is marked account_detect (it then supplies tests/fake_slurm.py's sacctmgr)."""
    if not os.environ.get("MACE_SITE_CONFIG"):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("site_config")))
    if request.node.get_closest_marker("account_detect") is None:
        monkeypatch.setenv("MACE_ACCOUNT_DETECT", "0")
    else:
        monkeypatch.delenv("MACE_ACCOUNT_DETECT", raising=False)


@pytest.fixture(autouse=True)
def _piped_answer_state_per_test():
    """mace.codes.crystal.d12.menu_nav keeps a run's refused piped answers and written files (UXR2-Q1's Rule B) in
    module state, which only a command's start resets (set_command): after each test it is reset, so a converter a
    test runs in this process cannot leave its refusals to the next test's plan or deck in the same worker (the
    wave 4 CI mirror: PipedAnswersStop in save_workflow_plan after another file's opt2d12 runs). A run's start also
    wraps builtins.input to count its answers; a wrapper a test leaves is taken off."""
    import builtins
    before = builtins.input
    yield
    nav = sys.modules.get("mace.codes.crystal.d12.menu_nav")
    if nav is not None:
        del nav.REFUSED[:]
        del nav.WROTE[:]
        nav._RUN[0] = False
        nav._ANSWERS[0] = 0
        nav._LAST_READ[0] = None
        nav.COMMAND = "mace"
    if builtins.input is not before and getattr(builtins.input, "_records_prompt", False):
        builtins.input = before


@pytest.fixture
def isolated_dir(tmp_path):
    """tmp_path/work: a directory private to this test whose parent holds nothing else, so code that looks in the
    folders beside a run's folder sees only this test's files, never other tests' tmp_paths in pytest's basetemp."""
    from helpers import new_isolated_dir
    return new_isolated_dir(tmp_path)
