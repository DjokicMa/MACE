"""The test suite never writes Quantum ESPRESSO pseudopotentials into the user's data folder.

QE's bundled families unpack on first use under ``MACE_QE_PSEUDO_ROOT``, else ``[qe] pseudo_root``, else
``~/.local/share/mace/pseudo`` (``mace/codes/qe/pseudo.py``), and the unpacked files are read-only. ``tests/conftest.py``
points the variable at one folder of the test process for the whole session, so a module- or session-scoped fixture
(built before any function-scoped one) and every child process it starts use that folder too. A guard lists the real
``~/.local/share/mace/pseudo`` when the session starts and when it ends and fails the run with what is new or changed.

Each case runs a small test module as a ``python -m pytest`` subprocess under this suite's own conftest (``-p conftest``)
with ``HOME`` set to a folder of the case, as a developer's shell would start the suite (no ``MACE_QE_PSEUDO_ROOT``).
"""
import os
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
FAMILY = "pseudodojo-nc-sr-pbe-0.4"          # a bundled family (mace/codes/qe/data/pseudodojo-nc-sr-pbe-0.4.json)

# what writing a QE input does first: the bundled family unpacks under QE's root (pseudo.ensure_unpacked, first use);
# here in a module-scoped fixture, as tests/gui/test_code_follow_e2e.py's `app` writes a QE run
MODULE_FIXTURE = '''
import pytest
from mace.codes.qe import pseudo


@pytest.fixture(scope="module")
def unpacked():
    return pseudo.ensure_unpacked(%r)[0]


def test_the_family_is_there(unpacked):
    assert (unpacked / "MANIFEST.json").is_file()
''' % FAMILY

PLANTED = '''
import os
from pathlib import Path


def test_a_file_under_the_real_data_folder():
    folder = Path(os.environ["HOME"]) / ".local" / "share" / "mace" / "pseudo" / "planted-by-a-test"
    folder.mkdir(parents=True)
    (folder / "x.upf").write_text("x")
'''

REDIRECTED = '''
from mace.codes.qe import pseudo


def test_a_test_of_the_default_root_under_its_own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("MACE_QE_PSEUDO_ROOT")
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)     # the root follows it when set (F456-165)
    root = pseudo.pseudo_root({})
    assert root == tmp_path / "home" / ".local" / "share" / "mace" / "pseudo"
    root.mkdir(parents=True)
    (root / "x.upf").write_text("x")
'''


def run_module(tmp_path, text, seed=()):
    """``text`` as test_case.py, run alone under this suite's conftest with HOME = tmp_path/home: (result, home).
    ``seed``: files (relative to the data folder) that are there before the session starts, as a user's are."""
    home, work = tmp_path / "home", tmp_path / "work"
    home.mkdir()
    work.mkdir()
    for rel in seed:
        f = home / ".local" / "share" / "mace" / "pseudo" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("kept")
    (work / "test_case.py").write_text(text, encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if k not in ("MACE_QE_PSEUDO_ROOT", "PYTHONPATH", "PYTEST_ADDOPTS") and not k.startswith("PYTEST_XDIST")}
    env.update(HOME=str(home), PYTHONPATH=str(TESTS), MACE_SITE_CONFIG="none", XDG_CONFIG_HOME=str(home / ".config"),
               XDG_DATA_HOME=str(home / ".local" / "share"))
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist",
                            "-p", "conftest", "test_case.py", f"--basetemp={tmp_path / 'bt'}"],
                           cwd=str(work), env=env, capture_output=True, text=True, timeout=600)
    finally:
        # a family unpacked where it should not be is read-only: writable again, so the basetemp can be removed
        for folder, _, _ in os.walk(home):
            os.chmod(folder, 0o755)
    r.text = r.stdout + r.stderr
    return r, home


def test_a_module_scoped_fixture_unpacks_into_the_sessions_folder_not_home(tmp_path):
    r, home = run_module(tmp_path, MODULE_FIXTURE)
    assert r.returncode == 0, r.text
    assert not (home / ".local" / "share" / "mace").exists(), sorted(
        str(p.relative_to(home)) for p in (home / ".local").rglob("*"))


def test_the_guard_names_what_a_test_left_in_the_real_data_folder(tmp_path):
    r, home = run_module(tmp_path, PLANTED)
    assert r.returncode != 0, r.text
    assert "~/.local/share/mace/pseudo" in r.text and "planted-by-a-test/x.upf" in r.text, r.text


def test_the_guard_is_quiet_for_a_test_that_moves_home_on_purpose(tmp_path):
    r, home = run_module(tmp_path, REDIRECTED)
    assert r.returncode == 0, r.text
    assert "1 passed" in r.text, r.text
    assert not (home / ".local" / "share" / "mace").exists()


# --- FIX-P3r-c: what the guard's two listings miss (EFG-13; the reviewer's guard_fool.py cases) -----------------------

WRITE_THEN_REMOVE = '''
import os
import shutil
from pathlib import Path


def test_a_folder_made_and_removed_again():
    folder = Path(os.environ["HOME"]) / ".local" / "share" / "mace" / "pseudo" / "made-and-removed"
    folder.mkdir(parents=True)
    (folder / "x.upf").write_text("x")
    shutil.rmtree(folder)
'''

REMOVE_A_FAMILY = '''
import os
import shutil
from pathlib import Path


def test_a_users_family_folder_removed():
    shutil.rmtree(Path(os.environ["HOME"]) / ".local" / "share" / "mace" / "pseudo" / "users-family")
'''


def test_the_guard_names_a_folder_made_and_removed_again(tmp_path):
    """No entry is left, so the guard names the data folder itself, whose listing changed (the made folder's name
    cannot be known from two listings)."""
    r, home = run_module(tmp_path, WRITE_THEN_REMOVE)
    assert r.returncode != 0, r.text
    assert "~/.local/share/mace/pseudo" in r.text and "the folder itself" in r.text, r.text


def test_the_guard_names_what_a_test_removed_from_the_real_data_folder(tmp_path):
    r, home = run_module(tmp_path, REMOVE_A_FAMILY, seed=["users-family/keep.upf", "other/keep.upf"])
    assert r.returncode != 0, r.text
    assert "removed: users-family, users-family/keep.upf" in r.text, r.text
    assert "other/keep.upf" not in r.text.split("removed:")[1].split("\n")[0], r.text


def test_the_guard_is_quiet_for_a_users_files_that_stay(tmp_path):
    """What was there when the session started and is still there unchanged (a user's own families; on a workstation
    the read-only files of an older leak) is not reported."""
    r, home = run_module(tmp_path, MODULE_FIXTURE, seed=["old-family/keep.upf"])
    assert r.returncode == 0, r.text
    assert "1 passed" in r.text and "~/.local/share/mace/pseudo" not in r.text, r.text
