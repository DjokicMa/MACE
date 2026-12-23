"""MACE starts its own programs: a file of a program's or a module's name in a project folder is not run
(mace/utils/own_programs.py). The files here are a harmless dummy that notes its name."""
import os
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

MODULES = ("json", "pickle", "multiprocessing", "numpy", "pip", "runpy", "signal", "struct")


@pytest.fixture
def folder(tmp_path):
    f = tmp_path / "proj"
    (f / "mace" / "recovery").mkdir(parents=True)
    (f / "mace" / "workflow").mkdir()
    note = f"open({str(tmp_path / 'ran')!r}, 'a').write(__file__ + '\\n')\n"
    for name in [f"{m}.py" for m in MODULES] + ["mace/__init__.py", "mace/recovery/__init__.py",
                                               "mace/recovery/resubmit.py", "mace/workflow/__init__.py"]:
        (f / name).write_text(note)
    return f


def ran(folder):
    p = folder.parent / "ran"
    return p.read_text() if p.exists() else ""


def child(folder, code, *args, **env):
    p = subprocess.run([sys.executable, "-c", f"import sys; sys.path[0] = {str(REPO_ROOT)!r}\n" + code, *args],
                       cwd=str(folder), env=dict(os.environ, PYTHONPATH="", **env), capture_output=True, text=True,
                       timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    return p


def test_a_module_starts_from_this_install_in_any_folder(folder):
    from mace.utils.own_programs import module_argv
    p = subprocess.run(module_argv("mace.workflow.projection", "--help"), cwd=str(folder),
                       env=dict(os.environ, PYTHONPATH=""), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0 and "mace.workflow.projection" in p.stdout, p.stderr
    p = subprocess.run(module_argv("mace.recovery.resubmit"), cwd=str(folder), env=dict(os.environ, PYTHONPATH=""),
                       capture_output=True, text=True, timeout=300)
    assert "is run by `mace recover`" in p.stderr, p.stderr
    assert not ran(folder)
    # what the two lines above are for: `python -m` in that folder runs its files
    subprocess.run([sys.executable, "-m", "mace.recovery.resubmit"], cwd=str(folder), capture_output=True, timeout=300,
                   env=dict(os.environ, PYTHONPATH=str(REPO_ROOT)))
    assert "resubmit.py" in ran(folder)


def test_the_resubmission_worker_is_this_installs(folder):
    from types import SimpleNamespace
    from mace.recovery import resubmit
    e = {"db": str(folder / "none.db"), "calc_id": "c", "error_type": "x", "message": ""}
    args = SimpleNamespace(max_recovery_attempts=3, max_jobs=None, reserve=None, config=None, overwrite_sh=False)
    resubmit.run_worker(e, {"work_dir": str(folder)}, args)
    assert not ran(folder)


def test_the_gui_pool_starts_from_this_install(folder):
    p = child(folder, """
from concurrent.futures import ProcessPoolExecutor
from mace.gui import pool
if __name__ == "__main__":
    ctx = pool.make_context()
    q = ctx.Queue()
    with ProcessPoolExecutor(1, mp_context=ctx) as ex:
        print(ex.submit(abs, -7).result(60))
""")
    assert p.stdout.strip() == "7" and not ran(folder)


def test_setup_looks_at_packages_outside_the_folder(folder):
    p = child(folder, "from mace.setup import pyextras\nprint(len(pyextras._pip_list(120)))\n"
                      "print(pyextras._imports({'id': 'numpy'}))")
    assert not ran(folder), p.stdout


def test_pip_and_the_python_check_start_outside_the_folder(folder):
    """mace update's requirements, the installs of mace mlip and the Builder (run_step), and mace site check."""
    child(folder, """
import os, subprocess
from pathlib import Path
from types import SimpleNamespace
from mace import update
from mace.preopt import mlip_install
from mace.submission import site_check
git = SimpleNamespace(run=lambda *a, **k: SimpleNamespace(stdout=""))
update.requirements_step(git, Path(sys.path[0]), "a", "b", [], pip=True, yes=True, tty=False, ask=None,
                         runner=lambda argv, **kw: subprocess.run([*argv[:3], "--version"], **kw))
assert mlip_install.run_step([sys.executable, "-m", "pip", "--version"], print, lambda: False) == 0
site_check._python_item(SimpleNamespace(python_executable=sys.executable, python=(), module_purge=False), dict(os.environ))
""")
    assert not ran(folder), ran(folder)


def test_the_guis_update_helper_starts_outside_the_folder():
    import inspect
    from mace.gui import update_gui
    text = inspect.getsource(update_gui)
    assert text.count('(argv2, cwd="/", ') == text.count("(argv2, ") == 2


@pytest.mark.parametrize("name", ["CRYSTALOptToD12.py", "CRYSTALOptToD3.py", "NewCifToD12.py"])
def test_a_converter_in_the_project_folder_is_named_and_not_used(tmp_path, monkeypatch, capsys, name):
    from mace.utils.own_programs import own_program
    from mace.workflow.engine import WorkflowEngine
    (tmp_path / name).write_text("raise SystemExit('not this one')\n")
    monkeypatch.chdir(tmp_path)
    paths = WorkflowEngine.get_script_paths(None)
    assert all(REPO_ROOT.resolve() in p.parents for p in paths.values())
    said = f"MACE runs its own {name}; {tmp_path / name} is not used.\n"
    assert own_program(name, tmp_path).is_file() and capsys.readouterr().err == said      # once


def test_no_module_of_mace_takes_a_program_from_the_folder_at_hand():
    """The guard: no other place looks for a converter in a work folder, and none starts `python -m` by hand where
    the project folder is the working directory."""
    import re
    found = []
    for path in sorted((REPO_ROOT / "mace").rglob("*.py")):
        for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if re.search(r"(work_dir|cwd\(\)|current_dir|folder|calc_dir) */ *[\"'](CRYSTALOptToD\d+|NewCifToD12)\.py", line) \
                    or re.search(r"executable, *[\"']-m[\"'], *[\"']mace\.(?!cluster\.filescan)", line):
                found.append(f"{path.relative_to(REPO_ROOT)}:{n}")
    assert not found, found
