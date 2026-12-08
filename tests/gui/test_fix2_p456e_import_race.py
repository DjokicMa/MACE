"""F2-CUBE-ANIM: the GUI server holds the whole database package before its handler and task threads start.

The freq task of ``test_cube_slice_patterns_anim_e2e.py::test_export_animation_gif_of_a_normal_mode`` failed in
the full suite's chunk order (1 of 10 chunk runs) with ``ImportError: cannot import name 'MaterialDatabase' from
partially initialized module 'mace.database.materials'``: ``tasks.py`` -> ``server.py`` ``plot_note`` ->
``workflow/status.py`` ``from mace.database import arrays`` ran the server's first import of ``mace.database`` in
a task thread while another thread imported it, and CPython gives one of two threads that meet in an import-lock
cycle the partly initialized module. A fresh ``import mace.gui.server`` must therefore leave
``mace.database.materials`` imported, and two threads that then import the package at once both get it whole.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

CHILD = r"""
import json, sys, threading
import mace.gui.server
loaded = "mace.database.materials" in sys.modules
errors, gate = [], threading.Barrier(2)
def first_use():
    gate.wait()
    try:
        from mace.database import MaterialDatabase  # noqa: F401
        from mace.workflow.status import plot_note  # noqa: F401  (the freq task's import path)
    except Exception as exc:  # the race's ImportError, reported to the parent
        errors.append(repr(exc))
threads = [threading.Thread(target=first_use) for _ in range(2)]
for t in threads:
    t.start()
for t in threads:
    t.join(60)
print(json.dumps({"loaded": loaded, "errors": errors}))
"""


def test_the_server_imports_the_database_package_before_any_thread(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MACE_")}
    env.update(PYTHONPATH=str(REPO), HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path / "c"),
               XDG_DATA_HOME=str(tmp_path / "d"), XDG_CACHE_HOME=str(tmp_path / "k"), MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, "-c", CHILD], cwd=str(tmp_path), env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got == {"loaded": True, "errors": []}, got
