"""Adapter for the PS-A listed pin (PS-standalone): an entry script of Crystal_d12/ or Crystal_d3/ launched where
the MACE package can or cannot be found.

launch(text, script, where) runs `python <script> <text>` with PYTHONPATH and MACE_HOME unset and COLUMNS=80, from
an empty folder, and returns [exit status, last non-blank stderr line] (temporary folders read "<tmp>"). where:
  "repo"        the script in the repository layout
  "flat"        a copy_dependencies flat copy of it, nothing else set
  "flat+home"   the flat copy with MACE_HOME set to the repository
  "other-mace"  the repository's script after another package named mace (mace/__init__.py only) was imported
"""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

_OTHER = ("import runpy, sys\nsys.path.insert(0, sys.argv[1])\nimport mace\nsys.path.insert(0, sys.argv[2])\n"
          "sys.argv = sys.argv[3:]\nrunpy.run_path(sys.argv[0], run_name='__main__')\n")


def launch(text, script, where):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        cwd = tmp / "cwd"
        cwd.mkdir()
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM")}
        env["COLUMNS"] = "80"
        path = REPO_ROOT / script
        if where in ("flat", "flat+home"):
            from mace.utils.copy_dependencies import copy_dependencies
            flat = tmp / "job"
            flat.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                copy_dependencies(str(flat))
            path = flat / path.name
            if where == "flat+home":
                env["MACE_HOME"] = str(REPO_ROOT)
            argv = [str(path)]
        elif where == "other-mace":
            stand_in = tmp / "stand_in"
            (stand_in / "mace").mkdir(parents=True)
            (stand_in / "mace" / "__init__.py").write_text("")
            argv = ["-c", _OTHER, str(stand_in), str(path.parent), str(path)]
        elif where == "repo":
            argv = [str(path)]
        else:
            raise ValueError(f"unknown launch {where!r}")
        r = subprocess.run([sys.executable, *argv, *text.split()], cwd=str(cwd), env=env, capture_output=True,
                           text=True, timeout=180)
        lines = [ln for ln in r.stderr.replace(str(tmp), "<tmp>").splitlines() if ln.strip()]
        return [r.returncode, lines[-1] if lines else ""]
