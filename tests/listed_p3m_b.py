"""Adapter for the P3M-B listed pin (P3M-B-help-paths): the help text, the GUESSPNOSO refusal's how-to and the GUI's
default-source notes name the moved files' new paths.

help_paths(text, script) runs `python <script> <text>` (an entry script of Crystal_d12/, or "mace_cli <command>")
with PYTHONPATH and MACE_HOME unset and COLUMNS=80, from an empty folder, and returns [the old README path is in
its stdout, the package README path is]. guesspnoso_howto(text) returns the same pair over
CRYSTALOptToD12.GUESSPNOSO_HOWTO read from the package module; defaults_source(text) returns the path part of
mace.gui.server.mace_defaults()["source"]["functional"].
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OLD = "Crystal_d12/README.md"
NEW = "mace/codes/crystal/d12/README.md"


def _pair(out):
    flat = " ".join(out.split())
    return [OLD in flat.replace(NEW, ""), NEW in flat]


def help_paths(text, script):
    with tempfile.TemporaryDirectory() as tmp:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM")}
        env.update(COLUMNS="80", MACE_SITE_CONFIG=str(Path(tmp) / "site.toml"))
        argv = [str(REPO_ROOT / part) if i == 0 else part for i, part in enumerate(script.split())]
        r = subprocess.run([sys.executable, *argv, *text.split()], cwd=tmp, env=env, capture_output=True,
                           text=True, timeout=180)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        return _pair(r.stdout)


def guesspnoso_howto(text):
    from mace.codes.crystal.d12 import CRYSTALOptToD12
    return _pair(CRYSTALOptToD12.GUESSPNOSO_HOWTO)


def defaults_source(text):
    from mace.gui import server
    server._MACE_DEFAULTS = None
    try:
        return server.mace_defaults()["source"]["functional"].split(":")[0]
    finally:
        server._MACE_DEFAULTS = None
