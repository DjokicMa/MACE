"""U-227 through the real `mace gui` and `mace_cli gui diagnostics`: a served folder named like a code (`crystal`)
no longer eats the report's own label "crystal on PATH"; a path under that folder is still removed."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

REPO = Path(__file__).resolve().parents[2]
SYSTEM = "Zq9Fake_system"


@pytest.fixture
def world(tmp_path):
    home = tmp_path / "home"
    served = home / "work" / "crystal"
    (served / "runs").mkdir(parents=True)
    (served / "crystal").mkdir()                          # a folder inside named the same: the Explorer lists it
    shutil.copy(H.EXAMPLES / "structures" / "MgO.cif", served / "runs" / f"{SYSTEM}.cif")
    return tmp_path, home, served


def _label_line(text):
    return [ln for ln in text.splitlines() if "on PATH" in ln]


def test_the_server_report_keeps_crystal_on_path(world):
    tmp, home, served = world
    proc, base, _ = H.start_server(served, tmp / "xdg", HOME=str(home), MACE_GUI_NO_WARMUP="1",
                                   MACE_GUI_TEST_HOOKS="1")
    try:
        assert U.req(base, "api/files")[0] == 200
        client = {"errors": [f"open crystal/runs/{SYSTEM}.cif failed", f"read {served}/runs/{SYSTEM}.cif",
                             "list crystal/crystal"]}
        st, _, r = U.post(base, "api/diagnostics", {"client": client})
        assert st == 200, r
        text = r["text"]
        assert re.search(r"^\s*crystal on PATH: (yes|no)$", text, re.M), _label_line(text)
        assert "<folder-name> on PATH" not in text, _label_line(text)
        # the folder's paths are still removed: no path under it, absolute or relative, and no file name
        for needle in (str(served), "crystal/runs", "crystal/crystal", SYSTEM, str(home)):
            assert needle not in text, (needle, [ln for ln in text.splitlines() if needle in ln][:3])
    finally:
        proc.terminate()
        proc.wait(15)


def test_the_cli_report_keeps_crystal_on_path(world):
    tmp, home, served = world
    e = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON") and k != "MACE_HOME"}
    e.update(HOME=str(home), XDG_CONFIG_HOME=str(tmp / "x2"), XDG_CACHE_HOME=str(tmp / "c2"))
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "diagnostics", "--dir",
                        str(served)], env=e, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    assert re.search(r"^\s*crystal on PATH: (yes|no)$", r.stdout, re.M), _label_line(r.stdout)
    for needle in (str(served), str(home), "work/crystal"):
        assert needle not in r.stdout, needle
