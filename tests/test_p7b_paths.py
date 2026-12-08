"""The recovery detector moved into mace/codes/crystal/recovery/ (MACE 1.1.7) and still finds the
updatelists2.py script at the repository root, through the moved module and through its old import path.

The script's path is relative to the detector's own file (`code/Check_Scripts/updatelists2.py` at the
repository root), so the move changes how many folders up the root is; the subprocess is replaced by a
stand-in that records the command, so the test checks the path the detector hands it, not the script."""
import importlib
import subprocess
import types
from pathlib import Path

import pytest

from conftest import REPO_ROOT

SCRIPT = REPO_ROOT / "code" / "Check_Scripts" / "updatelists2.py"


def test_updatelists_script_is_in_the_repository():
    assert SCRIPT.is_file(), SCRIPT


@pytest.mark.parametrize("path", ["mace.codes.crystal.recovery.detector", "mace.recovery.detector"])
def test_run_updatelists_integration_finds_the_script(path, tmp_path, monkeypatch):
    mod = importlib.import_module(path)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(mod, "subprocess", types.SimpleNamespace(run=fake_run,
                                                                 TimeoutExpired=subprocess.TimeoutExpired))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    det = mod.CrystalErrorDetector(base_dir=str(run_dir), db_path=str(tmp_path / "d.db"), enable_tracking=False)
    result = det.run_updatelists_integration()
    assert "error" not in result, result
    assert result["errors"] == [], result["errors"]
    assert len(calls) == 1, calls
    assert calls[0][0] == "python"
    assert Path(calls[0][1]).resolve() == SCRIPT.resolve()
