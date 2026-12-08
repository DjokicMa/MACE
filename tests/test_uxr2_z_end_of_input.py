"""mace workflow --interactive with no input (UXR2-z row 11, U-240's twin): exit status 2 and one line on stderr
(the top-level end-of-input handler, S-20f); 1.1.6 ended in an EOFError traceback with 1."""
import os
import subprocess
import sys

from conftest import REPO_ROOT


def test_no_input_ends_with_2_and_one_line(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_FOLDER_SETTINGS="none", MACE_NO_BANNER="1")
    with open(os.devnull) as nothing:
        r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "workflow", "--interactive"], cwd=tmp_path,
                           stdin=nothing, capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 2, r.stdout[-2000:] + r.stderr
    # one line of its own (a machine without ASE prints its own warning first)
    lines = r.stderr.strip().splitlines()
    assert lines[-1] == "mace workflow: the input ended before every question was answered.", r.stderr
    assert sum("input ended" in ln for ln in lines) == 1, r.stderr
    assert "Traceback" not in r.stdout + r.stderr
