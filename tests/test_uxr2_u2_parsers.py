"""`mace recover`, `mace engine` and `mace workflow` name themselves in their usage and errors (not recovery.py,
engine.py, run_mace.py), and `mace workflow` without a flag prints its help. Real `mace_cli` subprocesses."""
import os
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
#: an interpreter without ASE says so first on stderr (the database module's import); not this test's line
NO_ASE = "Warning: ASE not available"


def _without_ase_line(p):
    p.stderr = "".join(x for x in p.stderr.splitlines(True) if not x.startswith(NO_ASE))
    return p


def _mace(tmp_path, *args):
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM", "NO_COLOR")}
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env.update(HOME=str(home), MACE_SITE_CONFIG="none", XDG_CACHE_HOME=str(tmp_path / "cache"), COLUMNS="80")
    return _without_ase_line(subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args],
                                            cwd=str(tmp_path), env=env, stdin=subprocess.DEVNULL,
                                            capture_output=True, text=True, timeout=300))


@pytest.mark.parametrize("command, script", [("recover", "recovery.py"), ("engine", "engine.py"),
                                             ("workflow", "run_mace.py")])
def test_a_wrong_argument_names_the_command(tmp_path, command, script):
    r = _mace(tmp_path, command, "--bogus-flag")
    assert r.returncode == 2, r.stdout + r.stderr
    assert script not in r.stderr and script not in r.stdout, r.stderr
    assert r.stderr.startswith(f"Usage: mace {command} "), r.stderr
    assert f"\nmace {command}: error: unrecognized arguments: --bogus-flag" in r.stderr, r.stderr


def test_workflow_without_a_flag_prints_its_help(tmp_path):
    """Its parser's page (status 2 as before: S20-TABLE row 26), not argparse's "one of the arguments ... is
    required" with short flags the help does not list."""
    r = _mace(tmp_path, "workflow")
    assert r.returncode == 2, r.stdout + r.stderr
    assert r.stdout.startswith("Usage: mace workflow "), r.stdout[:300] + r.stderr
    assert "\nOptions:\n" in r.stdout and "\nExamples:\n" in r.stdout, r.stdout
    assert "one of the arguments" not in r.stderr and "run_mace.py" not in r.stdout + r.stderr
    assert "  mace workflow --quick-start --cif-dir ./my_cifs --workflow full_electronic" in r.stdout
    assert sorted(p.name for p in tmp_path.iterdir() if p.name not in ("home", "cache")) == []
