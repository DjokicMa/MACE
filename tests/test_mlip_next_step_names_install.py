"""``mace mlip list``'s next step with no ML environment names ``mace mlip install``, the one command that makes the
environment, then the record route for an environment the user made; the Calculators panel's command chips (the
commands inside the hint) carry the same commands, each a whole line to copy. ``mace_cli`` runs as a subprocess with
HOME and the XDG folders in ``tmp_path`` and no ML environment set up.
"""
import subprocess
import sys

from helpers import MACE_CLI, mace_env


def _mace(tmp_path, *args):
    env = mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester", XDG_DATA_HOME=str(tmp_path / "data"))
    for k in ("COLUMNS", "MACE_MLIP_PYTHON", "MACE_MLIP_PYTHON_FAIRCHEM"):
        env.pop(k, None)
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(tmp_path), env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


def test_the_next_step_names_mace_mlip_install(tmp_path):
    r = _mace(tmp_path, "mlip", "list")
    assert r.returncode == 0, r.stderr
    nexts = [line.strip() for line in r.stdout.splitlines() if line.strip().startswith("next: ")]
    assert nexts, r.stdout
    assert all("mace mlip install" in line for line in nexts if "ML environment" in line), nexts
    assert any("mace mlip install" in line for line in nexts), nexts
    assert not any("mace mlip setup prints how" in line for line in nexts), nexts


def test_the_command_chips_name_the_install_first():
    from mace.preopt import detect, registry
    model = registry.get(registry.default_id())
    got = detect.hint_commands(detect.setup_hint(model))
    assert got[:2] == ["mace mlip install", "mace mlip setup --python DIR/bin/python"], got
