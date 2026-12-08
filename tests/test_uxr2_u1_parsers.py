"""U-275, U-235 (mace monitor's parser): a wrong argument to ``mace monitor`` names the command, not the script
("usage: mace monitor ...", "mace monitor: error: ..."; 1.1.6 and the base printed "usage: monitor.py" or
"material_monitor.py"), through ``mace_cli`` as a subprocess."""
from queue_budget_helpers import _mace, setup


def test_a_wrong_action_names_mace_monitor(tmp_path):
    fake, env = setup(tmp_path)
    p = _mace(tmp_path, env, "monitor", "--action", "bogus")
    assert p.returncode == 2, p.stdout + p.stderr
    assert "usage: mace monitor" in p.stderr.lower(), p.stderr
    assert "mace monitor: error: argument --action: invalid choice: 'bogus'" in p.stderr, p.stderr
    assert "monitor.py" not in p.stderr and "CRYSTAL" not in p.stderr, p.stderr
