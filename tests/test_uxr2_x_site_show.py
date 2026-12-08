"""``mace site`` (show): the account line, and the settings tables only where the user set a key.

On a SLURM cluster whose accounts ``mace site check`` has not stored yet, the account line gave an answer and
"not determined yet" at once ("(your SLURM default account, grp_a)  (not determined yet: mace site check)"); it now
reads "your SLURM default (not read yet: mace site check)". The "Settings by table" block listed every table with
about 30 lines of built-in key names for a user who set none; it now lists a table only when a settings file sets a
key in it, and ends "mace site --init writes a file with every key."

A fake SLURM (``tests/fake_slurm.py``, the cluster of ``tests/test_px_acct_detect.py``) answers the account queries.
"""
from test_px_acct_detect import _cluster
from test_site_jobscript import _mace

INIT = "mace site --init writes a file with every key."


def _show(tmp_path, toml=None):
    env, _ = _cluster(tmp_path, toml=toml)
    r = _mace(tmp_path, env, "site")
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout.splitlines()


def test_the_account_line_before_mace_site_check(tmp_path):
    lines = _show(tmp_path)
    acct = [ln for ln in lines if ln.startswith("  Account:")]
    assert acct == ["  Account:     your SLURM default (not read yet: mace site check)"], acct


def test_no_table_without_a_key_of_the_user(tmp_path):
    lines = _show(tmp_path)
    assert not any("built-in: " in ln for ln in lines), lines
    assert "  Settings by table: none set (every value is built-in). " + INIT in lines, lines


def test_only_the_tables_the_user_set(tmp_path):
    lines = _show(tmp_path, toml='[resources]\nntasks = 16\n')
    i = lines.index("  Settings by table (the values your settings files set; the others are built-in):")
    end = lines.index("    " + INIT, i)
    block = lines[i + 1:end]
    tables = [ln.split()[0] for ln in block if ln.startswith("    [")]
    assert tables == ["[resources]"], block
    assert block[0].startswith("    [resources]") and "ntasks = 16" in block[0], block
