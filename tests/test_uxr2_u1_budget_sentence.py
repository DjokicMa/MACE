"""U-287: one sentence for the queue budget, in two forms, said once per command.

Limit read: "MACE keeps at most 900 of your jobs queued (your limit 950, 50 kept free). Change it with [queue]
budget in site.toml."; limit not read (SLURM): "MACE keeps at most 900 of your jobs queued (your SLURM limit could
not be read; set [queue] limit or budget in site.toml)." (the base said "MACE: your SLURM submit limit could not
be read; MACE keeps at most 900 jobs queued (950 - 50). Set [queue] limit or budget in site.toml to change it.").
``budget.budget_sentence(cfg)`` returns it (``mace manager --status`` prints it).
"""
import subprocess
import sys

from conftest import REPO_ROOT
from queue_budget_helpers import _mace, setup

READ = ("MACE keeps at most 900 of your jobs queued (your limit 950, 50 kept free). Change it with [queue] budget "
        "in site.toml.")
UNREAD = ("MACE keeps at most 900 of your jobs queued (your SLURM limit could not be read; set [queue] limit or "
          "budget in site.toml).")


def _py(env, cwd, code):
    p = subprocess.run([sys.executable, "-c", code], cwd=str(cwd), env=dict(env, PYTHONPATH=str(REPO_ROOT)),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def test_the_two_forms(tmp_path):
    fake, env = setup(tmp_path, assoc=950, site_text='[queue]\nreserve = 50\n')
    out = _py(env, tmp_path, "from mace.queue import budget as b\nprint(b.budget_sentence(b.resolve(quiet=True)))")
    assert out.strip() == READ, out
    fake2, env2 = setup(tmp_path / "unread")
    out = _py(env2, tmp_path, "from mace.queue import budget as b\n"
                              "print(b.budget_sentence(b.resolve(quiet=True), env=None))")
    assert out.strip() == UNREAD, out


def test_a_command_says_the_unread_form_once(tmp_path):
    fake, env = setup(tmp_path)
    p = _mace(tmp_path, env, "queue", "drain", "--dry-run")
    out = p.stdout + p.stderr
    assert p.returncode == 0, out
    assert out.count(UNREAD) == 1, out
    assert "MACE:" not in out and "950 - 50" not in out, out
