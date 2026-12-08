"""Adapters for PX-ACCT's listed change (tests/data/listed_changes/PX-ACCT-no-builtin-account.json): the account
lines of a job script MACE generates from a site.toml, on a machine without SLURM (a workstation, CI), where
1.1.6 kept its built-in account; and the account a workflow plan's step gets."""
import json
import os
import tempfile
from pathlib import Path


def account_lines(text, kind="scf"):
    """The #SBATCH -A lines of the job script generated from the shipped ``kind`` template with ``text`` as the
    user's site.toml, where no SLURM tool is on PATH."""
    from mace.submission import site
    with tempfile.TemporaryDirectory(prefix="mace_px_acct_") as tmp:
        cfg = Path(tmp) / "site.toml"
        cfg.write_text(text)
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "USER": "tester", "MACE_SITE_CONFIG": str(cfg),
               "MACE_SITE_GROUP_CONFIG": "none", "MACE_HOSTNAME": "laptop", "MACE_MODULES_NO_PROFILE": "1",
               "XDG_CACHE_HOME": os.path.join(tmp, "cache")}
        s = site.load(env)
        site.resolve(s, env, out=lambda t: None)
        out = site.customize_generator_text(site.TEMPLATES[kind].read_text(), kind, s, None)[0]
    return [l.split("'")[1] for l in out.splitlines() if l.startswith("echo '#SBATCH -A ")]


def plan_account(text):
    """The account a plan step's resources (``text``: JSON) give its job script where no SLURM tool is on PATH."""
    from mace.submission import site
    with tempfile.TemporaryDirectory(prefix="mace_px_acct_") as tmp:
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "USER": "tester", "MACE_SITE_CONFIG": "none",
               "MACE_SITE_GROUP_CONFIG": "none", "MACE_HOSTNAME": "laptop"}
        return site.plan_account(json.loads(text), env, out=lambda t: None)


def site_account(text):
    """The account a job script gets here (site.account) with ``text`` as site.toml and no SLURM tool on PATH: the
    value the workflow builder's account column shows (tests/gui/test_workflow_actions_e2e.py)."""
    from mace.submission import site
    with tempfile.TemporaryDirectory(prefix="mace_px_acct_") as tmp:
        cfg = Path(tmp) / "site.toml"
        cfg.write_text(text)
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "USER": "tester", "MACE_SITE_CONFIG": str(cfg),
               "MACE_SITE_GROUP_CONFIG": "none", "MACE_HOSTNAME": "login1.cluster.example.edu",
               "XDG_CACHE_HOME": os.path.join(tmp, "cache")}
        return site.account(env)
