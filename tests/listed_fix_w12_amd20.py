"""Adapter for the FIX-W12-AMD20 listed-change pin (tests/data/listed_changes/W12-amd20-default.json).

The pin's cases call ``adapter(text, *args, **kwargs)`` (tests/test_listed_changes.py):

    submit_lines    text = the options of a ``mace submit`` route ("", "--walltime 1:00:00", "-i", "--track",
                    "--array --walltime 1:00:00", ...); kind = "d12" or "d3"; features = a ``[crystal]
                    node_features`` value written to the user's site.toml (None: no site.toml);
                    constraint = a ``[slurm] constraint`` value for the same file. Two decks are submitted
                    through the real CLI with the fake SLURM on PATH, on MSU HPCC (its AMD20 nodes amr-000,
                    amr-001, nvf-000 and the nodes skl-001, acm-001), with HOME, XDG and the group files
                    isolated (no settings file of the person running the tests is read). Returns
                    {"exclude": the ``#SBATCH --exclude=`` value, "constraint": the ``#SBATCH --constraint=``
                    value} of the job scripts sbatch received (an array's wrapper with --array): None for no
                    line, the values joined by "+" when a script has more than one, a sorted list when the
                    scripts differ; plus "tip": True when the CLI printed the node_features tip. A route
                    that stops returns {"rc", "tail"}.
    menu_default    text = the answer typed at the workflow planner's node-exclusion question ("" = Enter);
                    menu = the name of the menu in mace/utils/node_exclusion.py (PLANNER_MENU). The menu as
                    offered on MSU HPCC (site_menu), with HOME, XDG and the group files under a temporary
                    folder and no SLURM on PATH. Returns {"choice": the choice the answer selects
                    (menu_choice), "default_answer": the option number the question names as its default
                    (menu_default_answer)}, as planner.py prompt_node_exclusion asks it.
"""
import re
import shlex
import site
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MACE_CLI = REPO_ROOT / "mace_cli"
NODES = "".join(f"NodeName={n} Arch=x86_64 State=IDLE\n"
                for n in ("amr-000", "amr-001", "nvf-000", "skl-001", "acm-001"))
AMD20 = "amr-[000-001],nvf-000"
TIP = "Tip: set [crystal] node_features in site.toml to use a node-type constraint instead."
D12 = """TESTGEOM
CRYSTAL
0 0 0
227
3.5
1
6 0.125 0.125 0.125
END
6 2
0 0 2 2. 1.
 8.0 1.0
 2.0 1.0
0 1 1 4. 1.
 1.0 1.0 1.0
99 0
END
DFT
B3LYP
END
SHRINK
8 8
END
"""
D3 = "BAND\nTESTBAND\n2 8 50 1 8 1 0\n 0 0 0  4 0 4\n 4 0 4  4 2 4\nEND\n"


def env_for(root, fake):
    """The environment of every run: MSU HPCC's host name, HOME and XDG under ``root``, no group file."""
    env = dict(fake.env)
    home = root / "home"
    home.mkdir(exist_ok=True)
    env.update(HOME=str(home), PYTHONUSERBASE=site.getuserbase(), USER="tester",
               MACE_HOSTNAME="dev-amd20.hpcc.msu.edu", XDG_CACHE_HOME=str(root / "cache"),
               XDG_CONFIG_HOME=str(home / ".config"), MACE_SITE_GROUP_CONFIG="none")
    for k in ("MACE_HOME", "PYTHONPATH", "COLORTERM", "TERM", "MACE_SITE_CONFIG", "MACE_SLURM_CONSTRAINT",
              "XDG_CONFIG_DIRS"):
        env.pop(k, None)
    return env


def write_site_toml(env, features=None, constraint=None):
    """The user's site.toml with the given values (none: no file)."""
    lines = []
    if constraint is not None:
        lines += ["[slurm]", f'constraint = "{constraint}"']
    if features is not None:
        lines += ["[crystal]", f'node_features = "{features}"']
    if lines:
        path = Path(env["XDG_CONFIG_HOME"]) / "mace" / "site.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")


def _one(values):
    return "+".join(values) if values else None


def submit_lines(text, kind="d12", features=None, constraint=None):
    from fake_slurm import FakeSlurm
    with tempfile.TemporaryDirectory(prefix="w12-amd20-") as d:
        root = Path(d)
        fake = FakeSlurm(root / "fs", {"nodes": NODES})
        env = env_for(root, fake)
        write_site_toml(env, features, constraint)
        decks = root / "decks"
        decks.mkdir()
        for name in ("a", "b"):
            if kind == "d3":
                (decks / f"{name}.d3").write_text(D3)
                (decks / f"{name}.f9").write_text("wavefunction")
            else:
                (decks / f"{name}.d12").write_text(D12)
        r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "submit", *shlex.split(text), "decks"],
                           cwd=str(root), env=env, input="\n" * 80, capture_output=True, text=True, timeout=600)
        out = r.stdout + r.stderr
        if r.returncode != 0:
            return {"rc": r.returncode, "tail": out[-400:]}
        found = set()
        for call in fake.calls("sbatch"):
            if "--test-only" in call["argv"]:
                continue
            script = call.get("script_text") or ""
            found.add((_one(re.findall(r"(?m)^#SBATCH --exclude=(\S+)", script)),
                       _one(re.findall(r"(?m)^#SBATCH --constraint=(\S+)", script))))
        if not found:
            return {"sbatch": 0}
        res = {}
        for i, key in enumerate(("exclude", "constraint")):
            values = {f[i] for f in found}
            res[key] = values.pop() if len(values) == 1 else sorted(values, key=str)
        res["tip"] = TIP in " ".join(out.split())
        return res


def menu_default(text, menu="PLANNER_MENU"):
    from mace.utils import node_exclusion as NE
    with tempfile.TemporaryDirectory(prefix="w12-amd20-menu-") as d:
        root = Path(d)
        env = {"HOME": str(root / "home"), "USER": "tester", "PATH": str(root / "bin"),
               "MACE_HOSTNAME": "dev-amd20.hpcc.msu.edu", "XDG_CACHE_HOME": str(root / "cache"),
               "XDG_CONFIG_HOME": str(root / "config"), "MACE_SITE_GROUP_CONFIG": "none",
               "MACE_SITE_CONFIG": "none"}
        offered = NE.site_menu(getattr(NE, menu), env=env)
        return {"choice": NE.menu_choice(offered, text), "default_answer": NE.menu_default_answer(offered)}
