"""Adapters for tests/data/listed_changes/P8-E-codes-list.json (P8-E, fourth round C9: `mace codes --list`
becomes a visible command).

`group_commands` reads mace_cli's command registry in a child process and returns the commands of one
group of the general help (`mace help GROUP`) in their order. `codes_list` runs `mace codes ARGS` through
mace_cli and returns its exit code and whether it listed CRYSTAL under the listing's header.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MACE_CLI = REPO / "mace_cli"

_REGISTRY = r"""
import importlib.machinery, importlib.util, json, sys
loader = importlib.machinery.SourceFileLoader("mace_cli_mod", sys.argv[1])
spec = importlib.util.spec_from_loader("mace_cli_mod", loader)
m = importlib.util.module_from_spec(spec)
loader.exec_module(m)
print(json.dumps({key: [e[0] for e in entries] for key, _, _, entries in m.COMMAND_GROUPS}))
"""


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_DEV_FAKE_CODES")}
    env["MACE_NO_BANNER"] = "1"
    return env


def group_commands(text):
    """text: a group key of the general help (e.g. setup)."""
    p = subprocess.run([sys.executable, "-c", _REGISTRY, str(MACE_CLI)], env=_env(), cwd=str(REPO),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-3000:])
    return json.loads(p.stdout.strip().splitlines()[-1])[text.strip()]


def codes_list(text):
    """text: the arguments after `mace codes`, space-separated (e.g. --list)."""
    p = subprocess.run([sys.executable, str(MACE_CLI), "codes", *text.split()], env=_env(), cwd=str(REPO),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
    lines = p.stdout.splitlines()
    return {"rc": p.returncode,
            "lists_crystal": bool(lines) and lines[0] == "Calculation codes in this installation"
            and any("CRYSTAL23 (crystal): " in ln for ln in lines)}
