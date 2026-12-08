"""``mace build run KIND --help`` (U-065): the description names the kind without a leading "Build", and the off
switch of a setting that is on by default says what off does ("Do not ..."). Through ``mace_cli`` for screen.mlip
and enumerate.groups; the rule over every kind's parser in this process.

Sources of the expected values: the brief's sentence for --no-screen-save; "Do not" and the setting's own help for
the others (``mace.builder.cli.off_help``'s rule, restated here); the kind titles from the registry."""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MACE_CLI = REPO / "mace_cli"
SAVE_OFF = "Do not save the screened candidates into materials.db (they stay in the run's index.jsonl)"


def _help(kind, tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR")}
    env.update(PYTHONDONTWRITEBYTECODE="1", COLUMNS="200")
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "run", kind, "--help"], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return p.stdout


def _option(text, flag):
    """The help of one option, its wrapped lines joined."""
    m = re.search(rf"^  {re.escape(flag)}\b(.*?)(?=^  -|^\S|\Z)", text, re.M | re.S)
    assert m, text
    return " ".join(m.group(1).split())


def test_screen_save_off_says_what_off_does(tmp_path):
    out = _help("screen.mlip", tmp_path)
    assert _option(out, "--no-screen-save") == SAVE_OFF
    assert "MLIP pre-screen (screen.mlip): " in out
    assert "Build MLIP" not in out


def test_enumerate_groups_off_switch_and_description(tmp_path):
    out = _help("enumerate.groups", tmp_path)
    assert _option(out, "--no-groups-clean").startswith("Do not run MACE's Clean")
    assert "on by default" not in _option(out, "--no-groups-clean")
    assert "Enumerate functional groups (enumerate.groups): " in out
    assert "Build Enumerate" not in out


def test_every_off_switch_starts_do_not():
    from mace.builder import cli
    reg = cli.registry()
    seen = 0
    for kind in reg.kinds():
        p = cli._run_parser(kind, reg.specs(kind))
        assert not p.description.startswith("Build "), (kind.id, p.description)
        for a in p._actions:
            if any(o.startswith("--no-") for o in a.option_strings) and a.dest != "no_input" and \
                    a.help != argparse.SUPPRESS:
                seen += 1
                assert a.help.startswith("Do not "), (kind.id, a.option_strings, a.help)
                assert "on by default" not in a.help, (kind.id, a.help)
    assert seen >= 18
