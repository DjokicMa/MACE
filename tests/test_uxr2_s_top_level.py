"""U-234, U-233, U-235, U-236, U-243: the top level of ``mace`` (UXR2-s rows 3, 4, 5, 6, 11).

- An unknown command is named in one sentence with the nearest commands (at most three), exit 2; the
  top-level parser is called "mace".
- ``mace help --help`` lists the groups from the registry (``COMMAND_GROUPS``): every command once.
- ``mace version``: "MACE <version>" and "Codes: <every registered code's product name> (mace codes)";
  ``mace --version`` stays "MACE v<version>".
- ``mace --no-banner credits`` prints the development team.
- ``mace help site`` is ``mace site --help`` (the module's page; no curated copy in ``mace_cli``).

Every case runs ``mace_cli`` as a subprocess.
"""
import json
import re
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env


def _mace(tmp_path, *args):
    p = subprocess.run([sys.executable, str(MACE_CLI), *args], cwd=str(tmp_path),
                       env=mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester", COLUMNS="80"),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    return p


def _registry(tmp_path):
    code = ("import importlib.machinery, importlib.util, json\n"
            f"loader = importlib.machinery.SourceFileLoader('mace_cli_mod', {str(MACE_CLI)!r})\n"
            "spec = importlib.util.spec_from_loader('mace_cli_mod', loader)\n"
            "m = importlib.util.module_from_spec(spec)\n"
            "loader.exec_module(m)\n"
            "from mace import codes\n"
            "print(json.dumps({'groups': [[k, t, [e[0] for e in es]] for k, t, p, es in m.COMMAND_GROUPS],"
            " 'version': m.__version__,"
            " 'products': [codes.entry(n).display_name for n in codes.names(include_dev=False)]}))\n")
    p = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=mace_env(tmp_path),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("word, sentence", [
    ("convrt", "mace: unknown command 'convrt'. Did you mean convert or recover? mace help lists the commands."),
    ("zzqqxx", "mace: unknown command 'zzqqxx'. mace help lists the commands."),
])
def test_an_unknown_command_is_named_with_the_nearest_ones(tmp_path, word, sentence):
    p = _mace(tmp_path, "--no-banner", word)
    assert p.returncode == 2, p.stderr
    assert p.stderr.strip() == sentence, p.stderr
    assert "invalid choice" not in p.stderr and "usage:" not in p.stderr


def test_the_top_level_parser_is_called_mace(tmp_path):
    p = _mace(tmp_path, "--no-banner", "--help")
    assert p.returncode == 0
    assert p.stdout.startswith("Usage: mace ["), p.stdout[:200]


def test_the_groups_of_mace_help_come_from_the_registry(tmp_path):
    reg = _registry(tmp_path)
    p = _mace(tmp_path, "help", "--help")
    assert p.returncode == 0, p.stderr
    block = p.stdout[p.stdout.index("Groups:\n"):]
    block = block[:block.index("\n\n")]
    listed = {}
    key = None
    for line in block.splitlines()[1:]:
        m = re.match(r"^  (\S+) +(.*)$", line)
        if m and line[2] != " ":
            key, text = m.group(1), m.group(2)
            listed[key] = text
        else:
            listed[key] += " " + line.strip()
        assert len(line) <= 79, line
    assert list(listed) == [g[0] for g in reg["groups"]], listed
    for key, title, names in reg["groups"]:
        title_part, _, names_part = listed[key].partition(": ")
        assert title_part == title, (key, listed[key])
        assert [n.strip() for n in names_part.split(",")] == names, (key, listed[key])


def test_mace_version_names_the_version_and_the_codes(tmp_path):
    reg = _registry(tmp_path)
    p = _mace(tmp_path, "version")
    assert p.returncode == 0, p.stderr
    lines = [x.strip() for x in p.stdout.splitlines() if x.strip()]
    assert f"MACE {reg['version']}" in lines, p.stdout
    assert f"Codes: {', '.join(reg['products'])} (mace codes)" in lines, p.stdout
    assert "CRYSTAL Support" not in p.stdout and "Version:" not in p.stdout


def test_mace_dash_dash_version_is_unchanged(tmp_path):
    reg = _registry(tmp_path)
    p = _mace(tmp_path, "--version")
    assert p.returncode == 0 and p.stdout.strip() == f"MACE v{reg['version']}", p.stdout


@pytest.mark.parametrize("argv", [("--no-banner", "credits"), ("credits", "--no-banner")])
def test_credits_without_the_banner_prints_the_team(tmp_path, argv):
    p = _mace(tmp_path, *argv)
    assert p.returncode == 0, p.stderr
    assert "Marcus Djokic" in p.stdout, p.stdout


def test_mace_help_site_is_mace_site_help(tmp_path):
    a = _mace(tmp_path, "help", "site")
    b = _mace(tmp_path, "site", "--help")
    assert a.returncode == b.returncode == 0, (a.stderr, b.stderr)
    assert a.stdout == b.stdout
    assert "Usage: mace site" in a.stdout and "LSF and SGE/UGE arrive in MACE 1.2.1" in " ".join(a.stdout.split())


def test_a_refusal_is_wrapped_on_a_terminal_and_unchanged_in_a_pipe(tmp_path):
    import fcntl
    import os
    import pty
    import struct
    import termios
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 60, 0, 0))
    env = mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester")
    env.pop("COLUMNS", None)
    p = subprocess.Popen([sys.executable, str(MACE_CLI), "--no-banner", "convrt"], cwd=str(tmp_path), env=env,
                         stdin=subprocess.DEVNULL, stdout=slave, stderr=slave)
    os.close(slave)
    buf = b""
    while True:
        try:
            chunk = os.read(master, 65536)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
    os.close(master)
    assert p.wait(120) == 2
    lines = [x for x in buf.decode(errors="replace").replace("\r", "").splitlines() if x.strip()]
    assert len(lines) > 1 and all(len(x) <= 60 for x in lines), lines
    assert " ".join(" ".join(lines).split()) == ("mace: unknown command 'convrt'. Did you mean convert or recover? "
                                                 "mace help lists the commands."), lines
