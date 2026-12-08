"""docs/cli.md's "Commands by group" tables say what `mace --help` says.

`tests/test_cli_groups.py::test_docs_cli_follows_the_groups` compares the group headings and the command names
of each table; this file compares the text: the second cell of each command's row is the one-liner `mace --help`
prints for it (the registry's text, COMMAND_GROUPS in mace_cli), word for word. The help is the real `mace_cli`
run in a subprocess, with a wide COLUMNS so no one-liner is wrapped.
"""
import re

from helpers import REPO_ROOT, minimal_env, run_mace

DOC = (REPO_ROOT / "docs" / "cli.md").read_text(encoding="utf-8")


def _help_oneliners(tmp_path):
    r = run_mace("--help", cwd=tmp_path, env=minimal_env(COLUMNS="1000"), stdin=None, timeout=120)
    assert r.returncode == 0, r.stderr
    text = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout)
    start = text.index("Commands, grouped from")
    end = text.index("\nWhich command shows my jobs?")
    out = {}
    for m in re.finditer(r"^  ([a-z0-9]+) {2,}(\S.*?)\s*$", text[start:end], re.M):
        out.setdefault(m.group(1), m.group(2))
    return out


def _doc_rows():
    start = DOC.index("\n## Commands by group\n")
    end = DOC.index("\n## Command reference\n")
    return re.findall(r"^\| `mace ([a-z0-9]+)` \| (.*?) \| .*\|$", DOC[start:end], re.M)


def test_each_row_says_the_one_liner_mace_help_prints(tmp_path):
    helps = _help_oneliners(tmp_path)
    rows = _doc_rows()
    assert len(rows) >= 40 and len(helps) >= 40
    assert sorted(c for c, _ in rows) == sorted(helps)
    for command, cell in rows:
        assert cell == helps[command], f"mace {command}: docs/cli.md says {cell!r}, mace --help {helps[command]!r}"
