"""U-403 (UXR-CLI-139): ``mace mcp --list-tools`` and ``mace mcp --help`` as a person reads them.

- On a terminal the list is wrapped to its width (``mace.utils.ui.wrap``), each description's continuation lines
  indented to the description column (never two spaces: a row of exactly two leading spaces is a tool's row, as
  ``tests/test_bld_cli_e2e.py`` reads the list); piped, every tool is one line as before;
- the "[plugin:...]" tag is only on a tool a site added with ``MACE_MCP_PLUGINS``, not on MACE's own modules;
- ``--help`` is MACE's help form (``mace.utils.helpfmt``): "Usage:", "Options:", "Examples:", 79 columns;
- ``docs/mcp.md`` names the Builder's group as the list prints it, "builder".

Run as subprocesses of ``mace_cli`` under a pty of 80 columns (``tests/test_uxr2_w1_ui.py``'s helper)."""
import json
import os
import subprocess
import sys
import textwrap

import pytest

import test_mcp_server as M
from test_uxr2_w1_ui import _pty_run

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the pty cases need a POSIX terminal")


def _env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ("COLORTERM", "TERM", "NO_COLOR", "FORCE_COLOR", "MACE_HOME", "COLUMNS", "MACE_MCP_PLUGINS")}
    env.update(extra)
    return env


def _mace(*args):
    return [sys.executable, str(M.MACE_CLI), "--no-banner", *args]


def _piped(root, env=None):
    r = subprocess.run(_mace("mcp", "--list-tools", "--root", str(root)), capture_output=True, text=True,
                       env=env or _env(), cwd=str(root), timeout=300)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_the_list_fits_a_terminal_of_80_columns(tmp_path):
    text, _, status = _pty_run(_mace("mcp", "--list-tools", "--root", str(tmp_path)), 80, _env(), tmp_path)
    assert status == 0, text
    lines = text.splitlines()
    assert max(len(ln) for ln in lines) <= 79, max(lines, key=len)
    rows = [ln for ln in lines if ln.startswith("  ") and not ln.startswith("   ")]
    col = {len(ln) - len(ln[2 + len(ln[2:].split(" ")[0]):].lstrip()) for ln in rows}
    assert len(col) == 1, sorted(col)
    more = [ln for ln in lines if ln.startswith("   ")]
    assert more and {len(ln) - len(ln.lstrip(" ")) for ln in more} == col, sorted(
        {len(ln) - len(ln.lstrip(" ")) for ln in more})


def test_piped_every_tool_is_one_line_without_the_module_tag(tmp_path):
    text = _piped(tmp_path)
    r = subprocess.run(_mace("mcp", "--list-tools", "--json", "--root", str(tmp_path)), capture_output=True,
                       text=True, env=_env(), cwd=str(tmp_path), timeout=300)
    names = [t["name"] for t in json.loads(r.stdout)["tools"]]
    rows = [ln for ln in text.splitlines() if ln.startswith("  ") and not ln.startswith("   ")]
    assert sorted(ln[2:].split(" ")[0] for ln in rows) == sorted(names)        # the list prints them by group
    assert not [ln for ln in text.splitlines() if ln.startswith("   ")]
    assert "[plugin:" not in text and "plugin:mace." not in text


def test_a_site_plugin_keeps_its_tag(tmp_path):
    (tmp_path / "acsite.py").write_text(textwrap.dedent('''\
        def shout(word: str):
            """Repeat a word."""
            return {"text": word.upper()}
        '''))
    text = _piped(tmp_path, _env(MACE_MCP_PLUGINS="acsite:shout", PYTHONPATH=str(tmp_path)))
    row = [ln for ln in text.splitlines() if ln.startswith("  shout ")]
    assert row and row[0].endswith("[plugin:acsite:shout]"), row


def test_the_help_page_has_maces_form(tmp_path):
    text, _, status = _pty_run(_mace("mcp", "--help"), 80, _env(), tmp_path)
    assert status == 0, text
    lines = text.splitlines()
    assert lines[0].startswith("Usage: mace mcp")
    assert "Options:" in lines and "Examples:" in lines
    assert max(len(ln) for ln in lines) <= 79, max(lines, key=len)


def test_the_guide_names_the_builder_group_as_the_list_prints_it():
    text = (M.REPO_ROOT / "docs" / "mcp.md").read_text(encoding="utf-8")
    assert "| builder | `builder_list` |" in text
    assert "| build | " not in text
