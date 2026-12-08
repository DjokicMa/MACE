"""U-396 (UXR-CLI-131): the ``instructions`` of ``initialize`` name only tools that exist, through the real
``mace mcp`` over stdio. The text was copied from ``docs/mcp.md``'s "typical session" paragraph; it also says that
the server sets up Quantum ESPRESSO and LAMMPS inputs, builds structures, runs analyses and quick calculations."""
import re

import pytest

import test_mcp_server as M

# a tool name as the instructions write it: lower case words joined by "_"
TOOL_WORD = re.compile(r"(?<![\w/.:-])[a-z][a-z0-9]*(?:_[a-z0-9]+)+(?![\w/-])")


@pytest.fixture
def started(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    c = M.Client(root, "--transport", "builtin")
    init = c.initialize()["result"]
    tools = [t["name"] for t in c.request("tools/list")["result"]["tools"]]
    yield init["instructions"], tools
    assert c.close() == 0


def test_every_tool_the_instructions_name_is_listed(started):
    text, tools = started
    named = TOOL_WORD.findall(text)
    assert len(named) >= 10, named
    assert [n for n in named if n not in tools] == []


def test_the_instructions_say_what_else_the_server_does(started):
    text, _ = started
    for words in ("setup_d12_preview", "setup_d12_write", "Quantum ESPRESSO", "LAMMPS", "setup_code_preview",
                  "setup_next_options", "builder_list", "calc_run", "analysis_pxrd"):
        assert words in text, words
