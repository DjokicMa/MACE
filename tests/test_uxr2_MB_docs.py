"""docs/mcp.md states the tool count the server lists (UXR2-MB row 7), through the real ``mace mcp`` over stdio, and
names the Builder's way in: builder_list, builder_describe and builder_run, builder_report on a read-only server."""
import re
from pathlib import Path

import test_mcp_server as M

DOC = Path(__file__).resolve().parents[1] / "docs" / "mcp.md"


def test_the_count_docs_mcp_states_is_the_servers(tmp_path):
    text = DOC.read_text(encoding="utf-8")
    m = re.search(r"The server lists (\d+) tools", text)
    assert m, "docs/mcp.md states the tool count"
    root = tmp_path / "root"
    root.mkdir()
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    try:
        tools = c.request("tools/list", {}, timeout=300)["result"]["tools"]
    finally:
        assert c.close() == 0
    assert int(m.group(1)) == len(tools), (m.group(1), len(tools))
    assert "A read-only server offers the Builder's report kinds through builder_report." in text
    assert "one tool per kind" not in text.replace("not through one tool per kind", "")
