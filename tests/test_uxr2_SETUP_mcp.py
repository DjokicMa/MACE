"""MCP ``install_status`` over the real ``mace mcp`` stdio server: read-only, its answer is ``mace setup list
--json``'s, and its closed schema refuses any other argument before anything runs.

The server and the command line run in the same home of their own (``setup_env``), so both read the same records.
"""
import ast
import json
import sys

import pytest

from helpers import REPO_ROOT
from test_mcp_server import Client
from test_uxr2_SETUP_status import DROP, PAGES, SENTINELS, listed, setup_env

TOOL = REPO_ROOT / "mace" / "mcp_server" / "tools" / "install.py"


def _client(tmp_path, *args, env=None):
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    c = Client(root, "--transport", "builtin", *args, env=env or setup_env(tmp_path))
    c.initialize()
    return c


def _tools(c):
    return {t["name"]: t for t in c.request("tools/list", {}, timeout=300)["result"]["tools"]}


def test_listed_read_only_with_and_without_read_only(tmp_path):
    for args in ((), ("--read-only",)):
        c = _client(tmp_path, *args)
        try:
            tool = _tools(c)["install_status"]
        finally:
            assert c.close() == 0
        assert tool["annotations"]["readOnlyHint"] is True, tool
        assert set(tool["inputSchema"]["properties"]) == {"page", "recheck", "academic"}, tool
        assert tool["inputSchema"]["additionalProperties"] is False
        assert tool["inputSchema"]["properties"]["page"]["enum"] == PAGES
        assert "installs, downloads and acknowledges nothing" in tool["description"]


@pytest.mark.parametrize("academic", [False, True])
def test_the_answer_is_mace_setup_list_json(tmp_path, monkeypatch, academic):
    # the server's environment starts from this process's (test_mcp_server._env): without the variables setup_env
    # drops (the session's MACE_QE_PSEUDO_ROOT among them), it reads the same records as the command line
    for k in DROP:
        monkeypatch.delenv(k, raising=False)
    env = setup_env(tmp_path)
    c = _client(tmp_path, env=env)
    try:
        got = c.call("install_status", {"academic": True} if academic else {})
        page = c.call("install_status", {"page": "python"})
    finally:
        assert c.close() == 0
    assert got["isError"] is False, got
    assert got["structuredContent"] == listed(tmp_path, *(["--academic"] if academic else []), env=env)
    assert page["structuredContent"] == listed(tmp_path, "--page", "python", env=env)


BAD = [{"items": ["pymatgen"]}, {"install": True}, {"install": "pymatgen"}, {"page": "/tmp/x"},
       {"page": "https://example.org/x.whl"}, {"page": "pymatgen<2027;x"}, {"path": "./x"},
       {"page": "python", "items": ["pymatgen<2027;touch x"]}]


@pytest.mark.parametrize("args", BAD, ids=[json.dumps(a) for a in BAD])
def test_any_other_argument_is_refused_by_the_schema(tmp_path, args):
    c = _client(tmp_path)
    try:
        r = c.call("install_status", args)
    finally:
        assert c.close() == 0
    assert r["isError"] is True, r
    text = r["content"][0]["text"]
    assert "unknown argument" in text or "page: one of mlip, builder, python, programs, access" in text, text
    assert "rows" not in (r.get("structuredContent") or {}), r


def test_no_key_value_in_the_answer(tmp_path):
    env = setup_env(tmp_path, MP_API_KEY=SENTINELS[0], HF_TOKEN=SENTINELS[1])
    c = _client(tmp_path, env=env)
    try:
        got = c.call("install_status", {"page": "access"})
    finally:
        assert c.close() == 0
    blob = json.dumps(got)
    assert not [s for s in SENTINELS if s in blob]
    rows = {r["id"]: r for r in got["structuredContent"]["rows"]}
    assert rows["materials-project-key"]["state"] == "found"


def test_the_tool_module_imports_only_the_standard_library():
    tree = ast.parse(TOOL.read_text(encoding="utf-8"))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert names and names <= set(sys.stdlib_module_names) | {"__future__"}, names
    from mace.mcp_server.tools import AREAS, install
    from mace.setup import status
    assert "install" in AREAS and tuple(install.PAGES) == status.PAGES
