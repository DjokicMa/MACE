"""The Builder's MCP answers (U-066, U-400 b, c, d, h), through the real ``mace mcp`` over stdio:

- ``builder_list`` answers a short index by default (id, title, group, available, reason, license per kind);
  ``kind`` gives one kind's whole entry with its form and ``full`` every entry, equal to ``mace build list --json``;
- refusals in the tool's words: ``builder_show``'s "(give the argument db)" and "nope.cif does not exist"; a kind that
  builds on a structure takes ``path`` and says "<title> needs a structure: give path"; a setting's key named as
  the tool's argument (``tube_m``, ``screen_job``), the "does not apply" sentence as what the argument is not used
  with. The command line keeps its flags.

Sources of the expected values: the brief's sentences; the kinds and the manifest from ``mace build list --json`` run
here; the nanotube's type default from the registry's spec."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import test_mcp_server as M

REPO = Path(__file__).resolve().parents[1]
INDEX = {"id", "title", "group", "available", "reason", "license"}


@pytest.fixture
def client(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    c.root = root
    yield c
    assert c.close() == 0


def _call(c, tool, args):
    r = c.request("tools/call", {"name": tool, "arguments": args}, timeout=600)
    assert "result" in r, r
    return r["result"]


def _text(res):
    return res["content"][0]["text"]


def _json(res):
    assert not res.get("isError"), res
    return res.get("structuredContent") or json.loads(_text(res))


def _list_json(root):
    env = M._env()
    p = subprocess.run([sys.executable, str(M.MACE_CLI), "--no-banner", "build", "list", "--json"], cwd=root, env=env,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_builder_list_answers_the_index(client):
    res = _call(client, "builder_list", {})
    assert len(_text(res)) < 40000
    got = _json(res)
    man = _list_json(client.root)
    assert [k["id"] for k in got["kinds"]] == [k["id"] for k in man["kinds"]]
    for k, full in zip(got["kinds"], man["kinds"]):
        assert set(k) == INDEX, k
        assert k["available"] == full["available"]
        lic = full["license"]
        assert k["license"] == (f"{lic['verdict']} {lic['tag']}" if lic["tag"] else lic["verdict"]), (k, lic)
        assert k["reason"] == (full["refusals"][0]["reason"] if full["refusals"] else "")
    assert got["groups"] == man["groups"]


def test_builder_list_kind_and_full(client):
    man = _list_json(client.root)
    one = _json(_call(client, "builder_list", {"kind": "nano.tube"}))
    assert [k["id"] for k in one["kinds"]] == ["nano.tube"]
    (want,) = [k for k in man["kinds"] if k["id"] == "nano.tube"]
    assert one["kinds"][0] == want and one["kinds"][0]["form"]["fields"]
    assert _json(_call(client, "builder_list", {"full": True})) == man


def test_builder_show_words(client):
    res = _call(client, "builder_show", {"target": "nope.cif"})
    assert res.get("isError") and _text(res).startswith("nope.cif does not exist"), res
    res = _call(client, "builder_show", {"target": "MgO_rocksalt"})
    assert res.get("isError") and "(give the argument db)" in _text(res) and "--db" not in _text(res), res


def test_a_kind_on_a_structure_requires_path(client):
    assert "path" in _json(_call(client, "builder_describe", {"kind": "topology.identify"}))["takes"]
    assert "path" not in _json(_call(client, "builder_describe", {"kind": "nano.tube"}))["takes"]
    res = _call(client, "builder_run", {"kind": "topology.identify"})
    assert res.get("isError") and "path" in _text(res), res
    from mace.builder import mcp
    from mace.mcp_server.context import ToolError
    with pytest.raises(ToolError) as e:
        mcp._run_tool(None, "topology.identify", {})
    assert str(e.value) == "Identify topology (RCSR) needs a structure: give path"


def test_setting_keys_are_the_tools_arguments(client):
    from mace.builder import default_registry
    reg = default_registry()
    (kind,) = [s.default for s in reg.specs(reg.get("nano.tube")) if s.key == "tube.kind"]
    res = _call(client, "builder_run", {"kind": "nano.tube", "settings": {"tube_n": 4, "tube_m": 4}})
    # one of the refusals (without ase the kind's own "needs the Python package ase" comes first)
    assert res.get("isError") and f"tube_m is not used with tube_kind {kind}" in res["structuredContent"]["refusals"], res
    assert "'tube.m'" not in _text(res) and "does not apply to Builder" not in _text(res)
    res = _call(client, "builder_run", {"kind": "screen.mlip", "settings": {"screen_job": {"path": "nope"}}})
    assert res.get("isError"), res
    first = _text(res).split("\n")[0]
    assert "'screen.job'" not in first and "screen.job" not in first, first


def test_the_command_line_keeps_its_flags(tmp_path):
    env = M._env()
    p = subprocess.run([sys.executable, str(M.MACE_CLI), "--no-banner", "build", "show", "MgO_rocksalt"], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 2 and "give --db PATH" in p.stderr, p.stderr
