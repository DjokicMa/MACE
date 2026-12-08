"""Every MCP tool's description is a short contract, and 1.1.6's tools keep their arguments (UXR2-MB row 5), through the
real ``mace mcp`` over stdio, under each of the three scheduler texts the job tools have (SLURM, PBS and MACE's local
queue, forced as tests/test_mcp_jobs_local.py forces them):

- every description has two to five sentences and at most 600 characters, and names no backtick, environment
  variable or source file;
- ``job_submit`` and ``job_cancel`` say in every variant that nothing is done without ``confirm: true``;
- every tool of 1.1.6 (``tests/data/mcp/tools_116.json``: ``mace mcp --list-tools --json`` at b2eb67b9e) is listed
  with the same argument names, types, defaults and required list, and every 1.1.6 enum value is still accepted.
"""
import json
import re
from pathlib import Path

import pytest

from fake_pbs import FakePbs
from fake_slurm import FakeSlurm
from test_mcp_codes import _queue_env
from test_mcp_server import Client
from test_scheduler_pbs import _env as pbs_env

OLD = Path(__file__).resolve().parent / "data" / "mcp" / "tools_116.json"
SAFETY = "Nothing is done without confirm: true; ask the user first."
SENTENCE = re.compile(r"(?<=[.!?])\s+")
ENV_VAR = re.compile(r"\b(MACE|XDG|SLURM|PBS|OMP)_[A-Z0-9_]+\b|\$[A-Z_]+")
SOURCE = re.compile(r"\b[\w/]+\.(py|js|css|toml)\b")
#: the one argument whose schema differs from 1.1.6's at bcce3f3b4, before this change: 1.1.6 gave no type (any
#: value), the tool now names the types of the page token it hands out
TYPED_SINCE_116 = {("db_search", "after", "type"): ["string", "array", "null"]}


def _env(kind, tmp_path):
    """The server's environment for one scheduler text."""
    if kind == "slurm":
        fake = FakeSlurm(tmp_path / "fs")
        env = pbs_env(tmp_path)
        env.update({k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
        env["PATH"] = f"{fake.bindir}:{env['PATH']}"
        env["MACE_GUI_TEST_HOOKS"] = "1"
        return env
    if kind == "pbs":
        return pbs_env(tmp_path, FakePbs(tmp_path / "fp"))
    env = _queue_env(tmp_path)
    (tmp_path / "site.toml").write_text('[scheduler]\nbackend = "none"\n')
    return env


@pytest.fixture(params=["slurm", "pbs", "local"])
def tools(request, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    c = Client(root, "--transport", "builtin", env=_env(request.param, tmp_path))
    c.initialize()
    try:
        listed = c.request("tools/list", {}, timeout=300)["result"]["tools"]
    finally:
        assert c.close() == 0
    return request.param, {t["name"]: t for t in listed}


def sentences(text):
    return [s for s in SENTENCE.split(text.strip()) if s]


def test_every_description_is_a_short_contract(tools):
    kind, by_name = tools
    bad = {}
    for name, t in by_name.items():
        d = t.get("description") or ""
        why = []
        if not 2 <= len(sentences(d)) <= 5:
            why.append(f"{len(sentences(d))} sentences")
        if len(d) > 600:
            why.append(f"{len(d)} characters")
        if "`" in d or ENV_VAR.search(d) or SOURCE.search(d):
            why.append("a backtick, an environment variable or a source file")
        if why:
            bad[name] = (why, d)
    assert not bad, (kind, bad)


def test_the_job_tools_say_nothing_is_done_without_confirm(tools):
    kind, by_name = tools
    for name in ("job_submit", "job_cancel"):
        assert SAFETY in by_name[name]["description"], (kind, name, by_name[name]["description"])
    cancel = by_name["job_cancel"]["description"]
    want = {"slurm": "SLURM", "pbs": "PBS", "local": "MACE's local queue"}[kind]
    assert want in cancel and want in by_name["job_status"]["description"], (kind, cancel)


def test_every_116_tool_keeps_its_arguments(tools):
    kind, by_name = tools
    old = {t["name"]: t for t in json.loads(OLD.read_text(encoding="utf-8"))["tools"]}
    assert len(old) == 30
    for name, t in old.items():
        assert name in by_name, (kind, name)
        was, now = t["inputSchema"], by_name[name]["inputSchema"]
        assert sorted(was.get("required", [])) == sorted(now.get("required", [])), (name, was, now)
        for arg, p in was.get("properties", {}).items():
            q = now["properties"].get(arg)
            assert q is not None, (name, arg)
            for key in ("type", "default", "items", "minimum", "maximum"):
                if (name, arg, key) in TYPED_SINCE_116 and key not in p:
                    assert q.get(key) == TYPED_SINCE_116[(name, arg, key)], (name, arg, q)
                    continue
                assert p.get(key) == q.get(key) or (key == "items" and _items_kept(p, q)), (name, arg, key, p, q)
            assert set(p.get("enum", [])) <= set(q.get("enum", p.get("enum", []))), (name, arg, p, q)


def _items_kept(p, q):
    """An array's items: the same type and every 1.1.6 enum value still there."""
    a, b = p.get("items") or {}, q.get("items") or {}
    return a.get("type") == b.get("type") and set(a.get("enum", [])) <= set(b.get("enum", a.get("enum", [])))
