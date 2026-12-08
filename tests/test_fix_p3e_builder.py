"""FIX-P3e: the MLIP pre-screen's academic listing, its Save survivors setting on the CLI and MCP routes, the
license tag on its rows, a repeated pre-screen, the route it hands the pre-optimization, and the framework kinds'
long topology list and refusal codes (FIX-P3 ledger F3-02, F3-31, F3-32, F3-34, F3-40, F3-50 to F3-52, F3-54).

Independent sources (V2):
- which models are academic-only: ``mace/preopt/mlip_registry.json``'s ``academic`` entries, read here with
  ``json`` (the two MACE-OFF models), never through the code under test;
- the tag "(academic license)": the acknowledgment statement MACE shows (``mace.utils.license_ack``,
  ``ACADEMIC_STATEMENT``: "MACE tags every result made with it \"(academic license)\""); the acknowledged date:
  the ``ACADEMIC.json`` this test writes;
- row counts: the stub job's candidate set, made by construction in ``tests/test_bld_screen.py`` (``_sets``);
- the 2,404 topology names: a stub list made here (REV-P3-B m7 counted 2,404 in PORMAKE's library);
- the routes: ``mace.preopt.core.preoptimize``'s ``route`` names the surface ("cli", "gui"; MCP's tools call it
  "mcp" as ``mace/mcp_server/context.py`` does for its writes).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from test_bld_screen import (ACAD, CLI, NEEDS_ACK, REPO_ROOT, _ack, _env, _file, _index, _job, _mcp, _mlip, _reg,
                             _rows, _sets, _stubbed_cli, stub)  # noqa: F401  (stub: the stub-model fixture)

REGISTRY = REPO_ROOT / "mace" / "preopt" / "mlip_registry.json"


def _academic_ids():
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    return [m["id"] for m in data["models"] if m.get("academic")]


def _flat(text):
    return " ".join(text.split())                    # argparse wraps


def _tag():
    from mace.utils import license_ack
    return re.search(r'"(\(academic license\))"', license_ack.ACADEMIC_STATEMENT).group(1)


# --- F3-02: the academic-only models are listed only when asked (real registry, real CLI) ------------------------

def test_real_help_lists_no_academic_model_without_the_flag(tmp_path):
    ids = _academic_ids()
    assert len(ids) == 2 and all("mace-off" in i for i in ids)
    run = lambda *a: subprocess.run([sys.executable, str(CLI), "--no-banner", *a], cwd=str(tmp_path),  # noqa: E731
                                    env=_env(tmp_path), capture_output=True, text=True, timeout=300)
    plain, asked = run("build", "run", "screen.mlip", "--help"), run("build", "run", "screen.mlip", "--help",
                                                                      "--academic")
    assert plain.returncode == asked.returncode == 0, plain.stderr + asked.stderr
    for i in ids:
        assert i not in plain.stdout, f"{i} is listed without --academic"
        assert i in _flat(asked.stdout)
    assert "acesuit-mace-mpa-0-medium" in _flat(plain.stdout)


def test_mcp_schema_names_no_academic_model_and_has_no_enum():
    from mace.builder import mcp
    prop = mcp.kind_schema(mcp.cli.registry().get("screen.mlip"))["properties"]["screen_model"]
    text = json.dumps(prop)
    for i in _academic_ids():
        assert i not in text
    assert "enum" not in prop                         # an acknowledged academic model still runs (no enum locks it out)
    assert "acesuit-mace-mpa-0-medium" in prop["description"]
    assert "builder_list(academic=true)" in prop["description"]


def test_unacknowledged_academic_model_is_refused_on_cli_and_mcp(tmp_path, stub):
    job = _job(tmp_path, 3)
    p = _stubbed_cli(tmp_path, "build", "run", "screen.mlip", "--screen-job", str(job / "job.json"),
                     "--screen-model", ACAD["id"], "--no-input")
    assert p.returncode != 0
    assert NEEDS_ACK["reason"] in p.stderr + p.stdout and NEEDS_ACK["hint"] in p.stderr + p.stdout
    out = _mcp(tmp_path, "builder_run").call_tool(
        "builder_run", {"kind": "screen.mlip", "settings": {"screen_job": {"path": "job3/job.json"},
                                                            "screen_model": ACAD["id"]}})
    assert out["isError"], out
    assert NEEDS_ACK["hint"] in json.dumps(out)
    assert not (tmp_path / "materials.db").exists()


def _keys(db):
    return [json.loads(r[0]) for r in _rows(db, "SELECT settings_json FROM calculations ORDER BY calc_id")]


def test_acknowledged_academic_model_runs_and_its_rows_are_tagged_on_cli_and_mcp(tmp_path, stub):
    job = _job(tmp_path, 3)
    _ack(tmp_path)
    n = len(_sets()[3])
    db = tmp_path / "cli.db"
    p = _stubbed_cli(tmp_path, "build", "run", "screen.mlip", "--screen-job", str(job / "job.json"),
                     "--screen-model", ACAD["id"], "--db", str(db), "--no-input")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    out = _mcp(tmp_path, "builder_run").call_tool(
        "builder_run", {"kind": "screen.mlip", "settings": {"screen_job": {"path": "job3/job.json"},
                                                            "screen_model": ACAD["id"]}, "db": "mcp.db"})
    assert not out["isError"], out
    for path in (db, tmp_path / "mcp.db"):
        rows = _keys(path)
        assert len(rows) == n
        for s in rows:
            assert s["license_tag"] == _tag()
            assert s["acknowledged"] == f"{ACAD['id']} 2026-01-01T00:00:00Z"


# --- F3-32: Save survivors, one setting on every route (CLI and MCP here; the GUI in tests/gui) ------------------

def test_cli_saves_into_the_folder_database_by_default_and_not_when_off(tmp_path, stub):
    job = _job(tmp_path, 3)
    n = len(_sets()[3])
    on = tmp_path / "on"
    on.mkdir()
    p = _stubbed_cli(on, "build", "run", "screen.mlip", "--screen-job", str(job / "job.json"), "--no-input")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert _rows(on / "materials.db", "SELECT COUNT(*), MIN(code) FROM calculations")[0] == (n, "mlip")
    off = tmp_path / "off"
    off.mkdir()
    p = _stubbed_cli(off, "build", "run", "screen.mlip", "--screen-job", str(job / "job.json"), "--no-screen-save",
                     "--no-input")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert not (off / "materials.db").exists()
    assert "Saved" not in p.stdout and "index.jsonl" in p.stdout


def test_mcp_saves_into_the_served_database_by_default_and_not_when_off(tmp_path, stub):
    _job(tmp_path, 3)
    n = len(_sets()[3])
    tool = _mcp(tmp_path, "builder_run")
    out = tool.call_tool("builder_run", {"kind": "screen.mlip", "settings": {"screen_job": {"path": "job3/job.json"}}})
    assert not out["isError"], out
    assert _rows(tmp_path / "materials.db", "SELECT COUNT(*) FROM calculations")[0][0] == n
    (tmp_path / "materials.db").unlink()
    out = tool.call_tool("builder_run", {"kind": "screen.mlip", "settings": {"screen_job": {"path": "job3/job.json"},
                                                                          "screen_save": False}})
    assert not out["isError"], out
    fin = out["structuredContent"]["on_finish"]
    assert fin["saved"] == [] and fin["db"] is None and "index.jsonl" in fin["note"]
    assert not (tmp_path / "materials.db").exists()


# --- F3-34: a repeated pre-screen adds no second row ----------------------------------------------------------------

def test_on_finish_twice_adds_no_rows(tmp_path, stub):
    from mace.builder import screen as S
    from mace.database.materials import MaterialDatabase
    job = _job(tmp_path, 3)
    reg = _reg()
    db = tmp_path / "materials.db"
    MaterialDatabase(str(db), ase_db_path=str(tmp_path / "structures.db"))
    counts = []
    outs = []
    for _ in range(2):
        built = _mlip(reg, job / "job.json")
        outs.append(S.on_finish({"report": built.report}, built.info["record"], db=str(db), lock=None))
        counts.append((_rows(db, "SELECT COUNT(*) FROM calculations")[0][0],
                       _rows(db, "SELECT COUNT(*) FROM properties")[0][0]))
    n = len([x for x in _index(built.report) if x["status"] == "screened"])
    assert counts[0] == counts[1] and counts[0][0] == n
    assert len(outs[1]["saved"]) == 0 and len(outs[1]["already"]) == n
    assert {s["calc_id"] for s in outs[1]["already"]} == {s["calc_id"] for s in outs[0]["saved"]}


# --- F3-52: the pre-optimization is told the caller's route -----------------------------------------------------------

class _Task:
    cancel_requested = False


class _Manager:
    def progress(self, *a, **k):
        pass


def test_the_route_handed_to_preoptimize_is_the_callers(tmp_path, stub, monkeypatch):
    from mace.builder import cli
    from mace.gui import tasks
    from mace.mcp_server.context import ServerConfig, ToolContext
    from mace.preopt import core
    job = _job(tmp_path, 3)
    reg = _reg()
    seen = []
    real = core.preoptimize

    def spy(atoms, method="springs", **kw):
        seen.append(kw.get("route"))
        return real(atoms, method, **kw)
    monkeypatch.setattr(core, "preoptimize", spy)
    for ctx, route in ((cli.CliCtx(), "cli"), (tasks.InlineCtx(_Task(), _Manager()), "gui"),
                       (ToolContext(ServerConfig(root=tmp_path)), "mcp")):
        seen.clear()
        reg.run(reg.get("screen.mlip"), values={"screen.job": _file(job / "job.json")}, ctx=ctx)
        assert seen and set(seen) == {route}, (route, seen)


# --- F3-51: rank given a job says what it needs ------------------------------------------------------------------

def test_rank_of_a_job_says_it_needs_an_mlip_screen_index(tmp_path, stub):
    from mace.core.refusal import RefusedError
    job = _job(tmp_path, 3)
    reg = _reg()
    with pytest.raises(RefusedError) as e:
        reg.run(reg.get("screen.rank"), values={"rank.screen": _file(job / "job.json")})
    reason = e.value.refusals[0].reason
    assert "MLIP pre-screen" in reason and "is not an enumeration job" not in reason


# --- F3-40: a long topology list keeps the help short and names its count -------------------------------------------

_FW_CHILD = """
import runpy, sys
sys.path[:0] = [{repo!r}]
from mace.builder import frameworks as F
names = ["t%04d" % k for k in range(2404)]
F._tables = lambda: {{"topologies": names, "nodes": {{}}, "blocks": {{}}, "pormake": "stub"}}
sys.argv = [{cli!r}, "--no-banner", "build", "run", "framework.build", "--help"]
runpy.run_path({cli!r}, run_name="__main__")
"""


def test_a_long_topology_list_keeps_the_help_short(tmp_path):
    code = _FW_CHILD.format(repo=str(REPO_ROOT), cli=str(CLI))
    p = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=_env(tmp_path), capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-3000:]
    assert len(p.stdout.encode("utf-8")) < 4000, len(p.stdout.encode("utf-8"))
    assert "t0001" not in p.stdout
    assert "2,404 topologies" in _flat(p.stdout)


# --- F3-54: an enumeration skips a refusal by its code, never by its first words -----------------------------------

def test_skippable_compares_the_refusal_codes():
    from mace.builder import frameworks as F
    one = F._refused({"ok": False, "code": "R-fw-1", "fields": {"t": "tbo", "n": 2}})
    assert one.refusals[0].reason.startswith("Topology ")          # R-fw-1 starts as EDGE_COUNT does
    assert not F._skippable(one)
    edges = F._refused({"ok": False, "code": "edge_count", "fields": {"t": "tbo", "n": 2}})
    assert F._skippable(edges)


def test_build_list_json_names_no_academic_model(tmp_path):
    # the same listing MCP's builder_list gives without academic=true (one filter for the three routes)
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", "build", "list", "--json"], cwd=str(tmp_path),
                       env=_env(tmp_path), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-3000:]
    for i in _academic_ids():
        assert i not in p.stdout, f"{i} is in mace build list --json"
    # a commercial-safe model stays listed (the registry's default, read with json; the GUI twin checks the same)
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    safe = next(m["id"] for m in data["models"] if m.get("default") and not m.get("academic"))
    kind = next(k for k in json.loads(p.stdout)["kinds"] if k["id"] == "screen.mlip")
    choices = [c["value"] for f in kind["form"]["fields"] if f.get("key") == "screen.model" for c in f["choices"]]
    assert safe in choices, choices
    # MCP's listing in the same environment as the CLI's (its XDG data folder says whether an engine such as PORMAKE
    # is set up, so the test's own process, where one may be, lists another availability)
    code = (f"import json, sys; sys.path.insert(0, {str(REPO_ROOT)!r}); from mace.builder import mcp; "
            "print(json.dumps(mcp.builder_list(full=True)))")
    m = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=_env(tmp_path), capture_output=True,
                       text=True, timeout=300)
    assert m.returncode == 0, m.stderr[-3000:]
    assert json.loads(p.stdout)["kinds"] == json.loads(m.stdout)["kinds"]
