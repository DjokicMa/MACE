"""The MCP tool ``setup_next_options``: what each code can run after a finished run, as ``mace next --list --json``
lists it (decision 40; rounds 67, 68: one listing on the CLI, GUI Setup and MCP).

The tool goes through the real server (``mace_cli mcp`` over stdio, ``test_mcp_server.Client``); the CLI side is
``mace_cli next --list --json`` in a child process on the same run. A refused row carries the CLI's reason, which
names its remedy (``codes.handoff.RESTART_NEEDS_SAME_CODE``: "run an SP in CRYSTAL first"). Runs: QE's committed pw.x
relax of diamond (``tests/data/qe``, staged with ``test_codes_qe_read.stage``) with the record its single setup writes
(``route_parity.parent_run``), PL-HP1's LAMMPS OPT of diamond and the suite's CRYSTAL23 OPT of diamond
(examples/suite/2-dense-3d/diamond/OPT/diamond_opt.{d12,out.xz}).
Without ASE the QE and LAMMPS rows say so (an optional reader); the comparison holds either way."""
import json
import lzma
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import route_parity as R
from conftest import REPO_ROOT
from test_mcp_server import Client

MACE_CLI = REPO_ROOT / "mace_cli"
DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT"
TIMEOUT = 300


def _has_ase():
    try:
        import ase  # noqa: F401
    except ImportError:
        return False
    return True


def _env(tmp_path):
    site = tmp_path / "site.toml"
    if not site.exists():
        site.write_text("", encoding="utf-8")
    (tmp_path / "home").mkdir(exist_ok=True)
    return {"MACE_SITE_CONFIG": str(site), "MACE_NO_BANNER": "1", "MACE_SITE_GROUP_CONFIG": "none",
            "MACE_MODULES_NO_PROFILE": "1", "MACE_DEV_FAKE_CODES": "0", "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg"), "XDG_CACHE_HOME": str(tmp_path / "cache"),
            "XDG_STATE_HOME": str(tmp_path / "state")}


def _cli(tmp_path, *args, cwd):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR")}
    env.update(_env(tmp_path), MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=TIMEOUT)


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "root"
    (r / "cry").mkdir(parents=True)
    (r / "cry" / "diamond_opt.out").write_bytes(lzma.decompress((DIAMOND / "diamond_opt.out.xz").read_bytes()))
    shutil.copyfile(DIAMOND / "diamond_opt.d12", r / "cry" / "diamond_opt.d12")
    if _has_ase():
        qe = R.parent_run("qe", "set", "OPT", 3, tmp_path / "parents" / "qe")
        shutil.copytree(qe.out.parent, r / "qe", ignore=shutil.ignore_patterns("parent-writer"))
        R.parent_run("lammps", "default", "OPT", 3, r / "lmp")
    return r


@pytest.fixture
def server(root, tmp_path):
    c = Client(root, "--transport", "builtin", env=_env(tmp_path))
    c.initialize()
    yield c
    assert c.close() == 0


def _ok(r):
    assert not r["isError"], r["content"][0]["text"]
    return r["structuredContent"]


def _runs(root):
    out = ["cry/diamond_opt.out"]
    if _has_ase():
        out += ["qe/F04_diamond_relax.pwo", "lmp/job.log"]
    return out


def test_setup_next_options_is_mace_next_s_listing(server, root, tmp_path):
    for rel in _runs(root):
        sc = _ok(server.call("setup_next_options", {"run": rel}))
        cli = _cli(tmp_path, "next", "--list", "--json", rel, cwd=root)
        assert cli.returncode == 0, cli.stderr
        want = json.loads(cli.stdout)
        assert {k: sc[k] for k in want} == want, rel
        assert sc["path"] == rel
        assert sc["rows"][0]["parent"] and sc["rows"][0]["code"] == want["code"]
        for r in sc["rows"]:
            assert r["offered"] == (not r["reason"]), r


def test_a_refusal_carries_its_reason_and_remedy(server, root, tmp_path):
    if not _has_ase():
        pytest.skip("the QE run's record is written by the QE writer, which needs ASE")
    from mace.codes import handoff
    sc = _ok(server.call("setup_next_options", {"run": "qe/F04_diamond_relax.pwo"}))
    band = next(r for r in sc["rows"] if r["code"] == "crystal" and r["kind"] == "BAND")
    assert not band["offered"]
    assert band["reason"] == handoff.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child="CRYSTAL", parent="QE")
    sp = next(r for r in sc["rows"] if r["code"] == "crystal" and r["kind"] == "SP")
    assert sp["offered"] and sp["route"] == "handoff"
    assert "setup_code_write" in sc["next"] and "mace next" in sc["next"]


def test_not_a_run_is_refused_with_the_cli_s_text(server, root, tmp_path):
    from mace.codes import next as code_next
    (root / "notes.txt").write_text("not a run\n", encoding="utf-8")
    r = server.call("setup_next_options", {"run": "notes.txt"})
    assert r["isError"], r
    assert code_next.NOT_A_RUN.format(name="notes.txt") in r["content"][0]["text"]
    cli = _cli(tmp_path, "next", "--list", "notes.txt", cwd=root)
    assert cli.returncode == 2 and code_next.NOT_A_RUN.format(name="notes.txt") in cli.stderr


def test_tools_list_names_the_tool(server):
    tools = {t["name"]: t for t in server.request("tools/list")["result"]["tools"]}
    t = tools["setup_next_options"]
    assert t["annotations"]["readOnlyHint"] is True
    assert t["inputSchema"]["required"] == ["run"]
