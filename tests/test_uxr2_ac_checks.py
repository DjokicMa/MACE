"""U-406 (UXR-CLI-143): checks before previews and the words of a few answers, through the real ``mace mcp``.

- ``structure_clean`` with an unknown method is refused at once, not after "Not done: replace ..." (1.1.6 also
  answered a confirmation preview first: the error that comes first changes, not a success into a failure);
- ``job_cancel``'s preview says each id must be yours and "queued or running" (its description's words);
- ``job_submit`` refuses a malformed walltime in the preview (the GUI's ``WALLTIME_RE`` and words);
- ``deck_preflight`` with ``static_only`` answers ``"verdict": "structural check only: CRYSTAL was not run"``;
- ``mace mcp --transport sdk --check`` without the ``mcp`` package says "the mcp package is not installed" and fails.

Source of the method words: ``mace.preopt.core.method_kind``'s refusal, as ``mace preopt`` prints it (step 0)."""
import importlib.util
import os
import subprocess
import sys

import pytest

import test_mcp_server as M

DECK = "mat\nCRYSTAL\n0 0 0\n225\n5.64\n2\n11 0 0 0\n17 .5 .5 .5\nEND\n"


@pytest.fixture
def client(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "NaCl.cif").write_text(M.NACL_CIF)
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    c.root = root
    yield c
    assert c.close() == 0


def test_an_unknown_clean_method_is_refused_before_the_replace_preview(client):
    (client.root / "NaCl_preopt.cif").write_text("old")
    r = client.call("structure_clean", {"path": "NaCl.cif", "method": "bogus"})
    assert r["isError"] is True
    assert r["content"][0]["text"] == "unknown method 'bogus': use springs, gfnff, mlip:<id> or auto", r
    assert "confirmation_required" not in (r.get("structuredContent") or {})
    assert (client.root / "NaCl_preopt.cif").read_text() == "old"


def test_job_cancel_preview_says_queued_or_running(client):
    r = client.call("job_cancel", {"job_ids": ["999999999"]})
    sc = r["structuredContent"]
    assert sc["confirmation_required"] is True
    assert sc["preview"]["checks"] == "each id must be yours and queued or running; arrays by task only"
    tools = {t["name"]: t for t in client.request("tools/list")["result"]["tools"]}
    assert "yours and queued or running" in tools["job_cancel"]["description"]


def test_job_submit_refuses_a_malformed_walltime_in_the_preview(client):
    (client.root / "mat.d12").write_text(DECK)
    r = client.call("job_submit", {"paths": ["mat.d12"], "walltime": "bogus"})
    assert r["isError"] is True
    assert r["content"][0]["text"] == "walltime: a SLURM time such as 30, 2:00:00, 1-00 or 1-00:00:00", r
    ok = client.call("job_submit", {"paths": ["mat.d12"], "walltime": "2:00:00"})
    assert ok["structuredContent"]["preview"]["commands"] == ["mace submit mat.d12 --walltime 2:00:00"]


def test_a_static_preflight_says_crystal_was_not_run(client):
    (client.root / "mat.d12").write_text(DECK)
    out = client.call("deck_preflight", {"paths": ["mat.d12"], "static_only": True})["structuredContent"]
    assert out["exit_code"] == 0, out
    assert out["verdict"] == "structural check only: CRYSTAL was not run"


@pytest.mark.skipif(importlib.util.find_spec("mcp") is not None, reason="the mcp package is installed here")
def test_the_sdk_check_without_the_package(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME")}
    r = subprocess.run([sys.executable, str(M.MACE_CLI), "--no-banner", "mcp", "--transport", "sdk", "--check",
                        "--root", str(tmp_path)], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "the mcp package is not installed" in r.stdout
    assert r.stdout.rstrip().splitlines()[-1] == "FAILED"
