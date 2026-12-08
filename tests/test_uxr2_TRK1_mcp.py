"""MCP's job_submit follows the command line's default (UXR2-TRK1, C3-810): `mace submit` records each job in
./materials.db unless --no-track, so the tool gains ``record`` (default true; false passes --no-track), and
``track`` keeps its meaning (true passes --track: the queue manager writes the job scripts and resubmits failed
jobs). Through the real server over stdio (``mace_cli mcp``, ``test_mcp_server.Client``) under the fake SLURM;
the preview (no confirm) names the command and runs none."""
from fake_slurm import FakeSlurm
from test_mcp_jobs_local import DECK, _tools
from test_mcp_server import Client
from test_scheduler_pbs import _env as pbs_env


def _client(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "mat.d12").write_text(DECK)
    fake = FakeSlurm(tmp_path / "fs")
    env = pbs_env(tmp_path)
    env.update({k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
    env["PATH"] = f"{fake.bindir}:{env['PATH']}"
    c = Client(root, "--transport", "builtin", env=env)
    c.initialize()
    return c, fake


def test_job_submit_records_by_default_and_record_false_passes_no_track(tmp_path):
    c, fake = _client(tmp_path)
    try:
        schema = _tools(c)["job_submit"]["inputSchema"]["properties"]
        assert schema["record"]["type"] == "boolean" and schema["record"]["default"] is True
        commands = {}
        for name, args in (("default", {}), ("record", {"record": True}), ("unrecorded", {"record": False}),
                           ("track", {"track": True})):
            sc = c.call("job_submit", {"paths": ["mat.d12"], **args})["structuredContent"]
            assert sc["confirmation_required"] is True, sc
            commands[name] = sc["preview"]["commands"]
        assert commands["default"] == commands["record"] == ["mace submit mat.d12"]
        assert commands["unrecorded"] == ["mace submit mat.d12 --no-track"]
        assert commands["track"] == ["mace submit mat.d12 --track"]
        assert fake.calls("sbatch") == []
    finally:
        assert c.close() == 0


def test_the_description_says_what_record_and_track_do(tmp_path):
    c, _ = _client(tmp_path)
    try:
        desc = _tools(c)["job_submit"]["description"]
        assert "record (default true) records each job in materials.db" in desc
        assert "track also resubmits failed jobs" in desc
    finally:
        assert c.close() == 0
