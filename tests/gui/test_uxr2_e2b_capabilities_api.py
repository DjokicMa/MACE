"""The Cluster view's capabilities answer (``/api/cluster/capabilities``) names the tabs this site can fill
(``views``) and the site's scheduler (``scheduler``): SLURM's node, limit and start views only where SLURM answers;
on a PBS site and with ``[scheduler] backend = "none"`` only Storage. The page draws only those tabs, so the
"No SLURM on this machine (sinfo not found)" answer of the other four is never shown there."""
import json
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "cluster"))
from cluster_fixtures import fake  # noqa: E402
from fake_pbs import FakePbs  # noqa: E402
from test_scheduler_pbs import _env as pbs_env  # noqa: E402

SLURM_VIEWS = ["overview", "nodes", "fit", "storage", "limits"]


def _caps(tmp_path, env):
    root = tmp_path / "proj"
    root.mkdir()
    env = {k: v for k, v in env.items() if k not in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME")}
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", **env)
    try:
        st, _, caps = U.req(base, "api/cluster/capabilities")
        assert st == 200, caps
        routes = {r: U.req(base, f"api/cluster/{r}")[0] for r in ("overview", "nodes", "limits", "quotas")}
        return caps, routes
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def test_pbs_site_has_the_storage_view_only(tmp_path):
    fp = FakePbs(tmp_path / "fp")
    caps, routes = _caps(tmp_path, pbs_env(tmp_path / "site", fp))
    assert caps["views"] == ["storage"] + (["software"] if caps["software"] else []), caps
    assert caps["scheduler"] == "pbs", caps
    assert "sinfo not found" not in json.dumps(caps)
    assert routes["quotas"] == 200


@pytest.mark.parametrize("queue", ["usable", "unusable"])
def test_no_scheduler_has_the_storage_view_only(tmp_path, queue):
    """The site's word is the backend it names, whether or not MACE's local queue can run here."""
    q = str(tmp_path / "q") if queue == "usable" else "/dev/null/mace-local-queue"
    env = pbs_env(tmp_path / "site", None, site_text='[scheduler]\nbackend = "none"\n', MACE_LOCAL_QUEUE_DIR=q)
    caps, routes = _caps(tmp_path, env)
    assert caps["views"] == ["storage"] + (["software"] if caps["software"] else []), caps
    assert caps["scheduler"] == "none", caps
    assert "sinfo not found" not in json.dumps(caps)


def test_slurm_site_keeps_every_view(tmp_path):
    fs = fake(tmp_path)
    env = {k: v for k, v in fs.env.items() if k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG",
                                                    "FAKE_SLURM_HOOK_LOG", "USER", "LOGNAME")}
    env.update(HOME=str(tmp_path), MACE_SITE_CONFIG="none")
    caps, routes = _caps(tmp_path, env)
    assert caps["views"] == SLURM_VIEWS + (["software"] if caps["software"] else []), caps
    assert caps["scheduler"] == "slurm", caps
    assert all(st == 200 for st in routes.values()), routes
