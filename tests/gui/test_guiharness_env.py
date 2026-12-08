"""The browser harness keeps the runner's own folders out of a test's server (RF456-R3-2; Marcus, round 206, 19a:
an EPINET guard test may record an academic-use acknowledgment in a scratch test HOME only).

guiharness.env() gives a test's server and children XDG folders under the test's xdg. A MACE_* variable of the
runner's environment that names a folder or file MACE writes (the config folder and its licenses/, the GUI's state
and File History, the queue's state, a workflow's context and database, the GUI's restart file) would send those
writes to the runner's own folders, so env() leaves each out; a test that names its own passes it in **extra. The
harness also checks that the runner's config folder gains no acknowledgment while GUI tests run."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H

# every MACE_* variable the product reads as a folder or file it writes (grep of mace/ and mace_cli at a75ee6471):
# license_ack.config_dir and rcsr.config_dir; appwindow.cache_dir, cache.state_dir and managed.state_dir;
# history.py; budget.state_dir and local.queue_dir; local.completion_db; update_gui's restart file
RUNNER_FOLDERS = ("MACE_CONFIG_DIR", "MACE_GUI_STATE_DIR", "MACE_GUI_HISTORY_DIR", "MACE_QUEUE_STATE_DIR",
                  "MACE_CONTEXT_DIR", "MACE_DB_PATH", "MACE_GUI_RESTART_FILE")


@pytest.mark.parametrize("name", RUNNER_FOLDERS)
def test_env_leaves_out_a_runner_folder(tmp_path, monkeypatch, name):
    monkeypatch.setenv(name, str(tmp_path / "runner" / name))
    assert name not in H.env(tmp_path / "xdg")
    own = str(tmp_path / "own")
    assert H.env(tmp_path / "xdg", **{name: own})[name] == own        # a test that names its own folder keeps it


def test_a_child_records_acknowledgments_under_its_xdg(tmp_path, monkeypatch):
    """The folder the product's own rule (license_ack.ack_dir) gives a child started with the harness's environment
    while the runner sets MACE_CONFIG_DIR: the test's xdg, never the runner's folder."""
    runner = tmp_path / "runner-config"
    monkeypatch.setenv("MACE_CONFIG_DIR", str(runner))
    xdg = tmp_path / "xdg"
    code = "from mace.utils import license_ack; print(license_ack.ack_dir())"
    r = subprocess.run([sys.executable, "-c", code], cwd=str(H.REPO_ROOT), env=H.env(xdg),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert Path(r.stdout.strip()) == xdg / "mace" / "licenses"


@pytest.mark.parametrize("given", [{"MACE_CONFIG_DIR": "cfg"}, {"XDG_CONFIG_HOME": "xch"}, {"HOME": "home"}])
def test_the_guard_watches_the_folder_the_product_writes(tmp_path, monkeypatch, given):
    """The guard's folder is license_ack.ack_dir()'s for the same environment."""
    from mace.utils import license_ack
    for k in ("MACE_CONFIG_DIR", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(k, raising=False)
    environ = {k: str(tmp_path / v) for k, v in given.items()}
    for k, v in environ.items():
        monkeypatch.setenv(k, v)
    assert H.runner_ack_dir(environ) == license_ack.ack_dir()


def test_the_guard_names_an_acknowledgment_the_runner_folder_gained(tmp_path, monkeypatch):
    folder = tmp_path / "runner-config" / "licenses"
    folder.mkdir(parents=True)
    (folder / "kept.json").write_text(json.dumps({"id": "kept"}))
    (folder / "notes.txt").write_text("not an acknowledgment")
    monkeypatch.setattr(H, "RUNNER_ACK_DIR", folder)
    monkeypatch.setattr(H, "RUNNER_ACKS", H.acknowledgments(folder))
    H.check_runner_config()                                        # nothing gained: no error
    (folder / "notes.txt").write_text("changed, still not an acknowledgment")
    H.check_runner_config()
    (folder / "epinet.json").write_text(json.dumps({"id": "epinet"}))
    with pytest.raises(AssertionError, match=r"epinet\.json"):
        H.check_runner_config()
    with pytest.raises(AssertionError, match=r"epinet\.json"):
        H.env(tmp_path / "xdg")                                    # no server or child starts while it is there
    (folder / "epinet.json").unlink()
    H.check_runner_config()
    (folder / "kept.json").write_text(json.dumps({"id": "kept", "acknowledged_utc": "2026-11-22T00:00:00Z"}))
    os.utime(folder / "kept.json", ns=(1, 1))
    with pytest.raises(AssertionError, match=r"kept\.json"):      # a changed acknowledgment counts too
        H.check_runner_config()
