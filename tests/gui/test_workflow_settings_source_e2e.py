"""The Workflows view says where a step's settings come from, as `mace workflow --status` does: for a material
given as two decks (an OPT and an SP deck of one structure), the SP step's detail reads "Settings: from
NiO_sp.d12"; a step that takes its settings from its own deck shows no such row. The status JSON is the source of
both (``settings_from``). Through a real `mace gui` in Firefox and Chromium at 1280x800, no SLURM.

Sources of the expected values (V2): `mace workflow --status` on the same plan, run in this test as a subprocess
(its "Settings:" block, "NiO SP: settings from NiO_sp.d12")."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

WID = "workflow_20261015_100000_ef56"


def _seed(root):
    wf = root / "pair"
    (wf / "workflow_configs").mkdir(parents=True)
    for n in ("NiO_opt.d12", "NiO_sp.d12"):
        (wf / n).write_text("NiO\nCRYSTAL\n0 0 0\n225\n4.17\n2\n28 0.0 0.0 0.0\n8 0.5 0.5 0.5\nEND\n")
    plan = {"workflow_id": WID, "created": "2026-10-15T10:00:00", "mode": "manual_progress", "input_type": "d12",
            "workflow_sequence": ["OPT", "SP", "BAND"], "label": "pair",
            "input_files": {"d12": [str(wf / "NiO_opt.d12")], "cif": []},
            "input_steps": {"NiO": {"OPT": str(wf / "NiO_opt.d12"), "SP": str(wf / "NiO_sp.d12")}},
            "execution_settings": {"auto_progression": True}}
    (wf / "workflow_configs" / f"workflow_plan_{WID[len('workflow_'):]}.json").write_text(json.dumps(plan))
    return wf


def _env(tmp_path):
    (tmp_path / "site.toml").write_text('[scheduler]\nbackend = "none"\n')
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "sh").symlink_to("/bin/sh")
    return {"PATH": str(tmp_path / "bin"), "MACE_LOCAL_QUEUE_DIR": "/dev/null/mace-local-queue",
            "MACE_SITE_CONFIG": str(tmp_path / "site.toml"), "MACE_SLURM_CONF_PATHS": ""}


@pytest.fixture(params=["firefox", "chromium"])
def app(request, tmp_path):
    root = tmp_path / "root"
    wf = _seed(root)
    env = _env(tmp_path)
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", **env)
    drv = None
    try:
        drv = H.firefox(1280, 800) if request.param == "firefox" else H.chromium(1280, 800)
        H.load(drv, base)
        yield {"drv": drv, "wf": wf, "env": env, "tmp": tmp_path}
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def _detail(drv, step):
    drv.execute_script("window.__mace.run('view.workflows')")
    H.wait(drv, "return document.querySelector('#workflow-host .wfv-item')", 60)
    drv.execute_script("document.querySelector('#workflow-host .wfv-item').click()")
    btn = H.wait(drv, "return [...document.querySelectorAll('.wfv-grid .wfv-node')]"
                      ".find((b) => (b.dataset.step || '') === arguments[0]) || null", 60, step)
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'}); arguments[0].click()", btn)
    H.wait(drv, "const h = document.querySelector('.wfv-node-detail h3'); return !!h && h.textContent.includes(arguments[0])",
           30, step.split("_")[0])
    return drv.execute_script("return [...document.querySelectorAll('.wfv-node-detail .wfv-kv tr')]"
                              ".map((r) => [r.querySelector('th').textContent, r.querySelector('td').textContent])")


def test_the_step_detail_says_where_its_settings_come_from(app):
    drv = app["drv"]
    env = dict(app["env"], HOME=str(app["tmp"] / "home"), MACE_FOLDER_SETTINGS="none")
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "workflow", "--status", WID],
                       cwd=str(app["wf"]), env=env, capture_output=True, text=True, timeout=300)
    assert "NiO SP: settings from NiO_sp.d12" in p.stdout, p.stdout + p.stderr
    rows = dict(_detail(drv, "SP_2"))
    assert rows.get("Settings") == "from NiO_sp.d12", rows
    rows = dict(_detail(drv, "OPT_1"))
    assert "Settings" not in rows, rows
