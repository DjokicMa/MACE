"""UXR2-e2a, U-046 (G1b-21): the Jobs tab at 1280x800 with the Explorer and the Inspector open (Firefox; Chromium
with MACE_GUI_BROWSER=chromium; the font is the node's system-ui, run once more under a fontconfig that makes it Noto
Sans): the table fits the panel's width (no sideways scroll), each job is one line (the row's actions are icon buttons
named by their tooltips and accessible names), the input column is "Input", and the list follows a submit of this
window at once (the `mace-jobs-changed` event of the Submit dialog), not at the next poll.

The jobs are fake SLURM records (tests/fake_slurm.py) whose decks are tracked in the folder's materials.db, as the
audit's case: long names, one job held by its user (its row has Release too)."""
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from test_submit_codes_e2e import _dialog

pytestmark = pytest.mark.gui

NAMES = ["Dm", "MgO_ff_lmp_opt_uff4mof", "diamond_ff_lmp_opt_uff4mof", "hBN_ff_lmp_opt_uff4mof", "C"]
ACTS = {"details": "Details", "output": "Open Output", "log": "Show Log", "release": "Release", "cancel": "Cancel"}
# a grayed action's tooltip is its reason (and, its name being the label, its accessible description)
GRAYED = {"output": "The job has written no output yet", "log": "The job has written no log yet"}
ROWS = "return document.querySelectorAll('.bottom-pane.jobs tr[data-id]').length"

TRACK = """
import sys
sys.path.insert(0, {repo!r})
from mace.database.materials import MaterialDatabase
db = MaterialDatabase({db!r})
for jid, mat, status in {rows!r}:
    if not db.get_material(mat):
        db.create_material(mat, "C")
    cid = db.create_calculation(material_id=mat, calc_type="OPT", input_file={d!r} + "/" + mat + ".d12", work_dir={d!r})
    db.update_calculation_status(cid, status, slurm_job_id=jid)
"""


@pytest.fixture()
def app(tmp_path):
    pytest.importorskip("selenium.webdriver")
    root = tmp_path / "proj"
    d = root / "decks"
    d.mkdir(parents=True)
    fake = SU.FakeSlurm(tmp_path / "fs", {"sacct": {}})
    rows = []
    for i, n in enumerate(NAMES):
        (d / f"{n}.d12").write_text(SU.SP_D12)
        jid = str(5100 + i)
        fake.add_record(id=jid, name=n, state="RUNNING" if i % 2 else "PENDING", user=SU.USER, workdir=str(d),
                        elapsed="0:00", limit="1:00:00", cpus=1, nodelist="n007",
                        reason="JobHeldUser" if i == 4 else "Resources")
        rows.append((jid, n, ("resubmitted", "running", "submitted", "running", "submitted")[i]))
    (d / "new_sp.d12").write_text(SU.SP_D12)
    r = subprocess.run([sys.executable, "-c", TRACK.format(repo=str(H.REPO_ROOT), db=str(root / "materials.db"),
                                                           rows=rows, d=str(d))], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    env = SU.fake_env(fake, tmp_path)
    env.pop("XDG_CACHE_HOME")
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", **env)
    # the panel's own poll as rare as it can be (300 s), so only the submit can bring a new job in time
    st, _, r = U.req(base, "api/settings", {"settings": {"cluster.pollSeconds": 300}})
    assert st == 200 and "cluster.pollSeconds" not in r.get("rejected", []), r
    drv = None
    try:
        drv = H.browser(width=1280, height=800)
        H.load(drv, base)
        drv.execute_script("window.__mace.run('view.jobs')")
        H.wait(drv, ROWS + f" === {len(NAMES)}", 60)
        yield {"drv": drv, "fake": fake}
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=30)


MEASURE = """const pane = document.querySelector('.bottom-pane.jobs'), t = pane.querySelector('table.jobs-table');
const body = document.getElementById('bottom-body'), ins = document.querySelector('#inspector');
return {table: [t.scrollWidth, t.clientWidth, t.getBoundingClientRect().width], pane: [pane.scrollWidth, pane.clientWidth],
        body: [body.scrollWidth, body.clientWidth], inspector: ins ? ins.getBoundingClientRect().width : 0,
        heads: [...t.tHead.rows[0].cells].map((c) => c.textContent.trim()),
        rows: [...t.tBodies[0].rows].map((r) => [r.dataset.id, r.getBoundingClientRect().height]),
        acts: [...t.querySelectorAll('.jobs-acts button')].map((b) => ({act: b.dataset.act, id: b.dataset.id,
            text: b.textContent.trim(), title: b.title, name: b.getAttribute('aria-label'), icon: !!b.querySelector('svg'),
            disabled: b.disabled}))};"""


def test_every_job_is_one_line_and_the_table_fits_the_panel(app):
    drv = app["drv"]
    drv.execute_async_script("const d = arguments[arguments.length - 1]; requestAnimationFrame(() => requestAnimationFrame(() => d(1)))")
    m = drv.execute_script(MEASURE)
    assert m["inspector"] > 0, m
    # base: the pane 880 px wide in 632 (Firefox), the panel scrolling sideways
    assert m["table"][0] == m["table"][1] and m["table"][2] <= m["pane"][1] + 0.5, m
    assert m["pane"][0] <= m["pane"][1] and m["body"][0] <= m["body"][1], m
    # base: rows 81 px high (the actions stacked three high), 107 px for the held job
    assert all(h < 36 for _, h in m["rows"]), m["rows"]
    assert "Input" in m["heads"] and "Deck" not in m["heads"], m["heads"]
    assert m["acts"], m
    for b in m["acts"]:
        assert b["icon"] and b["text"] == "" and b["title"] == (GRAYED[b["act"]] if b["disabled"] else ACTS[b["act"]]), b
        assert b["name"].startswith(ACTS[b["act"]]) and b["id"] in b["name"], b
    held = {b["act"] for b in m["acts"] if b["id"] == "5104"}
    assert held == set(ACTS), held
    assert {b["act"] for b in m["acts"] if b["disabled"]} == {"log"}, m["acts"]      # no job has written its log yet
    assert not H.errors(drv), H.errors(drv)


def test_the_list_follows_a_submit_of_this_window(app):
    drv, fake = app["drv"], app["fake"]
    _dialog(drv, "decks/new_sp.d12")
    H.wait(drv, "const b = document.querySelector('#submit-dialog [data-act=submit]'); return b && !b.disabled", 120)
    drv.execute_script("document.querySelector('#submit-dialog [data-act=submit]').click()")
    H.wait(drv, "return !document.querySelector('#submit-dialog[open]')", 120)
    sb = fake.calls("sbatch")
    assert any("new_sp" in str(c["argv"]) + (c.get("script_text") or "") for c in sb), sb
    # base: the new job shows only at the panel's next poll (here 300 s) or on Refresh
    H.wait(drv, ROWS + f" === {len(NAMES) + 1}", 15)
    names = drv.execute_script("return [...document.querySelectorAll('.bottom-pane.jobs tr[data-id] td.name')]"
                               ".map((c) => c.textContent)")
    assert "new_sp" in names, names
