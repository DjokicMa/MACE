"""UXR2-f: the Workflows view in headless Firefox and Chromium at 1280x800, through a real `mace gui` with the
logging fake SLURM (``tests/fake_slurm.py``), or with no SLURM and MACE's local queue.

- U-057: a listed workflow keeps its state chip ("In progress"), as wide as its text, and says under it which steps
  need the user ("Failed 1 · Not submitted 1"); a failed step's Error row says the cause in words ("out of memory"),
  its class the tooltip.
- U-059: the Database row is a button "Open Database" (its path the tooltip) that opens the workflow's own database
  as a Database document named after the workflow; a failed step's "Open Calculation" opens its Calculation page
  with its failure; the line under the heading says which database it is; nothing toasts "not in the served folder".
- U-056: the plan's name ends in an ellipsis in its column, its path the tooltip; the Cancel dialog's three bodies
  each start "Cancel this workflow?" and end "Resume starts it again later.", name the scheduler's own command (or
  MACE's local queue), and fold the command under "Details"; the toast names the same command; a canceled workflow
  reads "Canceled. Resume starts it again."
- U-058: a frame's geometry line reads "Geometry: from LAMMPS NVT, frame 40" (no doubled word); the hand-off list
  says the answers in words; no separate "Flagged" row; a frame blocked by its branch says "SP (step 2), frame 100
  failed".
- U-439: the frames' cell and the hand-off list are laid out by css/workflow.css.
- U-440: a branch's TRANSPORT shows the DOSS MACE added for it as a node after it, with its frame and job; the
  TRANSPORT frame reads "Waiting for the added DOSS".
- Every screen changed, in Light and in Dark: the computed-contrast sweep finds nothing below WCAG AA and axe finds
  no serious or critical violation but the two the base already has (``_AT_BASE``).

MACE_UXR2_F_SHOTS=<dir>: ``test_captures`` saves the screens at 1280x800 and 1920x1080 in Light and Dark there, with
each screen's contrast list and axe findings (all impacts) as JSON (run at the base and at the head to compare).
"""
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from test_workflow_api import _db, _plan

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import test_status_codes as T  # noqa: E402

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

WID = "workflow_20261015_100000_ab12"
WID2 = "workflow_20261016_100000_cd34"
BROWSERS = ["firefox", "chromium"]
DETAILS_RUN = f"This runs: mace workflow --cancel {WID} --yes --json"
CONTRAST = """const root = document.querySelector(arguments[0]); if (!root) return ['no ' + arguments[0]];
 const out = []; const c = document.createElement('canvas'); c.width = c.height = 1; const g = c.getContext('2d', {willReadFrequently: true});
 const rgba = (css) => { g.clearRect(0, 0, 1, 1); g.fillStyle = '#000'; g.fillStyle = css; g.fillRect(0, 0, 1, 1); return [...g.getImageData(0, 0, 1, 1).data]; };
 const lum = (p) => { const f = (x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(p[0]) + 0.7152 * f(p[1]) + 0.0722 * f(p[2]); };
 for (const e of root.querySelectorAll('*')) {
   if (e.offsetParent === null || e.closest('svg') || e.closest(':disabled')) continue;
   const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim().length > 1); if (!own) continue;
   const cs = getComputedStyle(e);
   let b = e, bg = null;
   while (b) { const px = rgba(getComputedStyle(b).backgroundColor); if (px[3] === 255) { bg = px; break; } b = b.parentElement; }
   bg = bg || rgba(getComputedStyle(document.documentElement).backgroundColor);
   const fg = rgba(cs.color), a = lum(fg), z = lum(bg), ratio = (Math.max(a, z) + 0.05) / (Math.min(a, z) + 0.05);
   const size = parseFloat(cs.fontSize), bold = Number(cs.fontWeight) >= 700;
   if (ratio < ((size >= 24 || (size >= 18.66 && bold)) ? 3 : 4.5)) out.push([Math.round(ratio * 100) / 100, e.tagName, e.className, e.textContent.trim().slice(0, 40)]);
 }
 return out;"""


# --- the served folder ------------------------------------------------------------------------------------------------

def _seed(root):
    """perov: perovskites, OPT -> SP -> BAND for A (OPT failed: out of memory), B (OPT done long ago: SP not
    submitted) and C (OPT queued as job 5102): In progress, with a failed and a not-submitted step. idle: one done OPT
    and nothing queued. frames: the sampled plan of tests/test_status_codes.py (MD -> SP sample:3 -> SP2, the f100
    branch failed) with a branch TRANSPORT whose f40 frame waits for the DOSS MACE added (job 7001)."""
    wf = root / "perov"
    wf.mkdir(parents=True)
    _plan(wf, WID, ["OPT", "SP", "BAND"], ["A", "B", "C"], label="perovskites")
    db = _db(wf, WID, [
        {"id": "a1", "mat": "A", "type": "OPT", "status": "failed", "job": "5099"},
        {"id": "b1", "mat": "B", "type": "OPT", "status": "completed", "completed": "2026-10-15T10:30:00"},
        {"id": "c1", "mat": "C", "type": "OPT", "status": "submitted", "job": "5102"},
    ])
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET error_type = 'memory_error' WHERE calc_id = 'a1'")
        # the materials the Database document lists
        conn.executemany("INSERT INTO materials (material_id, formula, created_at, updated_at) VALUES (?,?,?,?)",
                         [(m, f, "2026-10-15T10:00:00", "2026-10-15T10:00:00")
                          for m, f in (("A", "SrTiO3"), ("B", "BaTiO3"), ("C", "CaTiO3"))])
    idle = root / "idle"
    idle.mkdir()
    _plan(idle, WID2, ["OPT", "SP"], ["D"], label="idle chain")
    _db(idle, WID2, [{"id": "d1", "mat": "D", "type": "OPT", "status": "completed", "completed": "2026-10-15T10:30:00"}])
    fr = root / "frames"
    fr.mkdir()
    T.plan(fr, ["MD", "SP", "SP2", "TRANSPORT"], {
        "MD": {"code": "lammps", "calculation_type": "MD"},
        "SP": {"code": "qe", "calculation_type": "SP", "frame_branches": True,
               "handoff": {"frame": "sample:3", "md_supercell": "use"}},
        "SP2": {"code": "qe", "calculation_type": "SP", "frame_branches": True},
        "TRANSPORT": {"calculation_type": "TRANSPORT", "frame_branches": True}})
    rec = {"answers": {"md_supercell": "use"}, "not_carried": ["magnetic moments"]}
    rws = [T.row("md", "MD", code="lammps", workflow_calc_type="MD", workflow_step=1, **T.md_settings())]
    rws += [T.edge("md", "SP", 2, frame=i, sampled="sample:3", branch=i, record=dict(rec, frame={"indices": [i]}),
                   status="failed" if i == 100 else "completed") for i in T.FRAMES]
    rws += [T.edge("sp_md_f40", "SP2", 3, branch=40, foreign=False),
            T.edge("sp_md_f70", "SP2", 3, branch=70, foreign=False, status="running"),
            T.row("doss_f40", "DOSS", status="submitted", inserted_for="TRANSPORT", frame_branch=40,
                  parent_calc_id="sp2_f40")]
    fdb = T.database(fr, rws)
    with sqlite3.connect(str(fdb)) as conn:
        conn.execute("UPDATE calculations SET slurm_job_id = '7001' WHERE calc_id = 'doss_f40'")
    return db


def _start(tmp_path, browser, w=1280, h=800, slurm=True, local=False):
    from fake_slurm import FakeSlurm
    root = tmp_path / "proj"
    db = _seed(root)
    fake = None
    if slurm:
        fake = FakeSlurm(tmp_path / "fs", {"sacct": {}})
        fake.add_record(id="5102", name="C", state="PENDING", user=SU.USER, workdir=str(root / "perov"),
                        reason="Priority")
        fake.add_record(id="7001", name="doss_f40", state="PENDING", user=SU.USER, workdir=str(root / "frames"),
                        reason="Priority")
        env = SU.fake_env(fake, tmp_path)
        env.pop("XDG_CACHE_HOME")
    else:
        # no SLURM tools; MACE's local queue (local) or no queue at all (its folder below os.devnull)
        qdir = tmp_path / "lq" if local else Path("/dev/null/mace-local-queue")
        # the site's backend is MACE's local queue, on a workstation whatever machine runs the test: a PATH of its
        # own holding only sh (a cluster node's /usr/bin holds sbatch and qsub) and no slurm.conf
        (tmp_path / "site.toml").write_text('[scheduler]\nbackend = "none"\n')
        (tmp_path / "bin").mkdir()
        (tmp_path / "bin" / "sh").symlink_to("/bin/sh")
        env = {"PATH": str(tmp_path / "bin"), "MACE_LOCAL_QUEUE_DIR": str(qdir),
               "MACE_SITE_CONFIG": str(tmp_path / "site.toml"), "MACE_HOSTNAME": "ws1.example.org",
               "MACE_SLURM_CONF_PATHS": ""}
    env.setdefault("MACE_SITE_CONFIG", "none")
    env.update(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1")
    proc, base, _ = H.start_server(root, tmp_path / "xdg", **env)
    drv = H.firefox(w, h) if browser == "firefox" else H.chromium(w, h)
    H.load(drv, base)
    return {"drv": drv, "proc": proc, "base": base, "root": root, "db": db, "fake": fake, "browser": browser}


def _stop(app):
    try:
        app["drv"].quit()
    finally:
        app["proc"].terminate()
        app["proc"].wait(timeout=15)


@pytest.fixture(params=BROWSERS)
def app(request, tmp_path):
    a = _start(tmp_path, request.param)
    try:
        yield a
    except BaseException:
        H.save_failure(a["drv"], f"uxr2-f-{a['browser']}")
        raise
    finally:
        _stop(a)


# --- helpers ----------------------------------------------------------------------------------------------------------

def _text(drv, css):
    return drv.execute_script(f"const e = document.querySelector({css!r}); "
                              "return e ? e.innerText.replace(/\\s+/g, ' ').trim() : null")


def _click(drv, css, timeout=30):
    el = H.wait(drv, f"const e = document.querySelector({css!r}); return e && !e.disabled ? e : null", timeout)
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
    el.click()
    return el


def _open(drv, key):
    drv.execute_script("window.__mace.run('view.workflows')")
    H.wait(drv, "return document.querySelectorAll('#workflow-host .wfv-item').length >= 3", 60)
    _click(drv, f".wfv-item[data-key={key!r}]")
    H.wait(drv, f"const t = document.querySelector('.wfv-meta'); return t && t.innerText.includes({key.split('::')[1]!r})"
                " && document.querySelector('.wfv-grid .wfv-node')", 60)


def _row(drv, label):
    """The step detail's value for ``label`` (its <th>), or None."""
    return drv.execute_script("const th = [...document.querySelectorAll('.wfv-node-detail .wfv-kv th')]"
                              ".find((x) => x.textContent === arguments[0]);"
                              "return th ? th.nextElementSibling : null", label)


def _theme(drv, t):
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", t)
    H.wait(drv, "return document.documentElement.dataset.theme === arguments[0]", 10, t)


def _axe(drv, include, all_impacts=False):
    axe_mod = pytest.importorskip("axe_selenium_python")
    axe = axe_mod.Axe(drv)
    axe.inject()
    opts = '{"runOnly": {"type": "tag", "values": ["wcag2a", "wcag2aa", "best-practice"]}}'
    drv.set_script_timeout(120)
    res = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                   f"axe.run({json.dumps({'include': [[include]]})}, {opts})"
                                   ".then((r) => done(r), (e) => done({error: String(e)}))")
    assert "error" not in res, res
    return [(v["id"], v["impact"], [n["target"] for n in v["nodes"]][:5]) for v in res["violations"]
            if all_impacts or v.get("impact") in ("serious", "critical")]


# At the base already, not this package's (the captures' checks-*.json are the same before and after): axe's
# dlitem on the <div> groups of the details' <dl> (valid HTML), and the Clone button's aria-describedby naming a
# note that is not drawn.
_AT_BASE = {("dlitem", None), ("aria-valid-attr-value", 'button[data-wact="clone"]')}


def _new(found):
    """axe's findings (``_axe``) less the base's own: a rule on any node (None) or on that one node only."""
    return [f for f in found if (f[0], None) not in _AT_BASE
            and not (len(f[2]) == 1 and (f[0], f[2][0][0]) in _AT_BASE)]


def _themes_clean(drv, region):
    for t in ("light", "dark"):
        _theme(drv, t)
        assert drv.execute_script(CONTRAST, region) == [], (t, region)
        assert _new(_axe(drv, region)) == [], (t, region)
    _theme(drv, "light")


def _toasts(drv):
    return drv.execute_script("return [...document.querySelectorAll('#toasts > *')].map((t) => t.textContent)")


# --- U-057, U-059, U-056 (the plan) ------------------------------------------------------------------------------------

def test_the_list_says_what_needs_you_and_a_failed_step_its_cause(app):
    drv = app["drv"]
    _open(drv, f"perov::{WID}")
    item = f".wfv-item[data-key='perov::{WID}']"
    # the state chip stays, as wide as its text; the counts follow it
    assert "In progress" in _text(drv, f"{item} .wfv-badge")
    assert _text(drv, f"{item} .wfv-item-counts") == "Failed 1 · Not submitted 1"
    chip = drv.execute_script(f"const b = document.querySelector(\"{item} .wfv-badge\"); const s = b.lastElementChild;"
                              "return [b.getBoundingClientRect().width, s.getBoundingClientRect().width]")
    assert chip[0] < chip[1] + 48, chip
    # the plan's name ends in an ellipsis inside its column (narrowed here to 120 px); its path is the tooltip
    plan = drv.execute_script("const b = document.querySelector('.wfv-meta [data-kind=plan]'), c = b.closest('dd').parentElement;"
                              "c.style.width = '120px';"
                              "const r = [b.title, getComputedStyle(b).textOverflow, b.scrollWidth > b.clientWidth,"
                              " b.getBoundingClientRect().right <= b.closest('dd').getBoundingClientRect().right + 1];"
                              "c.style.width = ''; return r")
    assert plan == [f"perov/workflow_configs/workflow_plan_{WID[len('workflow_'):]}.json", "ellipsis", True, True], plan
    # which database the view shows, and its button
    assert _text(drv, ".wfv-dbline") == "Database: this workflow's own"
    db = drv.execute_script("const b = document.querySelector('.wfv-meta [data-opendb]');"
                            "return b ? [b.innerText.trim(), b.title] : null")
    assert db == ["Open Database", f"perov/.mace_context_{WID}/materials.db"], db
    # a failed step: its cause in words, the class as the tooltip
    _click(drv, ".wfv-node[data-mid='A'][data-step='OPT_1']")
    H.wait(drv, "return document.querySelector('.wfv-node-detail table')")
    err = _row(drv, "Error")
    assert err is not None and err.text == "out of memory"
    assert drv.execute_script("return arguments[0].querySelector('[title]').title", err) == "memory_error"
    assert _text(drv, ".wfv-node-detail [data-calc]") == "Open Calculation"
    _themes_clean(drv, "#workflow-host")
    # Open Database: a Database document named after the workflow, listing its materials
    _click(drv, ".wfv-meta [data-opendb]")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'db' && d.path === arguments[0]", 30,
           f"perov/.mace_context_{WID}/materials.db")
    assert U.doc(drv)["title"] == "perovskites (workflow database)"
    H.wait(drv, "const t = document.querySelector('#db-host').innerText; return ['A', 'B', 'C'].every((m) => "
                "new RegExp('(^|\\\\s)' + m + '(\\\\s|$)').test(t))", 30)
    # Open Calculation: the failed step's page with its failure in words
    # (the step stays selected in the view: a second click on it would close its details)
    drv.execute_script("window.__mace.run('view.workflows')")
    _click(drv, ".wfv-node-detail [data-calc='a1']")
    H.wait(drv, "return document.querySelector('#db-host .dbx-view[data-view=calc]:not([hidden])')", 30)
    H.wait(drv, "return !document.querySelector('#db-host .dbx-view[data-view=calc]').innerText.includes('Reading ')", 30)
    page = drv.execute_script("return document.querySelector('#db-host .dbx-view[data-view=calc]').innerText")
    # its failure: the class until i2 (U-096, the Calculation page's half) says it in words
    assert "Failed: out of memory" in page or "Failed: memory_error." in page, page[:800]
    assert not [t for t in _toasts(drv) if "not in the served folder" in t]
    assert not H.errors(drv), H.errors(drv)


# --- U-056: the Cancel dialog ------------------------------------------------------------------------------------------

def _cancel_dialog(drv):
    _click(drv, "[data-wact='cancel']")
    H.wait(drv, "return document.querySelector('#setup-confirm[open] [data-r=\"yes\"]')", 120)
    return drv.execute_script("const d = document.querySelector('#setup-confirm'); const s = d.querySelector('details');"
                              "return [d.querySelector('.dlg-body p').innerText, s ? s.querySelector('summary').innerText : null,"
                              " s ? s.open : null, s ? [...s.childNodes].filter((c) => c.nodeName !== 'SUMMARY')"
                              ".map((c) => c.textContent).join(' ').replace(/\\s+/g, ' ').trim() : null]")


def test_the_cancel_dialog_names_the_jobs_and_scancel(app):
    drv, fake = app["drv"], app["fake"]
    _open(drv, f"perov::{WID}")
    body, summary, opened, details = _cancel_dialog(drv)
    assert body == "Cancel this workflow? Its 1 queued or running job is canceled (scancel). Resume starts it again later."
    assert (summary, opened) == ("Details", False) and details == DETAILS_RUN, details
    _themes_clean(drv, "#setup-confirm")
    _click(drv, "#setup-confirm[open] [data-r='yes']")
    H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes('Canceled ('))", 60)
    assert [t for t in _toasts(drv) if "Canceled (" in t][0].startswith("Canceled (scancel): 5102")
    assert [c["argv"] for c in fake.calls("scancel")] == [["scancel", "5102"]]
    H.wait(drv, "const v = window.__mace.workflowView().state(); return v.status && v.status.control.state === 'canceled'", 60)
    H.wait(drv, "return document.querySelector('.wfv-detail').innerText.includes('Canceled. Resume starts it again.')", 30)
    assert "stopped for good" not in _text(drv, ".wfv-detail")


def test_the_cancel_dialog_of_a_workflow_with_no_job_running(app):
    drv = app["drv"]
    _open(drv, f"idle::{WID2}")
    body, summary, _, details = _cancel_dialog(drv)
    assert body == ("Cancel this workflow? None of its jobs is queued or running, so no job is canceled. "
                    "Resume starts it again later.")
    assert summary == "Details" and details.endswith(f"mace workflow --cancel {WID2} --yes --json")


@pytest.mark.parametrize("queue", ["none", "local"])
@pytest.mark.parametrize("browser", BROWSERS)
def test_the_cancel_dialog_without_slurm(tmp_path, browser, queue):
    a = _start(tmp_path, browser, slurm=False, local=queue == "local")
    try:
        drv = a["drv"]
        _open(drv, f"perov::{WID}")
        body, summary, _, _ = _cancel_dialog(drv)
        # no queue: SLURM's words, it cannot be asked; MACE's local queue is asked and holds none of its jobs
        # (job 5102 is SLURM's)
        middle = ("None of its jobs is queued or running, so no job is canceled." if queue == "local"
                  else "SLURM cannot be asked from here, so no job is canceled.")
        assert body == f"Cancel this workflow? {middle} Resume starts it again later.", body
        assert summary == "Details"
    except BaseException:
        H.save_failure(a["drv"], f"uxr2-f-cancel-{queue}-{browser}")
        raise
    finally:
        _stop(a)


# --- U-058, U-439, U-440: frames, hand-offs, the added DOSS ------------------------------------------------------------

def test_frames_hand_offs_and_the_added_doss(app):
    drv = app["drv"]
    _open(drv, f"frames::{T.WID}")
    # U-439: the frames' cell is laid out by the style sheet
    lay = drv.execute_script("const c = document.querySelector(\".wfv-cell-frames[data-step='SP_2']\");"
                             "const f = c.querySelector('.wfv-frames'); const s = getComputedStyle(c), t = getComputedStyle(f);"
                             "return [c.getAttribute('style'), s.display, s.flexDirection, t.display, t.flexDirection,"
                             " parseFloat(t.paddingLeft) > 0]")
    assert lay == [None, "flex", "column", "flex", "column", True], lay
    # U-058: a frame's geometry and hand-off, in words
    _click(drv, ".wfv-node[data-mid='dia'][data-step='SP_2#f40']")
    H.wait(drv, "return document.querySelector('.wfv-node-detail table')")
    assert _row(drv, "Geometry").text == f"from LAMMPS {T.md_ensemble()}, frame 40"
    assert _row(drv, "Flagged") is None
    ho = drv.execute_script("const u = document.querySelector('.wfv-handoff'); return [u.getAttribute('style'),"
                            " getComputedStyle(u).marginTop, [...u.querySelectorAll('li')].map((x) => x.textContent)]")
    assert ho[0] is None and ho[1] == "0px" and "MD supercell: used" in ho[2], ho
    _click(drv, ".wfv-node[data-mid='dia'][data-step='SP2_3#f100']")
    H.wait(drv, "return document.querySelector('.wfv-node-detail').innerText.includes('SP (step 2), frame 100 failed')")
    # U-440: the added DOSS after the TRANSPORT, with its frame and job; the TRANSPORT frame waits for it
    heads = drv.execute_script("return [...document.querySelectorAll('.wfv-grid tbody tr:first-child td .wfv-node')]"
                               ".map((b) => b.dataset.step)")
    i = heads.index("TRANSPORT_4")
    assert "DOSS (added for TRANSPORT)" in heads[i:] and "DOSS (added for TRANSPORT)#f40" in heads[i:], heads
    tr40 = drv.execute_script("return document.querySelector(\".wfv-node[data-step='TRANSPORT_4#f40']\").innerText")
    assert "Waiting for the added DOSS" in tr40, tr40
    _click(drv, ".wfv-node[data-mid='dia'][data-step='DOSS (added for TRANSPORT)#f40']")
    H.wait(drv, "return document.querySelector('.wfv-node-detail').innerText.includes('7001')")
    _themes_clean(drv, "#workflow-host")
    assert not H.errors(drv), H.errors(drv)


# --- captures (MACE_UXR2_F_SHOTS) ---------------------------------------------------------------------------------------

SCREENS = (("list", f"perov::{WID}", None), ("failed", f"perov::{WID}", ("A", "OPT_1")),
           ("frame", f"frames::{T.WID}", ("dia", "SP_2#f40")), ("doss", f"frames::{T.WID}", ("dia", "TRANSPORT_4#f40")),
           ("cancel", f"perov::{WID}", "cancel"))


@pytest.mark.parametrize("size", [(1280, 800), (1920, 1080)], ids=["1280", "1920"])
def test_captures(tmp_path, size):
    out = os.environ.get("MACE_UXR2_F_SHOTS")
    if not out:
        pytest.skip("MACE_UXR2_F_SHOTS not set")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    browser = os.environ.get("MACE_UXR2_F_SHOTS_BROWSER", "firefox")
    a = _start(tmp_path, browser, *size)
    found = {}
    try:
        drv = a["drv"]
        for theme in ("light", "dark"):
            _theme(drv, theme)
            for name, key, what in SCREENS:
                drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
                _open(drv, key)
                region = "#workflow-host"
                if what == "cancel":
                    try:
                        _cancel_dialog(drv)
                    except Exception:                 # the base's dialog has no Details part
                        pass
                    region = "#setup-confirm"
                elif what:
                    _click(drv, f".wfv-node[data-mid='{what[0]}'][data-step='{what[1]}']")
                    H.wait(drv, "return document.querySelector('.wfv-node-detail table')")
                    drv.execute_script("document.querySelector('.wfv-node-detail').scrollIntoView({block: 'start'})")
                drv.save_screenshot(str(out / f"{name}-{size[0]}x{size[1]}-{theme}-{browser}.png"))
                found[f"{name}-{theme}"] = {"contrast": drv.execute_script(CONTRAST, region),
                                            "axe": _axe(drv, region, all_impacts=True)}
        (out / f"checks-{size[0]}x{size[1]}-{browser}.json").write_text(json.dumps(found, indent=1, sort_keys=True))
    finally:
        _stop(a)
