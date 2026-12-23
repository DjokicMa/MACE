"""UXR2-e2a, U-042 and U-047 (G1b-05, G1b-22): the Recover dialog of the Jobs tab (Firefox; Chromium with
MACE_GUI_BROWSER=chromium).

The fake SLURM and the real `mace recover` behind the real `mace gui`; two OOM-killed OPTs from the test/ corpus, both
tracked and failed: one whose job script is there (the memory fix is real) and one whose job script is gone (the fix
produces nothing, so `mace recover` gives it the state ``no_fix`` and a ``why``). Every expected word is read from
`mace recover --dry-run --json` itself (the entry's ``error_text``, ``fix`` and ``why``), never from the dialog: the
dialog shows the cause, the change and how many jobs it resubmits above the raw dry run, which folds under Details;
with nothing to resubmit, Resubmit is grayed with the entry's why as its tooltip and its description, and Close is the
only live button. The Workflows view's route of the same dialog is tests/gui/test_workflow_actions_e2e.py."""
import json

import pytest

import guiharness as H
import submit_util as SU
from test_recover_api import _seed

pytestmark = pytest.mark.gui

DLG = "#recover-dialog"
READY, NOFIX = ("12345", "3_dia3_opt_rev1"), ("12346", "nofix_opt")


@pytest.fixture()
def app(tmp_path):
    pytest.importorskip("selenium.webdriver")
    if not (H.REPO_ROOT / "test" / "FAILED_QA" / "3_dia3_opt_killed_signal9_oom.out").exists():
        pytest.skip("test/ data corpus not present")
    s = SU.Served(tmp_path, {"sacct": {}})
    drv = None
    try:
        w, ready = _seed(s.root, job_id=READY[0], name=READY[1])
        _, nofix = _seed(s.root, job_id=NOFIX[0], name=NOFIX[1])
        s.own()
        (w / f"{NOFIX[1]}.sh").unlink()                     # the memory fix has no job script to change
        s.fake.update(sacct_rows={"": [f"{READY[0]}|{READY[1]}|OUT_OF_MEMORY|00:10:00|{w}",
                                       f"{NOFIX[0]}|{NOFIX[1]}|OUT_OF_MEMORY|00:10:00|{w}"]})
        drv = H.browser(width=1280, height=800)
        H.load(drv, s.base)
        yield {"drv": drv, "srv": s, "w": w, "ids": {READY[0]: ready, NOFIX[0]: nofix}}
    finally:
        if drv is not None:
            drv.quit()
        s.stop()


def _plan(app):
    """`mace recover --dry-run --json` in the folder, as a shell user runs it: {calc_id: entry}."""
    s = app["srv"]
    r = SU.twin_submit(s.tmp, s.fake, s.root, ["--no-banner", "recover", "--db", "materials.db", "--dry-run", "--json"])
    assert r.returncode == 0, r.stdout + r.stderr
    return {e["calc_id"]: e for e in json.loads(r.stdout[r.stdout.index("{"):])["entries"]}


def _open(app, act):
    drv = app["drv"]
    drv.execute_script("window.__mace.run('view.jobs')")
    H.wait(drv, "return document.querySelector('.bottom-pane.jobs details.jobs-recent')", 60)
    drv.execute_script("document.querySelector('.bottom-pane.jobs details.jobs-recent').open = true")
    sel = "[data-act=recover-all]" if act == "all" else f"[data-act=recover][data-id='{act}']"
    H.wait(drv, f"const b = document.querySelector(\".bottom-pane.jobs {sel}\"); return b && !b.disabled", 60)
    drv.execute_script(f"document.querySelector(\".bottom-pane.jobs {sel}\").click()")
    H.wait(drv, f"return document.querySelector('{DLG}[open] [data-r]')", 180)
    return drv.execute_script(f"""const d = document.querySelector('{DLG}');
        const txt = (s) => [...d.querySelectorAll(s)].map((e) => e.textContent.trim());
        const det = d.querySelector('details');
        const desc = (b) => (b.getAttribute('aria-describedby') || '').split(/\\s+/).filter(Boolean)
            .map((i) => (document.getElementById(i) || {{}}).textContent || '').join(' ');
        return {{title: d.querySelector('h2').textContent, text: d.innerText,
                 cause: txt('[data-part=cause]'), change: txt('[data-part=change]'), why: txt('[data-part=why]'),
                 count: txt('[data-part=count]'), calc: txt('[data-part=calc]'), rows: d.querySelectorAll('tbody tr').length,
                 detailsOpen: det ? det.open : null, summary: det ? det.querySelector('summary').textContent : null,
                 raw: det && det.querySelector('pre') ? det.querySelector('pre').textContent : null,
                 buttons: [...d.querySelectorAll('[data-r]')].map((b) => ({{r: b.dataset.r, label: b.textContent.trim(),
                     disabled: b.disabled, primary: b.classList.contains('primary'), title: b.title, desc: desc(b)}}))}}""")


def _toasts(drv):
    return drv.execute_script("return [...document.querySelectorAll('#toasts .toast2')].map((t) => "
                              "[[...t.classList].find((c) => c !== 'toast2'), t.querySelector('.msg').textContent])")


def test_a_job_whose_fix_produces_nothing_cannot_be_resubmitted(app):
    drv, s = app["drv"], app["srv"]
    e = _plan(app)[app["ids"][NOFIX[0]]]
    assert e["state"] == "no_fix" and e["why"], e
    d = _open(app, NOFIX[0])
    # base: "Nothing to Resubmit", the raw dry run as the body, buttons "Close" and "OK"
    assert d["title"] == f"Recover {NOFIX[1]}?", d
    assert d["cause"] == [f"Cause: {e['error_text']}"] and "_" not in e["error_text"], d
    assert d["change"] == [f"Change: {e['fix']}"], d
    assert d["why"] == [f"Not resubmitted: {e['why']}"], d
    assert d["count"] == ["Nothing would be resubmitted"], d
    assert d["detailsOpen"] is False and d["summary"] == "Details", d
    assert "nothing to change: not resubmitted" in d["raw"], d["raw"]
    yes = [b for b in d["buttons"] if b["r"] == "yes"]
    assert yes == [{"r": "yes", "label": "Resubmit", "disabled": True, "primary": False, "title": e["why"],
                    "desc": e["why"]}], d["buttons"]
    live = [b["label"] for b in d["buttons"] if not b["disabled"]]
    assert live == ["Close"], d["buttons"]
    drv.execute_script(f"document.querySelector('{DLG} [data-r=no]').click()")
    H.wait(drv, f"return !document.querySelector('{DLG}[open]')", 30)
    assert not s.calls("sbatch")
    assert not H.errors(drv), H.errors(drv)


def test_a_job_with_a_real_fix_shows_what_changes_and_resubmits(app):
    drv, s = app["drv"], app["srv"]
    cid = app["ids"][READY[0]]
    e = _plan(app)[cid]
    assert e["state"] == "ready", e
    d = _open(app, READY[0])
    # base: "Recover Failed Jobs?" for one job, "Keep As Is" the primary button, the raw text as the body
    assert d["title"] == f"Recover {READY[1]}?", d
    assert d["cause"] == [f"Cause: {e['error_text']}"] and d["change"] == [f"Change: {e['fix']}"], d
    assert d["why"] == [] and d["count"] == ["Resubmits 1 job"], d
    assert f"This runs: mace recover --db materials.db --calc-id {cid} --yes --json" in d["text"], d["text"]
    assert d["detailsOpen"] is False and "+#SBATCH --mem-per-cpu=7GB" in d["raw"], d
    assert [(b["label"], b["disabled"], b["primary"]) for b in d["buttons"]] == [
        ("Keep As Is", False, False), ("Resubmit 1", False, True)], d["buttons"]
    drv.execute_script(f"document.querySelector('{DLG} [data-r=yes]').click()")
    H.wait(drv, f"return !document.querySelector('{DLG}[open]')", 30)
    H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2 .msg')].some((m) => /^Resubmitted /.test(m.textContent))", 180)
    (sb,) = s.calls("sbatch")
    assert "#SBATCH --mem-per-cpu=7GB" in sb["script_text"]
    assert not H.errors(drv), H.errors(drv)


def test_recover_failed_lists_each_calculation_in_a_short_table(app):
    drv, s = app["drv"], app["srv"]
    plan = _plan(app)
    d = _open(app, "all")
    assert d["title"] == "Recover Failed Jobs?", d
    assert d["rows"] == 2, d
    want = sorted(f"{e['material_id']} · {e['calc_type']}" for e in plan.values())
    assert sorted(d["calc"]) == want, d
    assert sorted(d["cause"]) == sorted(e["error_text"] for e in plan.values()), d
    assert sorted(d["change"]) == sorted(e["fix"] for e in plan.values()), d
    assert d["why"] == [f"Not resubmitted: {plan[app['ids'][NOFIX[0]]]['why']}"], d
    assert d["count"] == ["Resubmits 1 job"] and d["detailsOpen"] is False, d
    assert [(b["label"], b["disabled"], b["primary"]) for b in d["buttons"]] == [
        ("Keep As Is", False, False), ("Resubmit 1", False, True)], d["buttons"]
    drv.execute_script(f"document.querySelector('{DLG} [data-r=no]').click()")
    H.wait(drv, f"return !document.querySelector('{DLG}[open]')", 30)
    assert not s.calls("sbatch")


def test_a_resubmit_that_submits_nothing_says_why_once(app):
    drv, s, w = app["drv"], app["srv"], app["w"]
    cid = app["ids"][READY[0]]
    d = _open(app, READY[0])
    assert d["count"] == ["Resubmits 1 job"], d
    (w / f"{READY[1]}.sh").unlink()                          # gone between the preview and the run
    drv.execute_script(f"document.querySelector('{DLG} [data-r=yes]').click()")
    H.wait(drv, f"return !document.querySelector('{DLG}[open]')", 30)
    H.wait(drv, f"return [...document.querySelectorAll('#toasts .toast2 .msg')].some((m) => m.textContent.startsWith({cid!r}))", 180)
    why = _plan(app)[cid]["why"]
    said = [t for t in _toasts(drv) if t[0] != "success"]
    # base: two toasts, "Nothing was resubmitted" and "<id>: the fix produced nothing: ..."
    assert said == [["warning", f"{cid}: nothing was resubmitted: {why}"]], _toasts(drv)
    assert not s.calls("sbatch")
