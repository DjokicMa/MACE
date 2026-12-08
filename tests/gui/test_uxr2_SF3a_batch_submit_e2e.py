"""UXR2-SF3a row 4 (d), its last clause: after Submit the Batch view says what the Submit dialog submitted.

The dialog (lazy/submit_dialog.js open) resolves with {job_ids, where} after a submit to SLURM and with null when
nothing was submitted; Batch Setup's step 4 draws "Submitted N jobs (<ids>)" and "Open Jobs" from that value only.
Real `mace gui` with the fake SLURM (tests/fake_slurm.py) first on its PATH; real clicks in a real browser."""
import pytest

import guiharness as H
import p4util as U
import submit_util as SU

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

B = "#batch-host "
REJECT = "Batch job submission failed: Invalid partition name specified"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sf3asub")
    root = H.examples_copy(tmp)
    cifs = root / "cifs"
    cifs.mkdir()
    for n in ("MgO", "NaCl"):
        (cifs / f"{n}.cif").write_bytes((H.EXAMPLES / "structures" / f"{n}.cif").read_bytes())
    fake = SU.FakeSlurm(tmp / "fs", {"sacct": {}})
    env = SU.fake_env(fake, tmp)
    env.pop("XDG_CACHE_HOME")
    env["MACE_VERSION_PROBE"] = "0"
    a = U.start_app(tmp, root=root, **env)
    try:
        yield a, fake, root
    finally:
        U.stop_app(a)


def js(drv, code, *a):
    return drv.execute_script(code, *a)


def written_batch(drv, name):
    """Batch Setup on cifs/ (two CIFs, the defaults), Preview, Write into ``name``: step 4 with its Submit… button."""
    js(drv, "window.__mace.profile.remember('submitLast', {})")
    js(drv, "window.__mace.run('explorer.batch', {dir: 'cifs'})")
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=rows] tbody tr').length === 2", 120)
    js(drv, f"document.querySelector('{B}[data-go=\"settings\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=cry-form] .sf-field') && !!document.querySelector('{B}[data-part=changed]')", 300)
    js(drv, f"document.querySelector('{B}[data-go=\"preview\"]').click()")
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=plan] tbody tr').length === 2 && !window.__mace.doc().batch.planning", 600)
    js(drv, f"document.querySelector('{B}[data-go=\"write\"]').click()")
    el = drv.find_element("css selector", f"{B}[data-b=name]")
    el.clear()
    el.send_keys(name)
    js(drv, f"document.querySelector('{B}[data-act=write]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=commands]') && !!document.querySelector('{B}[data-act=submit]')", 600)


def open_dialog(drv):
    js(drv, f"document.querySelector('{B}[data-act=submit]').click()")
    H.wait(drv, "return !!document.querySelector('#submit-dialog[open]')", 30)
    H.wait(drv, "const d = document.querySelector('#submit-dialog'); return d && d.querySelector('[data-part=command]') && !d.querySelector('[data-part=previewing]')", 120)
    H.wait(drv, "return !document.querySelector('#submit-dialog [data-act=submit]').disabled", 60)


def closed(drv):
    js(drv, "document.querySelector('#submit-dialog [data-act=cancel]').click()")
    H.wait(drv, "return !document.querySelector('#submit-dialog')", 30)


def nothing_shown(drv):
    assert js(drv, f"return document.querySelector('{B}[data-part=submitted]')") is None
    assert js(drv, "return window.__mace.doc().batch.written.submitted === undefined")


def active_bottom(drv):
    return js(drv, "const a = document.querySelector('.bottom-tab.active'); return a ? a.dataset.bottom : null")


def test_a_batch_submit_says_its_jobs_and_opens_jobs_as_the_dialog_does(app):
    (drv, *_), fake, root = app
    U.reset(drv)
    fake.update(reject_with=None)
    written_batch(drv, "batch_sub")
    fake.log_file.write_text("")
    nothing_shown(drv)
    open_dialog(drv)
    js(drv, "document.querySelector('#submit-dialog [data-act=submit]').click()")
    H.wait(drv, "return !document.querySelector('#submit-dialog')", 120)
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=submitted]')", 30)
    sb = [c for c in fake.calls("sbatch") if "--test-only" not in c["argv"]]
    assert len(sb) == 1
    arr = [c for c in fake.calls("scontrol") if c["argv"][1] == "release"][0]["argv"][2]
    line = js(drv, f"return document.querySelector('{B}[data-part=submitted]').innerText.replace(/\\s+/g, ' ').trim()")
    assert line == f"Submitted 2 jobs ({arr}_0-1) Open Jobs"
    assert js(drv, "return window.__mace.doc().batch.written.submitted") == {"job_ids": [f"{arr}_0", f"{arr}_1"], "where": "slurm"}
    # the dialog's own notice names the same jobs; its "Open Jobs" and the Batch line's end in the same bottom tab
    toast = [t for t in U.toasts(drv) if "Submitted 2 jobs" in t][0]
    assert f"{arr}_0" in toast and f"{arr}_1" in toast
    js(drv, "[...document.querySelectorAll('#toasts > * button')].find((b) => b.textContent.trim() === 'Open Jobs').click()")
    H.wait(drv, "const a = document.querySelector('.bottom-tab.active'); return a && a.dataset.bottom === 'jobs'", 10)
    by_toast = active_bottom(drv)
    js(drv, "window.__mace.run('view.tasks')")
    H.wait(drv, "const a = document.querySelector('.bottom-tab.active'); return a && a.dataset.bottom !== 'jobs'", 10)
    js(drv, f"document.querySelector('{B}[data-part=submitted] [data-act=jobs]').click()")
    H.wait(drv, "const a = document.querySelector('.bottom-tab.active'); return a && a.dataset.bottom === 'jobs'", 10)
    assert active_bottom(drv) == by_toast == "jobs"
    U.no_errors(drv)


def test_cancel_and_a_failed_submit_show_nothing(app):
    (drv, *_), fake, root = app
    U.reset(drv)
    fake.update(reject_with=None)
    written_batch(drv, "batch_none")
    fake.log_file.write_text("")
    # Cancel: the dialog resolves with null, the Batch view draws no line
    open_dialog(drv)
    closed(drv)
    nothing_shown(drv)
    assert [c for c in fake.calls("sbatch") if "--test-only" not in c["argv"]] == []
    # a failed submit (sbatch refuses): the dialog stays open with its error; closed, it resolves with null
    fake.update(reject_with=REJECT)
    try:
        open_dialog(drv)
        js(drv, "document.querySelector('#submit-dialog [data-act=submit]').click()")
        H.wait(drv, "const d = document.querySelector('#submit-dialog'); return d && !!d.querySelector('[data-part=error]')", 120)
        closed(drv)
        nothing_shown(drv)
    finally:
        fake.update(reject_with=None)
