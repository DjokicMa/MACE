"""Settings › Install and set up in Firefox and Chromium: the Programs and codes page, the Data access and licenses page,
and Open in Settings in the Builder's Needs Setup dialog.

- Programs and codes draws GET install/status's rows in two groups, Codes (the visible codes of mace codes) and Programs
  (xtb, DFTB+, Zeo++, ffmpeg: "code" names an engine only), then the QE pseudopotential families with the words that
  MACE never downloads one. No button installs anything: a code has Set Module or Folder… (mace site set through
  site/edit) and the page's Check, which runs mace site check for the visible codes with no_sbatch (never a test job);
  a program's Copy field holds one runnable line or none.
- Data access and licenses says whether the Materials Project key is set, never its value (a fake key in the test's own
  home); an acknowledgment the user gave has Withdraw…, which shows what withdrawing does before anything changes
  (Cancel is the default), then renames the record and deletes nothing; a dated license acceptance has no button; no
  academic-only model is named unless the user acknowledged it.
- Each row of the Needs Setup dialog has Open in Settings: it closes the dialog first, then Settings opens at the page
  of the same item with that row in view, its control focused and marked.

Through the real ``mace gui`` child process, nothing installed or downloaded: the server's pip is the fake of
tests/test_uxr2_SETUP_pyextras.py, the Builder's setups the stand-ins of tests/gui/bld_fake_kinds.py, and every record
(acknowledgments, acceptances, site settings) lives in the test's own folders.
"""
import json
import os
import re
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

GUI_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GUI_DIR.parent))
from test_uxr2_SETUP_pyextras import Fake  # noqa: E402

SENTINEL = "mp-key-sentinel-7f3a9c"
WORDS = {"found": "found", "missing": "not found", "installing": "installing", "failed": "failed",
         "not_here": "not installable here", "needs_ack": "needs your acknowledgment"}
NOT_CHECKED = "not checked yet: Check runs mace site check"
PSEUDO = "MACE never downloads pseudopotentials: install one from a tarball you downloaded"
#: the page's API requests from here on: method, path (no query) and body
NET = """if (!window.__insNet) { const log = window.__insNet = [], f0 = window.fetch;
  window.fetch = (u, o) => { const s = String(u); if (/(^|\\/)api\\//.test(s)) log.push([(o && o.method) || (o && o.body ? 'POST' : 'GET'),
    s.replace(/^(.*\\/)?api\\//, '').replace(/\\?.*$/, ''), (o && typeof o.body === 'string') ? o.body : '']); return f0(u, o); }; }
  window.__insNet.length = 0;"""
#: each drawn row: id, group, status word, its status cell's text, its buttons' names and texts, copy fields, titles
ROWS = """return [...document.querySelectorAll('#settings .ins-pane tr[data-row-id]')].map((tr) => ({id: tr.dataset.rowId,
  group: tr.closest('table').getAttribute('aria-labelledby').split('-').pop(), state: tr.dataset.state,
  word: tr.querySelector('.ins-st').textContent, status: tr.children[2].textContent.replace(/\\s+/g, ' ').trim(),
  names: [...tr.querySelectorAll('.ins-act button')].map((b) => b.getAttribute('aria-label') || b.textContent),
  buttons: [...tr.querySelectorAll('.ins-act button')].map((b) => b.textContent),
  codes: [...tr.querySelectorAll('.bns-cmd code')].map((c) => c.textContent),
  text: tr.textContent.replace(/\\s+/g, ' ').trim(), titled: [...tr.querySelectorAll('[title]')].length}))"""


def _record_acknowledgment(xdg):
    """EPINET acknowledged by the user ("flag"), in the server's own config folder."""
    from mace.builder import licenses
    from mace.utils import license_ack
    c = licenses.COMPONENTS["epinet"]
    return license_ack.record("epinet", "flag", license=c.license, statement="test statement",
                              directory=Path(xdg) / "mace" / "licenses", filename="epinet.json")


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"setup_pages2_{request.param}")
    fake = Fake(tmp)
    keep = ("MACE_TEST_HOOKS", "MACE_TEST_SETUP_PIP", "FAKE_SITE", "FAKE_ONLY", "FAKE_PURELIB", "FAKE_CONDA",
            "PYTHONNOUSERSITE", "HOME", "XDG_DATA_HOME")
    extra = {k: fake.env[k] for k in keep}
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    data = Path(extra["XDG_DATA_HOME"])
    # an acknowledgment with its download (the folder withdrawal keeps), a gated model's dated acceptance and an unpacked
    # QE family's: every record in the test's own folders
    _record_acknowledgment(xdg)
    (data / "mace-tool" / "builder" / "epinet").mkdir(parents=True)
    (data / "mace-tool" / "builder" / "epinet" / "nets.txt").write_text("stand-in\n" * 100)
    from mace.codes.qe import pseudo
    from mace.preopt import registry
    gated = next(m for m in registry.load(scope=None) if m.get("gated"))
    folder = data / "mace-tool" / "mlip" / gated["id"]
    folder.mkdir(parents=True)
    (folder / "ACCEPTED.json").write_text(json.dumps({"id": gated["id"], "license": gated["weights"]["license"],
                                                     "how": "typed", "accepted_utc": "2026-11-29T08:00:00Z"}))
    proot = tmp / "pseudo"
    family = pseudo.DEFAULTS["PBE"]
    pseudo.ensure_unpacked(family, root=proot)
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_GUI_TEST_BUILDER_KINDS="bld_fake_kinds", MP_API_KEY=SENTINEL, HF_TOKEN="",
                                   MACE_QE_PSEUDO_ROOT=str(proot),
                                   PYTHONPATH=os.pathsep.join([fake.env["PYTHONPATH"], str(GUI_DIR)]), **extra)
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
    except BaseException:
        proc.terminate()
        proc.wait(timeout=15)
        raise
    try:
        yield {"drv": drv, "base": base, "fake": fake, "xdg": xdg, "data": data, "tmp": tmp, "gated": gated,
               "family": family, "browser": request.param}
    finally:
        try:
            drv.quit()
        finally:
            proc.terminate()
            proc.wait(timeout=20)


def status(base, page):
    st, _, r = U.req(base, f"api/install/status?page={page}")
    assert st == 200, r
    return r["rows"]


def show(drv, page):
    """Settings at `page`, its rows drawn; the page's requests logged from before it opened."""
    G.open_settings(drv, "appearance")
    drv.execute_script(NET)
    G.section(drv, page)
    H.wait(drv, f"return !!document.querySelector('#settings .ins-pane[data-page=\"{page}\"] tr[data-row-id]')", 120)


def net(drv, prefix=("install/", "builder/", "tasks", "submit/", "site/")):
    return [r for r in drv.execute_script("return window.__insNet.slice()") if r[1].startswith(prefix)]


def close(drv):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def academic_labels():
    from mace.preopt import registry
    return [m["label"] for m in registry.load(scope=None, include_academic=True) if m.get("academic")]


def test_programs_and_codes_two_groups_and_no_install_button(app):
    drv = app["drv"]
    show(drv, "programs")
    assert net(drv) == [["GET", "install/status", ""]], net(drv)        # nothing but the rows before a click
    want = status(app["base"], "programs")
    got = drv.execute_script(ROWS)
    order = ["codes", "programs", "pseudopotentials"]
    assert [r["id"] for r in got] == [r["id"] for r in sorted(want, key=lambda r: order.index(r["group"]))], got
    heads = drv.execute_script("return [...document.querySelectorAll('#settings .ins-pane .ins-group')].map((h) => h.textContent)")
    assert heads[:2] == ["Codes", "Programs"], heads
    by = {r["id"]: r for r in want}
    codes = [r for r in got if r["group"] == "codes"]
    assert codes and [r["id"] for r in codes] == [r["id"] for r in want if r["group"] == "codes"], codes
    assert {r["id"] for r in got if r["group"] == "programs"} >= {"xtb", "dftb", "zeopp", "ffmpeg"}, got
    for r in got:
        w = by[r["id"]]
        assert r["word"] == WORDS[w["state"]], (r, w)
        if w["state"] != "found":
            assert w["reason"] and w["reason"] in r["status"], (r, w)       # the reason is text in the row
        assert r["titled"] == 0, r
        assert not [b for b in r["buttons"] if "Install" in b or "Download" in b], r      # MACE installs none of them
        if r["group"] == "codes":
            assert r["names"] == [f"Set the module or folder of {w['label']}…"] and r["buttons"] == ["Set Module or Folder…"], r
            assert w["state"] == "found" or NOT_CHECKED in r["status"], r  # no record of mace site check here yet
        else:
            assert len(r["codes"]) <= 1 and all("\n" not in c and c.strip() for c in r["codes"]), r   # one runnable line or none
    assert "code" not in " ".join(heads[1:]).lower(), heads                 # the programs are not called codes
    note = drv.execute_script("const n = document.querySelector('#settings .ins-note'); return n && [n.textContent, !!n.querySelector('[data-copy], button')]")
    assert note and note[0].startswith(PSEUDO) and "--from-tarball PATH" in note[0] and not note[1], note
    close(drv)
    U.no_errors(drv)


def test_check_runs_mace_site_check_for_the_codes_without_a_test_job(app):
    drv = app["drv"]
    show(drv, "programs")
    codes = [r["id"] for r in status(app["base"], "programs") if r["group"] == "codes"]
    drv.execute_script(NET)
    drv.execute_script("document.querySelector('#settings [data-ins=\"check\"]').click()")
    H.wait(drv, "return [...window.__insNet].some((r) => r[1] === 'submit/site-check')", 20)
    sent = [json.loads(b) for m, p, b in net(drv) if p == "submit/site-check"]
    assert sent == [{"codes": codes, "no_sbatch": True}], sent
    H.wait(drv, "const s = document.querySelector('#settings .ins-say'); return !!s && /^(Checked|mace site check stopped)/.test(s.textContent)", 300)
    said = drv.execute_script("return document.querySelector('#settings .ins-say').textContent")
    assert said.startswith("Checked ") and "(mace site check): " in said, said
    H.wait(drv, "return !!document.querySelector('#settings .ins-pane[data-page=\"programs\"] tr[data-row-id]')", 60)
    after = {r["id"]: r for r in drv.execute_script(ROWS)}
    assert not [c for c in codes if NOT_CHECKED in after[c]["status"]], after   # the record is read again
    close(drv)
    U.no_errors(drv)


def test_set_module_or_folder_runs_mace_site_set(app):
    drv = app["drv"]
    show(drv, "programs")
    code = next(r for r in status(app["base"], "programs") if r["group"] == "codes")
    drv.execute_script(NET)
    drv.execute_script("document.querySelector(`#settings tr[data-row-id='${arguments[0]}'] [data-site]`).click()", code["id"])
    H.wait(drv, "const d = document.getElementById('install-site'); return !!d && d.open", 30)
    assert drv.execute_script("return document.querySelector('#install-site [data-r=\"yes\"]').disabled")   # nothing to save yet
    keys = drv.execute_script("return [...document.querySelectorAll('#install-site [data-key]')].map((f) => f.dataset.key)")
    assert keys == [f"modules.{code['id']}", f"{code['id']}.bin_dir"], keys
    typed = ("const f = document.querySelectorAll('#install-site [data-key]')[arguments[1]]; f.value = arguments[0];"
             " f.dispatchEvent(new Event('input'))")
    # a value mace site set refuses: its words in the dialog, which stays
    drv.execute_script(typed, "not a module list;", 0)
    drv.execute_script("document.querySelector('#install-site [data-r=\"yes\"]').click()")
    H.wait(drv, "return !!document.querySelector('#install-site .ins-site-err').textContent", 60)
    assert drv.execute_script("return document.getElementById('install-site').open && document.querySelector('#install-site [data-key]').getAttribute('aria-invalid')") == "true"
    folder = str(app["tmp"])                                             # then a folder, the module field emptied
    drv.execute_script(typed, "", 0)
    drv.execute_script(typed, folder, 1)
    drv.execute_script("document.querySelector('#install-site [data-r=\"yes\"]').click()")
    try:
        H.wait(drv, "return !document.getElementById('install-site').open || !!document.querySelector('#install-site .ins-site-err').textContent", 60)
        err = drv.execute_script("return document.getElementById('install-site').open && document.querySelector('#install-site .ins-site-err').textContent")
        assert not err, err
        edits = [json.loads(b) for m, p, b in net(drv) if p == "site/edit"]
        assert [{k: e[k] for k in ("action", "key", "value")} for e in edits] == \
            [{"action": "set", "key": f"modules.{code['id']}", "value": "not a module list;"},
             {"action": "set", "key": f"{code['id']}.bin_dir", "value": folder}], edits
        out = drv.execute_script("return document.querySelector(`#settings tr[data-row-id='${arguments[0]}'] .ins-out`).textContent", code["id"])
        assert out.strip(), out                                              # the command's own words
    finally:
        st, _, info = U.req(app["base"], "api/site/settings")
        U.req(app["base"], "api/site/edit", {"action": "unset", "key": f"{code['id']}.bin_dir", "root_gen": info.get("root_gen")})
    close(drv)
    U.no_errors(drv)


def test_data_access_withdraw_shows_what_it_does_before_the_click(app):
    drv, xdg = app["drv"], app["xdg"]
    record = Path(xdg) / "mace" / "licenses" / "epinet.json"
    kept = record.with_name("epinet.withdrawn.json")
    show(drv, "access")
    assert net(drv) == [["GET", "install/status", ""]], net(drv)
    rows = {r["id"]: r for r in drv.execute_script(ROWS)}
    key = rows["materials-project-key"]
    assert key["state"] == "found" and "Set in the environment mace gui started from." in key["status"], key
    html = drv.execute_script("return document.documentElement.outerHTML")
    assert SENTINEL not in html                                              # whether, never what
    text = drv.execute_script("return document.querySelector('#settings .ins-pane').textContent")
    assert not [n for n in academic_labels() if n in text], text             # no academic-only model named unasked
    ep = rows["epinet"]
    assert ep["state"] == "found" and "acknowledged " in ep["status"] and "(flag)" in ep["status"], ep
    assert ep["buttons"] == ["Withdraw…"] and ep["names"] == ["Withdraw the EPINET acknowledgment…"], ep
    accepted = [r for r in rows.values() if r["group"] == "accepted"]
    assert {r["id"] for r in accepted} >= {f"accepted-{app['gated']['id']}", f"accepted-{app['family']}"}, accepted
    assert all(r["buttons"] == [] and "accepted " in r["status"] for r in accepted), accepted   # read-only
    # Withdraw…: what it does, Cancel the default; nothing changes on Cancel
    drv.execute_script(NET)
    drv.execute_script("document.querySelector('#settings tr[data-row-id=\"epinet\"] [data-withdraw]').click()")
    H.wait(drv, "const d = document.getElementById('install-withdraw'); return !!d && d.open", 30)
    assert [json.loads(b) for m, p, b in net(drv) if p == "install/withdraw"] == [{"id": "epinet"}], net(drv)
    said = drv.execute_script("return document.querySelector('#install-withdraw .dlg-body').textContent")
    folder = app["data"] / "mace-tool" / "builder" / "epinet"
    assert said.startswith("Withdraw your acknowledgment of EPINET (") and "MACE then refuses it again" in said, said
    assert f"What is downloaded stays in {folder} (" in said and "MACE deletes nothing." in said, said
    assert "Results you already made keep their" in said, said
    focus = drv.execute_script("return [document.activeElement.dataset.r, document.querySelector('#install-withdraw [data-r=\"yes\"]').textContent,"
                               " document.querySelector('#install-withdraw [data-r=\"yes\"]').classList.contains('danger')]")
    assert focus == ["no", "Withdraw", True], focus
    drv.execute_script("document.querySelector('#install-withdraw [data-r=\"no\"]').click()")
    H.wait(drv, "return !document.getElementById('install-withdraw').open", 10)
    assert len([r for r in net(drv) if r[1] == "install/withdraw"]) == 1 and record.is_file() and not kept.exists(), net(drv)
    # Withdraw: the record renamed with its history; the download stays; MACE refuses EPINET again
    try:
        drv.execute_script("document.querySelector('#settings tr[data-row-id=\"epinet\"] [data-withdraw]').click()")
        H.wait(drv, "const d = document.getElementById('install-withdraw'); return !!d && d.open", 30)
        drv.execute_script("document.querySelector('#install-withdraw [data-r=\"yes\"]').click()")
        H.wait(drv, "return [...window.__insNet].some((r) => r[1] === 'install/withdraw' && r[2].includes('accept'))", 30)
        sent = [json.loads(b) for m, p, b in net(drv) if p == "install/withdraw"]
        assert sent == [{"id": "epinet"}, {"id": "epinet"}, {"id": "epinet", "accept": True}], sent
        try:
            H.wait(drv, "const tr = document.querySelector('#settings tr[data-row-id=\"epinet\"]'); return !tr || tr.dataset.state !== 'found' || !!tr.querySelector('.ins-out').textContent", 60)
        except AssertionError:
            raise AssertionError(f"the EPINET row after Withdraw: requests {net(drv)}")
        row = drv.execute_script("const tr = document.querySelector('#settings tr[data-row-id=\"epinet\"]'); return tr && [tr.dataset.state, tr.querySelector('.ins-out').textContent]")
        assert row is None or (row[0] != "found" and row[1] == "Withdrawn. EPINET needs your acknowledgment again."), row
        assert not record.exists() and kept.is_file() and json.loads(kept.read_text()).get("withdrawn_utc"), kept
        assert (folder / "nets.txt").is_file()                              # MACE deletes nothing
        st = {r["id"]: r for r in status(app["base"], "builder")}
        assert st["epinet"]["state"] == "needs_ack", st["epinet"]
    finally:
        if kept.exists():
            kept.unlink()
        _record_acknowledgment(xdg)
    close(drv)
    U.no_errors(drv)


def test_the_key_is_present_or_absent_only(app, tmp_path):
    """The same page with no key in the server's environment: "not found" with where to set it; with the fake key (the
    module's server) "found" and the value nowhere in the page (the case above)."""
    drv = app["drv"]
    root, xdg = H.examples_copy(tmp_path), tmp_path / "xdg"
    home = tmp_path / "home"
    home.mkdir()
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MP_API_KEY="", HF_TOKEN="", HOME=str(home), XDG_DATA_HOME=str(tmp_path / "data"))
    try:
        H.load(drv, base)
        show(drv, "access")
        rows = {r["id"]: r for r in drv.execute_script(ROWS)}
        key, hf = rows["materials-project-key"], rows["hugging-face"]
        assert key["state"] == "missing" and key["word"] == "not found" and "Set MP_API_KEY to your own Materials Project API key" in key["status"], key
        assert hf["state"] == "missing" and hf["codes"] == ["hf auth login"], hf
        assert not [r for r in rows.values() if r["group"] == "acknowledgments" and r["state"] == "found"], rows
        # with no key, a Materials Project kind waits on it: its Open in Settings lands on the key's row here
        assert open_at(drv, base, "key"), "no (needs setup) kind waits on the Materials Project key"
        # and one that also waits on an acknowledgment (Materials Project's non-commercial data): that row there too
        assert open_at(drv, base, "acknowledge"), "no (needs setup) kind waits on an acknowledgment and a key"
        U.no_errors(drv)
    finally:
        proc.terminate()
        proc.wait(timeout=20)
        H.load(drv, app["base"])
        H.wait(drv, "return document.documentElement.dataset.appReady === '1'", 60)


#: the Needs Setup dialog's route -> the page its Open in Settings lands on
ROUTE_PAGE = {"pip": "python", "setup": "builder", "key": "access", "acknowledge": "access"}


def open_at(drv, base, route):
    """Open in Settings on the first "(needs setup)" kind's row of `route`: the dialog closes, then Settings shows the
    row of the same item (in view, its control or the row focused, marked). False when no kind here has such a row."""
    st, _, manifest = U.req(base, "api/builder/manifest")
    assert st == 200, manifest
    pick = None
    for k in manifest["kinds"]:
        refs = k["refusals"]
        if not k["placement"] or k["action_ids"] or k["available"] or not refs:
            continue
        if all(r.get("fix") == "acknowledge" for r in refs) or not all(r["category"] in ("build", "license") for r in refs):
            continue
        routes = [(r.get("how") or {}).get("route") for r in refs]
        tools = {(r.get("how") or {}).get("tool") for r in refs if (r.get("how") or {}).get("route") == "setup"}
        for r in refs:
            h = r.get("how") or {}
            if h.get("route") == route and not (route == "acknowledge" and h.get("tool") in tools) and \
                    not (route == "setup" and "acknowledge" in routes):
                pick = (k, r)
                break
        if pick:
            break
    if pick is None:
        return False
    kind, ref = pick
    page = ROUTE_PAGE[route]
    rid = re.sub(r"[-_.]+", "-", ref["value"].lower()) if route == "pip" else f"{ref['value']}-key" if route == "key" else ref["value"]
    close(drv)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === arguments[0])", 90, f"build.{kind['id']}")
    drv.execute_script("window.__mace.run(arguments[0])", f"build.{kind['id']}")
    H.wait(drv, "const d = document.getElementById('builder-needs'); return !!d && d.open", 30)
    li = f"document.querySelectorAll('#builder-needs .bns-row')[{kind['refusals'].index(ref)}]"
    name = drv.execute_script(f"const b = {li}.querySelector('[data-open]'); return [b.textContent, b.getAttribute('aria-label'), !!b.closest('.bns-act')]")
    assert name == ["Open in Settings", f"Open in Settings: {ref['value']}", False], name     # its action row is unchanged
    # the row's 2 s mark, seen when it is set
    drv.execute_script("""window.__insMarked = []; new MutationObserver((ms) => ms.forEach((m) => { const t = m.target;
      if (t.classList && t.classList.contains('ins-mark')) window.__insMarked.push(t.dataset.rowId); }))
      .observe(document.body, {subtree: true, attributes: true, attributeFilter: ['class']});""")
    drv.execute_script(f"{li}.querySelector('[data-open]').click()")
    H.wait(drv, "return !!document.querySelector('dialog#settings[open]')", 30)
    assert not drv.execute_script("return document.getElementById('builder-needs').open")          # never two dialogs
    H.wait(drv, f"""const tr = document.activeElement && document.activeElement.closest('#settings .ins-pane[data-page="{page}"] tr[data-row-id]');
      return !!tr && tr.dataset.rowId === arguments[0]""", 120, rid)
    seen = drv.execute_script("""const tr = document.activeElement.closest('tr'), p = document.getElementById('set-pane').getBoundingClientRect(),
        r = tr.getBoundingClientRect();
      return {mark: window.__insMarked.includes(tr.dataset.rowId), inView: r.top >= p.top - 1 && r.bottom <= p.bottom + 1,
        active: document.querySelector('#settings .set-nav-item.active').dataset.sec}""")
    assert seen["mark"] and seen["inView"] and seen["active"] == page, seen
    close(drv)
    return True


@pytest.mark.parametrize("route", ["pip", "setup"])
def test_open_in_settings_closes_the_dialog_and_lands_on_the_row(app, route):
    if not open_at(app["drv"], app["base"], route):
        pytest.skip(f"no (needs setup) kind here has a {route} row")
    U.no_errors(app["drv"])


# A confirmation opened again right after its Cancel: the close event of the canceled opening can arrive after the
# new opening has started (seen in Chromium: Cancel's close() at 122 ms, the second showModal at 136 ms, that close
# event at 138 ms). It answers its own opening only: the new one still waits for its own button. The late event is
# made certain here: held at the document when it comes, sent again once the dialog is open the second time.
HOLD = """window.__held = null; window.__hold = (e) => { if (e.target.id === arguments[0] && e.isTrusted && !window.__held) {
  e.stopImmediatePropagation(); window.__held = e.target; } }; document.addEventListener('close', window.__hold, true);"""
#: requests that would accept, answered here and never sent (nothing is set up or recorded); each one logged
BLOCK = """if (!window.__f1) { const f1 = window.__f1 = window.fetch; window.fetch = (u, o) => {
  const s = String(u), body = (o && typeof o.body === 'string') ? o.body : '';
  if (/api\\/builder\\/(setup|acknowledge)\\//.test(s) && body.includes('"accept"')) {
    window.__insNet.push(['POST', s.replace(/^(.*\\/)?api\\//, '').replace(/\\?.*$/, ''), body]);
    return Promise.resolve(new Response(JSON.stringify({error: 'not sent: the test answers it'}),
      {status: 400, headers: {'Content-Type': 'application/json'}})); }
  return f1(u, o); }; }"""
UNBLOCK = "if (window.__f1) { window.fetch = window.__f1; window.__f1 = null; }"


def _opened_again_after_a_late_close(drv, opener, dlg):
    """`opener` (a button's selector) opens `dlg`; Cancel, then the same opening again while Cancel's close event is
    still on its way; that event is sent once the dialog is open. One element with that id at every step."""
    one = f"return document.querySelectorAll('#{dlg}').length"
    drv.execute_script(HOLD, dlg)
    try:
        drv.execute_script("document.querySelector(arguments[0]).click()", opener)
        H.wait(drv, f"const d = document.getElementById('{dlg}'); return !!d && d.open", 60)
        assert drv.execute_script(one) == 1
        drv.execute_script(f"document.querySelector('#{dlg} [data-r=\"no\"]').click()")
        H.wait(drv, f"return !!window.__held && !document.getElementById('{dlg}').open", 10)
    finally:
        drv.execute_script("document.removeEventListener('close', window.__hold, true)")
    drv.execute_script("document.querySelector(arguments[0]).click()", opener)
    H.wait(drv, f"const d = document.getElementById('{dlg}'); return !!d && d.open", 60)
    assert drv.execute_script(one) == 1
    drv.execute_script("window.__held.dispatchEvent(new Event('close'))")
    assert drv.execute_script(f"return document.getElementById('{dlg}').open") is True    # still waiting for its button
    assert drv.execute_script(one) == 1


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_a_late_close_never_answers_the_next_withdraw(app, answer):
    drv, xdg = app["drv"], app["xdg"]
    record = Path(xdg) / "mace" / "licenses" / "epinet.json"
    kept = record.with_name("epinet.withdrawn.json")
    opener = '#settings tr[data-row-id="epinet"] [data-withdraw]'
    show(drv, "access")
    # Cancel gives the focus back to Withdraw… as before (a keyboard user's opening: the button focused, then pressed)
    drv.execute_script("const b = document.querySelector(arguments[0]); b.focus(); b.click()", opener)
    H.wait(drv, "const d = document.getElementById('install-withdraw'); return !!d && d.open", 60)
    drv.execute_script("document.querySelector('#install-withdraw [data-r=\"no\"]').click()")
    H.wait(drv, "return document.activeElement && document.activeElement.matches(arguments[0])", 10, opener)
    drv.execute_script(NET)
    try:
        _opened_again_after_a_late_close(drv, opener, "install-withdraw")
        drv.execute_script(f"document.querySelector('#install-withdraw [data-r=\"{answer}\"]').click()")
        H.wait(drv, "return !document.getElementById('install-withdraw').open", 10)
        if answer == "yes":
            H.wait(drv, "return [...window.__insNet].some((r) => r[1] === 'install/withdraw' && r[2].includes('accept'))", 30)
            H.wait(drv, "const tr = document.querySelector('#settings tr[data-row-id=\"epinet\"]'); return !tr || tr.dataset.state !== 'found'", 60)
        sent = [json.loads(b) for m, p, b in net(drv) if p == "install/withdraw"]
        accepts = [s for s in sent if s.get("accept")]
        assert sent[:2] == [{"id": "epinet"}, {"id": "epinet"}], sent
        assert accepts == ([{"id": "epinet", "accept": True}] if answer == "yes" else []), sent
        assert (kept.is_file() and not record.exists()) if answer == "yes" else (record.is_file() and not kept.exists())
    finally:
        if kept.exists():
            kept.unlink()
        if not record.exists():
            _record_acknowledgment(xdg)
    close(drv)
    U.no_errors(drv)


def _builder_row(base, kind):
    rows = [r for r in status(base, "builder") if r["action"].get("kind") == kind and r["state"] != "installing"]
    assert rows, f"no Builder tools row with a {kind} action here"
    return rows[0]


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_a_late_close_never_answers_the_next_setup_plan(app, answer):
    drv = app["drv"]
    row = _builder_row(app["base"], "setup")
    opener = f'#settings tr[data-row-id="{row["id"]}"] [data-b="setup"]'
    show(drv, "builder")
    drv.execute_script(BLOCK)
    try:
        _opened_again_after_a_late_close(drv, opener, "builder-needs-plan")
        drv.execute_script(f"document.querySelector('#builder-needs-plan [data-r=\"{answer}\"]').click()")
        H.wait(drv, "return !document.getElementById('builder-needs-plan').open", 10)
        if answer == "yes":
            H.wait(drv, "return [...window.__insNet].some((r) => r[1].startsWith('builder/setup/') && r[2].includes('accept'))", 30)
        sent = [json.loads(b) for m, p, b in net(drv) if p == f"builder/setup/{row['action']['tool']}"]
        assert sent[:2] == [{"plan": True}, {"plan": True}], sent
        assert [s for s in sent if s.get("accept")] == ([{"accept": True}] if answer == "yes" else []), sent
    finally:
        drv.execute_script(UNBLOCK)
    close(drv)
    U.no_errors(drv)


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_a_late_close_never_records_an_acknowledgment(app, answer):
    """Nothing is recorded unless the click on that opening said Acknowledge: the late close of a canceled opening
    answers nothing, and the second opening's Cancel records nothing (the server's folder is read)."""
    drv, xdg = app["drv"], app["xdg"]
    row = _builder_row(app["base"], "acknowledge")
    tool = row["action"]["tool"]
    folder = Path(xdg) / "mace" / "licenses"
    before = sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []
    opener = f'#settings tr[data-row-id="{row["id"]}"] [data-b="acknowledge"]'
    show(drv, "builder")
    drv.execute_script(BLOCK)
    try:
        _opened_again_after_a_late_close(drv, opener, "builder-acknowledge")
        drv.execute_script(f"document.querySelector('#builder-acknowledge [data-r=\"{answer}\"]').click()")
        H.wait(drv, "return !document.getElementById('builder-acknowledge').open", 10)
        if answer == "yes":
            H.wait(drv, "return [...window.__insNet].some((r) => r[1].startsWith('builder/acknowledge/') && r[2].includes('accept'))", 30)
        sent = [json.loads(b) for m, p, b in net(drv) if p == f"builder/acknowledge/{tool}"]
        assert sent[:2] == [{}, {}], sent
        assert [s for s in sent if s.get("accept")] == ([{"accept": True}] if answer == "yes" else []), sent
    finally:
        drv.execute_script(UNBLOCK)
    assert (sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []) == before     # nothing recorded
    close(drv)
    U.no_errors(drv)
