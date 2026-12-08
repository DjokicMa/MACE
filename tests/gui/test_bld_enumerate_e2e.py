"""The Enumerate panel and its results gallery (BUILDER BK109, §8 BK59-BK65, §6 BK47-BK54, BK87-BK88;
BUILDER_UX_AUDIT.md §3.5, §3.8, §4.0), and a pool build's Work folder: Build › Enumerate › Enumerate Functional
Groups… opens `builder_enumerate` on the open molecule (the module requested, not the generic dialog's job
refusal); its estimate line, thumbnails, Job folder and Create All N; the job's progress, Cancel and Resume; the
large-run question; the gallery's filter, Save, Save as Class and Send to Screen; the narrow layout; the Work folder
row of a single pool build. Checked through the real `mace gui` child process in Firefox and, when a chromedriver is
found, in Chromium.

Sources of the expected values (V2):
- benzene's isomer counts with identical substituents, known from chemistry (one substituent 1, two 3, three 3;
  PB-E2a's table derives each by Burnside and a brute-force oracle): F on its six H up to 2 groups is 4 candidates,
  up to 3 is 7; F and Cl up to 2 is 2 + 3 + 3 + 3 = 11 (two different X, Y: 3 more), so F, Cl and OH up to 3 is
  read from the job's own index (index.jsonl, read here), never typed; the benzene is a regular hexagon written
  here with its H in ring order, so H7-H8 are ortho, H7-H9 meta, H7-H10 para (the labels' rule: PB-E2a's hand-off);
- the large-run threshold from the server's environment (MACE_BUILDER_LARGE_COUNT, set here) and the texts from
  mace.builder.jobs and mace.gui.builder_routes (NO_OUT, NO_WORK), read from the modules;
- the budgets: 20 × 1024 bytes gzip -9 (contract BK88), the constant read from tests/gui/test_builder_entry_e2e.py
  (as test_bld_dialog_e2e.py reads it);
- the document-free path on every periodicity: tests/bld_jobs_kinds.py's fake chains (``fakejob.chain<p>d``, loaded
  as the server's test kinds), 6 candidates each by their own default (``chain.count``), periodicity p by
  construction.
"""
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

GUI_DIR = Path(__file__).resolve().parent
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
KIND = "enumerate.groups"
DLG = f"document.getElementById('builder-{KIND}')"
GAL = "document.getElementById('bld-gallery')"
BENZENE = "benzene.xyz"
H_ATOMS = [6, 7, 8, 9, 10, 11]                   # the editor's atom indices start at 0 (the GUI's numbers at 1)
LARGE_COUNT = 20
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"
NEW_MODULES = ("js/lazy/builder_enumerate.js", "js/lazy/builder_gallery.js", "js/lazy/builder_job.js")

pytestmark = pytest.mark.gui


def _benzene_xyz():
    lines = []
    for el, r in (("C", 1.39), ("H", 1.39 + 1.09)):
        for i in range(6):
            a = math.radians(60 * i)
            lines.append(f"{el} {r * math.cos(a):.6f} {r * math.sin(a):.6f} 0.000000")
    return "12\nbenzene, a regular hexagon\n" + "\n".join(lines) + "\n"


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


def _budget():
    """The constant of test_builder_entry_e2e.py's budget check (`<= 20 * 1024`), read from its source."""
    src = (GUI_DIR / "test_builder_entry_e2e.py").read_text()
    m = re.search(r"assert own \+ frame \+ css <= (\d+) \* (\d+)", src)
    assert m, "the budget line of test_builder_entry_e2e.py moved"
    return int(m.group(1)) * int(m.group(2))


def _gz(rel):
    return len(gzip.compress((STATIC / rel).read_bytes(), 9))


def test_the_new_modules_and_their_stylesheet_within_their_budgets():
    """BK88: each new panel module and its stylesheet within 20 KB gzip; the shared frame's sum unchanged in kind."""
    budget = _budget()
    for rel in NEW_MODULES + ("css/builder_enumerate.css",):
        size = _gz(rel)
        print(f"BK88 {rel} {size} <= {budget} bytes gzip -9")
        assert size <= budget, (rel, size)
    frame = _gz("js/lazy/builder_dialog.js") + _gz("js/lazy/builder_util.js") + _gz("css/builders.css")
    print(f"BK88 frame {frame} <= {budget} ({budget - frame} left)")
    assert frame <= budget


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    pytest.importorskip("selenium.webdriver")
    pytest.importorskip("ase")
    tmp = tmp_path_factory.mktemp("bldenume2e")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    (root / BENZENE).write_text(_benzene_xyz())
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   XDG_DATA_HOME=str(tmp / "xdgdata"), MACE_CONFIG_DIR=str(tmp / "cfg"),
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_BUILDER_LARGE_COUNT=str(LARGE_COUNT),
                                   MACE_GUI_TEST_HOOKS="1", MACE_GUI_TEST_BUILDER_KINDS="bld_jobs_kinds",
                                   PYTHONPATH=str(GUI_DIR.parent))
    st, _, manifest = U.req(base, "api/builder/manifest")
    assert st == 200, manifest
    yield {"base": base, "root": root, "manifest": manifest}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    drv = browser
    drv.execute_script("window.__mace.closeAll && window.__mace.closeAll()")
    drv.execute_script(CLEAR)
    U.reset(drv)
    H.wait(drv, f"return window.__mace.commands.some((c) => c.id === 'build.{KIND}')", 60)
    yield drv
    drv.execute_script("for (const d of document.querySelectorAll('dialog[open]')) { if (d.__frame) d.__frame.discard(); else d.close(); }")


# ---------------------------------------------------------------- helpers

def js(drv, src, *a):
    return drv.execute_script(src, *a)


def kinds(served):
    return {k["id"]: k for k in served["manifest"]["kinds"]}


def needs_rdkit(drv):
    H.wait(drv, "return window.__mace.menuReason(arguments[0]) === '' || /RDKit|rdkit/.test(window.__mace.menuReason(arguments[0]))",
           15, f"build.{KIND}")
    if js(drv, "return window.__mace.menuReason(arguments[0])", f"build.{KIND}"):
        pytest.skip("RDKit is not installed: Enumerate Functional Groups is grayed")


def open_panel(drv, groups="F", most=2):
    """Benzene open with its six H selected, then Build › Enumerate › Enumerate Functional Groups…"""
    U.open_doc(drv, BENZENE)
    needs_rdkit(drv)
    js(drv, "window.__mace.editor.select(arguments[0], 'replace')", H_ATOMS)
    js(drv, "window.__mace.run(arguments[0])", f"build.{KIND}")
    H.wait(drv, f"const d = {DLG}; return d && d.open && d.dataset.panel === 'builder_enumerate' && !!d.querySelector('.bld-job')", 40)
    js(drv, f"{DLG}.querySelector('.sf-field[data-key=\"groups.sites\"] [data-sf-usesel]').click()")     # B12: Use Selection
    set_value(drv, "groups.set", groups)
    set_value(drv, "groups.max_per_cell", str(most))


def set_value(drv, key, value):
    js(drv, f"""const d = {DLG}, i = d.querySelector('#sf-' + arguments[0].replace(/[^A-Za-z0-9_-]/g, '_'));
        i.value = arguments[1]; i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""",
       key, value)


def set_folder(drv, value):
    js(drv, f"""const i = {DLG}.querySelector('.bld-job .bld-folder input'); i.value = arguments[0];
        i.dispatchEvent(new Event('input', {{bubbles: true}}))""", value)


def estimate(drv, text, timeout=120):
    return H.wait(drv, f"const p = {DLG}.querySelector('.bld-estimate'); return p && p.textContent.includes(arguments[0]) && p.textContent",
                  timeout, text)


def go(drv):
    return js(drv, f"const b = {DLG}.querySelector('.bld-go'); return {{disabled: b.disabled, label: b.textContent.trim()}}")


def folder_why(drv):
    return js(drv, f"const p = {DLG}.querySelector('.bld-job .bld-folder-why'); return p.hidden ? '' : p.textContent")


def wait_gallery(drv, n, timeout=300):
    H.wait(drv, f"const g = {GAL}; return g && g.open && g.querySelectorAll('.bg-card').length === arguments[0]", timeout, n)


def index_of(served, out):
    path = Path(served["root"]) / out / "index.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()]


# ---------------------------------------------------------------- the cases

def test_the_modules_are_not_loaded_at_boot(browser):
    drv = browser
    names = js(drv, "return performance.getEntriesByType('resource').map((r) => r.name)")
    assert not [n for n in names if re.search(r"builder_(enumerate|gallery|job)\.js|builder_enumerate\.css", n)], names


def test_the_panel_estimates_then_creates_all_and_the_gallery_saves(page, served):
    from mace.gui import builder_routes as BR
    drv = page
    open_panel(drv, "F", 2)
    line = estimate(drv, "4 candidates")
    assert line.startswith("Estimate: 4 candidates, about "), line
    H.wait(drv, f"return {DLG}.querySelectorAll('.bld-thumb').length === 4", 30)
    assert js(drv, f"return [...{DLG}.querySelectorAll('.bld-thumb span')].map((s) => s.textContent)") == ["F7", "F7-F8", "F7-F9", "F7-F10"]
    assert js(drv, f"return {DLG}.querySelector('.bld-thumbs-n').textContent") == "1 of 4"
    # a click shows that candidate in the pane, its label in the readout
    js(drv, f"{DLG}.querySelector('.bld-thumb[data-i=\"3\"]').click()")
    H.wait(drv, f"return {DLG}.querySelector('.bld-thumbs-n').textContent === '4 of 4' && {DLG}.querySelector('.bld-readout').textContent.includes('F7-F10')", 10)
    # Maximum candidates sits in the Job section (the form's own row is not shown)
    assert js(drv, f"return !!{DLG}.querySelector('.bld-job .bld-cap input') && getComputedStyle({DLG}.querySelector('.bld-form .sf-field[data-key=\"jobs.max_candidates\"]')).display")  == "none"
    # no Job folder: Create All N disabled, with the server's reason under the field
    set_folder(drv, "")
    H.wait(drv, f"return {DLG}.querySelector('.bld-go').disabled", 10)
    assert folder_why(drv) == BR.NO_OUT.format(kind=kinds(served)[KIND]["title"])
    set_folder(drv, f"jobs/e2e_f2_{drv.name}")
    H.wait(drv, f"const b = {DLG}.querySelector('.bld-go'); return !b.disabled && b.textContent.trim() === 'Create All (4)'", 20)
    assert folder_why(drv) == ""
    U.shot(drv, "enumerate_filled")
    js(drv, f"{DLG}.querySelector('.bld-go').click()")
    wait_gallery(drv, 4)
    assert not js(drv, f"const d = {DLG}; return !!(d && d.open)")
    lines = index_of(served, f"jobs/e2e_f2_{drv.name}")
    assert [x["variant"]["label"] for x in lines] == ["F7", "F7-F8", "F7-F9", "F7-F10"]
    H.wait(drv, f"return [...{GAL}.querySelectorAll('.bg-pic')].every((p) => p.querySelector('svg'))", 30)
    # each card's formula is the candidate's whole formula (by construction: benzene - n H + n F), real subscripts
    assert js(drv, f"return [...{GAL}.querySelectorAll('.bg-f')].map((x) => x.textContent)") == ["C₆H₅F", "C₆H₄F₂", "C₆H₄F₂", "C₆H₄F₂"]
    # the filter narrows by label
    js(drv, f"const i = {GAL}.querySelector('.bg-head input'); i.value = 'F7-F'; i.dispatchEvent(new Event('input', {{bubbles: true}}))")
    H.wait(drv, f"return {GAL}.querySelectorAll('.bg-card').length === 3", 10)
    js(drv, f"{GAL}.querySelector('.bg-card[data-i=\"2\"]').click()")
    assert js(drv, f"return {GAL}.querySelector('.bg-n').textContent") == "1 selected"
    U.shot(drv, "gallery_selected")
    # Save as Class…: the job's recipe as the class's enumerate block, the open file as its base
    js(drv, f"{GAL}.querySelector('[data-act=\"class\"]').click()")
    H.wait(drv, "const d = document.getElementById('bld-gallery-class'); return d && d.open", 20)
    name = js(drv, "return document.querySelector('#bld-gallery-class input').value")
    js(drv, "document.querySelector('#bld-gallery-class [data-act=\"go\"]').click()")
    H.wait(drv, "const d = document.getElementById('bld-gallery-class'); return !d || !d.open", 30)
    st, _, listing = U.req(served["base"], "api/builder/classes")
    (cls,) = [c for c in listing["classes"] if c["name"] == name]
    assert cls["class"]["enumerate"]["kind"] == KIND and cls["class"]["base"]["path"] == BENZENE, cls
    U.no_errors(drv)


def test_save_from_the_gallery_into_materials_db(page, served):
    """Save…: the selected candidate into the served folder's materials.db; the material is in the database."""
    drv = page
    # one group per browser: the same variant saved twice is refused ("this variant is already saved as …")
    make_job(drv, f"jobs/e2e_save_{drv.name}", "F" if drv.name == "firefox" else "Cl")
    js(drv, f"{GAL}.querySelector('.bg-card').click()")
    js(drv, f"{GAL}.querySelector('[data-act=\"save\"]').click()")
    H.wait(drv, "const d = document.getElementById('bld-gallery-save'); return d && d.open", 20)
    assert js(drv, "return document.querySelector('#bld-gallery-save select').value") == "materials.db"
    U.shot(drv, "gallery_save")
    js(drv, "document.querySelector('#bld-gallery-save [data-act=\"go\"]').click()")
    H.wait(drv, "const d = document.getElementById('bld-gallery-save'); return !d || !d.open"
                " || !d.querySelector('.bld-error').hidden", 60)
    assert js(drv, "const d = document.getElementById('bld-gallery-save'); return d && d.open ? d.querySelector('.bld-error').textContent : ''") == ""
    saved = js(drv, "return [...document.querySelectorAll('#toasts > *')].map((t) => t.textContent).find((t) => /^Saved /.test(t)) || ''")
    mid = re.match(r"Saved (\S+) to materials\.db", saved)
    assert mid, saved
    st, _, mat = U.req(served["base"], f"api/db/material?path=materials.db&id={mid.group(1)}")
    assert st == 200, mat


def test_a_large_run_asks_first_and_cancel_then_resume_finish_it(page, served):
    drv = page
    open_panel(drv, "F,Cl,OH", 3)
    line = estimate(drv, "candidates", 180)
    n = int(re.match(r"Estimate: (?:at most )?([\d,]+) candidates", line).group(1).replace(",", ""))
    assert n > LARGE_COUNT, line                     # so the run is large (the threshold set for this server)
    assert "large: asks before it starts" in line
    set_folder(drv, f"jobs/e2e_big_{drv.name}")
    H.wait(drv, f"return !{DLG}.querySelector('.bld-go').disabled", 20)
    js(drv, f"{DLG}.querySelector('.bld-go').click()")
    H.wait(drv, "const d = document.getElementById('bld-enum-large'); return d && d.open", 10)
    U.shot(drv, "enumerate_large_confirm")
    assert js(drv, "return document.querySelector('#bld-enum-large .dlg-body').textContent").startswith("This run is large (more than 20 candidates).")
    js(drv, "document.querySelector('#bld-enum-large [data-r=\"yes\"]').click()")
    # running: the button's progress, then Cancel at the first written candidates
    H.wait(drv, f"return /^Building… \\d+%$/.test({DLG}.querySelector('.bld-go').textContent.trim())", 60)
    H.wait(drv, f"return /^[1-9][\\d,]* of [\\d,]+ candidates$/.test({DLG}.querySelector('.bld-estimate').textContent)", 120)
    U.shot(drv, "enumerate_running")
    js(drv, f"{DLG}.querySelector('[data-act=\"cancel\"]').click()")
    H.wait(drv, f"const r = {DLG}.querySelector('[data-act=\"resume\"]'); return r && !r.hidden", 60)
    assert js(drv, f"return {DLG}.querySelector('.bld-estimate').textContent").startswith("Canceled at ")
    job = json.loads((Path(served["root"]) / f"jobs/e2e_big_{drv.name}" / "job.json").read_text())
    assert job["status"] == "canceled" and 0 < job["count"] < n, job
    js(drv, f"{DLG}.querySelector('[data-act=\"resume\"]').click()")
    wait_gallery(drv, n, 600)
    assert len(index_of(served, f"jobs/e2e_big_{drv.name}")) == n
    assert json.loads((Path(served["root"]) / f"jobs/e2e_big_{drv.name}" / "job.json").read_text())["status"] == "done"
    U.no_errors(drv)


def test_a_folder_that_holds_this_job_offers_resume(page, served):
    drv = page
    folder = f"jobs/e2e_f1_{drv.name}"
    make_job(drv, folder)
    js(drv, f"{GAL}.close()")
    # the same recipe again (its seed kept, as the seed row's Keep does): the folder holds this job
    seed = json.loads((Path(served["root"]) / folder / "job.json").read_text())["recipe"]["seed"]
    open_panel(drv, "F", 1)
    set_value(drv, "seed", str(seed))
    estimate(drv, "1 candidate")
    set_folder(drv, folder)
    H.wait(drv, f"return !{DLG}.querySelector('.bld-go').disabled", 20)
    js(drv, f"{DLG}.querySelector('.bld-go').click()")
    H.wait(drv, f"const r = {DLG}.querySelector('[data-act=\"resume\"]'); return r && !r.hidden", 60)
    assert folder_why(drv) == f"{folder} already holds this job; resume it or choose a new folder"
    js(drv, f"{DLG}.querySelector('[data-act=\"resume\"]').click()")
    wait_gallery(drv, 1)
    U.no_errors(drv)


def make_job(drv, folder, groups="F", most=1, n=1):
    """A small job through the panel, ending in its gallery."""
    open_panel(drv, groups, most)
    estimate(drv, f"{n} candidate")
    set_folder(drv, folder)
    H.wait(drv, f"return !{DLG}.querySelector('.bld-go').disabled", 20)
    js(drv, f"{DLG}.querySelector('.bld-go').click()")
    wait_gallery(drv, n)


def test_send_to_screen_opens_the_screen_panel_with_the_job(page, served):
    drv = page
    make_job(drv, f"jobs/e2e_screen_{drv.name}")
    js(drv, f"{GAL}.querySelector('[data-act=\"screen\"]').click()")
    H.wait(drv, "const d = document.getElementById('builder-screen.dedupe'); return d && d.open && d.dataset.panel === 'builder_screen'", 20)


def test_send_to_screen_without_the_panel_opens_remove_duplicates_with_the_job(page, served):
    """The manifest fallback until the Screen panel exists: Remove Duplicates' generic dialog, its job filled in."""
    drv = page
    k = kinds(served).get("screen.dedupe")
    if not k or k.get("panel"):
        pytest.skip("screen.dedupe has its own panel here")
    folder = f"jobs/e2e_screen2_{drv.name}"
    make_job(drv, folder)
    js(drv, f"{GAL}.querySelector('[data-act=\"screen\"]').click()")
    H.wait(drv, "const d = document.getElementById('builder-screen.dedupe'); return d && d.open", 20)
    H.wait(drv, "const i = document.getElementById('builder-screen.dedupe').querySelector('#sf-dedupe_job'); return i && i.value === arguments[0]",
           10, f"{folder}/job.json")


@pytest.mark.parametrize("p", [0, 1, 2, 3])
def test_a_kind_without_a_document_opens_the_panel_on_every_periodicity(page, served, p):
    """An enumerating kind that builds from nothing (the panel host of the generic dialog): estimate, Create All N,
    the gallery with that periodicity."""
    drv = page
    kid = f"fakejob.chain{p}d"
    D = f"document.getElementById('builder-{kid}')"
    js(drv, "window.__mace.run(arguments[0])", f"build.{kid}")
    H.wait(drv, f"const d = {D}; return d && d.open && d.dataset.panel === 'builder_enumerate' && !!d.querySelector('.bld-job')", 40)
    H.wait(drv, f"return /^Estimate: 6 candidates, about /.test({D}.querySelector('.bld-estimate').textContent)", 60)
    assert js(drv, f"return {D}.querySelector('.bld-name').hidden && {D}.querySelectorAll('.bld-thumb').length") == 6
    js(drv, f"""const i = {D}.querySelector('.bld-job .bld-folder input'); i.value = arguments[0];
        i.dispatchEvent(new Event('input', {{bubbles: true}}))""", f"jobs/e2e_chain{p}_{drv.name}")
    H.wait(drv, f"const b = {D}.querySelector('.bld-go'); return !b.disabled && b.textContent.trim() === 'Create All (6)'", 20)
    js(drv, f"{D}.querySelector('.bld-go').click()")
    wait_gallery(drv, 6)
    assert set(js(drv, f"return [...{GAL}.querySelectorAll('.bg-p')].map((x) => x.textContent.split(' · ')[0])")) == {f"{p}D"}
    U.no_errors(drv)


def test_the_narrow_layout_puts_the_pane_above_the_form(page, served):
    drv = page
    U.reset(drv, 860, 700)
    open_panel(drv, "F", 1)
    estimate(drv, "1 candidate")
    r = js(drv, f"""const d = {DLG}, p = d.querySelector('.bp-pane').getBoundingClientRect(), f = d.querySelector('.bld-params').getBoundingClientRect(),
        j = d.querySelector('.bld-job').getBoundingClientRect(), b = d.getBoundingClientRect();
        return [p.bottom <= f.top + 1, j.top >= f.bottom - 1, b.right <= innerWidth, b.left >= 0, d.scrollWidth <= d.clientWidth + 1]""")
    assert r == [True, True, True, True, True], r
    U.shot(drv, "enumerate_narrow")


def test_a_single_pool_build_has_its_work_folder(page, served):
    """A pool kind's dialog (Molecule from SMILES) has the Work folder in Advanced, prefilled with the open document's
    folder; an empty one is the server's refusal under the row."""
    from mace.gui import builder_routes as BR
    drv = page
    kid = "molecule.from_smiles"
    k = kinds(served)[kid]
    if k.get("available") is False:
        pytest.skip(f"{kid} is grayed here: {(k.get('refusals') or [{}])[0].get('reason')}")
    js(drv, "window.__mace.run(arguments[0])", f"build.{kid}")
    D = f"document.getElementById('builder-{kid}')"
    H.wait(drv, f"const d = {D}; return d && d.open && d.dataset.workFolder === '1'", 40)
    assert js(drv, f"return {D}.querySelector('.bld-out .bld-adv summary').textContent") == "Advanced"
    assert js(drv, f"return {D}.querySelector('.bld-adv .bld-folder input').value") == "."
    js(drv, f"""const d = {D}; d.querySelector('.bld-adv').open = true; const i = d.querySelector('.bld-adv .bld-folder input');
        i.value = ''; i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""")
    set_smiles = f"""const d = {D}, i = d.querySelector('#sf-smiles_text'); i.value = 'O';
        i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))"""
    js(drv, set_smiles)
    H.wait(drv, f"const p = {D}.querySelector('.bld-adv .bld-folder-why'); return p && !p.hidden", 60)
    assert js(drv, f"return {D}.querySelector('.bld-adv .bld-folder-why').textContent") == BR.NO_WORK.format(kind=k["title"])
    U.shot(drv, "work_folder_refused")
    U.no_errors(drv)
