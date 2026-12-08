"""Row 6 of UXR2-SF2b (U-027, the pane half; G1-15): SPOLBP's Reference structure. Its Choose… offers the outputs
the server lists (``result.reference_candidates``: an output with its ``<name>.f9`` or ``.f98`` beside it), not every
file of the folder; while the reference is still to be chosen (``needs_input == "reference"``) the footer's state line
reads "No deck yet" (not "The CLI wrote no deck") and Write Input is off with "Choose the reference structure's output
first" as its tooltip. Choosing one writes the three decks as before. KNbO3 at lambda 0 and 1 (``tests/data/cry_prop``,
the manual's example); Run in Firefox and Chromium (``MACE_GUI_BROWSER``)."""
import lzma
import os
import shutil
import time

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

DATA = H.REPO_ROOT / "tests" / "data" / "cry_prop"
NEED = "Choose the reference structure's output first"
ROWS = "return [...document.querySelectorAll('#palette .pal-row .t')].map((t) => t.textContent)"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sf2_reference")
    root = H.examples_copy(tmp)
    sp = root / "spolbp"
    sp.mkdir()
    for lam in ("l0", "l1"):
        (sp / f"KNbO3_{lam}_sp.out").write_bytes(lzma.decompress((DATA / f"KNbO3_{lam}_sp.out.xz").read_bytes()))
        shutil.copyfile(DATA / f"KNbO3_{lam}_sp.d12", sp / f"KNbO3_{lam}_sp.d12")
        (sp / f"KNbO3_{lam}_sp.f9").write_text(f"stand-in wavefunction {lam}")
        # a finished run's wavefunction: an .f9 written seconds ago reads as a running job's (setup._f9_live)
        os.utime(sp / f"KNbO3_{lam}_sp.f9", (time.time() - 3600, time.time() - 3600))
    # an output without its wavefunction beside it: not a reference SPOLBP can read
    (sp / "KNbO3_nowf_sp.out").write_bytes(lzma.decompress((DATA / "KNbO3_l0_sp.out.xz").read_bytes()))
    a = U.start_app(tmp, width=1280, height=800, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def test_the_reference_is_chosen_from_the_candidates_and_the_footer_waits_for_it(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    U.open_doc(drv, "spolbp/KNbO3_l1_sp.out")
    drv.execute_script("window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector(`#inspector .su-calc [data-calc='SPOLBP']`)", 120)
    drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='SPOLBP']`).click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return s.calc === 'SPOLBP' && s.result && !s.busy && !s.pendingRun", 120)
    st = drv.execute_script("const r = window.__mace.setup.state().result; return {need: r.needs_input || null, cand: r.reference_candidates || []}")
    assert st["need"] == "reference" and "spolbp/KNbO3_l0_sp.out" in st["cand"], st
    assert "spolbp/KNbO3_nowf_sp.out" not in st["cand"] and "outputs/Si_sp.out" not in st["cand"], st
    # the footer waits for the reference: no deck yet, Write Input off with what to do first
    H.wait(drv, "const s = document.getElementById('su-state'); return !!s && s.textContent.trim().length > 0", 30)
    foot = drv.execute_script("""const w = document.querySelector('#inspector [data-act=writeNow]');
        return {state: document.getElementById('su-state').textContent.trim(), off: w.disabled, title: w.title}""")
    assert foot == {"state": "No deck yet", "off": True, "title": NEED}, foot
    # Choose… lists the candidates, nothing else of the folder
    drv.execute_script("""const b = document.querySelector('#inspector [data-sf-choose="spolbp_reference"]');
        b.scrollIntoView({block: 'center'}); b.click();""")
    H.wait(drv, "const p = document.getElementById('palette'); return p && p.open && document.querySelectorAll('#palette .pal-row').length > 0", 10)
    assert sorted(drv.execute_script(ROWS)) == sorted(st["cand"]), (drv.execute_script(ROWS), st["cand"])
    drv.execute_script("""const i = document.querySelector('#palette input'); i.value = 'KNbO3_l0_sp.out';
        i.dispatchEvent(new Event('input', {bubbles: true}))""")
    H.wait(drv, "const r = document.querySelector('#palette .pal-row'); return r && r.textContent.includes('KNbO3_l0_sp.out')", 10)
    drv.execute_script("document.querySelector('#palette input').dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true, cancelable: true}))")
    H.wait(drv, "const s = window.__mace.setup.state(); return s.result && !s.busy && !s.pendingRun && (s.result.decks || []).length === 3", 180)
    H.wait(drv, "return document.getElementById('su-state').textContent.includes('Deck matches these settings')", 60)
    assert not drv.execute_script("return document.querySelector('#inspector [data-act=writeNow]').disabled")
    U.no_errors(drv)
