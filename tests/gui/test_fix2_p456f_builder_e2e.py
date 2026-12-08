"""FIX2-P456f in the browser (the real ``mace gui`` child; Firefox, and Chromium when a chromedriver is found):

- F456-184 (= RF456-R3-4), one rule for the Builder panels: while Create is grayed by a refusal, a reason is in view
  (inside the panel's scrolled body and the window). Build Crystal's merge distance out of range (``crystal.symprec``,
  the ledger's case: its reason went to the list below the form) and its overlap limit out of range (the reason under
  the Atoms section, far above the Advanced field the user typed in); the generic panel (Carbon nanotube) with the
  form scrolled to its end and ``tube.n`` refused (the reason under its row at the top). Each at 1280 x 800 and
  1024 x 700, under DejaVu Sans and under Noto Sans (the F456-13 font class), the user's view on the field typed in
  (``scrollIntoView`` as focusing it does).
- F2-3DNA-UNREAD: with ``fiber`` on PATH and no ``$X3DNA`` the Build menu's 3DNA entry reads " (needs
  acknowledgment)" (``builder_manifest.js``: refused only by licenses).
- RF456-R3-N1: the acknowledgment dialog of that entry names the tool, "3DNA v2.4.8", in its title and first
  sentence (the row id stays in the record).

Sources (V2): the refusals come from the server's own answer (the panel's ``crystal.symprec`` and ``crystal.overlap``
bounds, ``nano.tube``'s ``tube.n``); the mark from ``test_fix_p456e_ack_e2e.MARK``; the label from
``licenses.COMPONENTS``. ``MACE_CONFIG_DIR`` is the test's own folder (19a): nothing is acknowledged for the user,
and the dialog is canceled.
"""
import os
import shutil
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui

FIBER_PDB = H.REPO_ROOT / "tests" / "data" / "builder_bio" / "fiber_B-DNA_ACGT.pdb"
SIZES = [(1280, 800), (1024, 700)]
FONTS = ["DejaVu Sans", "Noto Sans"]
DLG = "document.getElementById(arguments[0])"
CRYSTAL = "builder-crystal.build"
TUBE = "builder-nano.tube"
MARK = " (needs acknowledgment)"
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    pytest.importorskip("selenium.webdriver")
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    tmp = tmp_path_factory.mktemp("fix2f")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    bin_ = tmp / "bin"                                    # a stand-in fiber (test_fix_p456e_3dna's); no $X3DNA
    bin_.mkdir()
    fiber = bin_ / "fiber"
    fiber.write_text(f'#!/bin/sh\nfor a in "$@"; do last="$a"; done\ncp "{FIBER_PDB}" "$last"\n')
    fiber.chmod(0o755)
    assert "X3DNA" not in os.environ
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_CONFIG_DIR=str(tmp / "cfg"),
                                   PATH=os.pathsep.join([str(bin_), os.environ.get("PATH", "")]))
    yield {"base": base, "root": root, "cfg": tmp / "cfg"}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        drv.browser_name_for_shots = request.param
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    drv = browser
    drv.execute_script("window.__mace.closeAll && window.__mace.closeAll()")
    drv.execute_script(CLEAR)
    U.reset(drv)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.crystal.build')", 60)
    yield drv
    _font(drv, None)
    for d in (CRYSTAL, TUBE):
        drv.execute_script(f"const d = {DLG}; if (d && d.open) d.querySelector('[data-act=cancel]').click()", d)


def js(drv, src, *a):
    return drv.execute_script(src, *a)


def _font(drv, font):
    js(drv, """let st = document.getElementById('fix2f-font');
        if (!arguments[0]) { if (st) st.remove(); return; }
        if (!st) { st = document.createElement('style'); st.id = 'fix2f-font'; document.head.appendChild(st); }
        st.textContent = `* { font-family: "${arguments[0]}" !important; }`;""", font)


#: what the user sees of a panel: Create's state, the refusals shown, and whether one of them is inside the panel's
#: scrolled body and the window
SEEN = """const d = document.getElementById(arguments[0]), go = d.querySelector('.bld-go'), body = d.querySelector('.dlg-body');
  const b = body.getBoundingClientRect(), top = Math.max(b.top, 0), bottom = Math.min(b.bottom, innerHeight);
  const shown = [...d.querySelectorAll('.bld-field-refusal, .bld-refusals:not([hidden]) li')].filter((x) => x.getClientRects().length);
  const seen = shown.some((x) => { const r = x.getBoundingClientRect(); return r.height > 0 && r.bottom > top && r.top < bottom
    && r.right > Math.max(b.left, 0) && r.left < Math.min(b.right, innerWidth); });
  return {disabled: go.disabled, reasons: shown.map((x) => x.textContent), seen,
          scroll: [body.scrollTop, body.scrollHeight, body.clientHeight]};"""


def _seen(drv, dlg):
    return js(drv, SEEN, dlg)


def _wait_refused(drv, dlg, timeout=60):
    H.wait(drv, f"""const d = {DLG}; return d && d.querySelector('.bld-go').disabled
        && [...d.querySelectorAll('.bld-field-refusal, .bld-refusals:not([hidden]) li')].some((x) => x.getClientRects().length)""",
           timeout, dlg)


def _type_into(drv, dlg, css, value):
    """The user's way: the field scrolled into the panel's view as focusing it does, then typed."""
    js(drv, f"""const i = {DLG}.querySelector(arguments[1]); i.scrollIntoView({{block: 'nearest'}}); i.focus();
        i.value = arguments[2]; i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""",
       dlg, css, str(value))


# ---------------------------------------------------------------- Build Crystal (builder_crystal.js)

def _rock_salt(drv):
    import test_bld_crystal_e2e as C
    C.rock_salt(drv)


def test_build_crystal_shows_a_grayed_creates_reason_in_view(page):
    drv = page
    failures = []
    for w, h in SIZES:
        for font in FONTS:
            js(drv, "window.__mace.closeAll && window.__mace.closeAll()")
            js(drv, CLEAR)
            U.reset(drv, w, h)
            _font(drv, font)
            _rock_salt(drv)
            js(drv, f"{DLG}.querySelector('.bc-adv').open = true", CRYSTAL)
            for css, bad, good in ((".bc-symprec", "0.9", "0.001"), (".bc-overlap", "2", "0.5")):
                _type_into(drv, CRYSTAL, css, bad)
                _wait_refused(drv, CRYSTAL)
                s = _seen(drv, CRYSTAL)
                U.shot(drv, f"fix2f_crystal_{css[4:]}_{w}x{h}_{font.split()[0]}_{drv.browser_name_for_shots}")
                if not s["seen"]:
                    failures.append((w, h, font, css, s))
                _type_into(drv, CRYSTAL, css, good)
                H.wait(drv, f"""const d = {DLG}; return d.querySelector('.bp-view').dataset.state === 'fresh'
                    && !d.querySelector('.bld-go').disabled && !d.querySelector('.bld-field-refusal, .bld-refusals:not([hidden])')""",
                       60, CRYSTAL)
            js(drv, f"{DLG}.querySelector('[data-act=cancel]').click()", CRYSTAL)
    assert not failures, "; ".join(repr(f) for f in failures)
    U.no_errors(drv)


# ---------------------------------------------------------------- the generic panel (builder_dialog.js)

def test_the_generic_panel_shows_a_grayed_creates_reason_in_view(page):
    import test_bld_dialog_e2e as D
    drv = page
    failures = []
    for w, h in SIZES:
        for font in FONTS:
            js(drv, "window.__mace.closeAll && window.__mace.closeAll()")
            U.reset(drv, w, h)
            _font(drv, font)
            D.run(drv, "build.nano.tube")
            D.wait_panel(drv, "nano.tube")
            H.wait(drv, f"return !{DLG}.querySelector('.bld-go').disabled", 60, TUBE)
            js(drv, f"const b = {DLG}.querySelector('.dlg-body'); b.scrollTop = b.scrollHeight", TUBE)   # at the form's end
            D.set_field(drv, "nano.tube", "tube.n", "0")
            _wait_refused(drv, TUBE)
            s = _seen(drv, TUBE)
            U.shot(drv, f"fix2f_tube_n_{w}x{h}_{font.split()[0]}_{drv.browser_name_for_shots}")
            if not s["seen"]:
                failures.append((w, h, font, s))
            js(drv, f"{DLG}.querySelector('[data-act=cancel]').click()", TUBE)
    assert not failures, "; ".join(repr(f) for f in failures)
    U.no_errors(drv)


# ---------------------------------------------------------------- 3DNA with no readable version

def test_3dna_without_a_readable_version_needs_the_acknowledgment_named_for_the_tool(page, served):
    from mace.builder import licenses
    drv = page
    cid = "build.bio.nucleic_3dna"
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === arguments[0])", 60, cid)
    c = js(drv, "const c = window.__mace.commands.find((x) => x.id === arguments[0]);"
                " return {title: c.title, enabled: window.__mace.menuReason(arguments[0]) === ''}", cid)
    assert c["title"].endswith("…" + MARK) and c["enabled"], c
    js(drv, "window.__mace.run(arguments[0])", cid)
    H.wait(drv, "const d = document.getElementById('builder-acknowledge'); return d && d.open", 30)
    info = js(drv, """const d = document.getElementById('builder-acknowledge');
        return {title: d.querySelector('h2').textContent, first: d.querySelector('.dlg-body p').textContent}""")
    U.shot(drv, f"fix2f_3dna_ack_1280x800_light_{drv.browser_name_for_shots}")
    label = licenses.COMPONENTS["3dna-nc"].label
    assert info["title"] == f"Acknowledge {label}", info
    assert info["first"].startswith(f"{label} is for ACADEMIC"), info
    assert "3dna-nc" not in info["title"] + info["first"], info
    js(drv, "document.querySelector('#builder-acknowledge [data-r=\"no\"]').click()")
    H.wait(drv, "const d = document.getElementById('builder-acknowledge'); return !d || !d.open", 10)
    assert not (served["cfg"] / "licenses" / "3dna-nc.json").exists()
    U.no_errors(drv)
