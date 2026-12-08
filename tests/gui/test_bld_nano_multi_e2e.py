"""The multi-element nanostructure kinds in the GUI: Set Composition… opens its own panel (builder_compose, loaded on
first use) on a 147-atom Au icosahedron built here with Cluster…, previews a Pd shell as ghosts with the counts in the
readout, lists the seven shells in four layers, halos a shell's atoms on hover, switches to By shell when a shell's
chip changes, applies to This structure as one undo step or opens a New tab, and follows the viewport selection in
Picked atoms; its fractions are rows of element chips and percent boxes. Nanoparticle from Crystal… and Nanotube from
Sheet… open the generic dialog with a live preview on the suite's diamond and h-BN sheet, and are grayed with their
reason on the other periodicity. Checked through the real `mace gui` child process in Firefox and, when a
chromedriver is found, in Chromium.

Sources of the expected values (V2):
- the icosahedron: ASE's Icosahedron('Au', 4) through Cluster…, 147 atoms = 1 + 12 + 42 + 92 (Mackay layers
  10k² + 2), its shells 1, 12, 30, 12, 20, 60, 12 (tests/test_bld_nano_multi.py counts both with its own loops);
  one outer layer of Pd: 92 Pd and 147 - 92 = 55 Au; shell 2 (12 atoms) made Pt on that: 55 - 12 = 43 Au;
- the (10, 0) tube of the suite's h-BN (two atoms per cell, hexagonal): 2 × 2 (n² + nm + m²) / gcd(2n + m, 2m + n)
  = 2 × 200 / 10 = 40 atoms (Saito, Dresselhaus and Dresselhaus 1998, ch. 3);
- the grayed reasons: builder_manifest.js's acceptsRule texts, read from its source; menu titles from the manifest.
"""
import lzma
import os
import re
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
SUITE = H.REPO_ROOT / "examples" / "suite"
DIAMOND = "structures/diamond_opt.d12"
HBN = "structures/hBN_opt.extxyz"
DSEL = "dialog.builder-dialog[open]"
DLG = "document.getElementById(arguments[0])"
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"
CO = "nano.compose"

pytestmark = pytest.mark.gui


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
    tmp = tmp_path_factory.mktemp("bldnm")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    shutil.copy(SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.d12", root / DIAMOND)
    # the h-BN deck is a SLAB in layer group 78 (the GUI reads such decks from their output, which opens as the
    # optimization's trajectory): its final sheet, read by the CRYSTAL reader, as a 2D extended XYZ
    from ase.io import write
    from mace.codes.crystal.read import CrystalRead
    out = tmp / "hBN_opt.out"
    out.write_bytes(lzma.decompress((SUITE / "3-slab-2d" / "hBN" / "OPT" / "hBN_opt.out.xz").read_bytes()))
    sheet = CrystalRead().final_structure(out)
    assert sheet is not None and sheet.periodicity == 2 and len(sheet.numbers) == 2
    write(root / HBN, sheet.to_ase(vacuum=15.0), format="extxyz")
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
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
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.compose')", 60)
    yield drv
    drv.execute_script(f"for (const d of document.querySelectorAll('{DSEL}')) {{ const c = d.querySelector('[data-act=cancel]'); if (c) c.click(); else d.close(); }}")


# ---------------------------------------------------------------- helpers

def js(drv, src, *a):
    return drv.execute_script(src, *a)


def kinds(served):
    return {k["id"]: k for k in served["manifest"]["kinds"]}


def n_docs(drv):
    return js(drv, "return window.__mace.docs().length")


def reason(drv, kid):
    return js(drv, "return window.__mace.menuReason(arguments[0])", f"build.{kid}")


def open_kind(drv, kid):
    H.wait(drv, "return window.__mace.menuReason(arguments[0]) === ''", 15, f"build.{kid}")
    js(drv, "window.__mace.run(arguments[0])", f"build.{kid}")
    H.wait(drv, f"const d = {DLG}; return d && d.open && !!d.querySelector('.sf-form .sf-field')", 40, f"builder-{kid}")


def panel_of(drv, kid):
    return js(drv, f"const d = {DLG}; return d ? d.dataset.panel || null : null", f"builder-{kid}")


def set_value(drv, kid, key, value):
    js(drv, f"""const d = {DLG}, i = d.querySelector('#sf-' + arguments[1].replace(/[^A-Za-z0-9_-]/g, '_'));
        i.value = arguments[2]; i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""",
       f"builder-{kid}", key, value)


def mode(drv, label):
    """Compose's Mode select set to the option whose text is ``label`` (the choice labels of the kind)."""
    js(drv, f"""const s = {DLG}.querySelector('#sf-compose_mode'), o = [...s.options].find((x) => x.textContent.trim() === arguments[1]);
        s.value = o.value; s.dispatchEvent(new Event('input', {{bubbles: true}})); s.dispatchEvent(new Event('change', {{bubbles: true}}))""",
       f"builder-{CO}", label)


def mode_label(drv):
    return js(drv, f"const s = {DLG}.querySelector('#sf-compose_mode'); return s.options[s.selectedIndex].textContent.trim()",
              f"builder-{CO}")


def pick(drv, selector, symbol):
    """Click ``selector`` (an element chip) and the periodic table's cell of ``symbol``."""
    js(drv, f"{DLG}.querySelector(arguments[1]).click()", f"builder-{CO}", selector)
    H.wait(drv, "return !!document.querySelector('.ptable .pt-grid [data-sym]')", 10)
    js(drv, "document.querySelector('.ptable .pt-grid [data-sym=\"' + arguments[0] + '\"]').click()", symbol)


def wait_fresh(drv, kid, timeout=180):
    H.wait(drv, f"""const d = {DLG}, f = window.__mace.builderFrame(); if (!d || !f || f.id !== arguments[1]) return false;
        const v = d.querySelector('.bp-view'); return v && v.dataset.state === 'fresh' && !f.busy && !f.goDisabled""",
           timeout, f"builder-{kid}", kid)


def readout(drv):
    """The preview readout's lines (the formula with real subscripts first, then the summary's clauses)."""
    return js(drv, f"return [...{DLG}.querySelectorAll('.bld-body .bld-readout p')].map((p) => p.textContent.trim())", f"builder-{CO}")


def table(drv):
    return js(drv, f"""const t = {DLG}.querySelector('.bco-table'); return {{shells: t.dataset.shells || null, layers: t.dataset.layers || null,
        rows: [...t.querySelectorAll('.bco-row')].map((r) => [...r.cells].slice(0, 5).map((c) => c.textContent.trim()).concat(r.cells[5].textContent.replace('▾', '').trim())),
        rules: [...t.querySelectorAll('.bco-row.bco-rule')].map((r) => +r.dataset.shell)}}""", f"builder-{CO}")


def models(drv):
    return js(drv, "return window.__mace.viewport.models()")


def choose(drv, kid, r):
    js(drv, f"{DLG}.querySelector('.bld-result [data-r=\"' + arguments[1] + '\"]').click()", f"builder-{kid}", r)
    H.wait(drv, f"return {DLG}.querySelector('.bld-result [data-r=\"' + arguments[1] + '\"]').getAttribute('aria-checked') === 'true'",
           10, f"builder-{kid}", r)


def symbols(drv):
    return js(drv, "return window.__mace.doc().structure.symbols")


def tally(syms):
    out = {}
    for s in syms:
        out[s] = out.get(s, 0) + 1
    return out


def icosahedron(drv):
    """Cluster…: Au, four shells (147 atoms), opened as a new document."""
    before = n_docs(drv)
    js(drv, "window.__mace.run('build.nano.cluster')")
    H.wait(drv, f"const d = {DLG}; return d && d.open && !!d.querySelector('.sf-form .sf-field')", 40, "builder-nano.cluster")
    js(drv, f"{DLG}.querySelector('[data-sf-pick=\"cluster.element\"]').click()", "builder-nano.cluster")
    H.wait(drv, "return !!document.querySelector('.ptable .pt-grid [data-sym]')", 10)
    js(drv, "document.querySelector('.ptable .pt-grid [data-sym=\"Au\"]').click()")
    set_value(drv, "nano.cluster", "cluster.shells", "4")
    H.wait(drv, f"""const d = {DLG}, v = d.querySelector('.bp-view'), g = d.querySelector('.bld-go');
        return v && v.dataset.state === 'fresh' && g && !g.disabled && d.dataset.previewN === '147'""", 120, "builder-nano.cluster")
    js(drv, f"{DLG}.querySelector('.bld-go').click()", "builder-nano.cluster")
    H.wait(drv, "return window.__mace.docs().length === arguments[0] && window.__mace.doc().structure && "
           "window.__mace.doc().structure.numbers.length === 147", 120, before + 1)
    U.wait_idle(drv, 60)
    assert tally(symbols(drv)) == {"Au": 147}


def core_shell(drv):
    open_kind(drv, CO)
    mode(drv, "Core-shell")
    H.wait(drv, f"return !!{DLG}.querySelector('[data-sf-pick=\"compose.core\"]')", 10, f"builder-{CO}")
    pick(drv, '[data-sf-pick="compose.core"]', "Au")
    pick(drv, '[data-sf-pick="compose.shell"]', "Pd")
    wait_fresh(drv, CO)


# ---------------------------------------------------------------- 1. Set Composition on the 147-atom icosahedron

@pytest.mark.guismoke
def test_set_composition_core_shell_shells_halo_and_by_shell(page, served):
    drv = page
    names = js(drv, "return performance.getEntriesByType('resource').map((r) => r.name)")
    assert not any("builder_compose" in n for n in names), "the panel loaded at boot"
    icosahedron(drv)
    title = kinds(served)[CO]["placement"]["menu_title"][:-1]
    before = U.ed_state(drv)
    core_shell(drv)
    assert panel_of(drv, CO) == "builder_compose"
    assert any("builder_compose.js" in n for n in js(drv, "return performance.getEntriesByType('resource').map((r) => r.name)"))
    got = readout(drv)
    assert got[0].startswith("Au₅₅Pd₉₂ · 147 atoms") and "Au 55 (37.4 %), Pd 92 (62.6 %)" in got[1], got
    assert models(drv)["ghost"] == 147
    t = table(drv)
    assert (t["shells"], t["layers"]) == ("7", "4"), t
    assert [int(r[2]) for r in t["rows"]] == [1, 12, 30, 12, 20, 60, 12]
    assert [int(r[1]) for r in t["rows"]] == [1, 2, 3, 3, 4, 4, 4] and t["rules"] == [2, 3, 5]
    assert [r[5] for r in t["rows"]] == ["Au", "Au", "Au", "Au", "Pd", "Pd", "Pd"]
    # hovering shell 6 halos its 60 atoms; leaving clears it
    js(drv, f"{DLG}.querySelector('.bco-row[data-shell=\"6\"]').dispatchEvent(new MouseEvent('mouseenter'))", f"builder-{CO}")
    H.wait(drv, "return window.__mace.viewport.models().halo === 60", 20)
    js(drv, f"{DLG}.querySelector('.bco-row[data-shell=\"6\"]').dispatchEvent(new MouseEvent('mouseleave'))", f"builder-{CO}")
    H.wait(drv, "return window.__mace.viewport.models().halo === 0", 20)
    # shell 2's chip to Pt: By shell, with the Pd shells kept
    pick(drv, '[data-bco-shell="2"]', "Pt")
    H.wait(drv, f"return {DLG}.querySelector('#sf-compose_mode').selectedOptions[0].textContent.trim() === 'By shell'", 10,
           f"builder-{CO}")
    assign = js(drv, f"return {DLG}.querySelector('#sf-compose_assign').value", f"builder-{CO}")
    assert assign == "2: Pt; 5: Pd; 6: Pd; 7: Pd", assign
    H.wait(drv, f"return /Pt 12/.test({DLG}.querySelector('.bld-body .bld-readout').textContent)", 120, f"builder-{CO}")
    wait_fresh(drv, CO)
    assert "Au 43 (29.3 %), Pd 92 (62.6 %), Pt 12 (8.2 %)" in readout(drv)[1]
    # This structure: one undo step named after the dialog
    docs = n_docs(drv)
    js(drv, f"{DLG}.querySelector('.bld-go').click()", f"builder-{CO}")
    H.wait(drv, "return window.__mace.doc().structure.symbols.includes('Pt')", 60)
    U.wait_idle(drv, 60)
    assert n_docs(drv) == docs and tally(symbols(drv)) == {"Au": 43, "Pd": 92, "Pt": 12}
    after = U.ed_state(drv)
    assert after["rows"][-1] == title and len(after["rows"]) == len(before["rows"]) + 1, after["rows"]
    assert after["frac"] == before["frac"]
    from selenium.webdriver.common.keys import Keys
    js(drv, "document.body.focus()")
    U.keys(drv, Keys.CONTROL, "z")
    H.wait(drv, "return !window.__mace.doc().structure.symbols.includes('Pt')", 30)
    U.wait_idle(drv, 30)
    assert tally(symbols(drv)) == {"Au": 147}
    # New tab: a named document
    core_shell(drv)
    choose(drv, CO, "new")
    js(drv, f"{DLG}.querySelector('.bld-go').click()", f"builder-{CO}")
    H.wait(drv, "return window.__mace.docs().length === arguments[0] && window.__mace.doc().structure", 120, docs + 1)
    U.wait_idle(drv, 60)
    assert tally(symbols(drv)) == {"Au": 55, "Pd": 92}
    assert js(drv, "return window.__mace.doc().title")
    U.no_errors(drv)


# ---------------------------------------------------------------- 2. Picked atoms and the fraction rows

def test_picked_atoms_follow_the_selection(page, served):
    drv = page
    icosahedron(drv)
    open_kind(drv, CO)
    mode(drv, "Picked atoms")
    H.wait(drv, f"return !!{DLG}.querySelector('.sf-field[data-key=\"compose.atoms\"]:not([hidden])')", 10, f"builder-{CO}")
    js(drv, "window.__mace.editor.select(arguments[0], 'replace')", [0, 3])
    H.wait(drv, f"""const c = {DLG}.querySelector('.sf-field[data-key="compose.atoms"] [data-sf-atoms]');
        return c && c.textContent.trim() === 'Au1 Au4'""", 20, f"builder-{CO}")
    pick(drv, '[data-sf-pick="compose.element"]', "Ag")
    wait_fresh(drv, CO)
    assert readout(drv)[0].startswith("Ag₂Au₁₄₅") and "Ag 2 (1.4 %), Au 145 (98.6 %)" in readout(drv)[1]
    assert models(drv)["halo"] == 2
    U.no_errors(drv)


def test_the_fractions_are_rows_of_chips_and_percents(page, served):
    drv = page
    icosahedron(drv)
    open_kind(drv, CO)
    rows = js(drv, f"return [...{DLG}.querySelectorAll('.bco-rrow')].map((r) => r.querySelector('.sf-chip').textContent.replace('▾', '').trim())",
              f"builder-{CO}")
    assert rows == ["Au"]                                      # the structure's own element, no fraction yet
    js(drv, f"""const x = {DLG}.querySelector('.bco-rrow .bco-pct'); x.value = '25'; x.dispatchEvent(new Event('change', {{bubbles: true}}))""",
       f"builder-{CO}")
    pick(drv, "[data-bco-add]", "Pd")
    js(drv, f"""const x = [...{DLG}.querySelectorAll('.bco-rrow .bco-pct')][1]; x.value = '75'; x.dispatchEvent(new Event('change', {{bubbles: true}}))""",
       f"builder-{CO}")
    assert js(drv, f"return {DLG}.querySelector('#sf-compose_ratio').value", f"builder-{CO}") == "Au=0.25, Pd=0.75"
    assert js(drv, f"return {DLG}.querySelector('.bco-sum').textContent", f"builder-{CO}") == "Sum 100.0 %"
    wait_fresh(drv, CO)
    # 147 × 0.25 = 36.75 → 36 + the larger remainder (0.75 against Pd's 0.25) = 37 Au, 110 Pd
    assert "Au 37 (25.2 %), Pd 110 (74.8 %)" in readout(drv)[1]
    U.no_errors(drv)


# ---------------------------------------------------------------- 3. carve and roll: the generic dialog, grayed elsewhere

def _grayed_text(n):
    src = (STATIC / "js" / "lazy" / "builder_manifest.js").read_text()
    assert re.search(r"`Needs a \$\{", src) and "PER_TEXT" in src
    return f"Needs a {n} structure"


def test_carve_and_roll_open_the_generic_dialog_and_gray_on_the_other_periodicity(page, served):
    drv = page
    assert U.open_doc(drv, DIAMOND) == "structure"
    assert reason(drv, "nano.roll") == _grayed_text("2D")
    assert reason(drv, CO) == _grayed_text("1D or 0D")
    open_kind(drv, "nano.carve")
    assert panel_of(drv, "nano.carve") is None
    wait_fresh(drv, "nano.carve")
    n = int(js(drv, f"return {DLG}.dataset.previewN", "builder-nano.carve"))
    assert n > 0 and models(drv)["ghost"] == 0                 # a 0D particle from a crystal is a new object
    js(drv, f"{DLG}.querySelector('[data-act=cancel]').click()", "builder-nano.carve")
    js(drv, "window.__mace.closeAll()")
    assert U.open_doc(drv, HBN) == "structure"
    assert reason(drv, "nano.carve") == _grayed_text("3D")
    open_kind(drv, "nano.roll")
    assert panel_of(drv, "nano.roll") is None
    wait_fresh(drv, "nano.roll")
    assert js(drv, f"return {DLG}.dataset.previewN", "builder-nano.roll") == "40"     # (10, 0): 2 × 200 / 10
    U.no_errors(drv)
