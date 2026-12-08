"""The topology kinds' panel (BUILDER BK109, PB-S3): Build › Frameworks › Identify Topology (RCSR)… opens
`builder_topology` (the kind's declared panel module, not the generic dialog's), whose pane shows the report: the
net's RCSR name, its vertex classes, the building units' drawings and RCSR's citation, with a "Show net" switch that
draws the net over the structure in the viewport for the report's own document only; Identify Topology
(CrystalNets.jl)… shows CrystalNets.jl's answer and citation (a fake `julia` on the server's PATH). The panel loads on
first use, never at boot, and each of its files keeps the BK88 budget. Checked through the real `mace gui` child
process in Firefox and, when a chromedriver is found, in Chromium.

Sources of the expected values (V2):
- sodalite (examples/suite/1-porous/SOD) is RCSR's `sod`, HKUST-1 (COD 4002052) `tbo`
  (tests/test_analysis_structure_tools.py); SOD's net is its 12 Si atoms and 24 Si-O-Si links (the T-atom net:
  each Si is 4-connected, 12 × 4 / 2 = 24); HKUST-1's one organic unit is BTC, C9H3O6 (the CIF's formula
  'C18 H6 Cu3 O12', Z = 16: 32 per cell);
- the overlay draws one sphere per vertex and one stick per edge, so its shapes are vertices + edges of the report
  the pane holds (its Copy text), counted in the viewer;
- CrystalNets.jl's printed answer `dia` and its citation doi: its documentation (docs/src/index.md) and README
  (CrystalNets 1.2.0, read 2026-11-16);
- the budget (20 × 1024 bytes gzip -9): BUILDER BK88 (contracts/BUILDER.md:513), as
  tests/gui/test_bld_preview_e2e.py asserts it for the preview pane.
"""
import gzip
import json
import os
import shutil
import stat
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui

GUI_DIR = Path(__file__).resolve().parent
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
SOD = "structures/SOD.cif"
HKUST = "structures/HKUST1_COD4002052.cif"
DLG = "document.getElementById(arguments[0])"
BP = DLG + ".__bp"
DSEL = "dialog.builder-dialog[open]"
RCSR, CN = "topology.identify", "topology.crystalnets"
CN_DOI = "10.21468/SciPostChem.1.2.005"


def _fake_julia(folder: Path) -> None:
    """A `julia` that answers as CrystalNets.jl prints a known net (docs/src/index.md: diamond is `dia`)."""
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / "julia"
    script.write_text("#!/bin/sh\nprintf 'CrystalNets 1.2.0\\nMACE-CRYSTALNETS-RESULT\\ndia\\n'\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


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
    tmp = tmp_path_factory.mktemp("bldtopo")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    shutil.copy(H.REPO_ROOT / "examples" / "suite" / "1-porous" / "SOD" / "structure" / "SOD.cif", root / SOD)
    shutil.copy(H.REPO_ROOT / "tests" / "data" / "analysis" / "HKUST1_COD4002052.cif", root / HKUST)
    _fake_julia(tmp / "bin")
    path = str(tmp / "bin") + os.pathsep + os.environ.get("PATH", "")
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   PATH=path)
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
    U.reset(drv)
    H.wait(drv, f"return window.__mace.commands.some((c) => c.id === 'build.{RCSR}')", 60)
    yield drv
    drv.execute_script(f"for (const d of document.querySelectorAll('{DSEL}')) d.close()")


def js(drv, src, *a):
    return drv.execute_script(src, *a)


def kinds(served):
    return {k["id"]: k for k in served["manifest"]["kinds"]}


def available_or_skip(served, kid):
    k = kinds(served)[kid]
    if not k["available"]:
        pytest.skip(f"{kid} is grayed here: {k['refusals'][0]['reason']}")


def did(kid):
    return f"builder-{kid}"


def report(drv, kid, timeout=120):
    """Wait until the pane shows the kind's report; its JSON (the Copy text)."""
    H.wait(drv, f"const d = {DLG}; return d && d.open && d.__bp && d.__bp.el.dataset.drawn === 'report' "
                f"&& !!d.querySelector('.bt-report')", timeout, did(kid))
    return json.loads(js(drv, f"return {BP}.text", did(kid)))


def viewer_shapes(drv):
    return js(drv, "const v = window.MACE.state.viewers['viewer-main']; return v && v.shapes ? v.shapes.length : -1")


def net_switch(drv, kid, on):
    js(drv, f"const i = {DLG}.querySelector('.bt-net input'); if (i.checked !== arguments[1]) i.click()", did(kid), on)


def lazy_loaded(drv, name):
    return js(drv, "return performance.getEntriesByType('resource').some((r) => r.name.includes(arguments[0]))", name)


def menu_open(drv, label, item):
    """Build › Builder › <label> › <item>, clicked as a user does."""
    js(drv, """const b = [...document.querySelectorAll('.menu-top')].find((x) => x.textContent.trim() === 'Build');
        b.focus(); b.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', bubbles: true, cancelable: true}))""")
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Build\"]')", 10)
    js(drv, "[...document.querySelectorAll('.menu[aria-label=\"Build\"] .menu-item')].find((b) => b.textContent.trim() === 'Builder').click()")
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Builder\"]')", 10)
    row = js(drv, "return [...document.querySelectorAll('.menu[aria-label=\"Builder\"] .menu-item')].find((b) => b.textContent.trim() === arguments[0]) || null", label)
    assert row is not None, label
    js(drv, "arguments[0].click()", row)
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"' + arguments[0] + '\"]')", 10, label)
    items = js(drv, "return [...document.querySelectorAll('.menu[aria-label=\"' + arguments[0] + '\"] .menu-item')].map((b) => b.textContent.trim())", label)
    hit = js(drv, "return [...document.querySelectorAll('.menu[aria-label=\"' + arguments[0] + '\"] .menu-item')].find((b) => b.textContent.trim().startsWith(arguments[1])) || null", label, item)
    assert hit is not None, (item, items)
    js(drv, "arguments[0].click()", hit)
    return items


# ---------------------------------------------------------------- 1. SOD: the menu, the panel, the net

@pytest.mark.guismoke
def test_identify_opens_the_topology_panel_and_shows_sod_with_its_net(page, served):
    drv = page
    available_or_skip(served, RCSR)
    assert not lazy_loaded(drv, "builder_topology.js") and not lazy_loaded(drv, "topology_overlay.js")   # BK87
    assert U.open_doc(drv, SOD) == "structure"
    m = kinds(served)
    items = menu_open(drv, "Frameworks", m[RCSR]["placement"]["menu_title"])
    titles = [m[k]["placement"]["menu_title"] for k in (RCSR, CN)]
    assert items.index(titles[1]) == items.index(titles[0]) + 1, items
    H.wait(drv, f"const d = {DLG}; return d && d.open", 30, did(RCSR))
    assert js(drv, f"return {DLG}.dataset.panel", did(RCSR)) == "builder_topology"
    assert lazy_loaded(drv, "builder_topology.js") and lazy_loaded(drv, "topology_overlay.js")
    r = report(drv, RCSR)
    assert r["summary"]["topologies"] == ["sod"] and r["vertices"] == 12 and len(r["overlay"]["edges"]) == 24
    text = js(drv, f"return {DLG}.querySelector('.bt-report').textContent", did(RCSR))
    assert "sod" in text and "(RCSR)" in text and "doi:10.1021/ar800124u" in text, text
    assert js(drv, f"return {DLG}.querySelectorAll('.bt-table tbody tr').length", did(RCSR)) == 1   # one vertex class
    assert js(drv, f"return {DLG}.querySelectorAll('.bt-unit').length", did(RCSR)) == 0            # no organic unit
    # B11: Copy, Save as…, Close
    assert js(drv, f"return [...{DLG}.querySelectorAll('.bld-foot button')].map((b) => b.textContent.trim())",
              did(RCSR)) == ["Copy", "Save as…", "Close"]
    # Show net: one sphere per vertex and one stick per edge in the structure view
    off = viewer_shapes(drv)
    net_switch(drv, RCSR, True)
    want = len(r["overlay"]["frac"]) + len(r["overlay"]["edges"])
    H.wait(drv, f"return {DLG}.dataset.netShapes === String(arguments[1])", 20, did(RCSR), want)
    assert viewer_shapes(drv) - off == want == 36
    # another document: the net is not drawn on it; back on SOD it is
    assert U.open_doc(drv, HKUST) == "structure"
    H.wait(drv, f"return {DLG}.dataset.netShapes === '0'", 20, did(RCSR))
    js(drv, "window.__mace.activate(0)")
    H.wait(drv, f"return {DLG}.dataset.netShapes === String(arguments[1])", 20, did(RCSR), want)
    net_switch(drv, RCSR, False)
    H.wait(drv, f"return {DLG}.dataset.netShapes === '0'", 20, did(RCSR))
    assert viewer_shapes(drv) == off
    # closing the dialog takes the net away too
    net_switch(drv, RCSR, True)
    H.wait(drv, f"return {DLG}.dataset.netShapes === String(arguments[1])", 20, did(RCSR), want)
    js(drv, f"{DLG}.querySelector('.bld-foot [data-act=close]').click()", did(RCSR))
    H.wait(drv, f"const d = {DLG}; return !d || !d.open", 10, did(RCSR))
    # (the dialog's close event comes as a task after it closes)
    H.wait(drv, "const v = window.MACE.state.viewers['viewer-main']; return v.shapes.length === arguments[0]", 10, off)
    U.no_errors(drv)


# ---------------------------------------------------------------- 2. HKUST-1: tbo and its building unit

def test_hkust1_shows_tbo_and_the_btc_drawing(page, served):
    drv = page
    available_or_skip(served, RCSR)
    assert U.open_doc(drv, HKUST) == "structure"
    js(drv, "window.__mace.run(arguments[0])", f"build.{RCSR}")
    r = report(drv, RCSR)
    assert r["summary"]["topologies"] == ["tbo"] and r["mode"] == "sbu"
    assert [(u["label"], u["count"]) for u in r["units"]] == [("C9H3O6", 32)]
    figs = js(drv, f"""return [...{DLG}.querySelectorAll('.bt-unit')].map((f) => [f.querySelector('img') ? f.querySelector('img').naturalWidth > 0
        || f.querySelector('img').src.startsWith('data:image/svg+xml') : false, f.querySelector('figcaption').textContent])""", did(RCSR))
    assert figs == [[True, "C₉H₃O₆ · 32 per cell · charge −3"]], figs
    # the drawing is RDKit's in the theme's ink: no black left, no white box
    src = js(drv, f"return decodeURIComponent({DLG}.querySelector('.bt-unit img').src.split(',').slice(1).join(','))", did(RCSR))
    assert "#000000" not in src and "fill:#FFFFFF" not in src
    rows = js(drv, f"return [...{DLG}.querySelectorAll('.bt-table tbody tr')].map((t) => t.children[1].textContent)", did(RCSR))
    assert sorted(rows) == ["3", "4"], rows
    net_switch(drv, RCSR, True)
    H.wait(drv, f"return {DLG}.dataset.netShapes === String(arguments[1])", 20, did(RCSR), 56 + 96)
    U.no_errors(drv)


# ---------------------------------------------------------------- 3. CrystalNets.jl (a fake julia)

def test_crystalnets_shows_its_answer_and_citation_in_the_same_panel(page, served):
    drv = page
    available_or_skip(served, CN)
    assert U.open_doc(drv, SOD) == "structure"
    js(drv, "window.__mace.run(arguments[0])", f"build.{CN}")
    H.wait(drv, f"const d = {DLG}; return d && d.open", 30, did(CN))
    assert js(drv, f"return {DLG}.dataset.panel", did(CN)) == "builder_topology"
    r = report(drv, CN)
    assert r["summary"]["topologies"] == ["dia"] and r["citation"].endswith("doi:" + CN_DOI)
    text = js(drv, f"return {DLG}.querySelector('.bt-report').textContent", did(CN))
    assert "dia" in text and "CrystalNets.jl 1.2.0" in text and CN_DOI in text, text
    assert js(drv, f"return !!{DLG}.querySelector('.bt-net')", did(CN)) is False    # no net to draw
    U.no_errors(drv)


# ---------------------------------------------------------------- 4. budgets (BK88)

def test_the_panel_its_overlay_and_its_stylesheet_keep_the_budget_and_the_frame_is_untouched():
    size = lambda p: len(gzip.compress((STATIC / p).read_bytes(), 9))  # noqa: E731
    assert size("js/lazy/builder_topology.js") <= 20 * 1024
    assert size("js/viewport/topology_overlay.js") <= 20 * 1024
    assert size("css/builder_topology.css") <= 20 * 1024
    frame = size("js/lazy/builder_dialog.js") + size("js/lazy/builder_util.js") + size("css/builders.css")
    assert frame <= 20 * 1024, frame
