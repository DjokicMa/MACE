"""The combine kinds in the GUI: Strain/Deform Cell… opens its own panel (builder_strain, loaded on first use) on the
suite's diamond, h-BN sheet and polyacetylene chain, with a segmented Mode, a live preview of the new cell as the
dashed outline, This structure preselected (one undo step, the Inspector's lattice parameters scaled, Undo restores
them) or a New tab, and is grayed with its reason on a molecule; Merge Structures: Molecule into a Pore… lists LTA's
pores with their size and previews a water file in the cage, an overlapping position shows the refusal under
Position; Stack Structures: Two Layers… previews a graphene bilayer at the distance and the AB offset, with the
mismatch line for an h-BN top file. Checked through the real `mace gui` child process in Firefox and, when a
chromedriver is found, in Chromium.

Sources of the expected values (V2):
- the strained cells: the algebra of tests/test_bld_combine.py (every periodic vector × 1.02 for +2 % hydrostatic),
  computed here from the document's own cell before the edit;
- the pore: tests/test_bld_combine.py finds LTA's large cage at Wyckoff 1b (1/2, 1/2, 1/2) and the analysis's one
  accessible feature there; the readout's size is the analysis's own (the shared code path);
- the AB offset of the suite's graphene (a and b 120° apart): (2/3, 1/3), as tests/test_bld_combine.py counts it;
- the graphene/h-BN strain: computed here from the two suite cells (ag / ah - 1);
- the grayed reasons: builder_manifest.js's acceptsRule texts, read from its source; refusal texts from
  mace.builder.combine.
"""
import gzip
import lzma
import math
import os
import re
import shutil

import pytest

import guiharness as H
import p4util as U

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
SUITE = H.REPO_ROOT / "examples" / "suite"
DIAMOND = "structures/diamond_opt.d12"
HBN = "structures/hBN_opt.extxyz"
GRAPHENE = "structures/graphene_opt.extxyz"
CHAIN = "structures/polyacetylene_opt.extxyz"
LTA = "structures/LTA.cif"
WATER = "structures/water.xyz"
DSEL = "dialog.builder-dialog[open]"
DLG = "document.getElementById(arguments[0])"
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"
ST, INS, STK = "cell.strain", "merge.insert", "merge.stack"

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
    tmp = tmp_path_factory.mktemp("bldcomb")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    shutil.copy(SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.d12", root / DIAMOND)
    shutil.copy(H.REPO_ROOT / "tests" / "data" / "builder_packing" / "LTA.cif", root / LTA)
    # the sheets and the chain are SLAB / POLYMER decks the GUI reads from their outputs (an optimization's
    # trajectory): their final structures, read by the CRYSTAL reader, as extended XYZ
    from ase.io import write
    from mace.codes.crystal.read import CrystalRead
    sheets = {}
    for d, name, rel in (("3-slab-2d", "hBN", HBN), ("3-slab-2d", "graphene", GRAPHENE),
                         ("4-polymer-1d", "polyacetylene", CHAIN)):
        out = tmp / f"{name}_opt.out"
        out.write_bytes(lzma.decompress((SUITE / d / name / "OPT" / f"{name}_opt.out.xz").read_bytes()))
        s = CrystalRead().final_structure(out)
        assert s is not None
        write(root / rel, s.to_ase(vacuum=15.0), format="extxyz")
        sheets[name] = s
    h, t = 0.9572, math.radians(104.52 / 2)          # the test's own water geometry
    (root / WATER).write_text(f"3\nwater\nO 0 0 0\nH {h * math.sin(t):.6f} {h * math.cos(t):.6f} 0\n"
                              f"H {-h * math.sin(t):.6f} {h * math.cos(t):.6f} 0\n")
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
    st, _, manifest = U.req(base, "api/builder/manifest")
    assert st == 200, manifest
    yield {"base": base, "root": root, "manifest": manifest, "sheets": sheets}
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
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.cell.strain')", 60)
    yield drv
    drv.execute_script(f"for (const d of document.querySelectorAll('{DSEL}')) {{ const c = d.querySelector('[data-act=cancel]'); if (c) c.click(); else d.close(); }}")


# ---------------------------------------------------------------- helpers

def js(drv, src, *a):
    return drv.execute_script(src, *a)


def kinds(served):
    return {k["id"]: k for k in served["manifest"]["kinds"]}


def reason(drv, kid):
    return js(drv, "return window.__mace.menuReason(arguments[0])", f"build.{kid}")


def open_kind(drv, kid):
    H.wait(drv, "return window.__mace.menuReason(arguments[0]) === ''", 15, f"build.{kid}")
    js(drv, "window.__mace.run(arguments[0])", f"build.{kid}")
    H.wait(drv, f"const d = {DLG}; return d && d.open && !!d.querySelector('.sf-form .sf-field')", 40, f"builder-{kid}")


def panel_of(drv, kid):
    return js(drv, f"const d = {DLG}; return d ? d.dataset.panel || null : null", f"builder-{kid}")


def set_value(drv, kid, key, value, part=0):
    sid = "sf-" + re.sub(r"[^A-Za-z0-9_-]", "_", key) + (f"-{part}" if part else "")
    js(drv, f"""const d = {DLG}, i = d.querySelector('#' + arguments[1]);
        i.value = arguments[2]; i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""",
       f"builder-{kid}", sid, value)


def segment(drv, kid, key, label):
    sid = "sf-" + re.sub(r"[^A-Za-z0-9_-]", "_", key)
    js(drv, f"""const s = {DLG}.querySelector('#' + arguments[1]);
        [...s.querySelectorAll('button')].find((b) => b.textContent.trim() === arguments[2]).click()""", f"builder-{kid}", sid, label)


def is_segment(drv, kid, key):
    sid = "sf-" + re.sub(r"[^A-Za-z0-9_-]", "_", key)
    return js(drv, f"const s = {DLG}.querySelector('#' + arguments[1]); return !!s && s.getAttribute('role') === 'radiogroup'",
              f"builder-{kid}", sid)


def wait_fresh(drv, kid, timeout=180):
    H.wait(drv, f"""const d = {DLG}, f = window.__mace.builderFrame(); if (!d || !f || f.id !== arguments[1]) return false;
        const v = d.querySelector('.bp-view'); return v && v.dataset.state === 'fresh' && !f.busy && !f.goDisabled""",
           timeout, f"builder-{kid}", kid)


def readout(drv, kid):
    return js(drv, f"return [...{DLG}.querySelectorAll('.bld-body .bld-readout p')].map((p) => p.textContent.trim())", f"builder-{kid}")


def models(drv):
    return js(drv, "return window.__mace.viewport.models()")


def choose(drv, kid, r):
    js(drv, f"{DLG}.querySelector('.bld-result [data-r=\"' + arguments[1] + '\"]').click()", f"builder-{kid}", r)
    H.wait(drv, f"return {DLG}.querySelector('.bld-result [data-r=\"' + arguments[1] + '\"]').getAttribute('aria-checked') === 'true'",
           10, f"builder-{kid}", r)


def checked(drv, kid):
    return js(drv, f"const b = {DLG}.querySelector('.bld-result [aria-checked=\"true\"]'); return b ? b.dataset.r : null", f"builder-{kid}")


def cell(drv):
    return js(drv, "return window.__mace.doc().structure.cell")


def pbc(drv):
    return js(drv, "return window.__mace.doc().structure.pbc")


def n_docs(drv):
    return js(drv, "return window.__mace.docs().length")


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def inspector_a(drv):
    """The Inspector's cell a (its field's value)."""
    H.wait(drv, "return !!document.querySelector('input[aria-label=\"Cell a\"]')", 20)
    return float(js(drv, "return document.querySelector('input[aria-label=\"Cell a\"]').value"))


def _grayed_text(n):
    src = (STATIC / "js" / "lazy" / "builder_manifest.js").read_text()
    assert re.search(r"`Needs a \$\{", src) and "PER_TEXT" in src and '.join(" or ")' in src
    return f"Needs a {n} structure"


def strain_hydrostatic(drv, percent="2"):
    open_kind(drv, ST)
    segment(drv, ST, "strain.mode", "Hydrostatic")
    set_value(drv, ST, "strain.percent", percent)
    wait_fresh(drv, ST)


# ---------------------------------------------------------------- 1. Strain/Deform Cell on the three periodicities

@pytest.mark.guismoke
def test_strain_in_place_is_one_undo_step_and_new_tab_opens_a_document(page, served):
    drv = page
    names = js(drv, "return performance.getEntriesByType('resource').map((r) => r.name)")
    assert not any("builder_strain" in n for n in names), "the panel loaded at boot"
    assert U.open_doc(drv, DIAMOND) == "structure"
    title = kinds(served)[ST]["placement"]["menu_title"]
    assert title == "Strain/Deform Cell…"
    before_cell = cell(drv)
    before = U.ed_state(drv)
    n = before["n"]                                           # the deck's conventional cell, as the GUI opens it
    open_kind(drv, ST)
    assert panel_of(drv, ST) == "builder_strain"
    assert any("builder_strain.js" in n for n in js(drv, "return performance.getEntriesByType('resource').map((r) => r.name)"))
    assert is_segment(drv, ST, "strain.mode")
    assert checked(drv, ST) == "inplace"                       # This structure preselected
    segment(drv, ST, "strain.mode", "Hydrostatic")
    set_value(drv, ST, "strain.percent", "2")
    wait_fresh(drv, ST)
    m = models(drv)
    assert m["cell"] and m["ghost"] == n                        # the new cell's outline and the atoms as ghosts
    got = " · ".join(readout(drv, ST))
    assert "strained hydrostatic +2 % along a, b, c" in got and "volume +6.12 %" in got, got
    # Apply: one undo step named after the strain; every lattice vector × 1.02
    js(drv, f"{DLG}.querySelector('.bld-go').click()", f"builder-{ST}")
    H.wait(drv, "const c = window.__mace.doc().structure.cell; return Math.abs(Math.hypot(...c[0]) - arguments[0]) < 1e-6",
           60, norm(before_cell[0]) * 1.02)
    U.wait_idle(drv, 60)
    after = U.ed_state(drv)
    assert after["rows"][-1] == "Strain hydrostatic +2 % along a, b, c" and len(after["rows"]) == len(before["rows"]) + 1
    for k in range(3):
        assert [x * 1.02 for x in before_cell[k]] == pytest.approx(cell(drv)[k], abs=1e-9)
    assert all(f == pytest.approx(g, abs=1e-9) for f, g in zip(after["frac"], before["frac"]))   # atoms followed
    assert inspector_a(drv) == pytest.approx(norm(before_cell[0]) * 1.02, abs=1e-3)
    from selenium.webdriver.common.keys import Keys
    js(drv, "document.body.focus()")
    U.keys(drv, Keys.CONTROL, "z")
    H.wait(drv, "const c = window.__mace.doc().structure.cell; return Math.abs(Math.hypot(...c[0]) - arguments[0]) < 1e-6",
           30, norm(before_cell[0]))
    U.wait_idle(drv, 30)
    assert inspector_a(drv) == pytest.approx(norm(before_cell[0]), abs=1e-3)
    # New tab: a named document, the open one untouched
    docs = n_docs(drv)
    strain_hydrostatic(drv)
    choose(drv, ST, "new")
    name = js(drv, f"return {DLG}.querySelector('.bld-name input').value", f"builder-{ST}")
    assert name == f"C{n}_strain", name                        # the frame's rule: <formula>_<last part of the kind id>
    js(drv, f"{DLG}.querySelector('.bld-go').click()", f"builder-{ST}")
    H.wait(drv, "return window.__mace.docs().length === arguments[0] && window.__mace.doc().structure", 120, docs + 1)
    U.wait_idle(drv, 60)
    assert norm(cell(drv)[0]) == pytest.approx(norm(before_cell[0]) * 1.02, abs=1e-6)
    U.no_errors(drv)


@pytest.mark.parametrize("path,n_per", [(HBN, 2), (CHAIN, 1)])
def test_strain_in_place_on_a_sheet_and_a_chain(page, served, path, n_per):
    drv = page
    assert U.open_doc(drv, path) == "structure"
    p = pbc(drv)
    assert sum(bool(x) for x in p) == n_per
    before_cell = cell(drv)
    strain_hydrostatic(drv)
    assert checked(drv, ST) == "inplace"
    js(drv, f"{DLG}.querySelector('.bld-go').click()", f"builder-{ST}")
    per = [k for k in range(3) if p[k]]
    H.wait(drv, "const c = window.__mace.doc().structure.cell; return Math.abs(Math.hypot(...c[arguments[1]]) - arguments[0]) < 1e-6",
           60, norm(before_cell[per[0]]) * 1.02, per[0])
    U.wait_idle(drv, 60)
    now = cell(drv)
    for k in range(3):
        want = [x * 1.02 for x in before_cell[k]] if p[k] else before_cell[k]     # the box of a non-periodic axis stays
        assert now[k] == pytest.approx(want, abs=1e-9), k
    assert U.ed_state(drv)["rows"][-1] == f"Strain hydrostatic +2 % along {', '.join('abc'[:n_per])}"
    U.no_errors(drv)


def test_strain_is_grayed_on_a_molecule_and_a_bad_axis_shows_its_refusal(page, served):
    from mace.builder import combine
    drv = page
    assert U.open_doc(drv, WATER) == "structure"
    assert reason(drv, ST) == _grayed_text("3D or 2D or 1D")
    assert reason(drv, STK) == _grayed_text("2D") and reason(drv, INS) == _grayed_text("3D")
    js(drv, "window.__mace.closeAll()")
    assert U.open_doc(drv, HBN) == "structure"
    open_kind(drv, ST)
    js(drv, f"""const s = {DLG}.querySelector('#sf-strain_axis'), o = [...s.options].find((x) => x.textContent.trim() === 'Cartesian z');
        s.value = o.value; s.dispatchEvent(new Event('input', {{bubbles: true}})); s.dispatchEvent(new Event('change', {{bubbles: true}}))""",
       f"builder-{ST}")
    want = combine.R_COMB_2.format(axis="z")
    H.wait(drv, f"""const p = {DLG}.querySelector('.sf-field[data-key="strain.axis"] .bld-field-refusal');
        return p && p.textContent.trim() === arguments[1]""", 60, f"builder-{ST}", want)
    U.no_errors(drv)


def test_the_panel_module_is_small():
    src = (STATIC / "js" / "lazy" / "builder_strain.js").read_bytes()
    assert len(gzip.compress(src)) <= 20 * 1024


# ---------------------------------------------------------------- 2. Merge Structures: Molecule into a Pore…

def test_insert_lists_the_pores_previews_the_water_and_refuses_an_overlap(page, served):
    from mace.builder import combine
    drv = page
    assert U.open_doc(drv, LTA) == "structure"
    open_kind(drv, INS)
    assert panel_of(drv, INS) is None                          # the generic dialog
    set_value(drv, INS, "insert.molecule", WATER)
    wait_fresh(drv, INS, timeout=300)
    got = " · ".join(readout(drv, INS))
    assert "1 accessible pore for probe N2, largest first" in got, got
    assert re.search(r"pore 1: \d+\.\d\d Å across at \(0\.50, 0\.50, 0\.50\)", got), got
    assert js(drv, f"return {DLG}.dataset.previewN", f"builder-{INS}") == "75"      # 72 framework atoms + H2O
    assert models(drv)["ghost"] == 75
    # a position on a framework Si: the overlap refusal under Position
    segment(drv, INS, "insert.at", "Position")
    for k, x in enumerate(("0", "0.1823", "0.3684")):           # T1 of the file: Si at (0, 0.1823, 0.3684)
        set_value(drv, INS, "insert.position", x, part=k)
    head = combine.R_COMB_5.split("{a}")[0]
    H.wait(drv, f"""const p = {DLG}.querySelector('.sf-field[data-key="insert.position"] .bld-field-refusal');
        return p && p.textContent.trim().startsWith(arguments[1])""", 300, f"builder-{INS}", head)
    U.no_errors(drv)


# ---------------------------------------------------------------- 3. Stack Structures: Two Layers…

def test_stack_previews_a_bilayer_and_the_mismatch_line(page, served):
    drv = page
    assert U.open_doc(drv, GRAPHENE) == "structure"
    open_kind(drv, STK)
    assert panel_of(drv, STK) is None
    set_value(drv, STK, "stack.shift_a", str(2 / 3))
    set_value(drv, STK, "stack.shift_b", str(1 / 3))
    wait_fresh(drv, STK)
    assert js(drv, f"return {DLG}.dataset.previewN", f"builder-{STK}") == "4"
    got = " · ".join(readout(drv, STK))
    assert "two layers 3.35 Å apart" in got and "top layer offset by (0.6667, 0.3333) of the cell" in got, got
    set_value(drv, STK, "stack.top", HBN)
    g, h = served["sheets"]["graphene"], served["sheets"]["hBN"]
    ag, ah = norm(g.lattice[0]), norm(h.lattice[0])
    line = f"top layer compressed by {100 * (1 - ag / ah):.2f} %"
    H.wait(drv, f"return [...{DLG}.querySelectorAll('.bld-body .bld-readout p')].some((p) => p.textContent.includes(arguments[1]))",
           120, f"builder-{STK}", line)
    U.no_errors(drv)
