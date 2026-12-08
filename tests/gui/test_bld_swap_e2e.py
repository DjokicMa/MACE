"""The selection kinds' panel (BUILDER BK109; BUILDER_UX_AUDIT.md §4.3-§4.4): Replace Fragment…, Attach Group… and
Remove and Cap… open `builder_swap` (the kind manifest's resolved panel, which the Build menu now honors), whose
preview pane highlights the new atoms with a "Replaces n atoms · adds m atoms · k cut bonds" line, whose viewport
shows the cut bonds, whose cut-bond refusal sits under the group, and whose Result is This structure (the default,
one undo step) or New tab, remembered per builder; a kind whose declared panel has no module opens the generic
dialog; the Build menu's Frameworks, Enumerate, Biomolecules and Screen submenus have icons. Checked through the
real `mace gui` child process in Firefox and, when a chromedriver is found, in Chromium; one server case of the
editor's `set_atoms` edit.

This module is also the server's test kinds module (MACE_GUI_TEST_BUILDER_KINDS, with MACE_GUI_TEST_HOOKS=1):
KINDS adds one visible kind in each new Build category and one kind declaring a panel that has no module.

Sources of the expected values (V2):
- aspirin (PubChem CID 2244, SMILES CC(=O)OC1=CC=CC=C1C(=O)O, C9H8O4, 21 atoms), embedded once with RDKit's
  ETKDG v3 (seed 1) and MMFF94, written below; its atoms 13 (O, the carboxyl O) and 21 (its H) by that embedding's
  neighbor lists; the library group CH3 is C + 3 H = 4 atoms (its SMILES in mace/builder/data/fragments.json);
- HKUST-1 (COD 4002052, tests/data/analysis/HKUST1_COD4002052.cif): 624 atoms per conventional cell, 156 in the
  primitive one (tests/test_bld_fragments.py's count from the CIF's own lines); one BTC ring with its three H is
  C6H3 (9 atoms), cut from the rest by 3 C-C bonds, and the triazine core [*]c1nc([*])nc([*])n1 has 3 C + 3 N
  (6 atoms), so the swap makes 156 - 9 + 6 = 153;
- every count of a result by construction: host - removed + added, with the added atoms after the kept ones
  (the fragment kinds keep the host's atoms in order and append the new ones, PB-F1 §1.7);
- cut bonds from this test's own bond rule: two atoms are bonded when bond_min < d < tolerance × (r_i + r_j)
  over the periodic images, with the radii and the tolerance the GUI sends (the structure payload's radii,
  Settings' bondTolerance or the structure's bond_scale) and no metal-metal pair (the viewport's default);
- refusal and reason texts from their modules (mace.builder.fragments.R_FRAG_1, builder_util.js's in-place
  limit read from its source); menu titles from the manifest; icon names checked against the bundled sprites;
- what the viewport draws after Create and Apply: the same atoms opened from a file in the same run, window size and
  camera (the reference), never a stored number; a bond is drawn where its midpoint on the screen is not background.
"""
import io
import itertools
import math
import os
import re
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

from mace.builder.base import BuilderKind, Placement

GUI_DIR = Path(__file__).resolve().parent
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"

# ---------------------------------------------------------------- the test kinds (server side)
NEW_CATEGORIES = ("Frameworks", "Enumerate", "Biomolecules", "Screen")
_SAME = "bld_dialog_fake_kinds:same"
KINDS = tuple(
    BuilderKind(id=f"test.swapcat{i}", title=f"Fake {name.lower()} entry", group="cell", fn=_SAME,
                estimate="bld_dialog_fake_kinds:size_of_source", accepts=(0, 1, 2, 3), produces=(0, 1, 2, 3),
                placement=Placement(category=f"Build: {name}", order=10, when="structure"))
    for i, name in enumerate(NEW_CATEGORIES)) + (
    BuilderKind(id="test.nopanel", title="Fake missing panel", group="cell", fn=_SAME,
                estimate="bld_dialog_fake_kinds:size_of_source", accepts=(0, 1, 2, 3), produces=(0, 1, 2, 3),
                panel="builder_nosuch", placement=Placement(category="Build: Test", order=10, when="structure")),
)

pytestmark = pytest.mark.gui

ASPIRIN = """21
aspirin (PubChem CID 2244), RDKit ETKDG v3 seed 1 + MMFF94
C 3.0775 1.1828 -0.8399
C 2.0315 0.4613 -0.0439
O 2.1033 0.2459 1.1592
O 1.007 0.0691 -0.8984
C -0.0568 -0.5332 -0.2204
C -0.1034 -1.931 -0.2375
C -1.1532 -2.5938 0.3952
C -2.1565 -1.8626 1.0304
C -2.1169 -0.4643 1.0292
C -1.0672 0.2193 0.3958
C -1.0341 1.7053 0.3656
O -0.2294 2.4107 -0.2144
O -2.0363 2.2586 1.0757
H 2.6318 2.0426 -1.3464
H 3.528 0.4996 -1.564
H 3.8583 1.5462 -0.1656
H 0.6782 -2.4997 -0.7333
H -1.189 -3.6806 0.3953
H -2.9744 -2.3803 1.5265
H -2.9159 0.0821 1.5254
H -1.8828 3.2222 0.9833
"""
ASP = "structures/aspirin.xyz"
ASP_OH_H = 20                 # the carboxyl H (bonded to atom 12, the carboxyl O)
ASP_ESTER_O = 3               # the ester O: bonded to C 1 and C 4
HKUST = "structures/HKUST1_COD4002052.cif"
PA = "structures/polyacetylene_opt.d12"
GRAPHENE = "outputs/graphene_slab_sp.d12"
MGO = "structures/MgO.cif"
TRIAZINE = "[*]c1nc([*])nc([*])n1"
DSEL = "dialog.builder-dialog[open]"
DLG = "document.getElementById(arguments[0])"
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
    tmp = tmp_path_factory.mktemp("bldswap")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    (root / ASP).write_text(ASPIRIN)
    shutil.copy(H.REPO_ROOT / "tests" / "data" / "analysis" / "HKUST1_COD4002052.cif", root / HKUST)
    shutil.copy(H.REPO_ROOT / "examples" / "suite" / "4-polymer-1d" / "polyacetylene" / "OPT" / "polyacetylene_opt.d12",
                root / PA)
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_GUI_TEST_BUILDER_KINDS="test_bld_swap_e2e", PYTHONPATH=str(GUI_DIR),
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
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.fragment.remove')", 60)
    yield drv
    drv.execute_script(f"for (const d of document.querySelectorAll('{DSEL}')) {{ const c = d.querySelector('[data-act=cancel]'); if (c) c.click(); else d.close(); }}")


# ---------------------------------------------------------------- helpers

def js(drv, src, *a):
    return drv.execute_script(src, *a)


def kinds(served):
    return {k["id"]: k for k in served["manifest"]["kinds"]}


def n_docs(drv):
    return js(drv, "return window.__mace.docs().length")


def select(drv, atoms):
    js(drv, "window.__mace.editor.select(arguments[0], 'replace')", list(atoms))


def needs_rdkit(drv, served, kid):
    # without RDKit the kind is a "(needs setup)" entry that opens the Needs Setup dialog (the served manifest says
    # so: not available, refused for RDKit), or, before that dialog, a grayed one
    k = kinds(served)[kid]
    if not k["available"] and any("rdkit" in str(r).lower() for r in k["refusals"]):
        pytest.skip("RDKit is not installed: the kind needs setup")
    H.wait(drv, "return window.__mace.menuReason(arguments[0]) === '' || /rdkit/i.test(window.__mace.menuReason(arguments[0]))", 10,
           f"build.{kid}")
    if js(drv, "return window.__mace.menuReason(arguments[0])", f"build.{kid}"):
        pytest.skip("RDKit is not installed: the kind is grayed")


def open_kind(drv, kid):
    H.wait(drv, "return window.__mace.menuReason(arguments[0]) === ''", 15, f"build.{kid}")
    js(drv, "window.__mace.run(arguments[0])", f"build.{kid}")
    H.wait(drv, f"const d = {DLG}; return d && d.open && !!d.querySelector('.sf-form .sf-field')", 40, f"builder-{kid}")


def panel_of(drv, kid):
    return js(drv, f"const d = {DLG}; return d ? d.dataset.panel || null : null", f"builder-{kid}")


def pick_group(drv, served, kid, key, name):
    """A library group by its name: the list's options are the choices' positions in the manifest's form."""
    (f,) = [x for x in kinds(served)[kid]["form"]["fields"] if x["key"] == key]
    names = [c["value"] for c in f["choices"]]
    assert name in names, names
    set_value(drv, kid, key, str(names.index(name)))


def set_value(drv, kid, key, value):
    js(drv, f"""const d = {DLG}, i = d.querySelector('#sf-' + arguments[1].replace(/[^A-Za-z0-9_-]/g, '_'));
        i.value = arguments[2]; i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""",
       f"builder-{kid}", key, value)


def segment(drv, kid, key, i):
    js(drv, f"{DLG}.querySelector('#sf-' + arguments[1].replace(/[^A-Za-z0-9_-]/g, '_') + ' [data-seg-i=\"' + arguments[2] + '\"]').click()",
       f"builder-{kid}", key, i)


def switch_off(drv, kid, key):
    js(drv, f"""const c = {DLG}.querySelector('#sf-' + arguments[1].replace(/[^A-Za-z0-9_-]/g, '_'));
        c.checked = false; c.dispatchEvent(new Event('input', {{bubbles: true}})); c.dispatchEvent(new Event('change', {{bubbles: true}}))""",
       f"builder-{kid}", key)


def wait_fresh(drv, kid, timeout=180):
    """The preview of the values shown is drawn and Create (or Apply) can run."""
    H.wait(drv, f"""const d = {DLG}, f = window.__mace.builderFrame(); if (!d || !f || f.id !== arguments[1]) return false;
        const v = d.querySelector('.bp-view'); return v && v.dataset.state === 'fresh' && !f.busy && !f.goDisabled""",
           timeout, f"builder-{kid}", kid)


def pane(drv, kid):
    return js(drv, f"""const d = {DLG}, p = d.querySelector('.bp-pane'), c = d.querySelector('.bsw-counts');
        return {{added: p.dataset.added === undefined ? null : p.dataset.added, marked: p.dataset.marked || null, drawn: p.dataset.drawn,
                 counts: c ? c.textContent : null}}""", f"builder-{kid}")


def result_choice(drv, kid):
    return js(drv, f"""const d = {DLG}; return [...d.querySelectorAll('.bld-result [data-r]')].map((b) =>
        [b.dataset.r, b.textContent.trim(), b.getAttribute('aria-checked'), b.getAttribute('aria-disabled'), b.title || ''])""", f"builder-{kid}")


def choose(drv, kid, r):
    js(drv, f"{DLG}.querySelector('.bld-result [data-r=\"' + arguments[1] + '\"]').click()", f"builder-{kid}", r)
    H.wait(drv, f"return {DLG}.querySelector('.bld-result [data-r=\"' + arguments[1] + '\"]').getAttribute('aria-checked') === 'true'",
           10, f"builder-{kid}", r)


def create_new(drv, kid, timeout=120):
    before = n_docs(drv)
    js(drv, f"{DLG}.querySelector('.bld-go').click()", f"builder-{kid}")
    H.wait(drv, "return window.__mace.docs().length === arguments[0] && window.__mace.doc().structure", timeout, before + 1)
    return js(drv, "const d = window.__mace.doc(); return {n: d.structure.numbers.length, pbc: d.structure.pbc, cell: !!d.structure.cell}")


def structure(drv):
    return js(drv, """const s = window.__mace.doc().structure;
        return {cart: s.cart, radii: s.radii, metal: s.metal, symbols: s.symbols, cell: s.cell, pbc: s.pbc, bond_scale: s.bond_scale}""")


def periodicity(s):
    return 0 if not s["cell"] else sum(1 for p in (s["pbc"] or [True, True, True]) if p)


def bond_tolerance(drv, s):
    t = js(drv, "return window.__mace.settings.get('bondTolerance')")
    return float(t) if isinstance(t, (int, float)) and t > 0 else float(s["bond_scale"])


def bonds(drv, s):
    """This test's own bond rule (module docstring): (i, j, image) with j seen from i at that cell image."""
    tol, bmin = bond_tolerance(drv, s), js(drv, "const m = window.__mace.settings.get('bondMin'); return typeof m === 'number' ? m : null")
    if bmin is None:
        m = re.search(r"export const BOND_MIN = ([0-9.]+);", (STATIC / "js" / "geom" / "core.js").read_text())
        bmin = float(m.group(1))
    cart, radii, metal = s["cart"], s["radii"], s["metal"] or [False] * len(s["cart"])
    pbc = s["pbc"] if s["cell"] else [False, False, False]
    cell = s["cell"] or [[0.0] * 3] * 3
    images = list(itertools.product(*[(-1, 0, 1) if p else (0,) for p in pbc]))
    out = []
    for i in range(len(cart)):
        for j in range(i, len(cart)):
            for img in images:
                if j == i and img <= (0, 0, 0):          # an atom and its own image: each pair once
                    continue
                if metal[i] and metal[j]:
                    continue
                p = [cart[j][k] + sum(img[a] * cell[a][k] for a in range(3)) for k in range(3)]
                d = math.dist(cart[i], p)
                if bmin < d < tol * (radii[i] + radii[j]):
                    out.append((i, j, img))
    return out


def cut_count(drv, sel):
    sel = set(sel)
    return sum(1 for i, j, _ in bonds(drv, structure(drv)) if (i in sel) != (j in sel))


def models(drv):
    return js(drv, "return window.__mace.viewport.models()")


def cuts_drawn(drv, kid):
    """The cut bonds the panel marked on the viewport: its bands, each with an in-front mark (the dialog's counts)."""
    bands, marks = js(drv, f"const d = {DLG}; return [d.dataset.cuts || '-1', d.dataset.cutMarks || '-1']", f"builder-{kid}")
    assert bands == marks, (bands, marks)
    return int(bands)


def open_hkust_primitive(drv):
    assert U.open_doc(drv, HKUST) == "structure"
    assert js(drv, "return window.__mace.doc().structure.numbers.length") == 624
    js(drv, "const m = window.__mace.editor; m.E.api.edit(m.doc(), 'transform', {kind: 'primitive'}, {wait: true})")
    H.wait(drv, "return window.__mace.doc().structure.numbers.length === 156", 60)
    U.wait_idle(drv, 60)


def hkust_ring(drv):
    """One BTC ring with its three H: from the first H, the C and H atoms reachable without passing a carboxylate
    carbon (a C bonded to O); this test's own walk over its own bonds."""
    s = structure(drv)
    nb = {i: set() for i in range(len(s["symbols"]))}
    for i, j, _ in bonds(drv, s):
        nb[i].add(j)
        nb[j].add(i)
    sym = s["symbols"]
    carbox = {i for i, e in enumerate(sym) if e == "C" and any(sym[j] == "O" for j in nb[i])}
    allowed = {i for i, e in enumerate(sym) if e in ("C", "H") and i not in carbox}
    start = min(i for i, e in enumerate(sym) if e == "H")
    seen, todo = {start}, [start]
    while todo:
        i = todo.pop()
        for j in nb[i]:
            if j in allowed and j not in seen:
                seen.add(j)
                todo.append(j)
    return sorted(seen)


# ---------------------------------------------------------------- 1. Attach Group on aspirin (smoke)

@pytest.mark.guismoke
def test_attach_group_opens_the_panel_and_highlights_the_new_atoms(page, served):
    drv = page
    assert U.open_doc(drv, ASP) == "structure"
    select(drv, [ASP_OH_H])
    needs_rdkit(drv, served, "fragment.attach")
    open_kind(drv, "fragment.attach")
    assert panel_of(drv, "fragment.attach") == "builder_swap"
    chip = js(drv, f"return document.querySelector('{DSEL} .sf-field[data-key=\"attach.atom\"] [data-sf-atoms]').textContent.trim()")
    assert chip == f"H{ASP_OH_H + 1}"
    pick_group(drv, served, "fragment.attach", "attach.group", "CH3")
    wait_fresh(drv, "fragment.attach")
    kept, added = 21 - 1, 4                                          # the carboxyl H replaced by C + 3 H
    got = pane(drv, "fragment.attach")
    assert got["added"] == ",".join(str(kept + k) for k in range(added)), got
    if got["drawn"] == "atoms":
        assert got["marked"] == str(added), got
    cuts = cut_count(drv, [ASP_OH_H])
    assert cuts == 1
    assert got["counts"] == f"Replaces 1 atom · adds {added} atoms · {cuts} cut bond", got
    assert cuts_drawn(drv, "fragment.attach") == cuts and models(drv)["halo"] == 1
    choose(drv, "fragment.attach", "new")
    doc = create_new(drv, "fragment.attach")
    assert doc["n"] == kept + added and periodicity(doc) == 0
    U.no_errors(drv)


# ---------------------------------------------------------------- 2. Replace Fragment on HKUST-1

def test_replace_fragment_shows_the_cut_bonds_on_hkust(page, served):
    drv = page
    open_hkust_primitive(drv)
    ring = hkust_ring(drv)
    assert len(ring) == 9
    select(drv, ring)
    needs_rdkit(drv, served, "fragment.swap")
    open_kind(drv, "fragment.swap")
    assert panel_of(drv, "fragment.swap") == "builder_swap"
    segment(drv, "fragment.swap", "swap.with", 1)                     # SMILES
    H.wait(drv, f"return !!{DLG}.querySelector('#sf-swap_smiles')", 10, "builder-fragment.swap")
    set_value(drv, "fragment.swap", "swap.smiles", TRIAZINE)
    switch_off(drv, "fragment.swap", "swap.clean")
    wait_fresh(drv, "fragment.swap", 300)
    cuts = cut_count(drv, ring)
    assert cuts == 3
    assert cuts_drawn(drv, "fragment.swap") == cuts and models(drv)["halo"] == 9
    got = pane(drv, "fragment.swap")
    assert got["counts"] == "Replaces 9 atoms · adds 6 atoms · 3 cut bonds", got
    assert got["added"] == ",".join(str(147 + k) for k in range(6)), got
    choose(drv, "fragment.swap", "new")
    doc = create_new(drv, "fragment.swap", 300)
    assert doc["n"] == 156 - 9 + 6 and periodicity(doc) == 3
    U.no_errors(drv)


# ---------------------------------------------------------------- 3. Remove and Cap

def test_remove_and_cap_highlights_the_caps_and_none_adds_nothing(page, served):
    drv = page
    assert U.open_doc(drv, ASP) == "structure"
    sel = [0, 13]                                                     # the acetyl methyl C and one of its H
    select(drv, sel)
    open_kind(drv, "fragment.remove")
    assert panel_of(drv, "fragment.remove") == "builder_swap"
    wait_fresh(drv, "fragment.remove")
    cuts = cut_count(drv, sel)
    assert cuts == 3                                                  # C-C(=O) and the two other C-H
    got = pane(drv, "fragment.remove")
    assert got["added"] == ",".join(str(19 + k) for k in range(cuts)), got
    assert got["counts"] == f"Removes 2 atoms · adds {cuts} atoms · {cuts} cut bonds", got
    segment(drv, "fragment.remove", "remove.cap", 1)                  # None
    H.wait(drv, f"const p = {DLG}.querySelector('.bp-pane'); return p.dataset.added === ''", 60, "builder-fragment.remove")
    wait_fresh(drv, "fragment.remove")
    assert pane(drv, "fragment.remove")["counts"] == f"Removes 2 atoms · {cuts} cut bonds"
    choose(drv, "fragment.remove", "new")
    assert create_new(drv, "fragment.remove")["n"] == 21 - 2
    U.no_errors(drv)


# ---------------------------------------------------------------- 4. the cut-bond refusal under Group

def test_the_cut_bond_refusal_sits_under_the_group(page, served):
    from mace.builder import fragments as F
    drv = page
    assert U.open_doc(drv, ASP) == "structure"
    select(drv, [ASP_ESTER_O])
    needs_rdkit(drv, served, "fragment.swap")
    open_kind(drv, "fragment.swap")
    pick_group(drv, served, "fragment.swap", "swap.group", "NH2")
    want = F.R_FRAG_1.format(n=cut_count(drv, [ASP_ESTER_O]), m=1)
    assert want == F.R_FRAG_1.format(n=2, m=1)
    H.wait(drv, f"return [...{DLG}.querySelectorAll('.bld-field-refusal')].some((p) => p.textContent === arguments[1])", 60,
           "builder-fragment.swap", want)
    where = js(drv, f"""return [...{DLG}.querySelectorAll('.bld-field-refusal')].filter((p) => p.textContent === arguments[1])
        .map((p) => p.closest('.sf-field').dataset.key)""", "builder-fragment.swap", want)
    assert where == ["swap.group"], where
    H.wait(drv, f"return {DLG}.querySelector('.bld-go').disabled", 20, "builder-fragment.swap")
    U.no_errors(drv)


# ---------------------------------------------------------------- 5. the selection follows

def test_the_chip_and_the_preview_follow_the_selection(page, served):
    drv = page
    assert U.open_doc(drv, ASP) == "structure"
    select(drv, [ASP_OH_H])
    needs_rdkit(drv, served, "fragment.attach")
    open_kind(drv, "fragment.attach")
    pick_group(drv, served, "fragment.attach", "attach.group", "CH3")
    wait_fresh(drv, "fragment.attach")
    select(drv, [19])                                                 # the ring H on atom 8
    H.wait(drv, f"""const c = document.querySelector('{DSEL} .sf-field[data-key="attach.atom"] [data-sf-atoms]'); return c && c.textContent.trim() === 'H20'""", 20)
    wait_fresh(drv, "fragment.attach")
    assert js(drv, "return window.__mace.viewport.models().halo") == 1
    assert pane(drv, "fragment.attach")["counts"].startswith("Replaces 1 atom · adds 4 atoms")
    U.no_errors(drv)


# ---------------------------------------------------------------- 6. 3D, 2D, 1D, 0D

def _remove_one(drv, atom):
    s0 = structure(drv)
    select(drv, [atom])
    open_kind(drv, "fragment.remove")
    assert panel_of(drv, "fragment.remove") == "builder_swap"
    segment(drv, "fragment.remove", "remove.cap", 1)                  # None: one atom fewer
    switch_off(drv, "fragment.remove", "remove.clean")
    wait_fresh(drv, "fragment.remove")
    choose(drv, "fragment.remove", "new")
    doc = create_new(drv, "fragment.remove")
    assert doc["n"] == len(s0["symbols"]) - 1
    assert periodicity(doc) == periodicity(s0)
    return periodicity(s0)


def test_the_panel_keeps_the_periodicity_3d_2d_1d_0d(page, served):
    drv = page
    seen = []
    open_hkust_primitive(drv)                                         # 3D
    seen.append(_remove_one(drv, js(drv, "return window.__mace.doc().structure.symbols.indexOf('H')")))
    js(drv, "window.__mace.closeAll()")
    assert U.open_doc(drv, GRAPHENE) == "structure"                   # 2D: graphene, made 3 x 3 here
    js(drv, "const m = window.__mace.editor; m.E.api.edit(m.doc(), 'supercell', {matrix: [[3, 0, 0], [0, 3, 0], [0, 0, 1]]}, {wait: true})")
    H.wait(drv, "return window.__mace.doc().structure.numbers.length === 18", 60)
    U.wait_idle(drv, 60)
    seen.append(_remove_one(drv, 0))
    js(drv, "window.__mace.closeAll()")
    assert U.open_doc(drv, PA) == "structure"                         # 1D
    seen.append(_remove_one(drv, js(drv, "return window.__mace.doc().structure.symbols.indexOf('H')")))
    js(drv, "window.__mace.closeAll()")
    assert U.open_doc(drv, ASP) == "structure"                        # 0D
    seen.append(_remove_one(drv, 13))
    assert seen == [3, 2, 1, 0]
    U.no_errors(drv)


# ---------------------------------------------------------------- 7, 8, 10. the dispatch and the icons

def test_a_kind_without_a_panel_still_opens_the_generic_dialog(page, served):
    drv = page
    assert kinds(served)["nano.tube"]["panel"] is None
    js(drv, "window.__mace.run('build.nano.tube')")
    H.wait(drv, f"const d = {DLG}; return d && d.open", 30, "builder-nano.tube")
    assert panel_of(drv, "nano.tube") is None
    names = js(drv, "return performance.getEntriesByType('resource').map((r) => r.name)")
    assert not [n for n in names if "builder_swap.js" in n]
    U.no_errors(drv)


def test_a_panel_that_does_not_load_opens_the_generic_dialog_and_logs_once(page, served):
    drv = page
    assert kinds(served)["test.nopanel"]["panel"] == "builder_nosuch"
    assert U.open_doc(drv, MGO) == "structure"
    js(drv, "window.__swapWarn = []; const w = console.warn; window.__swapWarnOrig = window.__swapWarnOrig || w;"
            "console.warn = (...a) => { window.__swapWarn.push(a.join(' ')); };")
    try:
        for _ in range(2):
            js(drv, "window.__mace.run('build.test.nopanel')")
            H.wait(drv, f"const d = {DLG}; return d && d.open", 30, "builder-test.nopanel")
            assert panel_of(drv, "test.nopanel") is None
            js(drv, f"{DLG}.querySelector('[data-act=cancel]').click()", "builder-test.nopanel")
            H.wait(drv, "return !document.querySelector('dialog.builder-dialog[open]')", 10)
        warns = js(drv, "return window.__swapWarn")
    finally:
        js(drv, "console.warn = window.__swapWarnOrig")
    assert len([w for w in warns if "builder_nosuch" in w]) == 1, warns
    U.no_errors(drv)


def _sprite_names():
    out = set()
    for f in ("lucide.svg", "mace-icons.svg"):
        out |= set(re.findall(r'<symbol id="([a-z0-9-]+)"', (STATIC / "icons" / f).read_text()))
    return out


def test_the_new_build_categories_have_icons(page, served):
    drv = page
    js(drv, """const b = [...document.querySelectorAll('.menu-top')].find((x) => x.textContent.trim() === 'Build');
        b.focus(); b.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', bubbles: true, cancelable: true}))""")
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Build\"]')", 10)
    js(drv, "[...document.querySelectorAll('.menu[aria-label=\"Build\"] .menu-item')].find((b) => b.textContent.trim() === 'Builder').click()")
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Builder\"]')", 10)
    icon = """const u = arguments[0] && arguments[0].querySelector('svg use'); return u ? (u.getAttribute('href') || '').split('#').pop() : ''"""
    have = _sprite_names()
    names = {}
    for label in NEW_CATEGORIES:
        row = js(drv, "return [...document.querySelectorAll('.menu[aria-label=\"Builder\"] .menu-item')].find((b) => b.textContent.trim() === arguments[0]) || null", label)
        assert row is not None, label
        names[label] = js(drv, icon, row)
        assert names[label] in have, (label, names[label])
        js(drv, "arguments[0].click()", row)
        H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"' + arguments[0] + '\"]')", 10, label)
        subs = js(drv, f"""return [...document.querySelectorAll('.menu[aria-label="' + arguments[0] + '"] .menu-item')].map((b) => {{
            const u = b.querySelector('svg use'); return u ? (u.getAttribute('href') || '').split('#').pop() : ''; }})""", label)
        assert subs and all(s == names[label] for s in subs), (label, subs)
    assert len(set(names.values())) == 4, names
    for _ in range(4):
        js(drv, "const a = document.activeElement || document.body; a.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
    U.no_errors(drv)


# ---------------------------------------------------------------- 9. This structure

def test_this_structure_is_the_default_one_undo_step_and_remembered(page, served):
    from selenium.webdriver.common.keys import Keys
    drv = page
    assert U.open_doc(drv, ASP) == "structure"
    before, s0 = U.ed_state(drv), structure(drv)
    select(drv, [ASP_OH_H])
    needs_rdkit(drv, served, "fragment.attach")
    open_kind(drv, "fragment.attach")
    title = kinds(served)["fragment.attach"]["placement"]["menu_title"][:-1]
    rows = result_choice(drv, "fragment.attach")
    assert [r[:3] for r in rows] == [["new", "New tab", "false"], ["inplace", "This structure", "true"]], rows
    pick_group(drv, served, "fragment.attach", "attach.group", "CH3")
    switch_off(drv, "fragment.attach", "attach.clean")               # no Clean: the kept atoms do not move at all
    wait_fresh(drv, "fragment.attach")
    docs = n_docs(drv)
    js(drv, f"{DLG}.querySelector('.bld-go').click()", "builder-fragment.attach")
    H.wait(drv, "return window.__mace.doc().structure.numbers.length === 24", 60)
    U.wait_idle(drv, 60)
    assert n_docs(drv) == docs
    after = U.ed_state(drv)
    assert after["rows"][-1] == title and len(after["rows"]) == len(before["rows"]) + 1, after["rows"]
    # the kept atoms stay where they were (the result placed on them), the group's C bonded to the carboxyl O
    s = structure(drv)
    host = [i for i in range(21) if i != ASP_OH_H]                 # the result's first 20 atoms, in order
    moved = [math.dist(s["cart"][k], s0["cart"][i]) for k, i in enumerate(host)]
    assert max(moved) < 1e-6, moved
    assert any(s["symbols"][j] == "C" and j >= 20 for i, j, _ in bonds(drv, s) if i == 12) or \
        any(s["symbols"][i] == "C" and i >= 20 for i, j, _ in bonds(drv, s) if j == 12)
    js(drv, "document.body.focus()")
    U.keys(drv, Keys.CONTROL, "z")
    H.wait(drv, "return window.__mace.doc().structure.numbers.length === 21", 30)
    U.wait_idle(drv, 30)
    undone = U.ed_state(drv)
    assert undone["symbols"] == before["symbols"] and undone["frac"] == before["frac"]
    # New tab still opens a tab, and the choice is remembered for this builder
    select(drv, [ASP_OH_H])
    open_kind(drv, "fragment.attach")
    pick_group(drv, served, "fragment.attach", "attach.group", "CH3")
    wait_fresh(drv, "fragment.attach")
    choose(drv, "fragment.attach", "new")
    assert create_new(drv, "fragment.attach")["n"] == 24
    js(drv, "window.__mace.activate(0)")
    select(drv, [ASP_OH_H])
    open_kind(drv, "fragment.attach")
    assert [r[2] for r in result_choice(drv, "fragment.attach")] == ["true", "false"]
    U.no_errors(drv)


def test_this_structure_stops_at_the_editor_limit(page, served):
    drv = page
    util = (STATIC / "js" / "lazy" / "builder_util.js").read_text()
    limit = int(re.search(r"export const EDIT_MAX = (\d+)", util).group(1))
    assert U.open_doc(drv, HKUST) == "structure"
    js(drv, "const m = window.__mace.editor; m.E.api.edit(m.doc(), 'supercell', {matrix: [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}, {wait: true})")
    H.wait(drv, "return window.__mace.doc().structure.numbers.length === 4992", 120)       # 624 x 8
    U.wait_idle(drv, 120)
    h = js(drv, "return window.__mace.doc().structure.symbols.indexOf('H')")
    select(drv, [h])
    needs_rdkit(drv, served, "fragment.attach")
    open_kind(drv, "fragment.attach")
    segment(drv, "fragment.attach", "attach.with", 1)
    H.wait(drv, f"return !!{DLG}.querySelector('#sf-attach_smiles')", 10, "builder-fragment.attach")
    set_value(drv, "fragment.attach", "attach.smiles", "[*]CCCCCCCCCC")           # C10H21: 31 atoms
    switch_off(drv, "fragment.attach", "attach.clean")
    wait_fresh(drv, "fragment.attach", 400)
    n = 4992 - 1 + 31
    assert n > limit
    rows = {r[0]: r for r in result_choice(drv, "fragment.attach")}
    m = re.search(r"`In place is limited to \$\{fmtN\(EDIT_MAX\)\} atoms; this makes \$\{fmtN\(n\)\}`", util)
    assert m, "builder_util.js's in-place limit text moved"
    assert rows["inplace"][3] == "true" and rows["inplace"][4] == f"In place is limited to {limit:,} atoms; this makes {n:,}", rows
    assert rows["new"][2] == "true", rows
    U.no_errors(drv)


# ---------------------------------------------------------------- 11. the result is drawn (REV-P3-B M4)

#: every bond of the scene as the midpoint of its two atoms on the screen (canvas pixels; an orthographic view keeps
#: midpoints), from the scene's own display list and pairs
BOND_MIDS = """const vp = window.__mace.viewport, sc = vp.scene(), cam = vp.camera(), d = sc && sc.display, p = sc && sc.pairs;
    if (!d || !p) return [];
    const at = (k) => cam.screenOf([d.cart[3 * k], d.cart[3 * k + 1], d.cart[3 * k + 2]]), out = [];
    for (let q = 0; q < p.length; q += 2) { const a = at(p[q]), b = at(p[q + 1]); out.push([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]); }
    return out;"""
#: the frames after a drawing: two animation frames (the viewport paints one frame late)
FRAMES = "const done = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => done(true)))"


def painted(drv, n):
    """The viewport displays the `n` atoms of the active document and the frames after its drawing are painted."""
    H.wait(drv, "return window.__mace.viewport.displayed() === arguments[0]", 60, n)
    U.wait_idle(drv, 60)
    drv.execute_async_script(FRAMES)


def drawn(drv):
    """(pixels that are not the background, bonds of the scene, bonds whose midpoint is drawn) in the viewport's
    canvas; the background is the image's most common color, a drawn pixel more than 40 from it in a channel."""
    from collections import Counter
    from PIL import Image
    img = Image.open(io.BytesIO(drv.find_element("css selector", "#viewer-main canvas").screenshot_as_png)).convert("RGB")
    data = list(img.getdata())
    bg = Counter(data).most_common(1)[0][0]
    far = lambda p: max(abs(a - b) for a, b in zip(p, bg)) > 40
    mids = js(drv, BOND_MIDS)
    w, h = img.size
    on = sum(1 for x, y in mids if 0 <= x < w and 0 <= y < h and far(img.getpixel((int(x), int(y)))))
    return sum(1 for p in data if far(p)), len(mids), on


def show_cell(drv, on):
    """`drawn` after the cell box is turned on or off (the viewport draws its scene again)."""
    js(drv, "window.__mace.settings.set('showCell', arguments[0])", on)
    U.wait_idle(drv, 60)
    drv.execute_async_script(FRAMES)
    return drawn(drv)


def bare(drv):
    """`drawn` for the atoms and bonds alone: the box off and the view reset, so the camera is fitted to the atoms
    in the default orientation whatever box the document has and wherever its frame puts them."""
    show_cell(drv, False)
    js(drv, "window.__mace.run('view.reset')")
    U.wait_idle(drv, 60)
    drv.execute_async_script(FRAMES)
    return drawn(drv)


def reference(drv, served, s, name):
    """`bare` for the same atoms opened from a file."""
    path = f"structures/{name}.xyz"
    (served["root"] / path).write_text(f"{len(s['symbols'])}\n{name}\n" + "".join(
        f"{e} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}\n" for e, c in zip(s["symbols"], s["cart"])))
    H.wait(drv, "return !!window.MACE.fileByPath(arguments[0])", 60, path)
    assert U.open_doc(drv, path) == "structure"
    painted(drv, len(s["symbols"]))
    return bare(drv)


@pytest.mark.parametrize("result", ["new", "inplace"])
@pytest.mark.parametrize("kid", ["fragment.remove", "fragment.attach"])
def test_the_result_is_drawn_with_its_bonds(page, served, request, kid, result):
    """After Create (New tab) and Apply (This structure) the viewport draws the result's atoms and bonds with no
    further action: its drawn pixels are within 10 % of the same document drawn again, its atoms and bonds (the box
    off, the view reset) within 10 % of the same atoms opened from a file, and the bonds' midpoints are drawn as in
    that file's drawing."""
    drv = page
    assert U.open_doc(drv, ASP) == "structure"
    sel, n = ([0, 13], 21 - 2 + 3) if kid == "fragment.remove" else ([ASP_OH_H], 21 - 1 + 4)
    select(drv, sel)
    if kid == "fragment.attach":
        needs_rdkit(drv, served, kid)
    open_kind(drv, kid)
    if kid == "fragment.attach":
        pick_group(drv, served, kid, "attach.group", "CH3")
    choose(drv, kid, result)
    wait_fresh(drv, kid)
    docs = n_docs(drv)
    js(drv, f"{DLG}.querySelector('.bld-go').click()", f"builder-{kid}")
    if result == "new":
        H.wait(drv, "return window.__mace.docs().length === arguments[0] && window.__mace.doc().structure", 120, docs + 1)
    else:
        H.wait(drv, "return window.__mace.doc().structure.numbers.length === arguments[0]", 120, n)
    painted(drv, n)
    select(drv, [])                                     # the result's new atoms come selected: no halo in the count
    drv.execute_async_script(FRAMES)
    got = drawn(drv)
    # the drawing as it stood after Create or Apply (`got`, its box and its camera) against the same document drawn
    # again; then its atoms and bonds against the same atoms opened from a file (a structure edited in place keeps
    # its editor's box and view, the file has its own: the box off and the view reset in both)
    request.addfinalizer(lambda: js(drv, "window.__mace.settings.set('showCell', true)"))
    show_cell(drv, False)
    again = show_cell(drv, True)
    alone = bare(drv)
    want = reference(drv, served, structure(drv), f"drawn_{kid.split('.')[1]}_{result}")
    shots = (got, again, alone, want)
    assert want[1] == got[1] > 0 and want[2] >= 0.9 * want[1], shots             # the reference draws its bonds
    assert abs(got[0] - again[0]) <= 0.10 * again[0], shots
    assert abs(alone[0] - want[0]) <= 0.10 * want[0], shots
    assert got[2] >= 0.9 * got[1], shots
    U.no_errors(drv)


# ---------------------------------------------------------------- the editor's set_atoms edit (server)

def test_set_atoms_is_one_undo_step_with_its_label():
    pytest.importorskip("ase")
    import numpy as np
    from ase import Atoms
    from mace.gui.editor import EditSession
    a = Atoms("COH2", positions=[[0, 0, 0], [1.2, 0, 0], [-0.5, 0.9, 0], [-0.5, -0.9, 0]], cell=[8, 8, 8], pbc=False)
    s = EditSession(a, "f.xyz")
    rows = len(s.history_rows())
    # the result as the route sends it: the H at index 2 gone, two atoms appended, all moved by (3, 3, 3)
    shift = np.array([3.0, 3.0, 3.0])
    res = np.array([[0, 0, 0], [1.2, 0, 0], [-0.5, -0.9, 0], [-0.4, 1.0, 0], [-1.0, 1.4, 0]]) + shift
    p = s.apply("set_atoms", {"numbers": [6, 8, 1, 6, 1], "positions": res.tolist(), "kept": [0, 1, 3]},
                label="Attach Group")
    assert list(s.atoms.numbers) == [6, 8, 1, 6, 1]
    assert np.allclose(s.atoms.positions[:3], a.positions[[0, 1, 3]])
    assert p["index_map"] == [0, 1, None, 2]
    assert len(s.history_rows()) == rows + 1 and s.history_rows()[-1]["label"] == "Attach Group"
    s.apply("undo", {})
    assert list(s.atoms.numbers) == [6, 8, 1, 1] and np.allclose(s.atoms.positions, a.positions)
    # periodic: whole cell vectors in the offset are left out
    c = Atoms("Si2", scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25]], cell=[5.43] * 3, pbc=True)
    s = EditSession(c, "si.cif")
    res = c.positions.copy()
    res[1] -= [5.43, 0, 0]
    s.apply("set_atoms", {"numbers": [14, 14, 6], "positions": res.tolist() + [[2.0, 2.0, 2.0]], "kept": [0, 1]})
    assert np.allclose(s.atoms.positions[0], c.positions[0]) and np.allclose(s.atoms.positions[2], [2.0, 2.0, 2.0])
    from mace.gui.editor import EditError
    with pytest.raises(EditError):
        s.apply("set_atoms", {"numbers": [14], "positions": [[0, 0, 0]], "kept": [0, 0]})
