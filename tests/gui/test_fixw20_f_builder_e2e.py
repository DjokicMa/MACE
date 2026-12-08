"""FIX-W20 group F, the Builder dialog (REV-W20b findings 7, 12, 17, 18, 20, 21, 43 and the UX-BLD2 carry), through the
real `mace gui` child process in Firefox:
- a disabled Create is drawn disabled (shell.css's one `.tb-btn-text:disabled` rule, opacity .45);
- the readout names the seed only while the Seed row shows; the server's note and the build record keep it;
- the Name is empty with a placeholder until a preview names it, an untyped name goes once the values differ
  from the preview (Auto-update off), and Create (not previewed) names the document from the built formula;
- Perceive Bonds' ghost lies on the document's own atoms (the route boxes a molecule result again);
- Wulff: before any facet is touched the missing surface energy is the pane's hint and Create's reason, not a
  refusal; a facet touched and left empty is the refusal under its field;
- the form's labels stay on one line, the nanotube's Type segment is not clipped, Reset is a themed button;
- the 2D depiction has no white box and its black ink in the theme's text color; its summary's formula has
  real subscripts.

Sources of the expected values (V2): the tube's atoms per cell N = 4(n² + nm + m²)/gcd(2n + m, 2m + n) (by hand:
(6, 6) 24, (8, 8) 32); the refusal and hint texts are mace/builder/nano.py's R_NANO_3 and builder_dialog.js's
words, read from the modules where Python has them; opacity .45 is shell.css's own value (REV-W20b 12)."""
import math
import re

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

DLG = "document.getElementById(arguments[0])"
BP = DLG + ".__bp"
METHANOL = """6
methanol
C -0.0467 0.6629 0.0
O -0.0467 -0.7590 0.0
H -1.0869 0.9751 0.0
H 0.4377 1.0700 0.8892
H 0.4377 1.0700 -0.8892
H 0.8694 -1.0628 0.0
"""
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fixw20f-bld")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    (root / "structures" / "methanol.xyz").write_text(METHANOL)
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
    drv = H.firefox(1280, 800)
    try:
        H.load(drv, base)
        yield drv
    finally:
        drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


@pytest.fixture
def page(served):
    drv = served
    drv.execute_script(CLEAR)
    U.reset(drv)
    drv.execute_script("window.__mace.closeAll(); window.__mace.profile.setUi('builderAutoPreview', undefined)")
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 60)
    return drv


def did(kid):
    return f"builder-{kid}"


def run(drv, kid):
    drv.execute_script("window.__mace.run(arguments[0])", f"build.{kid}")
    H.wait(drv, f"const d = {DLG}; return d && d.open && !!d.__bp", 30, did(kid))


def bp(drv, kid, expr):
    return drv.execute_script(f"const b = {BP}, d = {DLG}; return {expr}", did(kid))


def state(drv, kid):
    return bp(drv, kid, "b.el.querySelector('.bp-view').dataset.state")


def fresh(drv, kid, timeout=90):
    H.wait(drv, f"const b = {BP}; return b && b.el.querySelector('.bp-view').dataset.state === 'fresh'", timeout, did(kid))


def set_field(drv, kid, key, value):
    drv.execute_script(f"""const d = {DLG}, i = d.querySelector('#sf-' + arguments[1].replace(/[^A-Za-z0-9_-]/g, '_'));
      i.value = arguments[2]; i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""",
                       did(kid), key, value)


def go(drv, kid):
    return bp(drv, kid, "(() => { const g = d.querySelector('.bld-go'); return [g.disabled, g.textContent.trim(), g.title]; })()")


def close(drv, kid):
    drv.execute_script(f"const d = {DLG}; if (d) d.querySelector('[data-close]').click()", did(kid))
    H.wait(drv, f"const d = {DLG}; return !d || !d.open", 10, did(kid))


def tube_atoms(n, m):
    return 4 * (n * n + n * m + m * m) // math.gcd(2 * n + m, 2 * m + n)


def pick_au(drv, kid):
    drv.execute_script(f"{DLG}.querySelector('[data-sf-pick]').click()", did(kid))
    H.wait(drv, "return !!document.querySelector('.ptable')", 10)
    drv.execute_script("document.querySelector('.ptable .pt-grid [data-sym=\"Au\"]').click()")


def test_a_disabled_create_is_drawn_disabled(page):
    drv = page
    run(drv, "nano.wulff")                          # no element yet: Create waits for it
    H.wait(drv, f"return {DLG}.querySelector('.bld-go').disabled", 20, did("nano.wulff"))
    look = bp(drv, "nano.wulff", "(() => { const s = getComputedStyle(d.querySelector('.bld-go')); return [s.opacity, s.cursor]; })()")
    assert look == ["0.45", "default"], look
    close(drv, "nano.wulff")
    U.no_errors(drv)


def test_wulff_asks_for_a_surface_energy_as_a_hint_until_a_facet_is_touched(page):
    from mace.builder import nano
    drv = page
    run(drv, "nano.wulff")
    pick_au(drv, "nano.wulff")
    hint = H.wait(drv, f"const t = {BP}.el.querySelector('.bp-hint'); return !t.hidden && t.textContent", 20, did("nano.wulff"))
    assert hint == 'Enter at least one surface energy', (hint, nano.R_NANO_3)     # the Builder's one prompt rule (U-061)
    assert state(drv, "nano.wulff") == "hint"
    assert bp(drv, "nano.wulff", "d.querySelectorAll('.bld-field-refusal').length") == 0      # no red refusal yet
    assert bp(drv, "nano.wulff", "b.runs") == 0                                               # nothing asked
    assert go(drv, "nano.wulff") == [True, "Create", nano.R_NANO_3]
    # a facet touched and left empty: the server's refusal under its field
    set_field(drv, "nano.wulff", "wulff.e100", "1.0")
    fresh(drv, "nano.wulff")
    set_field(drv, "nano.wulff", "wulff.e100", "")
    H.wait(drv, f"return {DLG}.querySelectorAll('.sf-field[data-key=\"wulff.e100\"] .bld-field-refusal').length > 0", 30, did("nano.wulff"))
    under = bp(drv, "nano.wulff", "d.querySelector('.sf-field[data-key=\"wulff.e100\"] .bld-field-refusal').textContent")
    assert under == nano.R_NANO_3, under
    assert bp(drv, "nano.wulff", "b.el.querySelector('.bp-hint').textContent") == "Not built: fix the fields in red"
    close(drv, "nano.wulff")
    U.no_errors(drv)


def test_the_name_waits_for_a_preview_and_follows_it(page):
    drv = page
    drv.execute_script("window.__mace.profile.setUi('builderAutoPreview', false)")
    run(drv, "nano.tube")
    name = "d.querySelector('.bld-name input')"
    assert bp(drv, "nano.tube", f"[{name}.value, {name}.placeholder]") == ["", "Named from the preview"]
    assert go(drv, "nano.tube")[:2] == [False, "Create (not previewed)"]        # an empty untyped name is no error
    assert bp(drv, "nano.tube", f"{name}.getAttribute('aria-invalid')") == "false"
    drv.execute_script(f"{BP}.el.querySelector('.bp-update').click()", did("nano.tube"))
    fresh(drv, "nano.tube")
    assert bp(drv, "nano.tube", f"{name}.value") == "C24_tube_6-6" and tube_atoms(6, 6) == 24
    # n 6 -> 8 with Auto-update off: the old name goes (the preview is stale), Create (not previewed) names it
    set_field(drv, "nano.tube", "tube.n", "8")
    H.wait(drv, f"return {BP}.el.querySelector('.bp-view').dataset.state === 'stale'", 10, did("nano.tube"))
    assert bp(drv, "nano.tube", f"{name}.value") == ""
    before = drv.execute_script("return window.__mace.docs().length")
    drv.execute_script(f"{DLG}.querySelector('.bld-go').click()", did("nano.tube"))
    H.wait(drv, "return window.__mace.docs().length === arguments[0] && window.__mace.doc().structure", 60, before + 1)
    doc = drv.execute_script("const d = window.__mace.doc(); return [d.title, d.structure.numbers.length]")
    assert doc == ["C32_tube_8-8", tube_atoms(8, 8)] and tube_atoms(8, 8) == 32, doc
    U.no_errors(drv)


def test_the_form_layout(page):
    drv = page
    run(drv, "nano.tube")
    fresh(drv, "nano.tube")
    # every label on one line; the Type segment inside its control column, no choice clipped
    lab = bp(drv, "nano.tube", """[...d.querySelectorAll('.sf-field > label')].filter((l) => l.offsetParent)
        .map((l) => [l.textContent, getComputedStyle(l).whiteSpace, l.scrollWidth <= l.clientWidth + 1])""")
    assert lab and all(w == "normal" and fits for _, w, fits in lab), lab     # labels wrap, never cut (U-060)
    seg = bp(drv, "nano.tube", """(() => { const s = d.querySelector('.sf-field[data-key="tube.kind"] .sf-seg'), r = s.getBoundingClientRect();
        const c = s.closest('.sf-ctl').getBoundingClientRect();
        return [r.right <= c.right + 0.5, [...s.querySelectorAll('button')].map((b) => [b.textContent,
          b.getBoundingClientRect().right <= r.right + 0.5 && b.scrollWidth <= b.clientWidth + 1])]; })()""")
    assert seg[0] and [t for t, ok in seg[1]] == ["Armchair (n, n)", "Zigzag (n, 0)", "Chiral (n, m)"], seg
    assert all(ok for _, ok in seg[1]), seg
    close(drv, "nano.tube")
    # a Reset beside the element chip: the themed button (a border of the theme, not the browser's)
    run(drv, "nano.wulff")
    pick_au(drv, "nano.wulff")
    H.wait(drv, f"return !!{DLG}.querySelector('.sf-field[data-key=\"wulff.element\"] .sf-reset')", 20, did("nano.wulff"))
    look = bp(drv, "nano.wulff", """(() => { const s = getComputedStyle(d.querySelector('.sf-field[data-key="wulff.element"] .sf-reset'));
        return [s.height, s.borderTopStyle, s.cursor]; })()""")
    assert look == ["24px", "solid", "pointer"], look
    close(drv, "nano.wulff")
    U.no_errors(drv)


def test_the_seed_shows_only_with_its_row_and_the_record_keeps_it(page):
    pytest.importorskip("rdkit")
    drv = page
    run(drv, "molecule.from_smiles")
    set_field(drv, "molecule.from_smiles", "smiles.text", "CCO")
    fresh(drv, "molecule.from_smiles")
    seed = bp(drv, "molecule.from_smiles", "b.last.seed")
    assert isinstance(seed, int)
    assert f"ETKDG v3 seed {seed}" in bp(drv, "molecule.from_smiles", "b.last.readout.notes"), "the server's note is whole"
    assert bp(drv, "molecule.from_smiles", "b.seedShown()") is False             # Basic: the Seed row is hidden
    text = bp(drv, "molecule.from_smiles", "d.querySelector('.bp-pane .bld-readout').textContent")
    assert "ETKDG v3" in text and "seed" not in text, text
    assert re.search(rf"seed {seed}", bp(drv, "molecule.from_smiles", "b.last.summary") or ""), "the summary keeps it"
    close(drv, "molecule.from_smiles")
    U.no_errors(drv)


def test_perceive_bonds_ghost_lies_on_the_document_atoms(page):
    pytest.importorskip("rdkit")
    drv = page
    U.open_doc(drv, "structures/methanol.xyz")
    run(drv, "molecule.perceive")
    fresh(drv, "molecule.perceive")
    H.wait(drv, "const s = window.__mace.viewport.scene(); return !!(s && s.preview && s.preview.atoms)", 20)
    far = drv.execute_script("""const s = window.__mace.viewport.scene(), a = s.preview.atoms, d = s.display;
        let worst = 0;
        for (let i = 0; i < a.cart.length; i++) for (let k = 0; k < d.n; k++) if (d.base[k] === i && !d.image[k])
          worst = Math.max(worst, Math.hypot(a.cart[i][0] - d.cart[3 * k], a.cart[i][1] - d.cart[3 * k + 1], a.cart[i][2] - d.cart[3 * k + 2]));
        return [a.cart.length, worst];""")
    assert far[0] == 6 and far[1] < 1e-3, far
    close(drv, "molecule.perceive")
    U.no_errors(drv)


def test_the_depiction_is_themed_and_its_formula_subscripted(page):
    pytest.importorskip("rdkit")
    drv = page
    drv.execute_script("window.__mace.settings.set('theme', 'dark')")
    try:
        U.open_doc(drv, "structures/methanol.xyz")
        run(drv, "molecule.depict")
        H.wait(drv, f"return !!{DLG}.querySelector('.bp-report img')", 60, did("molecule.depict"))
        raw = bp(drv, "molecule.depict", "b.text")
        shown = bp(drv, "molecule.depict", "decodeURIComponent(d.querySelector('.bp-report img').src.split(',').slice(1).join(','))")
        ink = drv.execute_script("return window.MACE.cssVar('--text')")
        assert re.search(r"fill:#FFFFFF", raw, re.I) and "#000000" in raw          # RDKit's own SVG, kept for Copy
        assert not re.search(r"<rect[^>]*fill:#FFFFFF", shown, re.I) and "#000000" not in shown and ink in shown
        summary = bp(drv, "molecule.depict", "d.querySelector('.bp-pane .bld-readout').textContent")
        assert summary.startswith("2D drawing of CH₄O"), summary
        close(drv, "molecule.depict")
    finally:
        drv.execute_script("window.__mace.settings.set('theme', 'light')")
    U.no_errors(drv)
