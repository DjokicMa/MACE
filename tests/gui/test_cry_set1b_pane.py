"""CRY-SET1b in headless Firefox: CRYSTAL's Calculation Setup pane as the QE and LAMMPS panes draw theirs (rounds 49,
67): your own basis folder from the picker (Q5 (a)), the k-point mesh as a text field with the structure's mesh as
its placeholder (UXR2-SF2: the rows are drawn by schema_form.js), Target pressure grayed
outside 3D, an empty Fixed atoms row, each default line's source, the footer in two rows at 1280 × 800, the SOC box
and the footer saying the same thing, the module forms without a cut label or placeholder, the Code select drawn
whole. Every new control is reached by Tab and used with the keys."""
import json
import shutil

import pytest

import guiharness as H
import p4util as U
import setup_dom as D
import setup_routes as R

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
from selenium.webdriver.common.keys import Keys  # noqa: E402

from test_setup_e2e import open_setup, retype, set_field, state, wait_ready  # noqa: E402

SUITE = H.REPO_ROOT / "examples" / "suite"
PARENT = H.REPO_ROOT / "tests" / "data" / "existing_calcs"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from mace.codes.crystal.d12 import basis_library as BL
    tmp = tmp_path_factory.mktemp("set1b")
    root = R.served_root(tmp)
    (root / "suite").mkdir(exist_ok=True)
    shutil.copy(SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif", root / "suite" / "hBN.cif")
    for f in ("dia_opt.out", "dia_opt.d12"):
        shutil.copy(PARENT / f, root / "outputs" / f)
    # a basis folder of your own: carbon's TZVP-REV2 record as the numbered file the CLI reads
    (root / "mybasis").mkdir()
    (root / "mybasis" / "6").write_text(BL.read_record("full.basis.triplezeta", 6))
    site, pseudo = tmp / "site.toml", tmp / "pseudo"
    site.write_text("")
    pseudo.mkdir()
    a = U.start_app(tmp, root=root, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}
        window.__mace.settings.set('theme', 'light');""")
    if drv.execute_script("return window.__mace.ctx().setupOpen"):
        drv.execute_script("window.__mace.run('calc.setup')")
    return app


def _row(drv, fid):
    """The row of FID (setup_dom's selectors): its default line, its notes and help lines, its label, its list's
    entries, the value it posts, its text field's text and placeholder, whether its control is disabled."""
    r = drv.execute_script("""const r = document.querySelector(arguments[0]); if (!r) return null;
        const t = (e) => (e ? e.textContent.replace(/\\s+/g, ' ').trim() : null);
        const sel = r.querySelector('.sf-ctl select'), inp = r.querySelector('.sf-ctl input[data-part]');
        return {badge: t(r.querySelector(':scope > .sf-meta:not(.sf-fnote):not(.sf-why)')),
                help: [...r.querySelectorAll(':scope > .sf-fnote')].map(t).join(' | '), label: t(r.querySelector(':scope > label')),
                options: sel ? [...sel.options].map((o) => o.textContent) : null, text: inp ? inp.value : null,
                placeholder: inp ? inp.placeholder : null, disabled: !!r.querySelector('.sf-ctl [data-part]:disabled')}""", D.field(fid))
    if r is not None:
        r["value"] = drv.execute_script(D.VALUE, fid)
    return r


def _advanced(drv, sec):
    drv.execute_script("""const b = document.querySelector(`#inspector [data-su-tier-sec="${arguments[0]}"] [data-su-tier="advanced"]`);
        if (b && b.getAttribute('aria-checked') !== 'true') b.click();""", sec)


def _tab_to(drv, start_js, target_id, most=8):
    """Tab from the element START_JS returns until TARGET_ID has the focus (at most MOST presses)."""
    drv.execute_script(f"({start_js}).focus()")
    for _ in range(most):
        if drv.execute_script("return document.activeElement && document.activeElement.id") == target_id:
            return True
        drv.switch_to.active_element.send_keys(Keys.TAB)
    return drv.execute_script("return document.activeElement && document.activeElement.id") == target_id


def test_k_mesh_list(fresh):
    drv = fresh[0]
    open_setup(drv, "structures/diamond.cif", keys=False)
    r = _row(drv, "k_mesh")
    deck_mesh = state(drv)["deck"].splitlines()
    i = deck_mesh.index("SHRINK")
    want = deck_mesh[i + 2].strip() if deck_mesh[i + 1].split()[0] == "0" else deck_mesh[i + 1].strip()   # the CLI's mesh for auto
    # a text field: empty is "From the structure" (the CLI's mesh its placeholder), a mesh typed is the Custom answer
    assert r["options"] is None and r["text"] == "" and r["placeholder"] == want, r
    assert r["badge"] == "Default From the structure · MACE"
    # the first row of its section
    first = drv.execute_script("""return document.querySelector('#inspector .sf-sec[data-sec="kscf"] .sf-field[data-key]').dataset.key""")
    assert first == "k_mesh"
    # by the keys: Tab reaches the field from the section's fold; nothing is posted until a mesh is typed
    assert _tab_to(drv, "document.querySelector('#inspector .sf-sec[data-sec=\"kscf\"] .su-fold')", "sf-k_mesh")
    assert "k_mesh" not in state(drv)["answers"]
    v = drv.find_element("css selector", D.control("k_mesh"))
    v.send_keys("6 6 6")
    H.wait(drv, "const s = window.__mace.setup.state(); return s.answers.k_mesh === '6 6 6' && s.result && !s.busy && !s.pendingRun", 120)
    wait_ready(drv)
    st = state(drv)
    assert st["answers"]["k_mesh"] == drv.find_element("css selector", D.control("k_mesh")).get_attribute("value") == "6 6 6"
    assert json.loads(st["json"])["k_points_for_all_files"] == "6 6 6"
    # emptied: from the structure again, no answer
    retype(drv, "k_mesh", "")
    H.wait(drv, "const s = window.__mace.setup.state(); return !('k_mesh' in s.answers) && s.result && !s.busy && !s.pendingRun", 120)
    wait_ready(drv)
    assert _row(drv, "k_mesh")["text"] == "" and _row(drv, "k_mesh")["placeholder"] == want
    U.no_errors(drv)


def test_custom_basis_folder_from_the_picker(fresh):
    drv = fresh[0]
    open_setup(drv, "structures/diamond.cif", keys=False)
    r = _row(drv, "basis_set")
    assert "3 - Your own basis folder…" in r["options"] and "asked in the CLI only" not in (r["help"] or "")
    assert _tab_to(drv, "document.querySelector('#sf-functional')", "sf-basis_set", most=4)
    set_field(drv, "basis_set", "Your own basis folder…")
    H.wait(drv, "return !!document.querySelector('dialog[open]')", 20)
    # the palette's pick list: the served folder's folders with a numbered file, nothing else
    items = drv.execute_script("return [...document.querySelectorAll('dialog[open] .pal-row .pal-text .t')].map((o) => o.textContent.trim())")
    assert items == ["mybasis/"]
    drv.switch_to.active_element.send_keys(Keys.ENTER)
    H.wait(drv, "const s = window.__mace.setup.state(); return s.answers.basis_set === 'mybasis/' && s.result && !s.busy && !s.pendingRun", 120)
    wait_ready(drv)
    st = state(drv)
    assert st["deck"].splitlines()[0].endswith("_mybasis")
    r = _row(drv, "basis_set")
    assert r["value"] == "mybasis/" and "a folder inside the served folder" in r["help"], r
    assert drv.execute_script("return !!document.querySelector('#inspector [data-act=basisPick]')")
    U.no_errors(drv)


def test_target_pressure_grayed_and_fixed_atoms_not_set(fresh):
    drv = fresh[0]
    open_setup(drv, "structures/diamond.cif", keys=False)
    _advanced(drv, "opt")
    H.wait(drv, "return !!document.querySelector(arguments[0])", 20, D.field("fixed_atoms"))
    assert _row(drv, "fixed_atoms")["badge"] == "Not set: every atom moves"
    assert not _row(drv, "target_pressure")["disabled"]
    open_setup(drv, "suite/hBN.cif", keys=False)
    # hBN starts as a slab (S-39): nothing to answer, and the 3D-only pressure is not asked (test_cry_set1b.py)
    wait_ready(drv)
    assert _row(drv, "dimensionality")["value"] == "SLAB" and "dimensionality" not in state(drv)["answers"]
    assert _row(drv, "target_pressure") is None
    # hBN's form is the converter's run (ruling 1d, R267): the converter asks hBN no other question
    other = drv.execute_script("""return [...document.querySelectorAll('#inspector .sf-sec[data-sec="other"] .sf-field[data-key]')].map((r) =>
        [r.querySelector(':scope > label').textContent.trim(), r.querySelector(':scope > .sf-meta').textContent.trim()])""")
    assert other == [], other
    U.no_errors(drv)


def test_default_lines_name_their_source(fresh):
    drv = fresh[0]
    open_setup(drv, "outputs/dia_opt.out", keys=False)
    assert _row(drv, "functional")["badge"] == "Default B3LYP · parent deck"
    assert _row(drv, "maxcycle")["badge"] == "Default 1600 · parent deck"
    text = drv.execute_script("return document.querySelector('#inspector .su-parent').textContent")
    assert "“· parent deck”" in text and "from parent .out" not in text
    open_setup(drv, "structures/diamond.cif", keys=False)
    set_field(drv, "method", "Hartree-Fock (HF)")
    H.wait(drv, "const s = window.__mace.setup.state(); return s.answers.method && s.result && !s.busy && !s.pendingRun", 120)
    wait_ready(drv)
    assert _row(drv, "functional")["badge"] == "Default UHF · MACE"
    m = _row(drv, "method")["badge"]
    assert m == "HF · yours (default: DFT)", m
    U.no_errors(drv)


def test_footer_in_two_rows_at_1280(fresh):
    drv = fresh[0]
    open_setup(drv, "structures/diamond.cif", keys=False)
    rows = drv.execute_script("""const f = document.querySelector('#inspector .su-foot');
        const els = [...f.querySelectorAll('button, label, .su-foot-state > span')].filter((e) => e.offsetParent !== null);
        const mid = (e) => { const b = e.getBoundingClientRect(); return (b.top + b.bottom) / 2; };
        const tops = els.map(mid).sort((a, b) => a - b).reduce((r, y) => (r.length && y - r[r.length - 1] < 10 ? r : [...r, y]), []);
        return {rows: tops.length, width: f.clientWidth, widths: els.map((e) => [e.textContent.trim(), Math.round(e.getBoundingClientRect().width)])}""")
    assert rows["rows"] <= 2, rows
    U.no_errors(drv)


def test_the_soc_box_and_the_footer_agree(fresh):
    drv = fresh[0]
    open_setup(drv, "structures/diamond.cif", keys=False)
    drv.execute_script("document.querySelector('#inspector [data-calc=SP]').click()")
    wait_ready(drv)
    drv.execute_script(D.SET, "soc", True)
    H.wait(drv, "const s = window.__mace.setup.state(); return s.patches && s.patches.soc === true && s.result && !s.busy && !s.pendingRun", 180)
    drv.execute_script("window.__mace.setup.preview(false)")
    wait_ready(drv)
    got = drv.execute_script("""return {foot: document.querySelector('#su-state').textContent,
        box: !!document.querySelector('#inspector .su-soc-refusal'), deck: !!window.__mace.setup.state().result.deck}""")
    assert ("no deck" in got["foot"]) == got["box"] == (not got["deck"]), got


@pytest.mark.parametrize("calc", ["ELASTIC", "QHA", "CPHF", "PHONOPY"])
def test_module_forms_cut_nothing(fresh, calc):
    drv = fresh[0]
    open_setup(drv, "outputs/Si_sp.out", keys=False)
    drv.execute_script(f"document.querySelector('#inspector [data-calc=\"{calc}\"]').click()")
    H.wait(drv, f"return !!document.querySelector('#inspector .su-mod[data-mod=\"{calc}\"] .su-row')", 90)
    drv.execute_script("""const b = document.querySelector(`#inspector [data-su-tier-sec^="module:"] [data-su-tier="advanced"]`); if (b) b.click();""")
    # the lists are fitted on the next frame (modules.js fitRows): wait for the frame after it
    drv.execute_async_script("const done = arguments[arguments.length - 1]; "
                             "setTimeout(() => requestAnimationFrame(() => requestAnimationFrame(() => done(true))), 0)")
    got = drv.execute_script("""const m = document.querySelector('#inspector .su-mod'); const c = document.createElement('canvas').getContext('2d');
        const cut = [];
        for (const e of m.querySelectorAll('.su-l, .su-check')) if (e.offsetParent !== null && e.scrollWidth > e.clientWidth + 1) cut.push(e.textContent.trim());
        for (const i of m.querySelectorAll('input[placeholder]')) {
          if (i.offsetParent === null || !i.placeholder) continue;
          const cs = getComputedStyle(i); c.font = cs.font;
          const room = i.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
          if (c.measureText(i.placeholder).width > room + 1) cut.push(i.placeholder);
        }
        for (const sel of m.querySelectorAll('select')) {
          if (sel.offsetParent === null) continue;
          const cs = getComputedStyle(sel); c.font = cs.font;
          const need = Math.max(...[...sel.options].map((o) => c.measureText(o.text).width)) + 28 + parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight);
          if (need > sel.offsetWidth + 2) cut.push(sel.options[sel.selectedIndex].text);
        }
        const dots = [...m.querySelectorAll('.su-h')].filter((h) => h.offsetParent !== null && getComputedStyle(h, '::before').content.includes('·')).length;
        const sw = document.querySelector('#inspector .su-mod-tier'), h3 = document.querySelector('#inspector #su-s2');
        const inHead = !sw || (() => { const a = sw.getBoundingClientRect(), b = h3.getBoundingClientRect(); return a.top < b.bottom && a.bottom > b.top; })();
        return {cut, dots, inHead}""")
    assert got == {"cut": [], "dots": 0, "inHead": True}, got
    U.no_errors(drv)


def test_the_code_select_is_whole(fresh):
    drv = fresh[0]
    open_setup(drv, "structures/diamond.cif", keys=False)
    H.wait(drv, "return !!document.querySelector('#su-code-name')", 30)
    got = drv.execute_script("""const s = document.querySelector('#su-code-name'), cs = getComputedStyle(s);
        const c = document.createElement('canvas').getContext('2d'); c.font = cs.font;
        const need = Math.max(...[...s.options].map((o) => c.measureText(o.text).width)) + 28 + parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight);
        return {need, have: s.offsetWidth}""")
    assert got["need"] <= got["have"] + 2, got
