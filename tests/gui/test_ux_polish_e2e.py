"""The P2 setup polish in the browser (headless Firefox), where a reader sees it:

- a list keeps its label at the left (U-032 d): the closed list capped at its column with its entry whole in its
  title (QE's dispersion and dimensionality lists, LAMMPS's ensemble list), the list no wider than its pane;
- QE's per-element row sits in the control column of the rows above it, and every code's "Grayed:" lines are
  spaced alike (the code rows' and the form's);
- the Properties tab keeps its sticky header row's height clear, and all runs of a material name each group's
  code ("CRYSTAL23 · SP · Energy"), as ``mace analyze --list-properties`` names it;
- the Build menu: Fetch after Molecule, with its icon; the long Materials Project title whole; the COD dialog's
  hint keeps the label's case ("Enter COD ID"); the search kind lists the databases it can search; the nanowire's
  name prefill reads its direction.
"""
import os
import shutil
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U
import setup_dom as D
from test_setup_renderer import READY, settle

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

SUITE = H.REPO_ROOT / "examples" / "suite"
DIAMOND = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
HBN = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
FORM = """const s = window.__mace.setup.state(), c = s && s.code; return c && c.form && c.cmd ? c.form : null"""
# an open list's longest entry against the list's width (the text measured in the list's own font)
CLIP = """const s = document.querySelector(arguments[0]); if (!s) return null;
    s.size = Math.min(s.options.length + s.querySelectorAll('optgroup').length, 24);
    const c = document.createElement('canvas').getContext('2d'), cs = getComputedStyle(s); c.font = cs.font;
    const pad = parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight) + parseFloat(cs.borderLeftWidth) * 2;
    const wide = Math.max(...[...s.options].map((o) => c.measureText(o.text).width)) + pad;
    const r = s.getBoundingClientRect(), pane = document.querySelector('#inspector').getBoundingClientRect();
    s.size = 0;
    return {width: r.width, wide: wide, right: r.right, pane_right: pane.right,
            texts: [...s.options].filter((o) => o.disabled).map((o) => o.text)}"""
# U-032 d: the list beside its label (the label's box left of the list's) and its selected entry whole in its title
BESIDE = """const s = document.querySelector(arguments[0]), r = s.closest('.sf-field, .su-code-row'), l = r && r.querySelector(':scope > label');
    const a = l.getBoundingClientRect(), b = s.getBoundingClientRect();
    return a.right <= b.left + 1 && a.top < b.bottom && b.top < a.bottom && s.title === s.options[s.selectedIndex].text"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("uxpolish")
    root = H.examples_copy(tmp)
    for src in (DIAMOND, HBN):
        shutil.copy(src, root / "structures" / src.name)
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    # a database the extractor writes (the demo's rows are the example builder's, which names no code)
    (root / "materials.db").unlink()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MACE_SITE_CONFIG=str(site), HOME=str(tmp), MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        "outputs", "--db-path", "materials.db"], cwd=str(root), env=env, capture_output=True, text=True,
                       timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    a = U.start_app(tmp, root=root, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    try:
        yield a
    finally:
        U.stop_app(a)


def _code(drv, path, code, calc):
    drv.execute_script("""try { window.__mace.profile.setUi('setupTier', {}); } catch (e) {}
        try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    U.open_doc(drv, path)
    drv.execute_script("if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 60)
    H.wait(drv, READY, 180)
    drv.execute_script("""const s = document.querySelector('#su-code-name'); s.value = arguments[0];
        s.dispatchEvent(new Event('change', {bubbles: true}));""", code)
    f = H.wait(drv, FORM, 180)
    if f["subject"]["calc_type"] != calc:
        drv.execute_script("window.__suOld = window.__mace.setup.state().code.form")
        drv.execute_script(f"document.querySelector('#inspector [data-cs-calc=\"{calc}\"]').click()")
        H.wait(drv, "const s = window.__mace.setup.state(); return s.code.form !== window.__suOld", 120)
        H.wait(drv, FORM, 180)
    settle(drv)


def _advanced(drv):
    for _ in range(40):
        if not drv.execute_script("""const b = [...document.querySelectorAll('#inspector button[data-su-tier="advanced"]')]
            .find((x) => x.getAttribute('aria-checked') !== 'true' && x.offsetParent !== null); if (b) { b.click(); return true; }
            return false"""):
            break
    settle(drv)


@pytest.mark.parametrize("width,height", [(1280, 800), (1920, 1080)])
def test_open_lists_hold_their_longest_entry(app, width, height):
    drv = app[0]
    U.reset(drv, width, height)
    _code(drv, "structures/diamond_opt.cif", "qe", "OPT")
    for sel in ("#inspector .sf-field[data-key='method.dispersion'] select", "#su-code-dimensionality"):
        m = drv.execute_script(CLIP, sel)
        assert m is not None, sel
        assert m["right"] <= m["pane_right"] + 1 and drv.execute_script(BESIDE, sel), (sel, m)
    _code(drv, "structures/hBN.cif", "lammps", "MD")
    m = drv.execute_script(CLIP, "#su-code-ensemble")
    assert m and m["texts"] and m["right"] <= m["pane_right"] + 1 and drv.execute_script(BESIDE, "#su-code-ensemble"), m


def test_per_element_row_and_grayed_spacing(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    _code(drv, "structures/diamond_opt.cif", "qe", "OPT")
    _advanced(drv)
    got = drv.execute_script("""const box = (s) => { const e = document.querySelector(s); return e ? e.getBoundingClientRect() : null; };
        const emap = box("#inspector .sf-field[data-key='qe.starting_magnetization'] input");
        const ctl = box("#inspector .sf-field[data-key='spin.initial_moment'] .sf-ctl");
        const gaps = (s) => { const ps = [...document.querySelectorAll(s)].filter((p) => p.offsetParent !== null);
          return ps.slice(1).map((p, i) => p.getBoundingClientRect().top - ps[i].getBoundingClientRect().bottom); };
        return {emap: emap && emap.left, ctl: ctl && ctl.left,
                qe: gaps("#inspector .sf-field[data-key='method.dispersion'] > .sf-meta, #inspector .sf-field[data-key='method.dispersion'] > .sf-grayed")}""")
    assert got["emap"] is not None and abs(got["emap"] - got["ctl"]) <= 2, got
    _code(drv, "structures/hBN.cif", "lammps", "MD")
    lmp = drv.execute_script("""const ps = [...document.querySelectorAll('#inspector .su-code-ens > .su-code-meta')];
        return ps.slice(1).map((p, i) => p.getBoundingClientRect().top - ps[i].getBoundingClientRect().bottom)""")
    assert lmp and got["qe"], (lmp, got)
    assert max(lmp) <= max(got["qe"]) + 1, (lmp, got)


def test_properties_header_keeps_its_height_clear(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    U.open_doc(drv, "outputs/Si_sp.out", wait_atoms=False)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, "return !!document.querySelector('.bottom-pane.properties .prp-table thead')", 120)
    m = drv.execute_script("""const b = document.querySelector('.bottom-pane.properties .prp-body');
        const th = b.querySelector('thead').getBoundingClientRect().height;
        return {pad: parseFloat(getComputedStyle(b).scrollPaddingTop) || 0, th: th}""")
    assert m["pad"] >= m["th"] - 1, m
    # all runs of the material: each group under its code
    drv.execute_script("const b = document.querySelector('.bottom-pane.properties .anr-scope[data-scope=material]'); if (b) b.click()")
    heads = H.wait(drv, """const hs = [...document.querySelectorAll('.bottom-pane.properties .prp-gh th')].map((x) => x.textContent);
        return hs.length && hs.every((h) => h.startsWith('CRYSTAL23 · ')) ? hs : null""", 60)
    assert heads, heads


def _menu(drv):
    """Build › Builder opened from the menubar's keyboard; its submenus' names and whether each has an icon."""
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.fetch.cod')", 90)
    drv.execute_script("""const b = [...document.querySelectorAll('.menu-top')].find((x) => x.textContent.trim() === 'Build');
        b.focus(); b.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', bubbles: true, cancelable: true}))""")
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Build\"]')", 10)
    drv.execute_script("[...document.querySelectorAll('.menu[aria-label=\"Build\"] .menu-item')].find((b) => b.textContent.trim() === 'Builder').click()")
    return H.wait(drv, """const ms = [...document.querySelectorAll('.menu[aria-label=Builder] .menu-item[data-sub]')];
        return ms.length ? ms.map((x) => ({text: x.textContent.trim(), icon: !!x.querySelector('svg:not(.sub) use')})) : null""", 30)


def test_the_build_menu_fetch_entries(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    subs = _menu(drv)
    names = [s["text"] for s in subs]
    assert names.index("Fetch") == names.index("Molecule") + 1, names
    assert all(s["icon"] for s in subs if s["text"] in ("Molecule", "Fetch")), subs
    drv.execute_script("""[...document.querySelectorAll('.menu[aria-label=Builder] .menu-item')].find((x) => x.textContent.trim() === 'Fetch').click()""")
    row = H.wait(drv, """const r = document.querySelector('.menu[aria-label=Fetch] .menu-item[data-cmd-id="build.fetch.mp_all"] .lbl'); return r ? r : null""", 30)
    cut = drv.execute_script("return arguments[0].scrollWidth > arguments[0].clientWidth + 1 || arguments[0].getBoundingClientRect().right > arguments[0].closest('.menu').getBoundingClientRect().right", row)
    assert not cut
    for _ in range(3):
        drv.execute_script("const a = document.activeElement || document.body; a.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")


def _dialog(drv, kid):
    drv.execute_script(f"window.__mace.run('build.{kid}')")
    H.wait(drv, "const d = document.getElementById(arguments[0]); return d && d.open && !!d.querySelector('.sf-form .sf-field')", 60, f"builder-{kid}")


def _close(drv):
    drv.execute_script("for (const d of document.querySelectorAll('dialog.builder-dialog[open]')) { const c = d.querySelector('[data-close], [data-act=cancel]'); if (c) c.click(); else d.close(); }")


def test_fetch_dialogs(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    _dialog(drv, "fetch.cod")
    text = H.wait(drv, "const d = document.getElementById('builder-fetch.cod'); return d && /Enter COD ID/.test(d.innerText) ? d.innerText : null", 30)
    assert "Enter cod id" not in text
    _close(drv)
    _dialog(drv, "fetch.search")
    # two databases: the Builder draws a 2-4 entry list as a segmented control (UX-BLD1 §1.1)
    opts = drv.execute_script("""return [...document.getElementById('builder-fetch.search')
        .querySelectorAll('.sf-field[data-key="search.provider"] option, .sf-field[data-key="search.provider"] [data-seg-i]')]
        .map((o) => o.textContent)""")
    assert [o for o in opts if "RCSB" in o] == [] and any("COD" in o for o in opts) and any("OQMD" in o for o in opts), opts
    _close(drv)


def test_the_nanowire_name_reads_its_direction(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    U.open_doc(drv, "structures/Si.cif")
    _dialog(drv, "nano.wire")
    # [110]: the prefill's suffix follows the direction typed (a nanowire's key is wire.direction)
    drv.execute_script("""const d = document.getElementById('builder-nano.wire');
        ['0', '1', '2'].forEach((n, i) => { const e = d.querySelector('#sf-wire_direction' + (i ? '-' + i : ''));
          e.value = ['1', '1', '0'][i]; e.dispatchEvent(new Event('input', {bubbles: true})); e.dispatchEvent(new Event('change', {bubbles: true})); });""")
    name = H.wait(drv, """const d = document.getElementById('builder-nano.wire'), i = [...d.querySelectorAll('input')]
        .find((x) => /_wire_/.test(x.value || x.placeholder || '')); return i && /_wire_110$/.test(i.value || i.placeholder) ? (i.value || i.placeholder) : null""", 30)
    assert name.endswith("_wire_110"), name
    _close(drv)


# --- the workflow builder's step form (a list with a grayed entry: its "Grayed:" line, as Setup's) --------------

@pytest.fixture(scope="module")
def wf(tmp_path_factory):
    cif = H.REPO_ROOT / "test" / "CIFs" / "1_dia_opt_rev1.cif"
    if not cif.exists():
        pytest.skip("test/ data corpus not present")
    import submit_util as SU
    from fake_slurm import FakeSlurm
    tmp = tmp_path_factory.mktemp("uxpolwf")
    root = tmp / "proj"
    (root / "cifs").mkdir(parents=True)
    shutil.copy(cif, root / "cifs" / "A.cif")
    env = SU.fake_env(FakeSlurm(tmp / "fs"), tmp)
    env.pop("XDG_CACHE_HOME", None)
    env.update(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG="none")
    proc, base, _ = H.start_server(root, tmp / "xdg", **env)
    drv = None
    try:
        drv = H.firefox(1440, 900)
        H.load(drv, base)
        yield drv
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def test_a_step_form_list_says_what_is_grayed(wf):
    from test_workflow_builder_e2e import _click
    drv = wf
    drv.execute_script("window.__mace.run('explorer.workflow', {dir: 'cifs'})")
    H.wait(drv, "const s = window.__maceWfBuilder && window.__maceWfBuilder.state(); return s && s.inputs && s.inputs.files.length === 1", 60)
    _click(drv, "[data-act='next']")
    _click(drv, "[data-template='full_electronic']")
    H.wait(drv, "return document.querySelectorAll('.wfb-chain .wfb-node').length === 4")
    _click(drv, "[data-act='next']")
    _click(drv, "[data-form='OPT_1']")
    H.wait(drv, f"return document.querySelector({D.wfb_control('OPT_1', 'functional')!r})", 120)
    rows = drv.execute_script("""return [...document.querySelectorAll(".wfb-form[data-step='OPT_1'] .sf-field")].map((r) => ({row: r.dataset.key,
        off: [...r.querySelectorAll('option[disabled]')].map((o) => o.textContent),
        hint: [...r.querySelectorAll('.sf-grayed')].map((g) => g.textContent).join(' ')}))""")
    # the step's own setup rows (the SOC group's restart guesses are its own control, "restart; not here")
    off = [r for r in rows if r["off"] and not str(r["row"]).startswith("soc-")]
    # HSE06 (the default functional) with POB-TZVP-REV2: CRYSTAL refuses some D3 forms and gCP (the Setup form's rules)
    assert off, rows
    for r in off:
        # one help line, as Setup's rows: the hint, then "Grayed: <entry>: <reason>"
        assert "Grayed: " in r["hint"] and all(o.endswith(" (not available)") for o in r["off"]), r
    # a later step: the k-point mesh as Setup labels it
    _click(drv, "[data-form='SP_2']")
    label = H.wait(drv, """const r = document.querySelector(".wfb-form[data-step='SP_2'] .sf-field[data-key='k_points_for_all_files'] > label"); return r ? r.textContent : null""", 120)
    assert label == "k-point mesh", label
