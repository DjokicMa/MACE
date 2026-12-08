"""DOM outline snapshots of five Calculation Setup panes (UX-4b §2; README §3 "Layout snapshots"): CRYSTAL diamond OPT,
QE diamond OPT, LAMMPS hBN MD, QE hBN SP, LAMMPS diamond OPT (LMP-SET1). Each outline is the step headings, the
sections in order with their labels, switch presence and state, the row labels in Basic and in Advanced, every list's
option texts with their optgroup labels, and the default lines; it is compared with ``tests/data/ux/dom_<pane>.json``
(written with ``MACE_UX_DOM_WRITE=1``, on the branch with UX-2, UX-3 and UX-CRY merged, CRT-UXb 7). No element of a
pane reads ``computed when not set``, ``(none)``, ``Expert`` or ``expert settings`` (the notes after UX-1)."""
import json
import os
import shutil

import pytest

import guiharness as H
import p4util as U
from test_setup_renderer import READY, pick, settle

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

SUITE = H.REPO_ROOT / "examples" / "suite"
DIAMOND = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
HBN = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
DATA = H.REPO_ROOT / "tests" / "data" / "ux"
WRITE = os.environ.get("MACE_UX_DOM_WRITE") == "1"
BANNED = ("computed when not set", "(none)", "Expert", "expert settings")

OUTLINE = """const p = document.querySelector('#inspector .setup'); if (!p) return null;
  const txt = (e) => (e ? e.textContent.replace(/\\s+/g, ' ').trim() : null);
  const opts = (s) => [...s.querySelectorAll('option')].map((o) => [o.parentElement.tagName === 'OPTGROUP' ? o.parentElement.label : null,
    txt(o), o.disabled]);
  const row = (r) => { const s = r.querySelector('select'), i = r.querySelector('input');
    return {label: txt(r.querySelector('label')), tier: r.dataset.sfTier || (r.dataset.suAdv ? 'advanced' : 'basic'),
      options: s ? opts(s) : null, switch: i && i.type === 'checkbox' ? i.checked : null,
      line: txt(r.querySelector(':scope > .sf-meta, :scope > .su-meta .su-h'))}; };
  const sections = [...p.querySelectorAll('.su-sec, .sf-sec, .su-s1-rows')].map((s) => ({
    id: s.dataset.sec || '', label: txt(s.querySelector(':scope > .su-sec-top .su-sec-h > span, :scope > .sf-sec-h > h4')),
    switch: s.dataset.suTier || null,
    rows: [...s.querySelectorAll(':scope .su-row[data-field], :scope > .sf-field, :scope > .sf-axis, :scope > .sf-merged, :scope > .sf-custom > .sf-field')].map(row)}));
  const top = [...p.querySelectorAll('.su-code-row')].map((r) => ({label: txt(r.querySelector('label')), options: opts(r.querySelector('select'))}));
  const grid = [...p.querySelectorAll('.su-calc-cap, .su-calc button')].map((b) => b.tagName === 'BUTTON'
    ? [b.dataset.n || null, txt(b), b.getAttribute('aria-disabled') === 'true'] : txt(b));
  return {steps: [...p.querySelectorAll('.su-step > h3')].map(txt), top, grid, sections, text: p.textContent};"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ux_layout")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    for src in (DIAMOND, HBN):
        shutil.copyfile(src, a[2] / src.name)
    try:
        for src in (DIAMOND, HBN):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, src.name)
        yield a
    finally:
        U.stop_app(a)
        for d, _, names in os.walk(pseudo):
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _open(drv, path, code, calc):
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    U.open_doc(drv, path)
    drv.execute_script("if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, READY, 120)
    settle(drv)
    if code != "crystal":
        pick(drv, "#su-code-name", code)
        H.wait(drv, "const c = window.__mace.setup.state().code; return !!c && !!c.form && !!c.cmd", 120)
        if drv.execute_script("return window.__mace.setup.state().code.calc_type") != calc:
            drv.execute_script(f"document.querySelector('#inspector [data-cs-calc=\"{calc}\"]').click()")
            H.wait(drv, "const c = window.__mace.setup.state().code; return c.calc_type === arguments[0] && !!c.form"
                        " && c.form.selection['axis:calc_type'] === arguments[0] && !!c.cmd && c.cmd.form === c.form", 120, calc)
    else:
        drv.execute_script(f"const b = document.querySelector('#inspector [data-calc=\"{calc}\"]'); if (b && b.getAttribute('aria-checked') !== 'true') b.click()")
        H.wait(drv, READY, 120)
    settle(drv)
    return drv.execute_script(OUTLINE)


@pytest.mark.parametrize("pane, path, code, calc", [("crystal_diamond_opt", "diamond_opt.cif", "crystal", "OPT"),
                                                     ("qe_diamond_opt", "diamond_opt.cif", "qe", "OPT"),
                                                     ("lammps_hbn_md", "hBN.cif", "lammps", "MD"),
                                                     ("qe_hbn_sp", "hBN.cif", "qe", "SP"),
                                                     ("lammps_diamond_opt", "diamond_opt.cif", "lammps", "OPT")])
def test_the_pane_s_outline(app, pane, path, code, calc):
    drv = app[0]
    U.reset(drv)
    got = _open(drv, path, code, calc)
    text = got.pop("text")
    for word in BANNED:
        assert word not in text, (pane, word)
    target = DATA / f"dom_{pane}.json"
    if WRITE:
        target.write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    want = json.loads(target.read_text(encoding="utf-8"))
    assert got == want, pane
    U.no_errors(drv)
