"""F13-c (the final review's area A, FR-A.md) in a browser: Firefox, Chromium with MACE_GUI_BROWSER=chromium.

Setup's default lines read at AA in Catppuccin Latte (FR-A-1, the Batch and builder forms: FR-A-18, 27, 31); a FREQ
after SP's Loose SCF tolerances loads (FR-A-2/23); the footer's state is not cut (FR-A-3); Quantum ESPRESSO's order
changed from Antiferromagnetic with "Cells up to 2x" to Ferromagnetic posts no cell (FR-A-4); refusals are a list in
an alert (FR-A-5); the refusal box has an opaque surface (FR-A-6); Edit as Custom and the footer's grayed buttons say
why (FR-A-7, 8, 9, 15); Quantum ESPRESSO's Custom draws Starting moments in Basic (FR-A-13); the orderings list spans
its row (FR-A-14); Run on This Node's grayed controls say why (FR-A-8); Batch Setup's headings follow its h2, its rule's radios are one named group, its Preview's notes
are whole (FR-A-19, 20, 21); the builder's opened folds follow the theme, its review says why the later steps were
not previewed and does not offer to submit no job, its glossary and lists are well formed, its grayed controls say
why (FR-A-24 to 28); Continue With's Copy says why it is grayed (FR-A-28)."""
import json
import os
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

NIO_CIF = (Path(__file__).resolve().parent / "test_mag_e_form_api.py").read_text().split('NIO_CIF = """')[1].split('"""')[0]
INS = "#inspector"
BH = "#batch-host"
READY = """const m = window.__mace.setup; const s = m && m.state(); if (!s) return false; const c = s.code;
  if (c && c.name && c.name !== 'crystal') return !!(c.form && document.querySelector('#inspector .sf-layout'));
  return !!(s.result && !s.busy && !s.pendingRun)"""
ROW = '#inspector .sf-field[data-key="{}"]'
# the audit's contrast sweep (FR-A.md's method): an enabled text's color, its own and its ancestors' opacity, on the
# first opaque background; WCAG AA
CONTRAST = """const root = document.querySelector(arguments[0]); if (!root) return null; const out = [];
  const c = document.createElement('canvas'); c.width = c.height = 1; const g = c.getContext('2d', {willReadFrequently: true});
  const rgba = (css) => { g.clearRect(0, 0, 1, 1); g.fillStyle = '#000'; g.fillStyle = css; g.fillRect(0, 0, 1, 1); return [...g.getImageData(0, 0, 1, 1).data]; };
  const lum = (p) => { const f = (x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(p[0]) + 0.7152 * f(p[1]) + 0.0722 * f(p[2]); };
  for (const e of [root, ...root.querySelectorAll('*')]) {
    if (e.offsetParent === null || e.closest('[disabled], [aria-disabled=true], .refused, option, .sf-off')) continue;
    if (![...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim().length > 1)) continue;
    const r = e.getBoundingClientRect(); if (!r.width || !r.height) continue;
    const cs = getComputedStyle(e); if (cs.visibility === 'hidden') continue;
    let b = e, bg = null, op = 1;
    while (b) { const s = getComputedStyle(b); op *= Number(s.opacity); const px = rgba(s.backgroundColor); if (px[3] === 255) { bg = px; break; } b = b.parentElement; }
    bg = bg || rgba(getComputedStyle(document.body).backgroundColor);
    let fg = rgba(cs.color); const al = (fg[3] / 255) * op; fg = fg.map((v, i) => i < 3 ? v * al + bg[i] * (1 - al) : 255);
    const a = lum(fg), z = lum(bg), ratio = (Math.max(a, z) + 0.05) / (Math.min(a, z) + 0.05);
    const need = (parseFloat(cs.fontSize) >= 24 || (parseFloat(cs.fontSize) >= 18.66 && Number(cs.fontWeight) >= 700)) ? 3 : 4.5;
    if (ratio < need) out.push([e.tagName + '.' + String(e.className).slice(0, 30), e.textContent.trim().slice(0, 40), Math.round(ratio * 100) / 100]);
  }
  return out"""
# a grayed control's reason: its title and the text its aria-describedby names
REASON = """const c = arguments[0]; const ids = (c.getAttribute('aria-describedby') || '').split(/\\s+/).filter(Boolean);
  return {off: c.disabled || c.getAttribute('aria-disabled') === 'true', title: c.title || '',
          said: ids.map((i) => document.getElementById(i)).filter(Boolean).map((x) => x.textContent.trim()).join(' ')}"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("f13c")
    root = H.examples_copy(tmp)
    (root / "area").mkdir()
    (root / "area" / "NiO.cif").write_text(NIO_CIF)
    (root / "mag").mkdir()
    for n in ("NiO", "NiO_b"):
        (root / "mag" / f"{n}.cif").write_text(NIO_CIF)
    # no bash on the server's PATH (FR-A-25's review): the projection of the later steps stops
    bin_ = tmp / "bin"
    bin_.mkdir()
    os.symlink("/bin/sh", bin_ / "sh")
    site = tmp / "site.toml"
    site.write_text("")
    a = U.start_app(tmp, root=root, width=1280, height=800, MACE_SITE_CONFIG=str(site), PATH=str(bin_),
                    MACE_LOCAL_QUEUE_DIR="/dev/null/mace-local-queue", MACE_SLURM_CONF_PATHS="")
    try:
        H.wait(a[0], "return !!window.MACE.fileByPath('area/NiO.cif')", 60)
        yield a
    finally:
        U.stop_app(a)


def js(drv, code, *a):
    return drv.execute_script(code, *a)


def theme(drv, t):
    js(drv, "window.__mace.settings.set('theme', arguments[0])", t)
    H.wait(drv, "return (document.documentElement.dataset.theme || 'light') === arguments[0] || arguments[0] === 'light'", 10, t)


def setup(drv, path, code=None, calc=None):
    js(drv, "try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}")
    U.open_doc(drv, path, wait_atoms=False)
    js(drv, "if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 60)
    if code:
        H.wait(drv, "const s = document.querySelector('#inspector #su-code-name'); return !!s && [...s.options].some((o) => o.value === arguments[0])", 120, code)
        js(drv, """const s = document.querySelector('#inspector #su-code-name'); if (s.value !== arguments[0]) {
            s.value = arguments[0]; s.dispatchEvent(new Event('change', {bubbles: true})); }""", code)
    if calc:
        js(drv, """const b = document.querySelector(`#inspector .su-calc [data-calc="${arguments[0]}"], #inspector [data-cs-calc="${arguments[0]}"]`);
            if (b) b.click()""", calc)
    H.wait(drv, READY, 300)


def choose(drv, key, start):
    H.wait(drv, "const r = document.querySelector(arguments[0]); return !!r && !!r.querySelector('select')", 120, ROW.format(key))
    got = js(drv, """const r = document.querySelector(arguments[0]); const s = r && r.querySelector('select');
        if (!s) return null; const o = [...s.options].find((x) => x.textContent.replace(/^\\d+ - /, '').startsWith(arguments[1]));
        if (!o) return null; s.value = o.value; s.dispatchEvent(new Event('change', {bubbles: true})); return o.textContent""",
             ROW.format(key), start)
    assert got, (key, start)


# ------------------------------------------------------------ Setup
def test_default_lines_read_at_aa_in_catppuccin_latte(app):
    """FR-A-1 (and B3's .su-code-meta): the code panes' default, Grayed and meta lines, then Batch Setup's form
    (FR-A-18, 31)."""
    drv = app[0]
    U.reset(drv)
    try:
        theme(drv, "catppuccin-latte")
        for code in ("qe", "lammps"):
            setup(drv, "structures/MgO.cif", code=code)
            assert js(drv, "return document.querySelectorAll('#inspector .sf-meta, #inspector .su-code-meta').length") >= 2
            assert js(drv, CONTRAST, INS) == [], code
        js(drv, "window.__mace.run('explorer.batch', {dir: 'structures'})")
        H.wait(drv, f"return document.querySelectorAll('{BH} [data-part=rows] tbody tr').length >= 1", 120)
        js(drv, f"document.querySelector('{BH} [data-go=\"settings\"]').click()")
        H.wait(drv, f"return !!document.querySelector('{BH} [data-part=cry-form] .sf-field .sf-meta')", 300)
        assert js(drv, CONTRAST, BH) == []
        # FR-A-19: the form's sections are h3 under Batch Setup's h2
        assert js(drv, f"return [...document.querySelectorAll('{BH} .sf-sec-h > :is(h3, h4)')].map((h) => h.tagName)") \
            and set(js(drv, f"return [...document.querySelectorAll('{BH} .sf-sec-h > :is(h3, h4)')].map((h) => h.tagName)")) == {"H3"}
    finally:
        theme(drv, "light")
        js(drv, "window.__mace.closeAll && window.__mace.closeAll()")


def test_freq_after_a_loose_sp_loads_and_says_what_it_reset(app):
    """FR-A-2/23: SCF tolerances Loose on SP, then FREQ (whose menu has no Loose): the form loads, the answer is
    reset with a toast, and the footer is not the driver's stop."""
    drv = app[0]
    U.reset(drv)
    setup(drv, "structures/MgO.cif", calc="SP")
    choose(drv, "tolerance", "Loose")
    H.wait(drv, "const s = window.__mace.setup.state(); return s.answers.tolerance === 'Loose' && !s.busy && !s.pendingRun && !!s.result", 300)
    js(drv, "document.querySelector('#inspector .su-calc [data-calc=\"FREQ\"]').click()")
    H.wait(drv, READY, 300)
    st = js(drv, "const s = window.__mace.setup.state(); return {answers: s.answers, error: s.error, calc: s.calc}")
    assert st["calc"] == "FREQ" and st["error"] in (None, "") and "tolerance" not in st["answers"], st
    toasts = " ".join(t[1] for t in js(drv, "return [...document.querySelectorAll('#toasts > *')].map((x) => [x.className, x.textContent])"))
    assert "Reset for FREQ: SCF tolerances (Loose is not offered here)." in toasts, toasts
    assert "did not ask what Setup expected" not in js(drv, "return document.querySelector('#su-state').textContent")


def test_the_footer_state_is_not_cut(app):
    """FR-A-3: the state line wraps (two lines at most), its first line never cut at 1280x800."""
    drv = app[0]
    U.reset(drv)
    setup(drv, "structures/MgO.cif", calc="SP")
    H.wait(drv, "return /Deck matches these settings/.test(document.querySelector('#su-state').textContent)", 300)
    got = js(drv, """const s = [...document.querySelectorAll('#su-state > span')].find((x) => x.offsetParent);
        const lh = parseFloat(getComputedStyle(s).lineHeight);
        return {w: s.clientWidth, sw: s.scrollWidth, h: s.scrollHeight, ch: s.clientHeight, lh}""")
    assert got["sw"] <= got["w"] + 1 and got["h"] <= got["ch"] + 1 and got["ch"] <= 2 * got["lh"] + 2, got


def test_quantum_espresso_drops_a_cell_its_new_order_has_none_of(app):
    """FR-A-4: Antiferromagnetic with "Cells up to 2x", then Ferromagnetic: no refusal, the cell not posted."""
    drv = app[0]
    U.reset(drv)
    setup(drv, "area/NiO.cif", code="qe")
    choose(drv, "magnetic.order", "Antiferromagnetic")
    H.wait(drv, f"return !!document.querySelector('{ROW.format('magnetic.cell')}:not([hidden])')", 120)
    choose(drv, "magnetic.cell", "Cells up to 2")
    H.wait(drv, "return window.__mace.setup.state().code.values['magnetic.cell'] === '2x'", 120)
    choose(drv, "magnetic.order", "Ferromagnetic")
    H.wait(drv, """const c = window.__mace.setup.state().code; return c.values['magnetic.order'] === 'ferromagnetic'
        && !!document.querySelector('#inspector .sf-layout') && !document.querySelector('#inspector .su-form .su-note')""", 300)
    got = js(drv, "return {v: window.__mace.setup.state().code.values, ref: [...document.querySelectorAll('#inspector .sf-refusals li')].map((l) => l.textContent)}")
    assert "magnetic.cell" not in got["v"] and got["ref"] == [], got


def test_refusals_are_a_list_inside_an_alert(app):
    """FR-A-5: the form's refusal list keeps its list role; the alert is the box around it."""
    drv = app[0]
    got = js(drv, """const host = document.createElement('div'); document.body.appendChild(host);
        return import(new URL(window.MACE.assetUrl('js/setup/schema_form.js'), document.baseURI).href).then((m) => {
          m.render(host, {schema: 'mace.optionform/1', fields: [], sections: [], refusals: [{reason: 'one'}, {reason: 'two'}],
                          substitutions: [{reason: 'three'}]}, {}, () => {});
          const ul = host.querySelector('.sf-refusals'), sub = host.querySelector('.sf-subs');
          const out = {ul: ul.getAttribute('role'), box: ul.parentElement.getAttribute('role'), items: ul.querySelectorAll(':scope > li').length,
                       sub: sub.getAttribute('role'), subBox: sub.parentElement.getAttribute('role')};
          host.remove(); return out; })""")
    assert got == {"ul": None, "box": "alert", "items": 2, "sub": None, "subBox": "note"}, got


def test_the_refusal_box_is_an_opaque_token_surface(app):
    """FR-A-6/16: BAND on an output without its .f9 shows the refusal on --surface-2 (axe can read it)."""
    drv = app[0]
    U.reset(drv)
    setup(drv, "outputs/Si_sp.out", calc="BAND")
    H.wait(drv, "return !!document.querySelector('#inspector .su-refused')", 300)
    got = js(drv, """const b = document.querySelector('#inspector .su-refused'), p = document.createElement('div');
        p.style.background = 'var(--surface-2)'; document.body.appendChild(p);
        const out = [getComputedStyle(b).backgroundColor, getComputedStyle(p).backgroundColor]; p.remove(); return out""")
    assert got[0] == got[1], got


def _edit_as_custom(drv):
    """Edit as Custom's state: grayed with its reason as its title and description and drawn in the muted token, or
    enabled with no reason."""
    ec = H.wait(drv, "return document.querySelector('#inspector [data-mag-custom]')", 60)
    r = js(drv, REASON, ec)
    if not r["off"]:
        assert r["title"] == "" and r["said"] == "", r
        return False
    assert r == {"off": True, "title": "Tick an ordering to edit it as Custom.", "said": "Tick an ordering to edit it as Custom."}, r
    colors = js(drv, "const e = arguments[0]; const n = document.createElement('span'); n.style.color = 'var(--text-3)'; e.after(n);"
                     "const out = [getComputedStyle(e).color, getComputedStyle(n).color]; n.remove(); return out", ec)
    assert colors[0] == colors[1], colors
    return True


def test_edit_as_custom_and_write_input_say_why_they_are_grayed(app):
    """FR-A-7/15 and FR-A-9: Edit as Custom says why when it is grayed (Quantum ESPRESSO's Ferromagnetic before its
    answer: no pattern) and is drawn grayed; with nothing ticked Write Input and the footer's grayed buttons say why
    as their title and their description."""
    drv = app[0]
    U.reset(drv)
    setup(drv, "area/NiO.cif", calc="SP")
    choose(drv, "magnetic.order", "Antiferromagnetic")
    H.wait(drv, "const l = document.querySelector('#inspector .sf-mag-list'); return l && !l.classList.contains('sf-mag-busy') && l.querySelectorAll('[role=option]').length >= 1", 300)
    seen = [_edit_as_custom(drv)]
    for b in js(drv, "return [...document.querySelectorAll('#inspector .su-foot button:disabled')]"):
        r = js(drv, REASON, b)
        assert r["title"] and r["said"] == r["title"], r
    # while the deck preview runs, Write Input is grayed and says why
    js(drv, "document.querySelector('#inspector .su-calc [data-calc=\"OPT\"]').click()")
    wi = H.wait(drv, "const b = document.querySelector('#inspector [data-act=\"writeNow\"]'); return b && b.disabled ? b : null", 60)
    r = js(drv, REASON, wi)
    assert r["off"] and r["title"] and r["said"] == r["title"], r
    H.wait(drv, READY, 300)
    setup(drv, "area/NiO.cif", code="qe")
    choose(drv, "magnetic.order", "Ferromagnetic")
    seen.append(_edit_as_custom(drv))
    assert any(seen), seen


def test_quantum_espresso_custom_draws_starting_moments_in_basic(app):
    """FR-A-13: Custom's rows in Quantum ESPRESSO's pane (a layout form) without opening Advanced."""
    drv = app[0]
    U.reset(drv)
    setup(drv, "area/NiO.cif", code="qe")
    choose(drv, "magnetic.order", "Custom")
    H.wait(drv, f"""const r = document.querySelector('{ROW.format('magnetic.moments')}');
        return !!r && r.offsetParent !== null && window.__mace.setup.state().code.values['magnetic.order'] === 'custom'""", 300)
    # QE's grayed calculation types say why to a screen reader too (FR-A-9)
    for b in js(drv, "return [...document.querySelectorAll('#inspector [data-cs-calc][aria-disabled=true]')]"):
        r = js(drv, REASON, b)
        assert r["said"], r


def test_the_orderings_list_spans_its_row(app):
    """FR-A-14: at 1280x800 the 2x list's entries take about two lines and the list the row's width."""
    drv = app[0]
    U.reset(drv)
    setup(drv, "area/NiO.cif", calc="SP")
    choose(drv, "magnetic.order", "Antiferromagnetic")
    H.wait(drv, f"return !!document.querySelector('{ROW.format('magnetic.cell')}:not([hidden])')", 120)
    choose(drv, "magnetic.cell", "Cells up to 2")
    H.wait(drv, "const l = document.querySelector('#inspector .sf-mag-list'); return l && !l.classList.contains('sf-mag-busy') && l.querySelectorAll('[role=option]').length >= 2", 300)
    got = js(drv, """const l = document.querySelector('#inspector .sf-mag-list'), row = l.closest('.sf-field');
        const o = l.querySelector('[role=option]'), lh = parseFloat(getComputedStyle(o).lineHeight) || 1.2 * parseFloat(getComputedStyle(o).fontSize);
        return {opt: o.getBoundingClientRect().height, lh, list: l.getBoundingClientRect().width, row: row.getBoundingClientRect().width}""")
    # an entry's three parts (its pattern, its numbers, its group's line) in about four lines, not seven
    assert got["opt"] <= 4.3 * got["lh"] and got["list"] >= 0.9 * got["row"], got


# ------------------------------------------------------------ Batch Setup
def test_the_batch_rule_is_one_named_group_and_its_preview_notes_are_whole(app):
    """FR-A-20: the two radios name one group; FR-A-21: the Status notes are not cut, and at 1920x1080 the table
    takes the pane's width."""
    drv = app[0]
    U.reset(drv)
    js(drv, "window.__mace.run('explorer.batch', {dir: 'mag'})")
    H.wait(drv, f"return document.querySelectorAll('{BH} [data-part=rows] tbody tr').length === 2", 120)
    js(drv, f"document.querySelector('{BH} [data-go=\"settings\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{BH} [data-part=cry-form] .sf-field')", 300)
    js(drv, f"""const r = document.querySelector('{BH} .sf-field[data-key="magnetic.order"]'), s = r.querySelector('select');
        const o = [...s.options].find((x) => /Antiferromagnetic$/.test(x.textContent)); s.value = o.value; s.dispatchEvent(new Event('change', {{bubbles: true}}))""")
    H.wait(drv, f"return !!document.querySelector('{BH} .sf-mag-batch')", 120)
    names = js(drv, f"return [...document.querySelectorAll('{BH} input[name=sf-mag-rule]')].map((r) => (r.getAttribute('aria-labelledby') || '').split(' ')[0])")
    group = js(drv, f"return document.querySelector('{BH} .sf-mag-batch').getAttribute('aria-labelledby')")
    assert len(names) == 2 and set(names) == {group} and js(drv, "return document.getElementById(arguments[0]).textContent", group), (names, group)
    js(drv, f"document.querySelector('{BH} [data-go=\"preview\"]').click()")
    H.wait(drv, f"return document.querySelectorAll('{BH} [data-part=plan] tbody tr').length === 2 && !window.__mace.doc().batch.planning", 1800)
    cut = f"return [...document.querySelectorAll('{BH} [data-part=changes]')].filter((d) => d.scrollWidth > d.clientWidth + 1 || d.scrollHeight > d.clientHeight + 1).map((d) => d.textContent)"
    assert js(drv, f"return document.querySelectorAll('{BH} [data-part=changes]').length") >= 1
    assert js(drv, cut) == []
    H.set_viewport(drv, 1920, 1080)
    try:
        H.wait(drv, "return innerWidth >= 1900", 10)
        got = js(drv, f"""const t = document.querySelector('{BH} [data-part=plan]'), h = document.querySelector('{BH}');
            const cs = getComputedStyle(h); return [t.getBoundingClientRect().width, h.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight)]""")
        assert got[0] >= 0.97 * got[1], got
        assert js(drv, cut) == []
    finally:
        H.set_viewport(drv, 1280, 800)
        js(drv, "window.__mace.closeAll && window.__mace.closeAll()")


# ------------------------------------------------------------ New Workflow… and Continue With…
def _builder(drv):
    js(drv, "const d = document.getElementById('wfb-dialog'); if (d) d.close();")
    js(drv, "window.__mace.run('explorer.workflow', {dir: 'structures'})")
    H.wait(drv, "return window.__maceWfBuilder && window.__maceWfBuilder.state().inputs", 180)


def test_the_builder_says_why_and_keeps_its_lists_well_formed(app):
    """FR-A-26, 27, 28: the glossary's terms are children of their list, the file and step lists carry no role axe
    refuses, Back on the first section and "array tasks running at once" say why they are grayed."""
    drv = app[0]
    U.reset(drv)
    _builder(drv)
    back = js(drv, "return document.querySelector('#wfb-dialog [data-act=\"back\"]')")
    assert js(drv, REASON, back) == {"off": True, "title": "This is the first section.", "said": "This is the first section."}
    assert js(drv, "return document.querySelector('#wfb-dialog .wfb-files').hasAttribute('role')") is False
    js(drv, "window.__maceWfBuilder.go(1)")
    H.wait(drv, "return !!document.querySelector('#wfb-dialog .wfb-glossary dt')", 60)
    assert js(drv, "return [...document.querySelectorAll('#wfb-dialog .wfb-glossary :is(dt, dd)')].every((x) => x.parentElement.tagName === 'DL')")
    js(drv, "window.__maceWfBuilder.go(3)")
    box = H.wait(drv, "return document.querySelector('#wfb-dialog [data-ex=\"max_running\"]')", 60)
    r = js(drv, REASON, box)
    assert r["off"] and r["title"] == r["said"] and "job array" in r["said"], r


def test_the_review_says_why_the_later_steps_were_not_previewed(app):
    """FR-A-25 (no bash on the server's PATH): one sentence, no traceback, no "[WARN]"; Submit grayed with its reason
    when the preview sent no job."""
    drv = app[0]
    U.reset(drv)
    _builder(drv)
    js(drv, "window.__maceWfBuilder.go(4)")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.previewing && (s.preview || s.previewError)", 900)
    text = js(drv, "return document.querySelector('#wfb-dialog .wfb-sec').innerText")
    assert "The later steps could not be previewed: bash was not found on this machine." in text, text[:3000]
    for bad in ("Traceback", "[WARN]", "FileNotFoundError", "_execute_child"):
        assert bad not in text, bad
    n = js(drv, "return window.__maceWfBuilder.state().preview.n_jobs || 0")
    sub = js(drv, "return document.querySelector('#wfb-dialog [data-act=\"submit\"]')")
    if not n:
        r = js(drv, REASON, sub)
        assert r["off"] and r["said"] == r["title"] and r["said"].startswith("Nothing to submit"), r
    js(drv, "const d = document.getElementById('wfb-dialog'); if (d) d.close();")


def test_an_open_fold_of_the_review_follows_a_dark_theme(app):
    """FR-A-24: the review's folds opened, then a dark theme picked with the dialog open: every text of the open folds
    reads at AA, at the base as at the head (the audit's hits were the text of folds shut again at the time of its
    sweep, which nobody sees: Firefox keeps a shut fold's body at its old style)."""
    drv = app[0]
    U.reset(drv)
    _builder(drv)
    js(drv, "window.__maceWfBuilder.go(4)")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.previewing && (s.preview || s.previewError)", 900)
    js(drv, "for (const d of document.querySelectorAll('#wfb-dialog details')) d.open = true")
    try:
        for t in ("dracula", "nord", "hc-dark"):
            theme(drv, t)
            H.wait(drv, "return document.documentElement.dataset.theme === arguments[0]", 10, t)
            assert js(drv, "return [...document.querySelectorAll('#wfb-dialog details')].every((d) => d.open)")
            assert js(drv, CONTRAST, "#wfb-dialog .wfb-sec") == [], t
    finally:
        theme(drv, "light")
        js(drv, "const d = document.getElementById('wfb-dialog'); if (d) d.close();")


def test_continue_with_copy_says_why_it_is_grayed(app, tmp_path):
    """FR-A-28: Continue With… on a material run in two codes: Copy grayed until a code is chosen, with its reason."""
    import test_mag_h_rows as M
    drv = app[0]
    root = app[2]
    M.build(M._copy_studies(root / "f13c_db"), tmp_path)
    U.reset(drv)
    drv.execute_async_script("const done = arguments[1]; Promise.resolve(window.__mace.open(arguments[0])).then(() => done(1), (e) => done(String(e)))",
                             "f13c_db/materials.db")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 120)
    js(drv, "window.__mace.dbView.openMaterial('NiO')")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbm-ord [data-act=ordcont]')", 60)
    js(drv, "document.querySelector('#tab-db .dbm-ord [data-act=ordcont]').click()")
    H.wait(drv, "const d = document.getElementById('dbm-ord-continue'); return d && d.open", 30)
    copy = js(drv, "return document.querySelector('#dbm-ord-continue [data-act=ordcopy]')")
    r = js(drv, REASON, copy)
    assert r == {"off": True, "title": "Choose the code whose table to go on with.",
                 "said": "Choose the code whose table to go on with."}, r
    js(drv, "const s = document.querySelector('#dbm-ord-continue [data-f=code]'); s.value = 'crystal'; s.dispatchEvent(new Event('change', {bubbles: true}))")
    r = js(drv, REASON, copy)
    assert r["off"] is False and r["title"] == "" and r["said"] == "", r
    js(drv, "document.getElementById('dbm-ord-continue').close()")
    U.no_errors(drv)


def test_run_on_this_node_says_why_its_controls_are_grayed(app):
    """FR-A-8: with no queue that can take jobs here, the queue's choice is grayed with the queue's reason as its
    tooltip and description; the run button, while grayed, says why too."""
    drv = app[0]
    U.reset(drv)
    setup(drv, "structures/MgO.cif", calc="SP")
    js(drv, "document.querySelector('#inspector [data-act=\"runNow\"]').click()")
    d = H.wait(drv, "return [...document.querySelectorAll('dialog[open]')].pop() || null", 120)
    H.wait(drv, "return !!arguments[0].querySelector('input[name=sub-where][value=slurm]')", 120, d)
    radio = js(drv, "return arguments[0].querySelector('input[name=sub-where][value=slurm]')", d)
    r = js(drv, REASON, radio)
    assert r["off"] and r["title"] and r["said"] == r["title"], r
    btn = js(drv, "return arguments[0].querySelector('[data-act=submit]')", d)
    r = js(drv, REASON, btn)
    assert not r["off"] or (r["title"] and r["said"]), r
    js(drv, "arguments[0].close()", d)
