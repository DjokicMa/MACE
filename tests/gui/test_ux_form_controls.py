"""The option-form renderer's controls (UX-4a; UX_AUDIT_QE_LAMMPS.md §3.0 R1, R3, R4, R10, R11; README rules 1, 2, 3, 10).

A fake form (no code backend: the JSON below, drawn by setup/schema_form.js into a page element) checks each control
of the UX contract: yes/no as CRYSTAL's switch with its Yes/No text; numbered and grouped lists with no "Default:"
entry, a required list on "Choose …", unavailable entries disabled with the full reason as their title, an empty
group as one disabled caption line; numbers holding the form's display text; the default line as the form sends it;
the per-section Basic / Advanced switch with "N more in Advanced" (a changed Advanced row stays in Basic, the state
survives a reload through the profile); the element table; the axis row; a merged control's Custom… entry; a
Builder-style form's segments and one-line text field. The DOM outline is pinned in tests/data/ux/dom_form_fake.json
(MACE_UX_DOM_WRITE=1 writes it instead).

Every expected text is the fake form's own (the brief's §2 list, UX-4a.md): the renderer adds only "<n> - ", "Choose
…", "Basic", "Advanced", "N more in Advanced", "Yes"/"No" and "Not set" (UX-4a §1.2, §1.5)."""
import json
import os

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

DOM_FILE = H.REPO_ROOT / "tests" / "data" / "ux" / "dom_form_fake.json"
SF = "const SF = await import(document.querySelector('script[src*=\"/js/shell.js\"]').src.replace('shell.js', 'setup/schema_form.js'));"
HOST = "#ux-fake-host"


def _choice(value, label, num, offered=True, reason="", short="", title=None):
    c = {"value": value, "label": label, "offered": offered, "reason": reason, "status": "supported" if offered else "not_yet",
         "note": "", "short": short, "later": not offered, "num": num}
    if title is not None:
        c["title"] = title
    return c


def _field(key, type_, label, section, value, line, display=None, advanced=False, required=False, choices=None,
           groups=None, units=""):
    f = {"key": key, "type": type_, "label": label, "section": section, "scope": "code", "units": units, "help": "",
         "required": required, "advanced": advanced,
         "default": {"value": value, "origin": "deviation" if value is not None else "none", "note": "",
                     "display": display if display is not None else ("" if value is None else str(value)), "line": line},
         "choices": choices, "constraints": {}, "visible_when": None, "depends_on": [], "refresh_on": [],
         "cli_flag": "--" + key.replace(".", "-").replace("_", "-"), "dynamic": False}
    if groups is not None:
        f["groups"] = groups
    return f


# the full reason of the grayed functional (a refusal text) and its short caption (labels.SHORT_REASONS' kind)
PBESOL_REASON = "PBEsol is not offered with this fake pseudopotential family: pick a PBEsol family first"
PBESOL_SHORT = "needs a PBEsol family"
OSMOTIC_REASON = "the NμPT (osmotic) ensemble is not available yet in MACE 1.1.7"
EMPTY_CAPTION = "none in Quantum ESPRESSO"          # README rule 3, O-4: QE's empty Composite (3c) group


def fake_form():
    """A layout form like a code's Setup form: Method (an axis row, a grouped list with a grayed entry and an empty
    group, a required list, a switch, an unavailable current value), k-points and SCF (a merged control with Custom…,
    two numbers, two Advanced rows), Spin (Advanced rows only: the element table and a "Not set" number)."""
    functional = _field("ux.functional", "choice", "Functional", "method", "PBE", "Default GGA 1 - PBE · MACE",
                        display="GGA 1 - PBE",
                        choices=[_choice("SVWN", "SVWN", 1), _choice("PBE", "PBE", 1),
                                 _choice("PBEsol", "PBEsol", 2, offered=False, reason=PBESOL_REASON, short=PBESOL_SHORT)],
                        groups=[{"label": "LDA/LSD Functionals", "values": ["SVWN"]},
                                {"label": "GGA Functionals", "values": ["PBE", "PBEsol"]},
                                {"label": "Composite (3c)", "values": [], "short": EMPTY_CAPTION}])
    dispersion = _field("ux.dispersion", "choice", "Dispersion correction", "method", None, "Not set: pw.x decides",
                        required=True, choices=[_choice("none", "None", 1), _choice("d3bj", "D3(BJ)", 2)])
    spin = _field("ux.spin", "bool", "Spin polarized", "method", True, "Default Yes · MACE (pw.x: No)", display="Yes")
    ensemble = _field("ux.ensemble", "choice", "Ensemble", "method", "osmotic", "Default 2 - NμPT (osmotic) · MACE",
                      choices=[_choice("nvt", "NVT (canonical)", 1),
                               _choice("osmotic", "NμPT (osmotic)", 2, offered=False, reason=OSMOTIC_REASON, short="later")])
    tier = _field("ux.tier", "choice", "SCF tier", "scf", "standard", "Default 1 - Standard · MACE",
                  choices=[_choice("loose", "Loose", 0), _choice("standard", "Standard", 1)])
    etol = _field("ux.etol", "float", "SCF energy tolerance", "scf", 1e-7, "Default 1e-7 Ry · MACE", display="1e-7", units="Ry")
    # V2 (UX-1 §1.3, README D7): fmt_num prints 3e-4 below 1e-3 and 0.001 from 1e-3 (round 52 Q4's approved "3e-4")
    ftol = _field("ux.ftol", "float", "Force tolerance", "scf", 3e-4, "Default 3e-4 Ry/bohr · MACE", display="3e-4", units="Ry/bohr")
    width = _field("ux.width", "float", "Smearing width", "scf", 0.001, "Default 0.001 Ry · MACE", display="0.001", units="Ry")
    mix = _field("ux.mix", "float", "Mixing factor", "scf", 0.7, "Default 0.7 · pw.x default", display="0.7", advanced=True)
    ndim = _field("ux.ndim", "int", "Mixing history", "scf", 8, "Default 8 · pw.x default", display="8", advanced=True)
    moment = _field("ux.moment", "element_map", "Starting magnetization per element", "spin", None,
                    "Not set: pw.x uses 0", advanced=True)
    lock = _field("ux.lock", "int", "Locked spin difference", "spin", None, "Not set: the moment floats", advanced=True)
    fields = [functional, dispersion, spin, ensemble, tier, etol, ftol, width, mix, ndim, moment, lock]
    keys = [f["key"] for f in fields]
    sections = {"ux.functional": "method", "ux.dispersion": "method", "ux.spin": "method", "ux.ensemble": "method",
                "ux.tier": "scf", "ux.etol": "scf", "ux.ftol": "scf", "ux.width": "scf", "ux.mix": "scf", "ux.ndim": "scf",
                "ux.moment": "spin", "ux.lock": "spin"}
    merged = [{"id": "scf.tol", "label": "SCF tolerances", "section": "scf", "keys": ["ux.tier", "ux.etol"],
               "choices": [{"label": "Loose (1e-6 Ry)", "num": 0, "values": {"ux.tier": "loose"}},
                           {"label": "Standard (1e-7 Ry)", "num": 1, "values": {"ux.tier": "standard"}},
                           {"label": "Custom…", "num": 4, "custom": True, "values": {}, "shows": ["ux.etol"]}],
               "default": "Standard (1e-7 Ry)", "initial": "Standard (1e-7 Ry)",
               "line": "Default 1 - Standard (1e-7 Ry) · MACE"}]
    axis = [{"axis": "method", "section": "method", "label": "Force field",
             "groups": [{"label": "Classical force fields", "values": ["UFF4MOF", "ReaxFF"]}],
             "choices": [_choice("UFF4MOF", "UFF4MOF", 1), _choice("ReaxFF", "ReaxFF", 2)],
             "default": {"line": "Default 1 - UFF4MOF · MACE"}}]
    return {"schema": "mace.optionform/1", "host": "setup", "subject": {"code": "uxfake", "calc_type": "SP", "kind": None},
            "selection": {"axis:code": "uxfake", "axis:calc_type": "SP", "axis:method": "UFF4MOF"},
            "sections": [{"id": "method", "label": "Method"}, {"id": "scf", "label": "k-points and SCF"},
                         {"id": "spin", "label": "Spin"}],
            "fields": fields, "refusals": [], "substitutions": [],
            "values": {f["key"]: f["default"]["value"] for f in fields if f["default"]["value"] is not None},
            "values_display": {f["key"]: f["default"]["display"] for f in fields if f["default"]["value"] is not None},
            "axis_rows": axis,
            "layout": {"sections": [{"id": "method", "label": "Method"}, {"id": "scf", "label": "k-points and SCF"},
                                    {"id": "spin", "label": "Spin"}],
                       "key_section": sections, "order": keys,
                       "advanced": {k: bool(next(f for f in fields if f["key"] == k)["advanced"]) for k in keys},
                       "merged": merged, "fold": "{section} expert settings", "plain_fold": "Expert settings"}}


def builder_form():
    """A Builder-style form (no code, no layout): a 3-entry list with titles, a text field, a number."""
    kind = _field("bx.kind", "choice", "Lattice", "", "fcc", "Default fcc",
                  choices=[_choice("fcc", "fcc", 1, title="Face-centered cubic"), _choice("bcc", "bcc", 2, title="Body-centered cubic"),
                           _choice("sc", "sc", 3)])
    smiles = _field("bx.smiles", "text", "SMILES", "", None, "Not set: draw a molecule")
    n = _field("bx.n", "int", "Layers", "", 6, "Default 6", display="6")
    for f in (kind, smiles, n):
        f["scope"] = "builder"
    return {"schema": "mace.optionform/1", "host": "builder", "subject": {"code": None, "calc_type": None, "kind": "test.ux"},
            "selection": {}, "sections": [], "fields": [kind, smiles, n], "refusals": [], "substitutions": [],
            "values": {"bx.kind": "fcc", "bx.n": 6}, "values_display": {"bx.kind": "fcc", "bx.n": "6"}}


# draw arguments[0] with options arguments[1] (onAxis/onChange record into window.__ux) into a fixed panel the size
# of the Inspector column; returns once drawn
DRAW = "const done = arguments[arguments.length - 1]; (async () => {" + SF + """
    let host = document.querySelector('#ux-fake-host');
    if (window.__uxForm) { window.__uxForm.destroy(); window.__uxForm = null; }
    if (!host) {
      host = document.createElement('div'); host.id = 'ux-fake-host'; host.className = 'setup su-form';
      const r = (document.querySelector('#inspector') || document.body).getBoundingClientRect();
      Object.assign(host.style, {position: 'fixed', top: Math.max(r.top, 40) + 'px', right: '0px', width: Math.max(r.width, 340) + 'px',
        bottom: '24px', overflow: 'auto', padding: '8px 12px', zIndex: 50, background: 'var(--surface)', color: 'var(--text)',
        borderLeft: '1px solid var(--border)', fontSize: 'var(--fs-md)'});
      document.body.appendChild(host);
    }
    window.__ux = {values: null, axis: []};
    const opts = Object.assign({}, arguments[1] || {});
    if (opts.axis) { delete opts.axis; opts.onAxis = (a, v) => window.__ux.axis.push([a, v]); }
    window.__uxForm = SF.render(host, arguments[0], arguments[2] || {}, (v) => { window.__ux.values = v; }, opts);
    return true; })().then(done, (e) => done('error: ' + e.message));"""

# the DOM outline (README §3 "Layout snapshots"): sections (id, heading, switch state), rows in order with their
# label, control kind, tier, shown, default line, and each select's entries with their optgroup
OUTLINE = """const host = document.querySelector(arguments[0]); if (!host) return null;
    const sel = (s) => s ? [...s.querySelectorAll(':scope > option, :scope > optgroup')].map((x) => x.tagName === 'OPTGROUP'
      ? {group: x.label, options: [...x.children].map((o) => ({text: o.textContent, disabled: o.disabled, selected: o.selected, title: o.title}))}
      : {text: x.textContent, disabled: x.disabled, selected: x.selected, title: x.title}) : null;
    const rowOf = (r) => ({key: r.dataset.key || r.dataset.merged || ('axis:' + (r.dataset.axis || '')),
      label: (r.querySelector(':scope > label') || {}).textContent || '',
      control: (() => { const c = r.querySelector(':scope > .sf-ctl > *'); return c ? c.tagName.toLowerCase() + (c.className ? '.' + c.className.split(' ').join('.') : '') : null; })(),
      tier: r.dataset.sfTier || 'basic', changed: r.classList.contains('changed'), shown: r.offsetParent !== null,
      line: [...r.querySelectorAll(':scope > .sf-meta')].map((m) => m.textContent),
      options: sel(r.querySelector(':scope > .sf-ctl > select')),
      switch: (() => { const s = r.querySelector(':scope > .sf-ctl .su-switch'); return s ? {checked: s.querySelector('input').checked, text: s.textContent} : null; })()});
    return [...host.querySelectorAll('.sf-sec')].map((s) => ({id: s.dataset.sec, tier: s.dataset.suTier || null,
      heading: (s.querySelector(':scope > .sf-sec-h > :is(h3, h4)') || {}).textContent || '',
      switch: [...s.querySelectorAll(':scope > .sf-sec-h .su-tier button')].map((b) => [b.textContent, b.getAttribute('aria-checked')]),
      switchLabel: (s.querySelector(':scope > .sf-sec-h .su-tier') || {getAttribute: () => null}).getAttribute('aria-label'),
      more: (s.querySelector(':scope > .tier-more') || {}).textContent || null,
      rows: [...s.querySelectorAll(':scope > .sf-field, :scope > .sf-field > .sf-custom > .sf-field')].map(rowOf)}));"""



@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("ux_form_controls"))
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def drv(app):
    d = app[0]
    U.reset(d)
    yield d
    d.execute_script("if (window.__uxForm) { window.__uxForm.destroy(); window.__uxForm = null; }"
                     " const h = document.querySelector('#ux-fake-host'); if (h) h.remove();")


def draw(drv, form, opts=None, values=None):
    got = drv.execute_async_script(DRAW, form, opts or {}, values or {})
    assert got is True, got


def outline(drv):
    return drv.execute_script(OUTLINE, HOST)


def section(out, sid):
    return next(s for s in out if s["id"] == sid)


def row(sec, key):
    return next(r for r in sec["rows"] if r["key"] == key)


def js(drv, script, *args):
    return drv.execute_script(f"const host = document.querySelector('{HOST}'); " + script, *args)


def click(drv, selector):
    js(drv, "host.querySelector(arguments[0]).click()", selector)


def test_switch_lists_numbers_and_default_lines(drv):
    form = fake_form()
    draw(drv, form, {"axis": True})
    out = outline(drv)
    m = section(out, "method")
    # yes/no: CRYSTAL's switch, role switch, the visual Yes/No text (README rule 2)
    sw = row(m, "ux.spin")
    assert sw["switch"] == {"checked": True, "text": "Yes"}, sw
    assert js(drv, "const i = host.querySelector('#sf-ux_spin'); return [i.type, i.getAttribute('role'), i.labels.length]") == ["checkbox", "switch", 1]
    js(drv, "const i = host.querySelector('#sf-ux_spin'); i.click();")
    assert js(drv, "return host.querySelector('[data-key=\"ux.spin\"] .sf-yn').textContent") == "No"
    assert drv.execute_script("return window.__ux.values")["ux.spin"] is False
    # a grouped, numbered list: no "Default:" entry, "<n> - <label>" inside numbered groups, the value selected
    fn = row(m, "ux.functional")["options"]
    assert [g["group"] for g in fn] == ["1 - LDA/LSD Functionals", "2 - GGA Functionals", "3 - Composite (3c)"], fn
    assert [o["text"] for o in fn[0]["options"]] == ["1 - SVWN"]
    assert [o["text"] for o in fn[1]["options"]] == ["1 - PBE", "2 - PBEsol (not available)"]
    assert fn[1]["options"][0]["selected"] is True
    assert not any("Default" in o["text"] for g in fn for o in g["options"])
    # the grayed entry: disabled, its short caption in its text (FIX-W20 b32: the axis rows' rule), the full reason as its title
    assert fn[1]["options"][1] == {"text": "2 - PBEsol (not available)", "disabled": True, "selected": False, "title": PBESOL_REASON}
    # the empty group keeps its place and number: one disabled line, its caption as text and title (README rule 3)
    assert fn[2]["options"] == [{"text": EMPTY_CAPTION, "disabled": True, "selected": False, "title": EMPTY_CAPTION}]
    # a required list with no value starts on "Choose <label in lower case>…"
    d = row(m, "ux.dispersion")["options"]
    assert d[0] == {"text": "Choose dispersion correction…", "disabled": True, "selected": True, "title": ""}, d
    assert [o["text"] for o in d[1:]] == ["1 - None", "2 - D3(BJ)"]
    # the current value unavailable: one muted line "<label>: <short>" (R11)
    e = row(m, "ux.ensemble")
    assert e["line"] == ["Default 2 - NμPT (osmotic) · MACE", "NμPT (osmotic): later"], e
    # numbers hold the form's display text, not a placeholder (UX-1 §1.3)
    s = section(out, "scf")
    assert js(drv, "return [host.querySelector('#sf-ux_ftol').value, host.querySelector('#sf-ux_ftol').placeholder]") == ["3e-4", ""]
    assert js(drv, "return host.querySelector('#sf-ux_width').value") == "0.001"
    # the default line is the form's default.line, as sent (R4)
    for f in form["fields"]:
        r = next((r for sec in out for r in sec["rows"] if r["key"] == f["key"]), None)
        if r is not None:
            assert r["line"][0] == f["default"]["line"], (f["key"], r["line"])
    # the merged control: numbered from its own num, its default line, Custom… shows its key's row in place
    tol = row(s, "scf.tol")
    assert [o["text"] for o in tol["options"]] == ["0 - Loose (1e-6 Ry)", "1 - Standard (1e-7 Ry)", "4 - Custom…"]
    assert tol["line"] == ["Default 1 - Standard (1e-7 Ry) · MACE"]
    assert js(drv, "return !host.querySelector('[data-key=\"ux.etol\"]')")
    js(drv, "const s = host.querySelector('#sf-m-scf_tol'); s.value = '2'; s.dispatchEvent(new Event('change', {bubbles: true}))")
    assert js(drv, "const r = host.querySelector('.sf-merged .sf-custom [data-key=\"ux.etol\"]'); return r && r.offsetParent !== null && r.querySelector('input').value") == "1e-7"
    # back to Standard (the form posts it and waits for the server's next form): the form remembers a Custom… pick
    # per code and calculation for the page's life (Chromium shares this script's module with the page), so the
    # next forms start from the defaults again
    js(drv, "const s = host.querySelector('#sf-m-scf_tol'); s.value = '1'; s.dispatchEvent(new Event('change', {bubbles: true}))")
    # the axis row: first in its section, numbered, one group as a plain optgroup, its default line; a pick calls onAxis
    out = outline(drv)
    m = section(out, "method")
    assert m["rows"][0]["key"] == "axis:method" and m["rows"][0]["label"] == "Force field"
    assert m["rows"][0]["options"] == [{"group": "Classical force fields", "options": [
        {"text": "1 - UFF4MOF", "disabled": False, "selected": True, "title": ""},
        {"text": "2 - ReaxFF", "disabled": False, "selected": False, "title": ""}]}]
    assert m["rows"][0]["line"] == ["Default 1 - UFF4MOF · MACE"]
    js(drv, "const s = host.querySelector('[data-axis=\"method\"] select'); s.value = '1'; s.dispatchEvent(new Event('change', {bubbles: true}))")
    assert drv.execute_script("return window.__ux.axis") == [["method", "ReaxFF"]]
    U.no_errors(drv)


def test_no_axis_row_without_on_axis(drv):
    draw(drv, fake_form())
    assert js(drv, "return host.querySelectorAll('.sf-axis').length") == 0


def test_the_section_switch(drv):
    draw(drv, fake_form())
    out = outline(drv)
    m, s, sp = section(out, "method"), section(out, "scf"), section(out, "spin")
    # a section without an Advanced row has no switch; one with has Basic / Advanced, Basic first
    assert m["tier"] is None and m["switch"] == []
    assert s["switch"] == [["Basic", "true"], ["Advanced", "false"]] and s["switchLabel"] == "k-points and SCF detail"
    assert s["more"] == "2 more in Advanced"
    assert [r["key"] for r in s["rows"] if r["shown"]] == ["scf.tol", "ux.ftol", "ux.width"]
    # an Advanced-only section in Basic: its header and the button only
    assert sp["more"] == "2 more in Advanced" and not any(r["shown"] for r in sp["rows"])
    assert js(drv, "return host.querySelector('.tier-more').title") == "Show this section's Advanced settings"
    # Advanced shows every row, no button
    click(drv, ".sf-sec[data-sec='scf'] .su-tier [data-su-tier='advanced']")
    s = section(outline(drv), "scf")
    assert s["tier"] == "advanced" and s["more"] is None
    assert [r["key"] for r in s["rows"] if r["shown"]] == ["scf.tol", "ux.ftol", "ux.width", "ux.mix", "ux.ndim"]
    # a changed Advanced row stays in Basic, marked changed; the count is of the rows still hidden
    js(drv, "const i = host.querySelector('#sf-ux_mix'); i.value = '0.3'; i.dispatchEvent(new Event('input', {bubbles: true})); i.dispatchEvent(new Event('change', {bubbles: true}))")
    click(drv, ".sf-sec[data-sec='scf'] .su-tier [data-su-tier='basic']")
    s = section(outline(drv), "scf")
    assert row(s, "ux.mix")["shown"] and row(s, "ux.mix")["changed"]
    assert not row(s, "ux.ndim")["shown"] and s["more"] == "1 more in Advanced"
    # "N more in Advanced" switches its section
    click(drv, ".sf-sec[data-sec='spin'] .tier-more")
    assert section(outline(drv), "spin")["tier"] == "advanced"
    # (the state through the profile and a reload: the next test, on the real Setup pane; a WebDriver script's
    # imports are a module graph of their own, with a profile module that never reaches the server)
    U.no_errors(drv)


@pytest.fixture(scope="module")
def fakes(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("ux_form_fakes"), MACE_DEV_FAKE_CODES="1")
    try:
        yield a
    finally:
        U.stop_app(a)


def test_the_setup_pane_keeps_the_switch_through_a_reload(fakes):
    """The real Setup pane (the page's own modules): FAKE's form has an Advanced row in its Expert section; the switch
    goes to the profile (ui.setupTier, "<code>|<section id>") and survives a reload."""
    from test_setup_renderer import open_setup, pick
    drv = fakes[0]
    U.reset(drv)
    sec = "#inspector .su-form .sf-sec[data-sec='expert']"

    def fake_pane():
        open_setup(drv)
        H.wait(drv, "return !!document.querySelector('#inspector #su-code-name')", 30)
        pick(drv, "#su-code-name", "fake")
        H.wait(drv, f"return !!document.querySelector(\"{sec} .su-tier\")", 60)

    fake_pane()
    assert drv.execute_script(f"return document.querySelector(\"{sec}\").dataset.suTier") == "basic"
    assert drv.execute_script(f"return document.querySelector(\"{sec} > .tier-more\").textContent") == "1 more in Advanced"
    drv.execute_script(f"document.querySelector(\"{sec} .su-tier [data-su-tier='advanced']\").click()")
    kept = drv.execute_async_script("const done = arguments[arguments.length - 1]; const P = window.__mace.profile;"
                                    " P.flush().then(() => done(P.ui('setupTier', null)), (e) => done('error: ' + e.message))")
    assert kept == {"fake|expert": "advanced"}, kept
    H.load(drv, fakes[1])
    U.reset(drv)
    fake_pane()
    assert drv.execute_script(f"return document.querySelector(\"{sec}\").dataset.suTier") == "advanced"
    assert drv.execute_script("return document.querySelector('#inspector .su-form .sf-field[data-key=\"fake.cutoff\"]').offsetParent !== null")
    drv.execute_script(f"document.querySelector(\"{sec} .su-tier [data-su-tier='basic']\").click()")
    U.no_errors(drv)


def test_element_map_posts_one_number_per_element(drv):
    draw(drv, fake_form(), {"species": ["Ni", "O"], "tierKey": "ux-emap"})
    click(drv, ".sf-sec[data-sec='spin'] .tier-more")
    labels = js(drv, "return [...host.querySelectorAll('.sf-emap tr')].map((r) => [r.querySelector('th').textContent, r.querySelector('input').value, r.querySelector('input').getAttribute('aria-label')])")
    assert labels == [["Ni", "", "Starting magnetization per element Ni"], ["O", "", "Starting magnetization per element O"]]
    js(drv, "const i = host.querySelector('.sf-emap input[data-el=\"Ni\"]'); i.value = '0.5'; i.dispatchEvent(new Event('change', {bubbles: true}))")
    assert drv.execute_script("return window.__ux.values")["ux.moment"] == {"Ni": 0.5}
    js(drv, "const i = host.querySelector('.sf-emap input[data-el=\"Ni\"]'); i.value = ''; i.dispatchEvent(new Event('change', {bubbles: true}))")
    assert "ux.moment" not in drv.execute_script("return window.__ux.values")
    U.no_errors(drv)


def test_builder_form_segments_single_line_and_unset_lines(drv):
    draw(drv, builder_form(), {"segments": True, "singleLine": True, "tierKey": "builder:test.ux"})
    seg = js(drv, "return [...host.querySelectorAll('[data-key=\"bx.kind\"] .segment button')].map((b) => [b.textContent, b.getAttribute('role'), b.getAttribute('aria-checked'), b.title])")
    # unnumbered (a Builder form: README rule 10); a button's title only when the form sends one
    assert seg == [["fcc", "radio", "true", "Face-centered cubic"], ["bcc", "radio", "false", "Body-centered cubic"], ["sc", "radio", "false", ""]]
    js(drv, "host.querySelectorAll('[data-key=\"bx.kind\"] .segment button')[1].click()")
    assert drv.execute_script("return window.__ux.values")["bx.kind"] == "bcc"
    one = js(drv, "const i = host.querySelector('#sf-bx_smiles'); return [i.tagName, i.className, getComputedStyle(i).fontFamily]")
    assert one[0] == "INPUT" and one[1] == "sf-mono" and "mono" in one[2].lower(), one
    # a Builder form: only "Not set:" default lines; the number prefilled
    lines = js(drv, "return [...host.querySelectorAll('.sf-field')].map((r) => [r.dataset.key, [...r.querySelectorAll(':scope > .sf-meta')].map((m) => m.textContent)])")
    assert lines == [["bx.kind", []], ["bx.smiles", ["Not set: draw a molecule"]], ["bx.n", []]], lines
    assert js(drv, "return host.querySelector('#sf-bx_n').value") == "6"
    U.no_errors(drv)


def test_builder_form_without_options_is_a_plain_list(drv):
    draw(drv, builder_form())
    opts = js(drv, "return [...host.querySelectorAll('#sf-bx_kind option')].map((o) => o.textContent)")
    assert opts == ["fcc", "bcc", "sc"]            # unnumbered, no "Default:" entry
    assert js(drv, "return host.querySelector('#sf-bx_smiles').tagName") == "TEXTAREA"


def test_dom_outline_is_pinned(drv):
    draw(drv, fake_form(), {"axis": True, "species": ["Ni", "O"], "tierKey": "ux-dom"})
    got = {"basic": outline(drv)}
    for sec in ("scf", "spin"):
        click(drv, f".sf-sec[data-sec='{sec}'] .su-tier [data-su-tier='advanced']")
    got["advanced"] = outline(drv)
    if os.environ.get("MACE_UX_DOM_WRITE") == "1":
        DOM_FILE.parent.mkdir(parents=True, exist_ok=True)
        DOM_FILE.write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        pytest.skip("written " + str(DOM_FILE))
    assert got == json.loads(DOM_FILE.read_text(encoding="utf-8"))


BLD_FILE = H.REPO_ROOT / "tests" / "data" / "ux" / "dom_bld_tube.json"


def test_nanotube_dialog_outline_is_pinned(drv):
    """CRT-UX M11: a Builder form at this tip draws switches, unnumbered lists with no "Default:" entry, prefilled
    numbers, only "Not set:" default lines and its declared sections (UX-4a §1.6); nano.tube's dialog is pinned."""
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 60)
    drv.execute_script("window.__mace.run('build.nano.tube')")
    H.wait(drv, "const d = document.getElementById('builder-nano.tube'); return d && d.open && !!d.querySelector('.sf-form .sf-field')", 60)
    got = drv.execute_script(OUTLINE, "[id='builder-nano.tube']")
    try:
        if os.environ.get("MACE_UX_DOM_WRITE") == "1":
            BLD_FILE.parent.mkdir(parents=True, exist_ok=True)
            BLD_FILE.write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            pytest.skip("written " + str(BLD_FILE))
        assert got == json.loads(BLD_FILE.read_text(encoding="utf-8"))
        rows = [r for s in got for r in s["rows"]]
        assert all(not o.get("text", "").startswith("Default") for r in rows for o in (r["options"] or []))
        assert all(m.startswith("Not set") for r in rows for m in r["line"])
    finally:
        drv.execute_script("window.__mace.closeAll && window.__mace.closeAll()")
        drv.execute_script("const d = document.querySelector('dialog.builder-dialog[open] [data-act=cancel]'); if (d) d.click()")


# ---- FIX-W20 group E (b13, b22, b43c, b46, U1): appended

def fixw20e_builder_form():
    """A Builder form with a text field, a host-prefilled atom field, an int, and a Size section whose only Advanced
    row shows for one lattice only (Icosahedron's Size, REV-b 43)."""
    f = builder_form()
    atoms = _field("bx.atoms", "atoms", "Atoms to remove", "", None, "Not set: the selection")
    shape = _field("bx.shape", "choice", "Shape", "size", "ico", "Default ico",
                   choices=[_choice("ico", "Icosahedron", 1), _choice("fcc", "fcc cluster", 2)])
    layers = _field("bx.layers", "int", "Layers", "size", None, "Not set: from the size", advanced=True)
    layers["visible_when"] = {"op": "eq", "ref": "field:bx.shape", "value": "fcc"}
    for x in (atoms, shape, layers):
        x["scope"] = "builder"
    f["fields"] += [atoms, shape, layers]
    f["sections"] = [{"id": "size", "label": "Size"}]
    f["values"]["bx.shape"] = "ico"
    return f


def test_fixw20e_builder_lines_prefill_numbers_and_switch(drv):
    draw(drv, fixw20e_builder_form(), {"tierKey": "builder:fixw20e"}, {"bx.smiles": "CCO", "bx.atoms": [3, 4]})
    rows = js(drv, """return Object.fromEntries([...host.querySelectorAll('.sf-field')].map((r) => [r.dataset.key,
        {lines: [...r.querySelectorAll(':scope > .sf-meta')].map((m) => m.textContent), changed: r.classList.contains('changed'),
         reset: !!r.querySelector('[data-sf-reset]')}]))""")
    # b13: a Builder field that holds a value keeps no "Not set:" line
    assert rows["bx.smiles"] == {"lines": [], "changed": True, "reset": True}, rows["bx.smiles"]
    # b22: the host's prefill (the selection's atoms) is not a change: no bold label, no Reset; it is still posted
    assert rows["bx.atoms"] == {"lines": [], "changed": False, "reset": False}, rows["bx.atoms"]
    js(drv, "const i = host.querySelector('#sf-bx_atoms'); i.value = '5'; i.dispatchEvent(new Event('change', {bubbles: true}))")
    assert drv.execute_script("return window.__ux.values")["bx.atoms"] == [5]
    assert js(drv, "return host.querySelector('[data-key=\"bx.atoms\"]').classList.contains('changed')") is True
    # b46: an int is a text box like a float (no spinners), with the numeric keyboard
    assert js(drv, "const i = host.querySelector('#sf-bx_n'); return [i.type, i.inputMode]") == ["text", "numeric"]
    # b43c: Size's only Advanced row is hidden by its visible_when: no switch and no "more in Advanced"
    sw = "const s = host.querySelector('.sf-sec[data-sec=\"size\"]'), t = s.querySelector('.su-tier'); return [!!t && !t.hidden && t.offsetParent !== null, !!s.querySelector('.tier-more')]"
    assert js(drv, sw) == [False, False]
    js(drv, "const s = host.querySelector('#sf-bx_shape'); s.value = '1'; s.dispatchEvent(new Event('change', {bubbles: true}))")
    assert js(drv, sw) == [True, True]
    U.no_errors(drv)


def test_fixw20e_builder_not_set_line_goes_when_a_value_is_typed(drv):
    """b13 (captures): the "Not set:" line of a Builder field goes as soon as a value is typed, not at the next draw."""
    draw(drv, fixw20e_builder_form(), {"tierKey": "builder:fixw20e"}, {})
    line = "return [...host.querySelectorAll('[data-key=\"bx.smiles\"] > .sf-meta')].map((m) => m.textContent)"
    assert js(drv, line) == ["Not set: draw a molecule"]
    js(drv, "const i = host.querySelector('#sf-bx_smiles'); i.value = 'CCO'; i.dispatchEvent(new Event('input', {bubbles: true}))")
    assert js(drv, line) == []
    U.no_errors(drv)


def test_fixw20e_a_section_note_is_drawn_grayed(drv):
    """U1: a layout section the code has no setting in, with its note (QE's Spin-orbit coupling), drawn in its place."""
    form = fake_form()
    note = "Spin-orbit coupling with this fake code is not in MACE 1.1.7"
    form["layout"]["sections"].insert(2, {"id": "soc", "label": "Spin-orbit coupling"})
    form["layout"]["section_notes"] = {"soc": note, "absent": "never drawn"}
    draw(drv, form)
    got = js(drv, """return [...host.querySelectorAll('.sf-sec')].map((s) => [s.dataset.sec, s.getAttribute('aria-disabled'),
        (s.querySelector(':scope > .sf-note') || {}).textContent || null, s.querySelectorAll('.sf-field').length])""")
    assert [g[0] for g in got] == ["method", "scf", "soc", "spin"], got
    assert got[2] == ["soc", "true", note, 0], got
    assert js(drv, "return getComputedStyle(host.querySelector('.sf-sec-note > .sf-note')).color") \
        == js(drv, "const p = document.createElement('p'); p.style.color = 'var(--text-3)'; host.appendChild(p); const c = getComputedStyle(p).color; p.remove(); return c")
    U.no_errors(drv)
