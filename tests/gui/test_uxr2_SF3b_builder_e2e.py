"""UXR2-SF3b: the workflow builder's parts that are not the step form (U-055, audit G1-28), the Code row's hook
(round 229 item 9) and the dialog under the UI scale (n1's grant 2), in Firefox and Chromium, on MgO.cif:

(a) the ready-made chains are listed in the order of the numbers they show (1 to 9, then 10), each keeping its id;
(b) the code menus name the codes as Setup does (the registry's product names: CRYSTAL23, Quantum ESPRESSO, LAMMPS);
(c) a link's chip stays on its step's line, and a link from a step that is not the one drawn before it names that
    step ("from SP");
(d) the first step's default line names the chain's value ("<value> · workflow default");
(f) a Quantum ESPRESSO step is named by the code's name, not "QE" or its category;
(g) an empty Resources box shows one placeholder, "SLURM default";
(h) a chain change clears the Review's old error and runs the Review again;
a choice offered later reads "not available yet", never "later";
row 8: each step's Code row is one element, id wf-code-row-<step>, ending in an empty span.code-row-extra;
n1 grant 2: at 130 % and 150 % the dialog lies inside a 1280x800 window with its footer in view.

Every expected word is read at test time from the registry (mace.codes) or from the page's own data."""
import json
import re
import shutil

import pytest

import guiharness as H
import setup_dom as D
import submit_util as SU
import test_uxr2_n1_toolbar_e2e as T
import test_workflow_builder_codes_e2e as C

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MGO = H.REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def app(request, tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp(f"sf3b_{request.param}"), MACE_SITE_CONFIG="none")
    (s.root / "cifs").mkdir()
    shutil.copyfile(MGO, s.root / "cifs" / "MgO.cif")
    drv = None
    try:
        drv = H.firefox(1440, 900) if request.param == "firefox" else H.chromium(1440, 900)
        H.load(drv, s.base)
        yield drv, s
    finally:
        if drv is not None:
            drv.quit()
        s.stop()
        from test_workflow_builder_codes import _writable
        _writable(s.tmp)


def _codes(srv):
    return {c["name"]: c for c in srv.req("api/workflow/templates")[2]["codes"]}


def _settings(drv, step):
    C._click(drv, "#wfb-dialog .wfb-tab[data-sec='2']")
    C._click(drv, f"#wfb-dialog [data-form='{step}']")


def test_ready_made_chains_are_in_display_order(app):
    """(a) The chips read 1, 2, ..., 9, 10 in turn; every template id is still there, once."""
    drv, srv = app
    temps = srv.req("api/workflow/templates")[2]["templates"]
    C._open(drv)
    got = drv.execute_script("return [...document.querySelectorAll('#wfb-dialog .wfb-chip[data-template]')]"
                             ".map((b) => [b.dataset.template, b.querySelector('b').textContent])")
    nums = [int(re.match(r"(\d+) - ", t).group(1)) for _, t in got if re.match(r"\d+ - ", t)]
    assert nums == sorted(nums) and len(nums) == len([t for t in temps if t.get("num")]), got
    assert sorted(i for i, _ in got) == sorted(t["name"] for t in temps), got


def test_code_menus_name_the_codes_as_setup_does(app):
    """(b) Each Code menu's entries start with the code's product name (mace.codes entry display_name)."""
    from mace import codes
    drv, srv = app
    C._open(drv)
    C._chain(drv, ["OPT", "SP"])
    opts = drv.execute_script("return [...document.querySelectorAll(\"#wfb-dialog select.wfb-code[data-code-step='SP_2'] option\")]"
                              ".map((o) => [o.value, o.textContent])")
    assert opts, opts
    for name, text in opts:
        assert text.startswith(codes.entry(name).display_name), (name, text)


def test_a_link_stays_with_its_step_and_names_a_parent_that_is_not_the_step_before(app):
    """(c) OPT -> SP in Quantum ESPRESSO -> BAND -> DOSS (the audit's chain): the chips into BAND and DOSS are refused;
    each sits on its step's line, and DOSS's, whose parent is SP, says "from SP"; BAND's, from the step before, does not."""
    drv, srv = app
    C._open(drv)
    C._chain(drv, ["OPT", "SP", "BAND", "DOSS"])
    C._select(drv, C.NODE_CODE.format("SP_2"), "qe")
    C._edge(drv, "DOSS_4")
    got = drv.execute_script("""const out = {};
      for (const k of ['BAND_3', 'DOSS_4']) {
        const e = document.querySelector(`#wfb-dialog .wfb-edge[data-edge='${k}']`), n = document.querySelector(`#wfb-dialog .wfb-node[data-node='${k}']`);
        const a = e.querySelector('button').getBoundingClientRect(), b = n.getBoundingClientRect();
        out[k] = {same: e.closest('li') === n.closest('li'), mid: a.top + a.height / 2 >= b.top && a.top + a.height / 2 <= b.bottom,
                  text: e.innerText.replace(/\\s+/g, ' ').trim(), parent: window.__maceWfBuilder.state().verdicts[k].parent};
      }
      return out;""")
    assert got["DOSS_4"]["parent"] == "SP_2", got
    for k in ("BAND_3", "DOSS_4"):
        assert got[k]["same"] and got[k]["mid"], got
    assert got["DOSS_4"]["text"].startswith("from SP") and "Refused" in got["DOSS_4"]["text"], got
    assert "from" not in got["BAND_3"]["text"], got


def test_the_first_steps_default_line_names_the_chains_value(app):
    """(d) OPT (step 1) of a CIF start: an unchanged row's line is "<value> · workflow default"."""
    drv, srv = app
    C._open(drv)
    C._chain(drv, ["OPT", "SP"])
    _settings(drv, "OPT_1")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.forms.OPT_1 && !s.formBusy.OPT_1", 300)
    lines = drv.execute_script("return [...document.querySelectorAll(`#wfb-dialog .wfb-form[data-step='OPT_1'] .sf-field:not(.changed):not(.sf-off)`)]"
                               ".map((r) => r.querySelector(':scope > .sf-meta:not(.sf-why):not(.sf-fnote)')).filter(Boolean).map((m) => m.textContent)")
    assert lines and not [x for x in lines if x.startswith("workflow default")], lines
    assert [x for x in lines if x.endswith(" · workflow default")], lines


def test_a_choice_offered_later_reads_not_available_yet(app):
    """SF1 A.3: a grayed choice's reason is the document's, "not available yet", never the CLI's "later"."""
    drv, srv = app
    C._open(drv)
    C._chain(drv, ["OPT", "SP"])
    _settings(drv, "OPT_1")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.forms.OPT_1 && !s.formBusy.OPT_1", 300)
    later = drv.execute_script("""const f = window.__maceWfBuilder.state().forms.OPT_1;
      return (f.form || []).filter((x) => (x.options || []).some((o) => o.disabled && o.text === 'later')).map((x) => x.id)""")
    assert later, "no row of this form has a choice offered later"
    text = drv.execute_script("return [...document.querySelectorAll(`#wfb-dialog .wfb-form .sf-field`)].filter((r) => arguments[0]"
                              ".includes(r.dataset.key)).map((r) => r.innerText + ' ' + [...r.querySelectorAll('option[disabled]')]"
                              ".map((o) => o.title).join(' '))", later)
    assert len(text) == len(later), (text, later)
    for t in text:
        assert "not available yet" in t and not re.search(r"\blater\b", t), t


def test_a_quantum_espresso_step_is_named_by_the_code(app):
    """(f) SP in Quantum ESPRESSO: its button in the step list and its header name the code's product name, without
    the code's category."""
    from mace import codes
    drv, srv = app
    qe = codes.entry("qe")
    C._open(drv)
    C._chain(drv, ["OPT", "SP"])
    C._select(drv, C.NODE_CODE.format("SP_2"), "qe")
    _settings(drv, "SP_2")
    note = H.wait(drv, "const n = document.querySelector(\"#wfb-dialog .wfb-form[data-step='SP_2'] .wfb-note2\"); return n ? n.innerText : null", 300)
    btn = drv.execute_script("return document.querySelector(\"#wfb-dialog [data-form='SP_2'] b\").textContent")
    assert btn.endswith(f" · {qe.display_name}"), btn
    assert f"runs in {qe.display_name}:" in note and codes.category_label(qe.category) not in note, note


def test_an_empty_resources_box_shows_one_placeholder(app):
    """(g) Resources of a Quantum ESPRESSO step with nothing set: each empty box (but Avoid nodes) shows "SLURM
    default" as its placeholder, and its cell does not say it a second time."""
    drv, srv = app
    C._open(drv)
    C._chain(drv, ["OPT", "SP"])
    C._select(drv, C.NODE_CODE.format("SP_2"), "qe")
    C._click(drv, "#wfb-dialog .wfb-tab[data-sec='3']")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.defaults && !s.defaultsBusy && document.querySelector(\"#wfb-dialog tr[data-step='SP_2']\")", 300)
    cells = drv.execute_script("""return [...document.querySelectorAll("#wfb-dialog tr[data-step='SP_2'] input[data-res]")]
      .filter((i) => !i.value).map((i) => [i.dataset.res, i.placeholder, i.closest('td').innerText.trim()])""")
    assert cells, "no empty box"
    for res, ph, cell in cells:
        assert ph == ("none" if res == "exclude" else "SLURM default"), (res, ph)
        assert ph not in cell, (res, cell)


def test_a_chain_change_clears_the_reviews_old_error(app):
    """(h) Review shows an error; a click on another ready-made chain, then Review: the old error is gone and Review
    asked the CLI again (its summary is there)."""
    drv, srv = app
    C._open(drv)
    C._click(drv, "#wfb-dialog [data-template='opt_sp']")
    r = C._review(drv)
    assert not r["error"], r
    old = "An error of the draft before"
    # the error a failed Review shows (a route's refusal); the page draws it on its next render
    drv.execute_script("const s = window.__maceWfBuilder.state(); s.preview = null; s.previewError = arguments[0];"
                       " window.__maceWfBuilder.go(4)", old)
    assert old in drv.execute_script("return document.querySelector('#wfb-dialog .wfb-sec').innerText")
    C._click(drv, "#wfb-dialog .wfb-tab[data-sec='1']")
    C._click(drv, "#wfb-dialog [data-template='basic_opt']")
    r = C._review(drv)
    assert old not in r["text"] and r["preview"] and "Submit sends" in r["text"], r["text"][:400]


def test_each_code_row_is_one_element_with_an_empty_hook(app):
    """Row 8 (round 229 item 9): #wf-code-row-<step> holds the step's code menu, then an empty span.code-row-extra."""
    drv, srv = app
    C._open(drv)
    C._chain(drv, ["OPT", "SP", "BAND"])
    got = drv.execute_script("""return ['OPT_1', 'SP_2', 'BAND_3'].map((k) => {
      const r = document.getElementById(`wf-code-row-${k}`); if (!r) return [k, null];
      const sel = r.querySelector('select.wfb-code'), x = r.querySelector(':scope > span.code-row-extra');
      return [k, {menu: !!sel && sel.dataset.codeStep === k, last: r.lastElementChild === x, after: !!sel && !!x &&
        !!(sel.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING), hook: !!x && [...x.childNodes].map((c) => c.textContent).join('|')}];
    })""")
    for k, v in got:
        assert v == {"menu": True, "last": True, "after": True, "hook": "What This Build Runs…"}, (k, v)   # UXR2-CF2's button


@pytest.mark.parametrize("s", [130, 150])
def test_the_dialog_lies_inside_the_window_under_the_ui_scale(app, s):
    """n1 grant 2 (U-177): at 130 % and 150 % the builder lies inside a 1280x800 window, its footer in view."""
    drv, srv = app
    try:
        T.size(drv, 1280, 800)
        T.scale(drv, s)
        C._open(drv)
        got = drv.execute_script("""const d = document.getElementById('wfb-dialog'), r = d.getBoundingClientRect();
          const f = d.querySelector(':scope > .dlg-foot').getBoundingClientRect();
          return {box: [r.left, r.top, r.right, r.bottom].map(Math.round), w: innerWidth, h: innerHeight,
                  inside: r.left >= -0.5 && r.top >= -0.5 && r.right <= innerWidth + 0.5 && r.bottom <= innerHeight + 0.5,
                  foot: f.height > 0 && f.bottom <= Math.min(r.bottom, innerHeight) + 0.5}""")
        assert got["inside"] and got["foot"], got
    finally:
        drv.execute_script("const d = document.getElementById('wfb-dialog'); if (d) d.close();")
        T.scale(drv, 100)
        T.size(drv, 1440, 900)


# what a row of step arguments[0] shows: a box its text, a menu its chosen entry's text, a switch its word (and mixed)
SHOWN = """const r = document.querySelector(`#wfb-dialog .wfb-form[data-step="${CSS.escape(arguments[0])}"] .sf-field[data-key="${CSS.escape(arguments[1])}"]`);
const c = r && r.querySelector('.sf-ctl select, .sf-ctl input:not([type=hidden]), .sf-ctl textarea');
if (!c) return null;
if (c.tagName === 'SELECT') return c.options[c.selectedIndex] ? c.options[c.selectedIndex].textContent.trim() : '';
if (c.type === 'checkbox') { const sp = [...c.parentElement.querySelectorAll('span')]; return [sp.length ? sp[sp.length - 1].textContent.trim() : '', c.getAttribute('aria-checked')]; }
return c.value;"""


def test_each_step_shows_the_values_the_builder_showed(app):
    """Row 3: a step's rows show what the builder's own rows showed (the first step's chain values, a later step's
    inherited ones, a properties step's MACE defaults in their boxes; the menu's chosen entry; the SOC switch "Off"),
    never an empty box or "Not set" for a value the step has."""
    drv, srv = app
    C._open(drv)
    C._click(drv, "#wfb-dialog .wfb-chip[data-template='full_electronic']")
    H.wait(drv, "return window.__maceWfBuilder.state().draft.template === 'full_electronic'", 30)
    want = {"OPT_1": {"maxcycle": "800", "fmixing": "30", "histdiis_size": "100", "spinlock": "0", "target_pressure": "0"},
            "SP_2": {"soc": ["Off", "false"]},
            "BAND_3": {"n_points": "1000", "band_path": "1 - Automatic"},
            "DOSS_4": {"npol": "14", "doss_points": "auto", "doss_window_lo": "-20", "doss_window_hi": "15"}}
    got = {}
    for step, rows in want.items():
        _settings(drv, step)
        H.wait(drv, f"const s = window.__maceWfBuilder.state(); return !s.formBusy[{step!r}] && s.forms[{step!r}]", 300)
        got[step] = {k: H.wait(drv, "const v = (() => {" + SHOWN.replace("arguments[0]", json.dumps(step))
                               .replace("arguments[1]", json.dumps(k)) + "})(); return v === null ? null : [v]", 60)[0]
                     for k in rows}
    assert got == want, got


def test_a_read_only_later_row_and_a_preset_entry_show_what_the_builder_showed(app):
    """Row 3: a later step's read-only row shows its inherited value and its empty box what it means, as the builder's
    own rows did (OPT2 (step 2) of double_opt: Target pressure "0", Fixed atoms "Not set: every atom moves"), and a
    preset menu's entry reads its values ("1 - Standard (TOLINTEG: 7 7 7 7 14, TOLDEE: 7)")."""
    drv, srv = app
    C._open(drv)
    C._click(drv, "#wfb-dialog .wfb-chip[data-template='double_opt']")
    H.wait(drv, "return window.__maceWfBuilder.state().draft.template === 'double_opt'", 30)
    got = {}
    for step, keys in (("OPT2_2", ("target_pressure", "fixed_atoms")), ("OPT_1", ("tolerance",))):
        _settings(drv, step)
        H.wait(drv, f"const s = window.__maceWfBuilder.state(); return !s.formBusy[{step!r}] && s.forms[{step!r}]", 300)
        for k in keys:
            got[(step, k)] = H.wait(drv, "const v = (() => {" + SHOWN.replace("arguments[0]", json.dumps(step))
                                    .replace("arguments[1]", json.dumps(k)) + "})(); return v === null ? null : [v]", 60)[0]
        got[(step, "placeholders")] = drv.execute_script(
            f"return Object.fromEntries([...document.querySelectorAll('#wfb-dialog .wfb-form[data-step=\"{step}\"] .sf-field[data-key]')]"
            ".map((r) => [r.dataset.key, (r.querySelector('.sf-ctl input:not([type=hidden])') || {}).placeholder || '']))")
    assert got[("OPT2_2", "target_pressure")] == "0", got
    assert got[("OPT2_2", "placeholders")].get("fixed_atoms") == "Not set: every atom moves", got
    assert re.fullmatch(r"\d+ - \w[\w ]* \(TOLINTEG: [0-9 ]+, TOLDEE: \d+\)", got[("OPT_1", "tolerance")]), got


# each section of the step's Settings with an Advanced row: its Basic / Advanced switch (Setup's, section_tier.js) and
# the Advanced rows Basic hides now (not hidden by their visible_when), every section unfolded first
TIERS = """const form = document.querySelector(`#wfb-dialog .wfb-form[data-step="${CSS.escape(arguments[0])}"]`);
for (const d of form.querySelectorAll('details.sf-sec:not([open])')) d.open = true;     // a folded section opened, as a user does
return [...form.querySelectorAll('.sf-sec')].filter((s) => s.querySelector('[data-sf-tier="advanced"]')).map((s) => ({
  sec: s.dataset.sec, tier: s.dataset.suTier || null, switch: !!s.querySelector('[data-su-tier-sec] button[data-su-tier="advanced"]'),
  hidden: [...s.querySelectorAll('.sf-field[data-sf-tier="advanced"]')].filter((r) => !r.hidden && r.offsetParent === null).map((r) => r.dataset.key)}))"""


def _tier(drv, step, sec, tier):
    C._click(drv, f'#wfb-dialog .wfb-form[data-step="{step}"] .sf-sec[data-sec="{sec}"] [data-su-tier-sec] button[data-su-tier="{tier}"]')


def _advanced_reached(drv, step):
    """Every section of ``step`` with an Advanced row has Setup's switch, and its Advanced shows every row Basic hid."""
    secs = drv.execute_script(TIERS, step)
    assert all(s["switch"] for s in secs), (step, secs)
    hid = {s["sec"]: s["hidden"] for s in secs if s["hidden"]}
    for sec in hid:
        _tier(drv, step, sec, "advanced")
    left = [s for s in drv.execute_script(TIERS, step) if s["hidden"]]
    assert not left, (step, left)
    return hid


def test_advanced_rows_open_by_setups_switch_and_a_set_value_stays_in_view(app):
    """Row 3, row 5 (e): every row a step's Basic hides (OPT, SP, BAND, DOSS of full_electronic) is reached by its
    section's Basic / Advanced switch, Setup's own; a row holding a value of yours stays in view in Basic (SMEAR 0.005); with SOC on the Spin-orbit ECP holds
    "INPSOC" and the Starting guess "From scratch"; the first step's k-point mesh box takes each mesh form the
    builder's "Custom…" took (IS ISP, IS1 IS2 IS3, n) and an emptied box is the structure's mesh again."""
    drv, srv = app
    C._open(drv)
    C._click(drv, "#wfb-dialog .wfb-chip[data-template='full_electronic']")
    H.wait(drv, "return window.__maceWfBuilder.state().draft.template === 'full_electronic'", 30)
    _settings(drv, "OPT_1")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.OPT_1 && s.forms.OPT_1", 300)
    for mesh in ("8 16", "4 4 8", "6", ""):
        H.wait(drv, f"return document.querySelector({D.wfb_control('OPT_1', 'k_mesh')!r})", 300)
        drv.execute_script(D.WFB_SET, "OPT_1", "k_mesh", mesh)
        want = "!('k_mesh' in a)" if mesh == "" else f"a.k_mesh === {mesh!r}"
        H.wait(drv, "const s = window.__maceWfBuilder.state(), a = (s.draft.steps.OPT_1 || {}).answers || {}; "
                    f"return !s.formBusy.OPT_1 && {want}", 300)
    _advanced_reached(drv, "OPT_1")
    # the properties steps before SOC is switched on below (their forms follow the SP step)
    for step in ("BAND_3", "DOSS_4"):
        _settings(drv, step)
        H.wait(drv, f"const s = window.__maceWfBuilder.state(); return !s.formBusy[{step!r}] && s.forms[{step!r}]", 300)
        H.wait(drv, f"return document.querySelector('#wfb-dialog .wfb-form[data-step=\"{step}\"] .sf-field')", 300)
        _advanced_reached(drv, step)
    _settings(drv, "SP_2")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && s.forms.SP_2", 300)
    if not (drv.execute_script("return window.__maceWfBuilder.state().forms.SP_2.soc_group") or {}).get("applies"):
        pytest.skip("spin-orbit coupling does not apply to this SP")
    drv.execute_script(D.WFB_SET, "SP_2", "soc", True)
    H.wait(drv, "const s = window.__maceWfBuilder.state(), x = (s.draft.steps.SP_2 || {}).soc || {}; return !s.formBusy.SP_2 && x.soc === true", 300)
    H.wait(drv, f"return document.querySelector({D.wfb_control('SP_2', 'soc_ecp')!r})", 300)
    hid = _advanced_reached(drv, "SP_2")
    assert {"smear", "soc_guess"} <= set(hid.get("soc") or []), hid
    shown = {k: H.wait(drv, "const v = (() => {" + SHOWN.replace("arguments[0]", json.dumps("SP_2"))
                       .replace("arguments[1]", json.dumps(k)) + "})(); return v === null ? null : [v]", 60)[0]
             for k in ("soc_ecp", "soc_guess")}
    assert shown == {"soc_ecp": "INPSOC", "soc_guess": "From scratch"}, shown
    drv.execute_script(D.WFB_SET, "SP_2", "smear", "0.005")
    H.wait(drv, "const s = window.__maceWfBuilder.state(), x = (s.draft.steps.SP_2 || {}).soc || {}; return !s.formBusy.SP_2 && x.smear === 0.005", 300)
    H.wait(drv, f"return document.querySelector({D.wfb_control('SP_2', 'smear')!r})", 300)
    _tier(drv, "SP_2", "soc", "basic")
    left = {s["sec"]: s["hidden"] for s in drv.execute_script(TIERS, "SP_2")}
    assert "smear" not in (left.get("soc") or []) and "soc_guess" in (left.get("soc") or []), left
    assert drv.execute_script(f"return document.querySelector({D.wfb_field('SP_2', 'smear')!r}).offsetParent !== null")
