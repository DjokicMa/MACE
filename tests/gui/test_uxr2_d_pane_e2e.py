"""UXR2-d in the browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium): GUI Setup's Quantum ESPRESSO and LAMMPS
pane and the "next" pane.

- U-032 b: a changed row's line names your value and the default it replaces, "yours" once.
- U-032 d: every row's label is left of its control at 1280x800 and 1920x1080 (no list drawn under its label); a
  closed list is capped at its column, its selected entry whole in its title.
- U-033: Load… of a flat options file: the message is on its own line, at least 300 px wide, inside the pane's
  visible area.
- U-034: CRYSTAL after the suite's Quantum ESPRESSO SP: at most three lines under the grid, one per group; after the
  suite's LAMMPS MD the stop names the row, never "--md-supercell"; Preview is busy and off while it runs.
- U-016 i: the Other pw.x keys table's empty state is one short sentence.

Every expected text is read at test time from the form, ``mace next``'s offers or the product's constants. Runs: the
suite's diamond_opt.cif and hBN.cif, its Quantum ESPRESSO SP and LAMMPS MD of diamond."""
import json
import lzma
import shutil

import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import DIAMOND, HBN, app, changed, code_pane, form  # noqa: F401 (app: fixture)
from test_setup_renderer import pick

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

SUITE = H.REPO_ROOT / "examples" / "suite"
QE_SP = SUITE / "qe" / "2-dense-3d" / "diamond" / "SP"
LMP_MD = SUITE / "lammps" / "2-dense-3d" / "diamond" / "MD"
QE_RUN = "qe/diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo"
MD_RUN = "md/diamond_md_lmp_nvt298p15K_UFF4MOF.log"
NEXT = "#inspector .su-next-pane"


def _field(f, key):
    return next(x for x in f["fields"] if x["key"] == key)


# ------------------------------------------------------------------------------------------- U-032 b
def test_a_changed_row_names_your_value_and_the_default(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    f = code_pane(drv, DIAMOND.name, "qe", "SP")
    fn = _field(f, "method.functional")
    at = next(i for i, c in enumerate(fn["choices"]) if c["offered"] and c["value"] != fn["default"]["value"])
    f = changed(drv, "method.functional", str(at))
    sent = _field(f, "method.functional")["default"]["line"]
    initial = f["layout"]["initial"]["method.functional"]
    line = drv.execute_script("""const r = document.querySelector('#inspector .sf-field[data-key="method.functional"]');
        return [...r.querySelectorAll(':scope > .sf-meta:not(.sf-why)')].map((m) => m.textContent)""")
    assert line == ["%s (default: %s)" % (sent[len("Default "):], initial)], (line, sent, initial)
    word = sent.rsplit(" · ", 1)[1]                     # the source word of your value, as the form sends it
    assert line[0].count(word) == 1 and not line[0].startswith("Default "), line
    U.no_errors(drv)


# ------------------------------------------------------------------------------------------- U-032 d
LEFT = """const out = [];
  for (const r of document.querySelectorAll('#inspector .sf-field, #inspector .su-code-row')) {
    if (r.offsetParent === null) continue;
    const l = r.querySelector(':scope > label'), c = r.querySelector(':scope > .sf-ctl, :scope > select');
    if (!l || !c) continue;
    const a = l.getBoundingClientRect(), b = c.getBoundingClientRect();
    if (!(a.right <= b.left + 1 && a.top < b.bottom && b.top < a.bottom))
      out.push([r.dataset.key || r.dataset.merged || r.dataset.axis || r.className, l.textContent, [a.left, a.top, a.right], [b.left, b.top]]);
  }
  return out"""
LISTS = """const out = [];
  for (const s of document.querySelectorAll('#inspector .sf-field select, #inspector .su-code-row > select')) {
    if (s.offsetParent === null || s.selectedIndex < 0) continue;
    const r = s.closest('.sf-field, .su-code-row'), a = s.getBoundingClientRect(), b = r.getBoundingClientRect();
    if (s.title !== s.options[s.selectedIndex].text || a.right > b.right + 1) out.push([r.dataset.key || r.className, s.title, a.right, b.right]);
  }
  return out"""
ADVANCED = "document.querySelectorAll('#inspector .sf-sec-h .su-tier [data-su-tier=\"advanced\"]').forEach((b) => b.click())"
BASIC = "document.querySelectorAll('#inspector .sf-sec-h .su-tier [data-su-tier=\"basic\"]').forEach((b) => b.click())"


@pytest.mark.parametrize("path, code, calc", [(HBN.name, "qe", "SP"), (DIAMOND.name, "qe", "OPT"), (HBN.name, "lammps", "MD")])
def test_every_row_has_its_label_left_of_its_control(app, path, code, calc):
    drv = app[0]
    for w, h in ((1280, 800), (1920, 1080)):
        U.reset(drv, w, h)
        code_pane(drv, path, code, calc)
        drv.execute_script(ADVANCED)
        H.wait(drv, "return ![...document.querySelectorAll('#inspector .sf-sec[data-su-tier]')].some((s) => s.dataset.suTier === 'basic')", 30)
        drv.execute_script("return new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")
        assert drv.execute_script(LEFT) == [], (w, h, drv.execute_script(LEFT))
        assert drv.execute_script(LISTS) == [], (w, h, drv.execute_script(LISTS))
        drv.execute_script(BASIC)
    U.no_errors(drv)


# ------------------------------------------------------------------------------------------- U-033
BOX = """const s = document.getElementById('su-code-optstate'), r = s.getBoundingClientRect();
  let p = s.parentElement; while (p && !(p.scrollHeight > p.clientHeight + 2 && /auto|scroll/.test(getComputedStyle(p).overflowY))) p = p.parentElement;
  const v = p ? p.getBoundingClientRect() : {top: 0, bottom: innerHeight}, f = document.querySelector('.su-code-foot');
  const bottom = Math.min(v.bottom, f ? f.getBoundingClientRect().top : innerHeight, innerHeight);
  return {text: s.textContent, top: r.top, bottom: r.bottom, width: r.width, view: [Math.max(v.top, 0), bottom]}"""


def test_the_options_message_is_in_view_at_the_pane_s_width(app):
    drv, base, root, *_ = app
    U.reset(drv, 1280, 800)
    (root / "flat.json").write_text(json.dumps({"opt.cell_relax": False}))
    code_pane(drv, DIAMOND.name, "qe", "SP")
    sec = "#inspector .su-code-opts"
    drv.execute_script(f"const s = document.querySelector('{sec}.collapsed'); if (s) s.querySelector('.su-sec-h').click()")
    H.wait(drv, f"return !!document.querySelector('{sec}:not(.collapsed)')", 30)
    drv.execute_script("""const i = document.getElementById('su-code-optname'); i.value = 'flat.json';
        i.dispatchEvent(new Event('input', {bubbles: true}));""")
    drv.execute_script(f"const b = document.querySelector('{sec} [data-cso=\"load\"]'); b.scrollIntoView({{block: 'center'}}); b.click()")
    H.wait(drv, "const s = document.getElementById('su-code-optstate'); return s && s.textContent", 120)
    form(drv)
    drv.execute_script("return new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")
    box = drv.execute_script(BOX)
    assert box["width"] >= 300, box
    assert box["top"] >= box["view"][0] - 1 and box["bottom"] <= box["view"][1] + 1, box
    U.no_errors(drv)


# ------------------------------------------------------------------------------------------- U-016 i
def test_the_pw_keys_table_says_none_set_in_one_sentence(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    f = code_pane(drv, DIAMOND.name, "qe", "SP")
    sec = next(s for s in f["layout"]["sections"] if s["id"] == "pw_keys")
    drv.execute_script("const t = document.querySelector('#inspector .sf-sec[data-sec=\"pw_keys\"] [data-su-tier=\"advanced\"]'); if (t) t.click()")
    text = H.wait(drv, "const p = document.querySelector('#inspector .sf-sec[data-sec=\"pw_keys\"] .sf-ktable > .sf-meta');"
                       " return p && p.offsetParent !== null && p.textContent", 30)
    label = sec["label"]
    assert text == "No %s set." % (label[0].lower() + label[1:]), (text, label)
    drv.execute_script("const t = document.querySelector('#inspector .sf-sec[data-sec=\"pw_keys\"] [data-su-tier=\"basic\"]'); if (t) t.click()")
    U.no_errors(drv)


# ------------------------------------------------------------------------------------------- U-034
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("uxr2_d_next")
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG="none")
    root = a[2]
    try:
        for src, rel in ((QE_SP, "qe"), (LMP_MD, "md")):
            (root / rel).mkdir()
            for f in src.iterdir():
                if f.suffix == ".xz":
                    (root / rel / f.name[:-3]).write_bytes(lzma.decompress(f.read_bytes()))
                else:
                    shutil.copyfile(f, root / rel / f.name)
        for p in (QE_RUN, MD_RUN):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 60, p)
        yield a
    finally:
        U.stop_app(a)


def _next(drv, path):
    drv.execute_script("try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.'))"
                       ".forEach((k) => localStorage.removeItem(k)); } catch (e) {}")
    drv.execute_script("window.__mace.run('explorer.setup', {path: arguments[0]})", path)
    H.wait(drv, "const s = document.querySelector('#su-code-name'); return !!s && s.options.length > 1", 120)
    pick(drv, "#su-code-name", "crystal")
    H.wait(drv, f"return !!document.querySelector('{NEXT} [data-cs-calc]')", 60)
    # the command of the answers on screen has come back: the launch is on, or off with a reason
    H.wait(drv, f"""const w = document.querySelector('{NEXT} #su-code-why'), c = document.querySelector('{NEXT} .su-code-cmd');
        const s = document.getElementById('su-code-status'); return !!c && (!!w || (!!s && s.textContent.includes('matches')))""", 180)


GRAYED = f"return [...document.querySelectorAll('{NEXT} .su-code-grayed')].map((p) => p.textContent)"


def test_the_next_pane_lists_one_line_per_group(runs):
    from mace import codes
    from mace.codes import next as code_next
    drv, base, root, *_ = runs
    U.reset(drv, 1280, 800)
    _next(drv, QE_RUN)
    default = codes.code_or_default(None)
    rows = [r for r in code_next.offers(root / QE_RUN) if r["code"] == default and r["kind"]]
    drawn = {k: (text, title, d) for k, text, title, d in drv.execute_script(
        f"return [...document.querySelectorAll('{NEXT} [data-cs-calc]')].map((b) => [b.dataset.csCalc, b.textContent, b.title, b.getAttribute('aria-disabled')])")}
    lines = drv.execute_script(GRAYED)
    assert any(d == "true" for _, _, d in drawn.values()) and len(lines) <= 3, lines
    groups = {}
    for r in rows:                                      # the kinds of each group in mace next's order
        if r["kind"] in drawn and drawn[r["kind"]][2] == "true" and r.get("group"):
            groups.setdefault(r["group"], []).append(drawn[r["kind"]][0])
    assert groups, rows
    for g, ks in groups.items():
        line = next((x for x in lines if x.startswith(g + ": ")), None)
        assert line is not None and line[len(g) + 2:].split(", ") == ks, (g, ks, lines)
    # each cell keeps its own reason as its tooltip
    for r in rows:
        if r["kind"] in drawn and drawn[r["kind"]][2] == "true":
            assert drawn[r["kind"]][1] == (r["short"] or r["reason"]), (r["kind"], drawn[r["kind"]], r)
    U.no_errors(drv)


def test_the_md_supercell_stop_names_the_row(runs):
    from mace.gui import code_setup
    drv, *_ = runs
    U.reset(drv, 1280, 800)
    _next(drv, MD_RUN)
    why = H.wait(drv, f"const w = document.querySelector('{NEXT} #su-code-why'); return w && w.textContent", 60)
    text = drv.execute_script(f"return document.querySelector('{NEXT}').textContent")
    assert "--md-supercell" not in text, text
    assert why.endswith('Set "%s" above to Use to run on it.' % code_setup.HANDOFF_ROWS["md_supercell"]), why
    U.no_errors(drv)


def test_preview_is_busy_while_it_runs(runs):
    drv, *_ = runs
    U.reset(drv, 1280, 800)
    _next(drv, QE_RUN)
    drv.execute_script(f"const b = document.querySelector('{NEXT} [data-cs-calc=\"SP\"]'); if (b) b.click()")
    H.wait(drv, "const b = document.querySelector('[data-nx=preview]'); return !!b && !b.disabled", 120)
    got = drv.execute_script("""document.querySelector('[data-nx=preview]').click();
        const b = document.querySelector('[data-nx=preview]'), s = document.getElementById('su-code-status');
        return {disabled: b.disabled, busy: b.getAttribute('aria-busy'), status: s && s.textContent}""")
    assert got == {"disabled": True, "busy": "true", "status": "Writing the preview…"}, got
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && s.textContent !== 'Writing the preview…' && s.textContent", 300)
    assert status.startswith("Preview of "), status
    assert drv.execute_script("const b = document.querySelector('[data-nx=preview]'); return !b.disabled && !b.hasAttribute('aria-busy')")
    U.no_errors(drv)
