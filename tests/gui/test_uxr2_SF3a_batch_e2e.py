"""UXR2-SF3a: Batch Setup draws Setup's one form, in a real browser (MACE_GUI_BROWSER picks it; Firefox by default).

* Row 1 (U-022, PX-F2): step 2 of a CRYSTAL batch and the per-file Override dialog draw the representative file's
  mace.optionform/1 document with schema_form.js; the plan body the page posts for the suite's six CIFs (SP, PBE0,
  one tolerance; one file's Functional; one SOC route) is the body the batch rows posted, and the six written
  options files and batch.json are the files that body writes through the API.
* Row 2 (U-051): "Post-HF", D2 with HSE06 and gCP with POB-TZVP-REV2 are drawn disabled with their reason; a plan that
  holds one is refused with the label, the choice and the reason.
* Row 4 (U-052 to U-054): the folder name follows the calculation until edited; the summary names labels; "differs
  from the default deck in N lines"; step 4 is "Write" and its button "Write 6 Inputs"; the folder note names the
  batch folder.
* Row 7: hBN, polyacetylene and EC start at their detected kind; their options carry no dimensionality key and their
  decks are SLAB, POLYMER and MOLECULE.
* Themes: axe and the contrast sweep on step 2 in Light and Dark; no color literal in the batch pane's script."""
import hashlib
import json
import re
import shutil

import pytest

import guiharness as H
import p4util as U
from test_setup_soc_api import HFO_CIF, PBTE_CIF, SOC_READY

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

B = "#batch-host "
SIX = ("diamond", "hBN", "LiF", "MgO", "NaCl", "Si")
SUITE = H.REPO_ROOT / "examples" / "suite"
DIMS = {"hBN.cif": (SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif", "SLAB"),
        "polyacetylene.cif": (SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif", "POLYMER"),
        "EC_opt.cif": (SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif", "MOLECULE")}
# every batch/plan body the page posts (fetch keeps the window as its receiver: Firefox runs this script apart)
HOOK = """if (!window.__bodies) { window.__bodies = []; const f = window.fetch;
  window.fetch = function (u, o) { try { if (String(u && u.url || u).includes('batch/plan') && o && o.body) window.__bodies.push(JSON.parse(o.body)); } catch (e) { /* not JSON */ }
    return f.apply(window, arguments); }; }
  window.__bodies.length = 0"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sf3a")
    root = H.examples_copy(tmp)
    d = root / "cifs"
    d.mkdir()
    for n in SIX:
        shutil.copy2(H.EXAMPLES / "structures" / f"{n}.cif", d)
    s = root / "soc"
    s.mkdir()
    (s / "PbTe.cif").write_text(PBTE_CIF)
    (s / "HfO.cif").write_text(HFO_CIF)
    k = root / "kinds"
    k.mkdir()
    for n, (p, _) in DIMS.items():
        shutil.copyfile(p, k / n)
    a = U.start_app(tmp, root=root)
    try:
        yield a, root
    finally:
        U.stop_app(a)


def js(drv, code, *a):
    return drv.execute_script(code, *a)


def row(key, dialog=False):
    scope = "[...document.querySelectorAll('dialog[open]')].pop()" if dialog else f"document.querySelector('{B.strip()}')"
    return f"({scope} || null)?.querySelector('.sf-field[data-key=\"{key}\"]')"


def pick(drv, key, pattern, dialog=False):
    """Pick the entry of the form's list ``key`` whose words match ``pattern`` (as a user does); its value."""
    got = js(drv, f"""const r = {row(key, dialog)}, s = r && r.querySelector('select'); if (!s) return null;
        const o = [...s.options].find((x) => new RegExp(arguments[0]).test(x.textContent) && !x.disabled);
        if (!o) return null; s.value = o.value; s.dispatchEvent(new Event('change', {{bubbles: true}})); return o.textContent""", pattern)
    assert got, f"no entry {pattern} in {key}"
    return re.sub(r"^\d+ - ", "", got)


def open_batch(drv, folder, n, calc=None):
    js(drv, HOOK)
    js(drv, f"window.__mace.run('explorer.batch', {{dir: '{folder}'}})")
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=rows] tbody tr').length === {n}", 120)
    if calc:
        js(drv, f"const s = document.querySelector('{B}[data-b=calc]'); s.value = '{calc}'; s.dispatchEvent(new Event('change', {{bubbles: true}}))")
    js(drv, f"document.querySelector('{B}[data-go=\"settings\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=cry-form] .sf-field')", 300)


def preview(drv, n):
    js(drv, f"document.querySelector('{B}[data-go=\"preview\"]').click()")
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=plan] tbody tr').length === {n} && !window.__mace.doc().batch.planning", 900)


def write(drv, name):
    js(drv, f"document.querySelector('{B}[data-go=\"write\"]').click()")
    el = drv.find_element("css selector", f"{B}[data-b=name]")
    el.clear()
    el.send_keys(name)
    js(drv, f"document.querySelector('{B}[data-act=write]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=commands]')", 600)


def last_body(drv):
    b = dict(js(drv, "return window.__bodies[window.__bodies.length - 1]"))
    b.pop("batch_id", None)
    return b


def files(d, name):
    out = {}
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".sh", ".d12"):
            t = p.read_text()
            if p.name == "batch.json":
                j = json.loads(t)
                j.pop("created_at", None)
                t = json.dumps(j, sort_keys=True)
            out[p.relative_to(d).as_posix()] = hashlib.sha256(t.replace(name, "NAME").encode()).hexdigest()
    return out


def _done(base, r):
    """A task route's answer (the request waits for the task: "wait"): (status, result)."""
    st, _, body = r
    if st == 202:
        st, _, body = U.req(base, f"api/tasks/{body['task']['id']}/result", timeout=900)
    return st, body


def api_batch(a, body, name):
    """The rows' body through the API (plan, then write): the files it writes are the batch's reference."""
    base = a[1]
    st, r = _done(base, U.req(base, "api/batch/plan", data={**body, "wait": 600}, timeout=900))
    assert st == 200, r
    st, w = _done(base, U.req(base, "api/batch/write", data={"batch_id": r["batch_id"], "name": name, "wait": 600}, timeout=900))
    assert st == 200, w


# the body the batch rows posted for these edits ($BASE's batch/panel.js: the CLI's heads, nothing else)
def rows_body(files_, calc, answers, overrides=None, patches=None, rep=None):
    return {"folder": files_[0].split("/")[0], "files": files_, "calc": calc, "template_answers": answers,
            "template_patches": patches or {}, "overrides": overrides or {}, "override_patches": {},
            "representative": rep or files_[0]}


def test_the_six_cif_batch_posts_the_rows_body_and_writes_the_same_files(app):
    a, root = app
    drv = a[0]
    U.reset(drv)
    open_batch(drv, "cifs", 6, "SP")
    assert pick(drv, "functional", r"^(\d+ - )?PBE0$") == "PBE0"
    tol = js(drv, f"""const r = {row('tolerance')}; return r ? [...r.querySelector('select').options].map((o) => o.textContent) : null""")
    picked = pick(drv, "tolerance", "Tight")
    head = next(o for o in js(drv, "return window.__mace.doc().batch.result.optionform.fields.find((f) => f.key === 'tolerance').choices")
                if o["label"] == re.sub(r" \(.*\)$", "", picked) or picked.startswith(o["label"]))["value"]
    files_ = js(drv, "return [...window.__mace.doc().batch.selected]")
    preview(drv, 6)
    want = rows_body(files_, "SP", {"functional": "PBE0", "tolerance": head})
    assert last_body(drv) == want, (tol, last_body(drv))
    # one file's Functional in the Override dialog: the same document, that file's values over the batch's
    js(drv, f"document.querySelector('{B}[data-override=\"cifs/NaCl.cif\"]').click()")
    H.wait(drv, f"return !!{row('functional', True)}", 60)
    assert pick(drv, "functional", r"^(\d+ - )?PBE$", dialog=True) == "PBE"
    js(drv, "[...[...document.querySelectorAll('dialog[open]')].pop().querySelectorAll('button')].find((b) => /Apply Override/.test(b.textContent)).click()")
    H.wait(drv, "const b = window.__mace.doc().batch; return !!b.overrides['cifs/NaCl.cif'] && b.plan && !b.planning", 900)
    # the closed dialog keeps no form: back in step 2 no id of the page repeats (its form draws the same ids)
    js(drv, f"document.querySelector('{B}[data-go=\"settings\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=cry-form] .sf-field')", 300)
    assert js(drv, """const m = {}; for (const e of document.querySelectorAll('[id]')) m[e.id] = (m[e.id] || 0) + 1;
        return Object.keys(m).filter((k) => m[k] > 1)""") == []
    preview(drv, 6)
    want = rows_body(files_, "SP", {"functional": "PBE0", "tolerance": head}, {"cifs/NaCl.cif": {"functional": "PBE"}})
    assert last_body(drv) == want, last_body(drv)
    write(drv, "batch_page")
    api_batch(a, want, "batch_api")
    page, ref = files(root / "cifs" / "batch_page", "batch_page"), files(root / "cifs" / "batch_api", "batch_api")
    # the six decks, and the options files as the batch groups them (one per set of answers, and the template)
    assert len([k for k in page if k.startswith("decks/")]) == 6 and "options/template.json" in page, page
    assert page == ref, (page, ref)
    U.no_errors(drv)


def test_one_soc_route_posts_the_rows_body(app):
    drv = app[0][0]
    U.reset(drv)
    open_batch(drv, "soc", 2, "SP")
    js(drv, "Object.assign(window.__mace.doc().batch.answers, arguments[0])", SOC_READY)
    js(drv, f"{row('soc')}.querySelector('input[type=checkbox]').click()")
    H.wait(drv, f"const r = {row('soc_ecp')}; return !!r && !r.hidden && [...r.querySelectorAll('option')].some((o) => /refused for Hf in 1 of 2 files/.test(o.textContent))", 120)
    note = js(drv, f"return {row('soc_ecp')}.textContent")
    assert "Hf: CRYSTAL's internal STUTSC for Hf is not the published ECP60MDF" in note, note
    pick(drv, "soc_ecp", "STUTSC")
    assert js(drv, "return window.__mace.doc().batch.patches") == {"soc": True, "soc_ecp": "stutsc"}
    files_ = js(drv, "return [...window.__mace.doc().batch.selected]")
    preview(drv, 2)
    assert last_body(drv) == rows_body(files_, "SP", dict(SOC_READY), patches={"soc": True, "soc_ecp": "stutsc"})
    U.no_errors(drv)


def test_grayed_choices_are_disabled_with_their_reason_and_a_plan_with_one_is_refused(app):
    drv = app[0][0]
    U.reset(drv)
    open_batch(drv, "cifs", 6)
    js(drv, "const b = window.__mace.doc().batch; b.selected = new Set(['cifs/MgO.cif']); b.rep = 'cifs/MgO.cif'; b.formFor = null")
    js(drv, f"document.querySelector('{B}[data-go=\"pick\"]').click()")
    js(drv, f"document.querySelector('{B}[data-go=\"settings\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=cry-form] .sf-field')", 300)
    off = js(drv, """return Object.fromEntries(['method', 'dispersion_form', 'gcp'].map((k) => {
        const r = document.querySelector(`#batch-host .sf-field[data-key="${k}"]`); if (!r) return [k, null];
        return [k, [...r.querySelectorAll('option')].filter((o) => o.disabled && o.value !== '').map((o) => [o.textContent, o.title])]; }))""")
    assert any("Post-HF" in t and "not available yet" in w for t, w in off["method"]), off
    assert any(re.search(r"\bD2\b", t) and "HSE06" in w for t, w in off["dispersion_form"] or []), off
    assert any("gCP" in t and "POB-TZVP-REV2" in w for t, w in off["gcp"] or []), off
    # the grays follow the batch's answers: with PBE0 picked, D2 is offered (CRYSTAL23 refuses it with HSE06 only)
    pick(drv, "functional", r"^(\d+ - )?PBE0$")
    H.wait(drv, """const r = document.querySelector('#batch-host .sf-field[data-key="dispersion_form"]');
        const o = r && [...r.querySelectorAll('option')].find((x) => /\\bD2\\b/.test(x.textContent));
        return !!o && !o.disabled""", 300)
    line = js(drv, """return document.querySelector('#batch-host .sf-field[data-key="dispersion_form"]').textContent""")
    assert "with HSE06" not in line, line
    # a plan that holds one anyway (a body written by hand): refused with the label, the choice and the reason
    js(drv, "window.__mace.doc().batch.answers.method = 'Post-HF'")
    js(drv, f"document.querySelector('{B}[data-go=\"preview\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[role=alert]')", 600)
    said = js(drv, f"return document.querySelector('{B}[role=alert]').textContent")
    assert said.startswith("Method type: Post-HF is not available yet."), said


def test_batch_words(app):
    a, root = app
    drv = a[0]
    U.reset(drv)
    open_batch(drv, "cifs", 6, "SP")
    assert js(drv, f"return [...document.querySelectorAll('{B}.bat-steps button')].map((b) => b.textContent)")[3] == "4 · Write"
    pick(drv, "functional", r"^(\d+ - )?PBE0$")
    H.wait(drv, f"return /^2 changed: /.test(document.querySelector('{B}[data-part=changed]').textContent)", 30)
    said = js(drv, f"return document.querySelector('{B}[data-part=changed]').textContent")
    assert said == "2 changed: Calculation = Single Point (SP), Functional = PBE0", said
    preview(drv, 6)
    cells = js(drv, f"return [...document.querySelectorAll('{B}[data-part=plan] tbody tr')].map((r) => r.children[3].textContent)")
    assert all(re.fullmatch(r"differs from the default deck in \d+ lines?", c) for c in cells), cells
    js(drv, f"document.querySelector('{B}[data-go=\"write\"]').click()")
    name = js(drv, f"return document.querySelector('{B}[data-b=name]').value")
    assert name.startswith("batch_SP_"), name
    assert js(drv, f"return document.querySelector('{B}[data-act=write]').textContent") == "Write 6 Inputs"
    assert js(drv, f"return document.querySelector('{B}[data-part=where]').textContent") == \
        f"In cifs/{name}/: options/, decks/, commands.sh and batch.json"
    # the name follows the calculation until it is edited
    js(drv, f"document.querySelector('{B}[data-go=\"pick\"]').click()")
    js(drv, f"const s = document.querySelector('{B}[data-b=calc]'); s.value = 'FREQ'; s.dispatchEvent(new Event('change', {{bubbles: true}}))")
    js(drv, f"document.querySelector('{B}[data-go=\"settings\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=cry-form] .sf-field')", 300)
    preview(drv, 6)
    js(drv, f"document.querySelector('{B}[data-go=\"write\"]').click()")
    assert js(drv, f"return document.querySelector('{B}[data-b=name]').value").startswith("batch_FREQ_")
    el = drv.find_element("css selector", f"{B}[data-b=name]")
    el.clear()
    el.send_keys("mine")
    js(drv, f"document.querySelector('{B}[data-go=\"preview\"]').click()")
    H.wait(drv, "return !window.__mace.doc().batch.planning", 600)
    js(drv, f"document.querySelector('{B}[data-act=plan]').click()")
    H.wait(drv, "const b = window.__mace.doc().batch; return b.plan && !b.planning", 600)
    js(drv, f"document.querySelector('{B}[data-go=\"write\"]').click()")
    assert js(drv, f"return document.querySelector('{B}[data-b=name]').value") == "mine"
    U.no_errors(drv)


def test_the_three_kinds_start_detected_and_write_slab_polymer_and_molecule(app):
    a, root = app
    drv = a[0]
    U.reset(drv)
    js(drv, HOOK)
    js(drv, "window.__mace.run('explorer.batch', {dir: 'kinds'})")
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=rows] tbody tr').length === 3", 120)
    for n, (_, kind) in DIMS.items():
        js(drv, "const b = window.__mace.doc().batch; b.rep = arguments[0]; b.formFor = null", f"kinds/{n}")
        js(drv, f"document.querySelector('{B}[data-go=\"settings\"]').click()")
        H.wait(drv, f"return !!document.querySelector('{B}[data-part=cry-form] .sf-field') && window.__mace.doc().batch.formFor && window.__mace.doc().batch.formFor.startsWith('kinds/{n}')", 300)
        line = js(drv, f"return {row('dimensionality')}.textContent")
        assert "detected from the structure" in line and kind in line.upper(), (n, line)
        js(drv, f"document.querySelector('{B}[data-go=\"pick\"]').click()")
    js(drv, f"document.querySelector('{B}[data-go=\"settings\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=cry-form] .sf-field')", 300)
    preview(drv, 3)
    assert "dimensionality" not in last_body(drv)["template_answers"]
    write(drv, "batch_kinds")
    out = root / "kinds" / "batch_kinds"
    for p in (out / "options").glob("*.json"):
        assert "dimensionality" not in json.loads(p.read_text()), p
    decks = {p.name: p.read_text() for p in (out / "decks").glob("*.d12")}
    for n, (_, kind) in DIMS.items():
        d = next(t for k, t in decks.items() if k.startswith(n.split(".")[0].split("_")[0]))
        assert d.splitlines()[1].strip() == kind, (n, d.splitlines()[:3])


CONTRAST = """const host = document.querySelector(arguments[0]); const out = [];
  const c = document.createElement('canvas'); c.width = c.height = 1; const g = c.getContext('2d', {willReadFrequently: true});
  const rgba = (css) => { g.clearRect(0, 0, 1, 1); g.fillStyle = '#000'; g.fillStyle = css; g.fillRect(0, 0, 1, 1); return [...g.getImageData(0, 0, 1, 1).data]; };
  const lum = (p) => { const f = (x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(p[0]) + 0.7152 * f(p[1]) + 0.0722 * f(p[2]); };
  for (const e of host.querySelectorAll('*')) {
    if (!e.offsetParent || e.closest('[disabled], [aria-disabled=true], option')) continue;
    const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()); if (!own) continue;
    let b = e, bg = null;
    while (b) { const v = getComputedStyle(b).backgroundColor; const px = rgba(v); if (px[3] === 255 && v !== 'transparent') { bg = px; break; } b = b.parentElement; }
    bg = bg || [255, 255, 255, 255];
    const st = getComputedStyle(e), fg = rgba(st.color), a = lum(fg), z = lum(bg), r = (Math.max(a, z) + 0.05) / (Math.min(a, z) + 0.05);
    const large = parseFloat(st.fontSize) >= 24 || (parseFloat(st.fontSize) >= 18.66 && Number(st.fontWeight) >= 700);
    if (r < (large ? 3 : 4.5)) out.push([e.tagName, e.className, e.textContent.trim().slice(0, 40), Math.round(r * 100) / 100]);
  }
  return out"""


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_step_two_passes_axe_and_the_contrast_sweep(app, theme):
    from test_a11y_e2e import _axe
    drv = app[0][0]
    U.reset(drv)
    js(drv, "window.__mace.settings.set('theme', arguments[0])", theme)
    open_batch(drv, "cifs", 6, "SP")
    assert js(drv, CONTRAST, "#batch-host") == []
    assert _axe(drv, f"batch-{theme}", [["#batch-host"]]) == []


def test_no_color_literal_in_the_batch_pane():
    text = (H.REPO_ROOT / "mace" / "gui" / "static" / "js" / "batch" / "panel.js").read_text()
    found = re.findall(r"#[0-9a-fA-F]{3,8}\b(?![\w-])|\brgba?\(|\bhsla?\(", text)
    assert found == [], found
