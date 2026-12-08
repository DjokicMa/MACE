"""Build › Molecule › Sketch Molecule… (BUILDER §15.2 molecule.sketch, BK86-BK88, BK109; RB8): the panel
lazy/builder_sketch.js on the real `mace gui` child process, in Firefox and in Chromium.

Two servers: one with the Ketcher stub (tests/gui/data/ketcher_stub/, finished as the bundle by
mace.builder.ketcher.finish_bundle, so MACE's real host page and host script run in the frame) installed as the
`ketcher` asset in its own XDG_DATA_HOME; one without it, whose `ketcher` setup hook (the stub's test kinds
module) installs the stub, so Set Up Ketcher… runs end to end without a download.

Sources of the expected values (V2):
- the frame's policy: mace.gui.builder_routes.ASSET_CSP as PB-A4 froze it, compared header for header; the
  sandbox attribute: the DOM; the frame's own origin ("null"): the frame itself;
- atom counts and formulas: counted here with RDKit (AddHs, CalcMolFormula) from the stub's benzene molfile and
  from the SMILES typed in, never through the kind;
- the license line: the setup route's own 409 answer; the version, sizes and frame query: mace.builder.ketcher;
- the budget: 20 × 1024 bytes gzip -9, read from tests/gui/test_builder_entry_e2e.py (BK88);
- the fit and Esc rules: tests/gui/test_builder_entry_e2e.py's.
The kind needs RDKit (it is grayed without it), so the file skips where RDKit is missing.
"""
import gzip
import http.client
import importlib.util
import json
import os
import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

GUI_DIR = Path(__file__).resolve().parent
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
STUB = GUI_DIR / "data" / "ketcher_stub"
KID = "molecule.sketch"
CID = "build.molecule.sketch"
DLG = "document.getElementById('builder-molecule.sketch')"
FRAME = DLG + ".querySelector('iframe.bsk-frame')"
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"


def _stub():
    spec = importlib.util.spec_from_file_location("ketcher_stub_kinds", STUB / "ketcher_stub_kinds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rdkit():
    return pytest.importorskip("rdkit.Chem")


def counted(text, smiles=False):
    """(formula, atoms with hydrogens) by RDKit alone."""
    Chem = _rdkit()
    from rdkit.Chem import rdMolDescriptors
    mol = Chem.AddHs(Chem.MolFromSmiles(text) if smiles else Chem.MolFromMolBlock(text))
    return rdMolDescriptors.CalcMolFormula(mol), mol.GetNumAtoms()


def stub_benzene():
    """The stub's benzene molfile, read from its script (the e2e's drawing)."""
    src = (STUB / "static" / "js" / "ketcher_stub.js").read_text()
    body = re.search(r'var BENZENE = ("(?:[^"\\]|\\.)*"(?:\s*\+\s*"(?:[^"\\]|\\.)*")*);', src).group(1)
    return "".join(json.loads(p) for p in re.findall(r'"(?:[^"\\]|\\.)*"', body))


SUB = "₀₁₂₃₄₅₆₇₈₉"


def subs(formula):
    return re.sub(r"\d", lambda m: SUB[int(m.group(0))], formula)


@pytest.fixture(scope="module")
def servers(tmp_path_factory):
    _rdkit()
    tmp = tmp_path_factory.mktemp("bldsketch")
    common = dict(MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2")
    with_data, without_data = tmp / "data-with", tmp / "data-without"
    _stub().install(with_data / "mace-tool" / "builder" / "ketcher")
    p1, b1, _ = H.start_server(H.examples_copy(tmp / "a"), tmp / "xdg-a", XDG_DATA_HOME=str(with_data), **common)
    p2, b2, _ = H.start_server(H.examples_copy(tmp / "b"), tmp / "xdg-b", XDG_DATA_HOME=str(without_data),
                               MACE_GUI_TEST_HOOKS="1", MACE_GUI_TEST_BUILDER_KINDS="ketcher_stub_kinds",
                               PYTHONPATH=str(STUB), **common)
    yield {"with": b1, "without": b2, "with_data": with_data, "without_data": without_data}
    for p in (p1, p2):
        p.terminate()
        p.wait(timeout=15)


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)), None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, servers):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    drv.__base = None
    try:
        yield drv
    finally:
        drv.quit()


def _page(drv, base):
    drv.switch_to.default_content()
    if drv.__base != base:
        H.load(drv, base)
        drv.__base = base
    drv.execute_script(CLEAR)
    U.reset(drv)
    H.wait(drv, f"return window.__mace.commands.some((c) => c.id === '{CID}')", 60)
    return drv


@pytest.fixture
def page(browser, servers):
    return _page(browser, servers["with"])


@pytest.fixture
def bare(browser, servers):
    return _page(browser, servers["without"])


def run(drv):
    drv.execute_script("window.__mace.run(arguments[0])", CID)


def opened(drv, mode, timeout=60):
    H.wait(drv, f"const d = {DLG}; return d && d.open && !!d.__bp && d.dataset.sketchMode === arguments[0]"
                + (" && d.dataset.sketch === 'ready'" if mode == "ketcher" else ""), timeout, mode)


def st(drv, expr):
    return drv.execute_script(f"const d = {DLG}, s = d.__sketch, b = d.__bp; return {expr}")


def fresh(drv, timeout=90):
    try:
        H.wait(drv, f"const b = {DLG}.__bp; return b && b.el.querySelector('.bp-view').dataset.state === 'fresh'", timeout)
    except AssertionError as e:
        seen = st(drv, """{state: b.el.querySelector('.bp-view').dataset.state, hint: b.el.querySelector('.bp-hint').textContent,
            refusals: [...d.querySelectorAll('.bld-field-refusal, .bld-refusals li')].map((x) => x.textContent).filter(Boolean),
            errors: s.errors, value: s.value.slice(0, 80)}""")
        raise AssertionError(f"{e}; the panel: {seen}") from None


def in_frame(drv, script, *args):
    drv.switch_to.frame(drv.execute_script(f"return {FRAME}"))
    try:
        return drv.execute_script(script, *args)
    finally:
        drv.switch_to.default_content()


def create(drv):
    before = drv.execute_script("return window.__mace.docs().length")
    drv.execute_script(f"{DLG}.querySelector('.bld-go').click()")
    H.wait(drv, "return window.__mace.docs().length === arguments[0]", 90, before + 1)
    # the periodicity as the Build menu reads it (builder_manifest.js periodicityOf): 0 for a molecule
    return drv.execute_script("""const s = window.__mace.doc().structure;
        return [s.numbers.length, s.symbols.slice().sort().join(' '), !s.cell ? 0 : Array.isArray(s.pbc) ? s.pbc.filter(Boolean).length : 3]""")


def close(drv):
    drv.execute_script(f"const d = {DLG}; if (d && d.open) d.querySelector('[data-close]').click()")
    H.wait(drv, f"const d = {DLG}; return !d || !d.open", 10)


def _raw(base, path):
    u = urlsplit(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
    c.request("GET", u.path + path)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, body


def symbols_of(formula):
    out = []
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        out += [el] * int(n or 1)
    return " ".join(sorted(out))


# ---------------------------------------------------------------- with Ketcher (the stub)

def test_the_panel_loads_on_use_and_frames_ketcher_in_a_sandbox(page, servers):
    from mace.builder import ketcher
    from mace.gui import builder_routes
    drv = page
    loaded = "return performance.getEntriesByType('resource').some((e) => /lazy\\/builder_sketch\\.js/.test(e.name))"
    assert not drv.execute_script(loaded)                              # BK87: not before its first use
    run(drv)
    opened(drv, "ketcher")
    assert drv.execute_script(loaded)
    assert st(drv, "d.dataset.panel") == "builder_sketch"
    attrs = drv.execute_script(f"const f = {FRAME}; return [f.getAttribute('sandbox'), [...f.sandbox], f.getAttribute('src')]")
    assert attrs[0] == "allow-scripts" and attrs[1] == ["allow-scripts"], attrs          # never allow-same-origin
    src = attrs[2]
    path, _, query = src.partition("?")
    assert query == ketcher.FRAME_QUERY
    assert path.endswith(f"/{ketcher.HOST_PAGE}") and path.startswith("builder-assets/ketcher/")
    st_, h, body = _raw(servers["with"], path)
    assert st_ == 200
    assert body == (servers["with_data"] / "mace-tool" / "builder" / "ketcher" / ketcher.HOST_PAGE).read_bytes()
    u = urlsplit(servers["with"])
    cap_path = path[: -len(ketcher.HOST_PAGE)]
    assert h["content-security-policy"] == builder_routes.ASSET_CSP.format(connect=f"{u.netloc}{u.path}{cap_path}")
    assert "set-cookie" not in h and h["access-control-allow-origin"] == "null" and h["x-content-type-options"] == "nosniff"
    # inside the frame: an opaque origin, and Ketcher's storage answered by the host script's stand-in
    assert in_frame(drv, "return [self.origin, window.__stubStored(), typeof window.ketcher.getMolfile]") == ["null", "1", "function"]
    assert st(drv, "s.errors") == []
    # the Molfile field is carried, not shown; the pane says what to do
    assert st(drv, "getComputedStyle(d.querySelector('.sf-field[data-key=\"sketch.molfile\"]')).display") == "none"
    assert st(drv, "b.el.querySelector('.bp-hint').textContent") == "Draw a molecule to see it in 3D"
    close(drv)
    U.no_errors(drv)


@pytest.mark.guismoke
def test_a_drawn_molecule_previews_and_creates_what_it_shows(page):
    drv = page
    mol = stub_benzene()
    formula, n = counted(mol)
    run(drv)
    opened(drv, "ketcher")
    in_frame(drv, "document.getElementById('stub-benzene').click()")
    fresh(drv)
    assert st(drv, "b.atoms") == n
    assert subs(formula) in st(drv, "b.el.querySelector('.bld-readout').textContent")
    assert st(drv, "s.value") == mol
    assert create(drv) == [n, symbols_of(formula), 0]                   # 0D
    # the last sketch is kept and drawn again in the frame
    run(drv)
    opened(drv, "ketcher")
    H.wait(drv, f"return {DLG}.__sketch.taken >= 2", 30)
    assert in_frame(drv, "return window.__stubText()") == mol
    close(drv)
    U.no_errors(drv)


def test_messages_from_elsewhere_or_of_another_shape_change_nothing(page):
    from mace.builder import ketcher
    drv = page
    mol = stub_benzene()
    run(drv)
    opened(drv, "ketcher")
    in_frame(drv, "document.getElementById('stub-benzene').click()")
    fresh(drv)
    seen, taken, runs = st(drv, "[s.seen, s.taken, b.runs]")
    want = st(drv, "s.wanted")
    good = {"mace": ketcher.PROTOCOL, "op": "molfile", "id": want, "molfile": "CCO"}
    # another window (the page itself), with the right shape
    drv.execute_script("window.postMessage(arguments[0], '*')", good)
    # another frame with the same opaque origin ("null"): a second copy of the host page
    drv.execute_script(f"""const f = document.createElement('iframe'); f.id = 'bsk-other'; f.setAttribute('sandbox', 'allow-scripts');
        f.src = {FRAME}.getAttribute('src'); document.body.appendChild(f);""")
    H.wait(drv, f"return {DLG}.__sketch.seen >= arguments[0]", 30, seen + 2)          # its "ready", dropped
    drv.switch_to.frame(drv.find_element("id", "bsk-other"))
    H.wait(drv, "return !!window.__stubPost", 30)
    drv.execute_script("window.__stubPost(arguments[0])", good)
    drv.switch_to.default_content()
    # this panel's own frame, with other shapes, a stale id and a text over the cap
    bad = [{**good, "molfile": 5}, [good], {**good, "mace": "sketch/2"}, {**good, "id": want + 100}, "CCO",
           {**good, "molfile": "C" * (ketcher.MAX_TEXT + 1)}, {**good, "op": "eval"}]
    in_frame(drv, "arguments[0].forEach((m) => window.__stubPost(m))", bad)
    H.wait(drv, f"return {DLG}.__sketch.seen >= arguments[0]", 30, seen + 3 + len(bad))
    assert st(drv, "[s.taken, s.value, b.runs]") == [taken, mol, runs]
    drv.execute_script("document.getElementById('bsk-other').remove()")
    close(drv)


def test_paste_puts_a_smiles_into_the_drawing(page):
    drv = page
    formula, n = counted("CCO", smiles=True)
    run(drv)
    opened(drv, "ketcher")
    drv.execute_script(f"{DLG}.querySelector('.bsk-paste').click()")
    H.wait(drv, "const d = document.getElementById('bsk-paste-dlg'); return d && d.open", 10)
    drv.execute_script("const t = document.getElementById('bsk-paste-text'); t.value = 'CCO'; document.querySelector('#bsk-paste-dlg [data-r=\"yes\"]').click()")
    H.wait(drv, "return !document.getElementById('bsk-paste-dlg').open", 10)
    fresh(drv)
    assert in_frame(drv, "return window.__stubText()") == "CCO"
    assert st(drv, "[b.atoms, s.value]") == [n, "CCO"]
    assert subs(formula) in st(drv, "b.el.querySelector('.bld-readout').textContent")
    close(drv)


def test_a_refused_molfile_shows_under_the_sketch(page):
    from mace.builder import molecule
    drv = page
    run(drv)
    opened(drv, "ketcher")
    in_frame(drv, "window.ketcher.setMolecule('not\\na\\nmolfile\\nat all')")
    head = molecule.R_MOL_1.format(syntax="molfile", message="")
    H.wait(drv, f"const p = {DLG}.querySelector('.bsk-refusal'); return p && !p.hidden && p.textContent.startsWith(arguments[0])", 90, head)
    assert st(drv, "d.querySelector('.bld-go').disabled")
    close(drv)


def test_the_panel_fits_1024x640_and_esc_closes_it(page):
    drv = page
    H.set_viewport(drv, 1024, 640)
    run(drv)
    opened(drv, "ketcher")
    r = drv.execute_script(f"const r = {DLG}.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom, innerWidth, innerHeight]")
    assert r[0] >= 0 and r[1] >= 0 and r[2] <= r[4] and r[3] <= r[5], r
    assert drv.execute_script(f"const r = {DLG}.querySelector('.bld-go').getBoundingClientRect(); return r.bottom <= innerHeight && r.width > 0")
    assert drv.execute_script("return !!document.activeElement.closest('dialog.builder-dialog')")
    drv.execute_script("document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
    H.wait(drv, f"const d = {DLG}; return !d || !d.open", 5)
    H.set_viewport(drv, 1280, 800)


# ---------------------------------------------------------------- without Ketcher

def test_without_ketcher_the_box_previews_and_creates(bare):
    drv = bare
    mol = stub_benzene()
    formula, n = counted(mol)
    run(drv)
    opened(drv, "box")
    line = st(drv, "d.querySelector('.bsk-line').textContent.replace(/\\s+/g, ' ').trim()")
    assert line == "Ketcher (the drawing tool) is not set up · Set Up Ketcher…", line
    assert st(drv, "!d.querySelector('iframe')")
    assert st(drv, "b.el.querySelector('.bp-hint').textContent") == "Paste a molfile or SMILES to see it in 3D"
    box = st(drv, "(() => { const t = d.querySelector('.sf-field[data-key=\"sketch.molfile\"] textarea'); return t && t.offsetParent !== null; })()")
    assert box
    drv.execute_script(f"""const t = {DLG}.querySelector('.sf-field[data-key="sketch.molfile"] textarea'); t.value = arguments[0];
        t.dispatchEvent(new Event('input', {{bubbles: true}})); t.dispatchEvent(new Event('change', {{bubbles: true}}));""", mol)
    fresh(drv)
    assert st(drv, "b.atoms") == n
    assert create(drv) == [n, symbols_of(formula), 0]
    U.no_errors(drv)


def test_set_up_ketcher_shows_the_license_before_any_request_that_accepts(bare, servers):
    from mace.builder import ketcher
    drv = bare
    st_, _, lic = U.req(servers["without"], "api/builder/setup/ketcher", data={})
    assert st_ == 409, lic
    text = lic["license"]["text"]
    drv.execute_script("""window.__bskPosts = []; const f = window.fetch;
        window.fetch = (u, o) => { if (String(u).includes('builder/setup/')) window.__bskPosts.push(o && o.body || ''); return f(u, o); };""")
    run(drv)
    opened(drv, "box")
    drv.execute_script(f"{DLG}.querySelector('.bsk-setup').click()")
    H.wait(drv, "const d = document.getElementById('bsk-setup-dlg'); return d && d.open", 30)
    shown = drv.execute_script("return document.getElementById('bsk-setup-dlg').textContent.replace(/\\s+/g, ' ')")
    for part in (text[0].upper() + text[1:], lic["license"]["license"], f"Ketcher {ketcher.VERSION}", f"{round(ketcher.BYTES / 1e6)} MB download",
                 f"about {ketcher.UNPACKED_MB} MB on disk", "Indigo"):
        assert part in shown, (part, shown)
    assert drv.execute_script("return window.__bskPosts") == ["{}"]                 # the license first, nothing accepted
    drv.execute_script("document.querySelector('#bsk-setup-dlg [data-r=\"no\"]').click()")
    H.wait(drv, "return !document.getElementById('bsk-setup-dlg').open", 10)
    assert drv.execute_script("return window.__bskPosts") == ["{}"]
    assert st(drv, "d.dataset.sketchMode") == "box"
    dest = servers["without_data"] / "mace-tool" / "builder" / "ketcher"
    try:
        drv.execute_script(f"{DLG}.querySelector('.bsk-setup').click()")
        H.wait(drv, "const d = document.getElementById('bsk-setup-dlg'); return d && d.open", 30)
        drv.execute_script("document.querySelector('#bsk-setup-dlg [data-r=\"yes\"]').click()")
        opened(drv, "ketcher", 120)                                                   # the same panel, not closed
        assert [json.loads(b) for b in drv.execute_script("return window.__bskPosts")] == [{}, {}, {"accept": True}]
        assert (dest / "manifest.json").is_file()
    finally:
        close(drv)
        if dest.exists():
            shutil.rmtree(dest)                    # the next browser starts without Ketcher again


# ---------------------------------------------------------------- budget and constants (no browser)

def test_bk88_the_panel_and_its_stylesheet_within_their_budget():
    src = (GUI_DIR / "test_builder_entry_e2e.py").read_text()
    assert "20 * 1024" in src
    size = lambda p: len(gzip.compress((STATIC / p).read_bytes(), 9))  # noqa: E731
    assert size("js/lazy/builder_sketch.js") <= 20 * 1024
    assert size("css/builder_sketch.css") <= 20 * 1024


def test_the_panels_constants_are_ketchers():
    from mace.builder import ketcher
    src = (STATIC / "js" / "lazy" / "builder_sketch.js").read_text()
    m = re.search(r'export const KETCHER = \{ version: "([^"]+)", downloadMb: (\d+), diskMb: (\d+),\s*query: ((?:"[^"]*"\s*\+?\s*)+)\}', src)
    assert m, "KETCHER not found"
    query = "".join(re.findall(r'"([^"]*)"', m.group(4)))
    assert (m.group(1), int(m.group(2)), int(m.group(3)), query) == (
        ketcher.VERSION, round(ketcher.BYTES / 1e6), ketcher.UNPACKED_MB, ketcher.FRAME_QUERY)
    assert f'P = "{ketcher.PROTOCOL}"' in src and f"MAX = {ketcher.MAX_TEXT}" in src
    assert f'var P = "{ketcher.PROTOCOL}", MAX = {ketcher.MAX_TEXT}' in ketcher.HOST_SCRIPT_TEXT
