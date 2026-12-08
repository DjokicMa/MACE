"""UXR2-n2a: the panel context's words and the read-only structure card in Firefox and Chromium (UXR-G3 G3-50, G3-19,
G3b-18, UXR-G2 G2-13; U-176, U-180, U-150).

- a wave function (.f9) is called what it is: "No properties: this is a wavefunction file.", never "a text file";
- the Timeline under a results document (the hBN monolayer's ELASTIC run): "No timeline: this is a results document." (one short sentence, without the
  document's title, which the panel's header names already);
- the read-only Structure card of a plot: heading "Structure" with no caption, the source file's name under it (cut in
  the middle, its whole path as tooltip), "Periodicity" in the words of the structure chip ("3D (bulk)", "2D (slab)"),
  "Read-only: the structure of the run this file came from.", and the button "Open Structure"; no horizontal scroll bar
  in the Inspector column with a 60-character file name at 1280x800 and 1920x1080;
- the banner over the Atoms table: "From <name>, 2D (slab): read-only." for the hBN monolayer's DOS, one line of the
  banner inside the pane, its button "Open Structure";
- Batch Setup of another code names the code ("this is Batch Setup for Quantum ESPRESSO"; null code: "Batch Setup").

Expected values: the sentences are the brief's; "3D (bulk)" and "2D (slab)" are S-33's words (the chip's DIM_LABEL);
MgO is 3D and the hBN monolayer a SLAB in its own output."""
import pytest

import guiharness as H
import test_uxr2_n2a_frame_e2e as F

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")


@pytest.fixture(scope="module", params=F.BROWSERS)
def app(request, tmp_path_factory):
    a = F.start(tmp_path_factory.mktemp(f"n2a_ctx_{request.param}"), request.param)
    try:
        yield a
    finally:
        F.stop(a)


@pytest.fixture
def drv(app):
    F.reset(app.drv)
    return app.drv


def tab(drv, key):
    drv.execute_script("document.querySelector(`.bottom-tab[data-bottom='${arguments[0]}']`).click()", key)
    H.wait(drv, "const t = document.querySelector('.bottom-tab.active'); return t && t.dataset.bottom === arguments[0]", 10, key)


def placeholder(drv, where):
    sel = "#inspector .pc-ph .pc-ph-t" if where == "inspector" else ".bottom-pane.active > .pc-ph .pc-ph-t"
    return H.wait(drv, "const e = document.querySelector(arguments[0]); return e && e.getClientRects().length && e.textContent", 30, sel)


def test_a_wave_function_is_called_what_it_is(drv):
    F.open_doc(drv, "outputs/Si_sp.f9")
    assert placeholder(drv, "inspector") == "No properties: this is a wavefunction file."
    tab(drv, "measurements")
    assert placeholder(drv, "bottom") == "No measurements: this is a wavefunction file."
    F.no_errors(drv)


def test_the_timeline_under_a_results_document(drv):
    kind = F.open_doc(drv, "elastic/hBN_elastic.out")
    assert kind == "mech", kind
    tab(drv, "timeline")
    assert placeholder(drv, "bottom") == "No timeline: this is a results document."
    F.no_errors(drv)


CARD = r"""
const insp = document.getElementById('inspector'), sec = insp.querySelector('.insp-section[data-key="structure"]');
if (!sec || !sec.querySelector('.pc-ro')) return null;
const card = sec.querySelector('.pc-ro'), name = card.querySelector('.pc-ro-name'), btn = card.querySelector('.pc-ro-open');
const rows = Object.fromEntries([...card.querySelectorAll('table.kv tr')].map((r) => [r.children[0].textContent, r.children[1].textContent]));
const cr = card.getBoundingClientRect(), out = [...card.querySelectorAll('*')].filter((e) => { const r = e.getBoundingClientRect();
  return r.width > 0 && (r.left < cr.left - 0.5 || r.right > cr.right + 0.5); }).map((e) => e.className || e.tagName);
const head = sec.querySelector('.insp-head');
return {head: head.textContent.replace(/\s+/g, ' ').trim(), caption: !!sec.querySelector('.insp-caption'),
  name: name ? name.textContent : null, nameTip: name ? name.title : null,
  nameCut: name ? name.scrollWidth <= name.clientWidth + 0.5 : null, rows, hint: card.querySelector('.insp-hint').textContent,
  button: btn.textContent, buttonTip: btn.title, buttonOff: btn.getAttribute('aria-disabled'), out,
  hscroll: insp.scrollWidth - insp.clientWidth};"""


@pytest.mark.parametrize("w, h", [(1280, 800), (1920, 1080)])
def test_the_read_only_structure_card_with_a_long_file_name(drv, w, h):
    F.size(drv, w, h)
    F.open_doc(drv, f"long/{F.LONG}.DOSS.DAT")
    c = H.wait(drv, CARD, 60)
    assert len(f"{F.LONG}.out") == 60
    assert c["head"] == "Structure" and not c["caption"], c
    assert c["name"] == f"{F.LONG}.out" and c["nameTip"] == f"long/{F.LONG}.out" and c["nameCut"], c
    assert c["rows"]["Periodicity"] == "3D (bulk)", c
    assert c["hint"] == "Read-only: the structure of the run this file came from.", c
    assert c["button"] == "Open Structure" and c["buttonOff"] is None and c["buttonTip"] == f"Open long/{F.LONG}.out", c
    assert c["hscroll"] <= 0 and not c["out"], c
    F.no_errors(drv)


def test_open_structure_is_grayed_on_the_run_it_came_from(drv):
    # an output opened as text borrows its own run's structure: the button would open what is shown
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0], {as: 'text'}).then(() => done(1), () => done(0))",
                             "parity/mgo_doss.out")
    c = H.wait(drv, CARD, 60)
    assert c["button"] == "Open Structure" and c["buttonOff"] == "true" and c["buttonTip"] == "This is the document shown", c


BANNER = r"""
const b = document.querySelector('.bottom-pane.atoms > .pc-from');
if (!b || !b.getClientRects().length) return null;
const s = b.querySelector('.pc-from-s'), r = b.getBoundingClientRect(), pane = document.querySelector('.bottom-pane.atoms').getBoundingClientRect();
const out = [...b.querySelectorAll('*')].filter((e) => { const q = e.getBoundingClientRect(); return q.width > 0 && (q.left < r.left - 0.5 || q.right > r.right + 0.5); });
return {text: s.textContent, tip: b.querySelector('.pc-from-t').title, button: b.querySelector('.pc-from-open').textContent,
  inside: r.left >= pane.left - 0.5 && r.right <= pane.right + 0.5, out: out.map((e) => e.className || e.tagName)};"""


def test_the_atoms_banner_of_the_hbn_monolayer(drv):
    F.open_doc(drv, "hBN/hBN_doss.DOSS.DAT")
    tab(drv, "atoms")
    b = H.wait(drv, BANNER, 60)
    assert b["text"] == "From hBN_doss.out, 2D (slab): read-only.", b
    assert b["button"] == "Open Structure" and b["tip"].startswith("hBN/hBN_doss.out"), b
    assert b["inside"] and not b["out"], b
    F.no_errors(drv)


def test_the_atoms_banner_with_a_long_file_name(drv):
    F.open_doc(drv, f"long/{F.LONG}.DOSS.DAT")
    tab(drv, "atoms")
    b = H.wait(drv, BANNER, 60)
    assert b["text"] == f"From {F.LONG}.out, 3D (bulk): read-only.", b
    assert b["inside"] and not b["out"], b


def test_batch_setup_names_its_code(drv):
    got = drv.execute_async_script(
        "const done = arguments[0]; import(new URL('./panelctx.js', document.querySelector('script[type=module][src*=\"js/shell.js\"]').src).href).then((m) => done(["
        "m.nounOf({kind: 'batch', code: null, batch: {product: 'CRYSTAL23'}}),"
        "m.nounOf({kind: 'batch', code: 'qe', batch: {code: 'qe', product: 'Quantum ESPRESSO'}})]), (e) => done(String(e)))")
    assert got == ["Batch Setup", "Batch Setup for Quantum ESPRESSO"], got
