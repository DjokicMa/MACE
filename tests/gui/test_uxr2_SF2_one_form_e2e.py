"""Row 1 of UXR2-SF2 (the mount, A.1, A.2, A.4, A.6): CRYSTAL's Setup rows are drawn from the run's form document
(``result.optionform``, SF1's ``mace.optionform/1``) by the renderer the Quantum ESPRESSO and LAMMPS panes use
(``schema_form.js``), and no request, deck or settings file changes, in Firefox and Chromium.

The rows are ``.sf-field[data-key]`` elements, one per field of ``result.optionform.fields`` (``tests/gui/setup_dom.py``
holds the selectors). Each scripted edit below is made in the new pane as a user makes it, and the body of the
``setup/run`` request it starts must equal, key for key, the body the same edit made the old pane post at ``$BASE``
(``BASE``: recorded there with the old pane, Firefox, dev-amd24, 2026-11-28, before this commit), and the previewed
deck must be the same bytes (its sha256; ``None`` where the CLI refused the deck at ``$BASE`` too). Two keys are left
out of the comparison: ``doc`` (the page's own document number) and ``default_sources`` (new with the mount: the
Settings sources of a default, A.1 (h)). The edits: on MgO.cif (CRYSTAL, OPT) Functional PBE0, Tolerance Loose, one
Advanced row (FMIXING 40), one yes/no row (Dispersion off), the k-point mesh's own value, Reset of the Functional,
Undo, one Charged-system switch (net charge 1: the Charged system switch on, which posts nothing, then the net charge)
and Dimensionality SLAB (refused by the CLI at ``$BASE``: MgO has no unambiguous layer group); on the suite's
polyacetylene (a POLYMER) one Other questions answer (MgO and the hBN slab have no Other questions row at ``$BASE``);
SP with spin-orbit coupling on; the OPT follow-up of ``Si_sp.out`` (opt2d12) with another functional; BAND on its
output (opt2d3) as it opens and with its number of k-points typed. Also: ELASTIC's ``elastic/generate`` body for three
edits, a section shut under its old name (``ui.setupCollapsed``), and the Quantum ESPRESSO pane on MgO.cif, each as at
``$BASE``. No deck, settings file or posted answer changes, so nothing of
1.1.6 changes (no listed change)."""
import hashlib
import json
import shutil

import pytest

import guiharness as H
import p4util as U
import setup_dom as D

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

BROWSERS = ("firefox", "chromium")
POLY = H.REPO_ROOT / "examples" / "suite" / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif"
LEFT_OUT = ("doc", "default_sources")

# every setup/run body the page posts (fetch keeps the window as its receiver)
SPY = """if (!window.__sfRuns) { window.__sfRuns = []; window.__sfEl = []; const f = window.fetch;
  window.fetch = function (u, o) { try { const s = String(u && u.url || u);
    if (s.includes('setup/run') && o && o.body) window.__sfRuns.push(JSON.parse(o.body));
    if (s.includes('elastic/generate') && o && o.body) window.__sfEl.push(JSON.parse(o.body)); } catch (e) { /* not JSON */ }
    return f.apply(window, arguments); }; }"""
READY = """const m = window.__mace.setup, a = window.__mace.activeDoc(); if (!m || !a) return false;
    const subj = m.subject(); if (!subj || subj.id !== (a.setupFor || a.id)) return false;
    const s = m.state(); return s && s.result && !s.busy && !s.pendingRun && (!arguments[0] || s.calc === arguments[0])"""

# the old pane's bodies and decks at $BASE, by "<case>/<step>" (zz_sf2_record.py, not committed: keep/t/rec-base3.txt)
BASE = {'mgo_opt/0': {'body': {'answers': {},
                        'calc_type': 'OPT',
                        'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'structures/MgO.cif'},
                        'wait': 0.3},
               'deck': '09979786180f6b947105b2c680dcf05bb051e042ca9b658e39a66e8182ec2981',
               'what': 'start'},
 'mgo_opt/1': {'body': {'answers': {'functional': 'PBE0'},
                        'calc_type': 'OPT',
                        'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'structures/MgO.cif'},
                        'wait': 0.3},
               'deck': '602979e42cf25f9bafb03b4fa3bd69ad134abca3440b1bc759cc34e9b73bbc32',
               'what': 'functional PBE0'},
 'mgo_opt/2': {'body': {'answers': {'functional': 'PBE0', 'tolerance': 'Loose'},
                        'calc_type': 'OPT',
                        'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'structures/MgO.cif'},
                        'wait': 0.3},
               'deck': '5647469d3fc714995bf519087853e13dc53d341fb103829ae501ce0e4a99beb3',
               'what': 'tolerance Loose'},
 'mgo_opt/3': {'body': {'answers': {'fmixing': '40', 'functional': 'PBE0', 'tolerance': 'Loose'},
                        'calc_type': 'OPT',
                        'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'structures/MgO.cif'},
                        'wait': 0.3},
               'deck': '6df2941fef9a8e1e0f1b731af5f7af9be21c8ef77577e9cd4163c075df9126c3',
               'what': 'fmixing 40'},
 'mgo_opt/4': {'body': {'answers': {'dispersion': False,
                                    'fmixing': '40',
                                    'functional': 'PBE0',
                                    'tolerance': 'Loose'},
                        'calc_type': 'OPT',
                        'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'structures/MgO.cif'},
                        'wait': 0.3},
               'deck': 'bf770f40a4c2500a49aa61cf1d95e0434b5de391952199a65d8c8f422f7bb354',
               'what': 'dispersion False'},
 'mgo_opt/5': {'body': {'answers': {'dispersion': False,
                                    'fmixing': '40',
                                    'functional': 'PBE0',
                                    'k_mesh': '6 6 6',
                                    'tolerance': 'Loose'},
                        'calc_type': 'OPT',
                        'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'structures/MgO.cif'},
                        'wait': 0.3},
               'deck': '6fcd580cdcb4d89537858755571058c0d3d2ff7ff9ea40df440f80a2ab1cf189',
               'what': 'k_mesh custom 6 6 6'},
 'mgo_opt/6': {'body': {'answers': {'dispersion': False, 'fmixing': '40', 'k_mesh': '6 6 6', 'tolerance': 'Loose'},
                        'calc_type': 'OPT',
                        'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'structures/MgO.cif'},
                        'wait': 0.3},
               'deck': 'e79696f95536fbe934014d56291d6ca1e78d27d14de9f7fc1eae1c89872b9fc3',
               'what': 'reset functional'},
 'mgo_opt/7': {'body': {'answers': {'dispersion': False,
                                    'fmixing': '40',
                                    'functional': 'PBE0',
                                    'k_mesh': '6 6 6',
                                    'tolerance': 'Loose'},
                        'calc_type': 'OPT',
                        'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'structures/MgO.cif'},
                        'wait': 0.3},
               'deck': '6fcd580cdcb4d89537858755571058c0d3d2ff7ff9ea40df440f80a2ab1cf189',
               'what': 'undo'},
 'mgo_opt/8': {'body': {'answers': {'dispersion': False,
                                    'fmixing': '40',
                                    'functional': 'PBE0',
                                    'k_mesh': '6 6 6',
                                    'tolerance': 'Loose'},
                        'calc_type': 'OPT',
                        'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                        'flags': {'net_charge': 1},
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'structures/MgO.cif'},
                        'wait': 0.3},
               'deck': 'eb95ba3f16a2cfaab02a7ae49a271e1e66a4bd740dc7cf51d7758e42f54104f2',
               'what': 'net_charge 1'},
 'mgo_opt/9': {'body': {'answers': {'dimensionality': 'SLAB',
                                    'dispersion': False,
                                    'fmixing': '40',
                                    'functional': 'PBE0',
                                    'k_mesh': '6 6 6',
                                    'tolerance': 'Loose'},
                        'calc_type': 'OPT',
                        'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                        'flags': {'net_charge': 1},
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'structures/MgO.cif'},
                        'wait': 0.3},
               'deck': None,
               'what': 'dimensionality SLAB'},
 'mgo_sp_soc/1': {'body': {'answers': {},
                           'calc_type': 'SP',
                           'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                           'host': 'setup',
                           'patches': {'soc': True},
                           'preview': True,
                           'source': {'path': 'structures/MgO.cif'},
                           'wait': 0.3},
                  'deck': None,
                  'what': 'soc on'},
 'poly_opt/0': {'body': {'answers': {},
                         'calc_type': 'OPT',
                         'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                         'host': 'setup',
                         'patches': {},
                         'preview': True,
                         'source': {'path': 'poly/polyacetylene.cif'},
                         'wait': 0.3},
                'deck': 'c5c5f1a79fb8cb13a3cb6a2c8f4da175f696ec4a87450278ac6d4c6b0fd415a6',
                'what': 'start'},
 'poly_opt/1': {'body': {'answers': {'q:Enter your choice:#1': 'Try different tolerance values'},
                         'calc_type': 'OPT',
                         'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                         'host': 'setup',
                         'patches': {},
                         'preview': True,
                         'source': {'path': 'poly/polyacetylene.cif'},
                         'wait': 0.3},
                'deck': None,
                'what': 'q:Enter your choice:#1 Try different tolerance values'},
 'si_band/0': {'body': {'answers': {},
                        'calc_type': 'BAND',
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'outputs/Si_sp.out'},
                        'wait': 0.3},
               'deck': 'bb94ebf85d1b10a32c6b5b694d2392519bd138608f357d20d20b1459b53e631b',
               'what': 'start'},
 'si_opt2d12/0': {'body': {'answers': {},
                           'calc_type': 'OPT',
                           'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                           'host': 'setup',
                           'patches': {},
                           'preview': True,
                           'source': {'path': 'outputs/Si_sp.out'},
                           'wait': 0.3},
                  'deck': '89aaed1fbdbd7c1cd4aeb1c779e5d517d79e21a6ace94a22c5e3c5d5223b75d8',
                  'what': 'start'},
 'si_opt2d12/1': {'body': {'answers': {'functional': 'SVWN'},
                           'calc_type': 'OPT',
                           'defaults': {'basis_set': '', 'functional': '', 'rejoin': '', 'rejoin_margin': ''},
                           'host': 'setup',
                           'patches': {},
                           'preview': True,
                           'source': {'path': 'outputs/Si_sp.out'},
                           'wait': 0.3},
                  'deck': '8c70a3093f8dfb593907148fd283fed0894659c631d58f52abf8d291fccd8b43',
                  'what': 'functional SVWN'},
 # recorded the same way at 14:53Z (zz_sf2_record2.py, keep/t/rec-base4.txt): BAND's number of k-points typed
 'si_band/1': {'body': {'answers': {'n_points': '200'},
                        'calc_type': 'BAND',
                        'host': 'setup',
                        'patches': {},
                        'preview': True,
                        'source': {'path': 'outputs/Si_sp.out'},
                        'wait': 0.3},
               'deck': '255d7219accb2468f0f4c7c925c2484addad7cbc2ea4749a97f544b2d5582c7c',
               'what': 'n_points 200'}}
# ELASTIC's elastic/generate body at $BASE for three edits of its module form (Points per strain 5, Strain step 0.02,
# Nuclear relaxation NUCHESS), then Write Deck (zz_sf2_record2.py, both browsers, keep/t/rec-base4*.txt)
BASE_ELASTIC = {"parent": "outputs/Si_sp.out",
                "settings": {"mode": "ELASTCON", "nuchess": True, "numderiv": 5, "print": True, "stepsize": 0.02}}
# the Quantum ESPRESSO pane on MgO.cif (OPT) at $BASE: QE_DUMP's rows and sections (class, key, hidden, text, control,
# box), footer left out, per browser: their count and the sha256 of json.dumps of the list (the dumps themselves:
# keep/t/rec-base4.txt, rec-base4-cr.txt)
BASE_QE = {"firefox": (79, "2e55da6e9bee7d1a1b9a9f3e1cb76cb19a95e4fc21f930e463b011c97d585087"),
           "chromium": (79, "485ad5b749bf556199c43c532a16cb535317a1bdd75f14e7ea4b15d0dfb46e17")}
QE_DUMP = """const root = document.querySelector('#inspector .setup'), R = root.getBoundingClientRect();
return [...root.querySelectorAll('.sf-sec, .sf-field')].filter((e) => !e.closest('.su-foot')).map((e) => {
  const b = e.getBoundingClientRect(), f = e.matches('.sf-field');
  const c = f ? e.querySelector('.sf-ctl [data-part], .sf-ctl [data-mpart], .sf-ctl [data-apart], .sf-ctl select, .sf-ctl input') : null;
  const h = f ? null : e.querySelector(':scope > .sf-sec-h');
  return [e.className, e.dataset.key || e.dataset.sec || e.dataset.merged || e.dataset.axis || '', !!e.hidden,
    f ? e.innerText : (h ? h.innerText : ''), c ? [c.tagName, c.value, !!c.disabled, c.title || ''] : null,
    [Math.round(b.x - R.x), Math.round(b.y - R.y), Math.round(b.width), Math.round(b.height)]]; });"""


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"sf2_one_form_{request.param}")
    root = H.examples_copy(tmp)
    # opt2d3 reads the parent's wavefunction: a placeholder beside the output (as tests/gui/setup_routes.py)
    (root / "outputs" / "Si_sp.f9").write_text("wavefunction placeholder\n")
    (root / "poly").mkdir()
    shutil.copyfile(POLY, root / "poly" / "polyacetylene.cif")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
        yield drv, root, base
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def n_runs(drv):
    return drv.execute_script("return (window.__sfRuns || []).length")


def after_run(drv, action, calc=None, timeout=180):
    """Do ``action`` and wait for the run it starts to end: a new setup/run request, then the pane idle."""
    n0 = n_runs(drv)
    action()
    H.wait(drv, "return (window.__sfRuns || []).length > arguments[0]", timeout, n0)
    H.wait(drv, READY, timeout, calc)


def open_setup(drv, path, calc):
    U.reset(drv)
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    if drv.execute_script("return window.__mace.ctx().setupOpen"):
        drv.execute_script("window.__mace.run('calc.setup')")
    drv.execute_script(SPY + " window.__sfRuns.length = 0; window.__sfEl.length = 0;")
    U.open_doc(drv, path)
    after_run(drv, lambda: drv.execute_script("window.__mace.run('calc.setup', {open: true})"))
    if drv.execute_script("return window.__mace.setup.state().calc") != calc:
        after_run(drv, lambda: drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='${arguments[0]}']`).click()", calc), calc)


def last(drv):
    """(the last setup/run body without LEFT_OUT, the sha256 of the deck now previewed or None)."""
    body = drv.execute_script("return window.__sfRuns[window.__sfRuns.length - 1]")
    deck = drv.execute_script("const s = window.__mace.setup.state(); return s.result && s.result.deck || null")
    return {k: v for k, v in body.items() if k not in LEFT_OUT}, hashlib.sha256(deck.encode()).hexdigest() if deck else None


def check(drv, case, step):
    want = BASE[f"{case}/{step}"]
    body, deck = last(drv)
    assert body == want["body"], (want["what"], body, want["body"])
    assert deck == want["deck"], (want["what"], deck, want["deck"])


def put(drv, key, value):
    after_run(drv, lambda: drv.execute_script(D.SET, key, value))


def form(drv):
    return drv.execute_script("return window.__mace.setup.state().result.optionform")


def test_the_rows_are_the_form_documents_fields(app):
    drv = app[0]
    open_setup(drv, "structures/MgO.cif", "OPT")
    doc = form(drv)
    keys = drv.execute_script(D.KEYS)
    # the calculation (calc_type, section "calculation") is the pane's own grid of buttons, not a row (SF1)
    want = sorted(f["key"] for f in doc["fields"] if f["key"] != "calc_type")
    assert keys and sorted(keys) == want and len(set(keys)) == len(keys), (keys, want)
    assert not drv.execute_script("return document.querySelectorAll('#inspector .su-row[data-field]').length")
    U.no_errors(drv)


def test_mgo_opt_edits_post_the_base_bodies_and_decks(app):
    drv = app[0]
    open_setup(drv, "structures/MgO.cif", "OPT")
    check(drv, "mgo_opt", 0)
    put(drv, "functional", "PBE0"); check(drv, "mgo_opt", 1)
    put(drv, "tolerance", "Loose"); check(drv, "mgo_opt", 2)
    put(drv, "fmixing", "40"); check(drv, "mgo_opt", 3)
    put(drv, "dispersion", False); check(drv, "mgo_opt", 4)
    put(drv, "k_mesh", "6 6 6"); check(drv, "mgo_opt", 5)
    after_run(drv, lambda: drv.execute_script(D.RESET, "functional")); check(drv, "mgo_opt", 6)
    after_run(drv, lambda: drv.execute_script("window.__mace.setup.undo()")); check(drv, "mgo_opt", 7)
    # the Charged system switch posts nothing (it shows the section's switches); the net charge posts its flag
    drv.execute_script(D.SET, "charged", True)
    put(drv, "charge.net_charge", "1"); check(drv, "mgo_opt", 8)
    put(drv, "dimensionality", "SLAB"); check(drv, "mgo_opt", 9)
    U.no_errors(drv)


def test_an_other_questions_answer_posts_the_base_body(app):
    drv = app[0]
    open_setup(drv, "poly/polyacetylene.cif", "OPT")
    check(drv, "poly_opt", 0)
    what = BASE["poly_opt/1"]["what"]                  # "<q: key ending in #1> <the answer>"
    i = what.index("#1 ") + 2
    key, value = what[:i], what[i + 1:]
    put(drv, key, value); check(drv, "poly_opt", 1)
    U.no_errors(drv)


def test_spin_orbit_coupling_on_posts_the_base_body(app):
    drv = app[0]
    open_setup(drv, "structures/MgO.cif", "SP")
    put(drv, "soc", True); check(drv, "mgo_sp_soc", 1)
    U.no_errors(drv)


def test_the_follow_ups_post_the_base_bodies(app):
    drv = app[0]
    open_setup(drv, "outputs/Si_sp.out", "OPT")
    check(drv, "si_opt2d12", 0)
    key, value = BASE["si_opt2d12/1"]["what"].split(" ", 1)
    put(drv, key, value); check(drv, "si_opt2d12", 1)
    after_run(drv, lambda: drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='BAND']`).click()"), "BAND")
    check(drv, "si_band", 0)
    put(drv, "n_points", "200"); check(drv, "si_band", 1)
    U.no_errors(drv)


def test_elastic_writes_with_the_base_body(app):
    drv = app[0]
    open_setup(drv, "outputs/Si_sp.out", "OPT")
    drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='ELASTIC']`).click()")
    H.wait(drv, """return !!document.querySelector('#inspector [data-mod="ELASTIC"] [data-f="numderiv"]')""", 60)
    drv.execute_script("""const q = (k) => document.querySelector(`#inspector [data-mod="ELASTIC"] [data-f="${k}"]`);
        const put = (k, v) => { const c = q(k); c.value = v; c.dispatchEvent(new Event('input', {bubbles: true})); c.dispatchEvent(new Event('change', {bubbles: true})); };
        put('numderiv', '5'); put('stepsize', '0.02'); put('relax', 'nuchess');
        document.querySelector('#inspector [data-mact="write"]').click();""")
    H.wait(drv, "return (window.__sfEl || []).length > 0", 60)
    assert drv.execute_script("return window.__sfEl[0]") == BASE_ELASTIC
    U.no_errors(drv)


def test_a_section_shut_under_its_old_name_opens_shut(app):
    """A.2 (b): ui.setupCollapsed held CRYSTAL's sections by their names ("Method"); the pane folds its sections by
    "crystal|<section id>", as another code's: a stored old name is taken over once and its section opens shut."""
    drv = app[0]
    drv.execute_script("window.__mace.profile.setUi('setupCollapsed', ['Method'])")
    try:
        open_setup(drv, "structures/MgO.cif", "OPT")
        got = drv.execute_script("""const s = document.querySelector(arguments[0]), b = s && s.querySelector('.su-fold');
            return {folded: !!s && s.classList.contains('su-folded'), expanded: b && b.getAttribute('aria-expanded'),
              kept: window.__mace.profile.ui('setupCollapsed', [])}""", D.section("method"))
        assert got == {"folded": True, "expanded": "false", "kept": ["crystal|method"]}, got
    finally:
        drv.execute_script("window.__mace.profile.setUi('setupCollapsed', [])")
    U.no_errors(drv)


def test_the_quantum_espresso_pane_is_the_base_one(app):
    drv = app[0]
    open_setup(drv, "structures/MgO.cif", "OPT")
    H.wait(drv, "return !!document.querySelector('#su-code-name')", 60)
    drv.execute_script("const s = document.querySelector('#su-code-name'); s.value = 'qe'; s.dispatchEvent(new Event('change', {bubbles: true}));")
    try:
        H.wait(drv, "return document.querySelectorAll('#inspector .su-code-s2 .sf-field').length > 3", 90)
        H.wait(drv, """const s = window.__mace.setup.state(); return !!(s && s.code && s.code.form && s.code.calc_type && s.code.form.subject
            && s.code.form.subject.calc_type === s.code.calc_type)""", 90)
        dump = drv.execute_script(QE_DUMP)
    finally:
        drv.execute_script("const s = document.querySelector('#su-code-name'); s.value = 'crystal'; s.dispatchEvent(new Event('change', {bubbles: true}));")
    name = drv.capabilities.get("browserName", "")
    want = BASE_QE["chromium" if "chrom" in name else "firefox"]
    got = (len(dump), hashlib.sha256(json.dumps(dump).encode()).hexdigest())
    assert got == want, (got, want, dump)
    U.no_errors(drv)
