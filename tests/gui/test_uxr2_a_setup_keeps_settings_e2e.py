"""U-003 (UXR-G1b G1b-01): a calculation click in CRYSTAL's Setup keeps the settings that still apply, in Firefox and
Chromium.

Setup's answers are an answer script matched against the CLI's questions (mace/gui/setup.py ``answer_rules``): a
field key answers its own question in the modes the schema lists, a ``q:<question>`` key ("Other questions") is a
pattern over any prompt, and a field of another mode is refused. So a click on another calculation keeps a field's
answer only when the schema says the field is asked in the new calculation (``schema.fields``: ``modes`` holds the
mode, ``calcs`` is null or holds the calculation), keeps a patch only when ``schema.patch_fields`` says the same and
it is not a spin-orbit key (kind "soc": CRYSTAL23 refuses a spin-orbit optimization), and drops every ``q:`` answer;
a click that changes the CLI mode (OPT to BAND on an output: opt2d12 to opt2d3) clears everything, as before. What
was dropped is named in one toast; one Undo brings back the calculation before the click with all its answers.

Every expectation is read from the schema the page loaded and from the requests the page posted (``setup/run``'s
body), never retyped. The cases that need a slab use the suite's hBN monolayer (MgO.cif as a slab is refused by the
CLI; its symmetry question is an Other questions row, and MgO has none). 1.1.6 had one form per type, so this changes no file 1.1.6 wrote (no listed change)."""
import shutil

import pytest

import guiharness as H
import p4util as U
import setup_dom as D

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

BROWSERS = ("firefox", "chromium")
HBN_SLAB = H.REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
PA_CHAIN = H.REPO_ROOT / "examples" / "suite" / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif"


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2a_keep_{request.param}")
    root = H.examples_copy(tmp)
    # opt2d3 reads the parent's wavefunction: a placeholder beside the output (as tests/gui/setup_routes.py)
    (root / "outputs" / "Si_sp.f9").write_text("wavefunction placeholder\n")
    (root / "slab").mkdir()
    shutil.copyfile(HBN_SLAB, root / "slab" / "hBN.cif")
    (root / "chain").mkdir()
    shutil.copyfile(PA_CHAIN, root / "chain" / "polyacetylene.cif")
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


# every setup/run request's body, as the page posts it (fetch keeps the window as its receiver)
SPY = """if (!window.__uaRuns) { window.__uaRuns = []; const f = window.fetch;
  window.fetch = function (u, o) { try { if (String(u && u.url || u).includes('setup/run') && o && o.body) window.__uaRuns.push(JSON.parse(o.body)); } catch (e) { /* not JSON */ }
    return f.apply(window, arguments); }; }
// every toast shown, as it is shown (an info toast leaves before a slow run ends)
if (!window.__uaToasts) { window.__uaToasts = [];
  new MutationObserver((ms) => ms.forEach((m) => m.addedNodes.forEach((n) => { if (n.nodeType === 1 && n.parentElement && n.parentElement.id === 'toasts')
    window.__uaToasts.push(n.textContent); }))).observe(document.body, {childList: true, subtree: true}); }"""
READY = """const m = window.__mace.setup, a = window.__mace.activeDoc(); if (!m || !a) return false;
    const subj = m.subject(); if (!subj || subj.id !== (a.setupFor || a.id)) return false;
    const s = m.state(); return s && s.result && !s.busy && !s.pendingRun && (!arguments[0] || s.calc === arguments[0])"""


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}
        document.querySelectorAll('#toasts > *').forEach((t) => t.remove());""")
    if drv.execute_script("return window.__mace.ctx().setupOpen"):
        drv.execute_script("window.__mace.run('calc.setup')")
    drv.execute_script(SPY + " window.__uaRuns.length = 0; window.__uaToasts.length = 0;")
    return app


def n_runs(drv):
    return drv.execute_script("return (window.__uaRuns || []).length")


def after_run(drv, action, calc=None, timeout=180):
    """Do ``action`` and wait for the run it starts to end: a new setup/run request, then the pane idle (the old
    result stays in place while the next run is scheduled, so idle alone can be the state before the run)."""
    n0 = n_runs(drv)
    action()
    H.wait(drv, "return (window.__uaRuns || []).length > arguments[0]", timeout, n0)
    H.wait(drv, READY, timeout, calc)


def open_setup(drv, path):
    U.open_doc(drv, path)
    after_run(drv, lambda: drv.execute_script("window.__mace.run('calc.setup', {open: true})"))


def schema(app):
    """The schema the page loads (``api/setup/schema``, the server's ``setup.schema()``)."""
    code, _, body = U.req(app[2], "api/setup/schema")
    assert code == 200, (code, body)
    return body


def st(drv):
    return drv.execute_script("""const s = window.__mace.setup.state(); return {mode: s.mode, calc: s.calc, answers: s.answers,
        patches: s.patches, deck: s.result && s.result.deck, refused: s.result && (s.result.refused || s.result.save_blocked) || null,
        pos: s.pos, hist: s.history.length}""")


def runs(drv, calc):
    return [b for b in drv.execute_script("return window.__uaRuns || []") if b.get("calc_type") == calc]


def row_value(drv, fid):
    return drv.execute_script(D.VALUE, fid)


def options(drv, fid):
    return drv.execute_script(D.OPTIONS, fid)


def set_field(drv, fid, value):
    after_run(drv, lambda: drv.execute_script(D.SET, fid, value))


def click_calc(drv, calc):
    drv.execute_script("document.querySelectorAll('#toasts > *').forEach((t) => t.remove()); window.__uaToasts.length = 0;")
    after_run(drv, lambda: drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='${arguments[0]}']`).click()", calc), calc)


def toasts(drv):
    """The toasts shown since the last calculation click."""
    return [t.strip() for t in drv.execute_script("return window.__uaToasts || []")]


def kept(sch, mode, calc, key):
    """The rule, read from the schema: is a field's answer asked in this mode and calculation?"""
    f = next((x for x in sch["fields"] if x["id"] == key), None)
    return f is not None and mode in f["modes"] and (not f["calcs"] or calc in f["calcs"])


def test_a_changed_functional_and_dimensionality_survive_sp_and_freq(fresh):
    drv = fresh[0]
    sch = schema(fresh)
    # the suite's hBN monolayer: MgO.cif as a slab is refused by the CLI on every calculation ("MACE cannot orient
    # this cell for a SLAB deck"), so its deck could not carry the answer
    open_setup(drv, "slab/hBN.cif")
    assert st(drv)["mode"] == "cif2d12", st(drv)
    set_field(drv, "functional", "PBE0")
    two_d = next(v for v, t in options(drv, "dimensionality") if "2D" in t)
    assert row_value(drv, "dimensionality") == two_d          # the slab starts as one (S-39): nothing to answer
    want = st(drv)["answers"]
    assert want == {"functional": "PBE0"}, want
    keyword = st(drv)["deck"].splitlines()[1]
    assert keyword == "SLAB", st(drv)["deck"][:300]
    for calc in ("SP", "FREQ"):
        assert all(kept(sch, "cif2d12", calc, k) for k in want), (calc, want)
        click_calc(drv, calc)
        s = st(drv)
        assert s["calc"] == calc and s["answers"] == want, s
        assert row_value(drv, "functional") == "PBE0" and row_value(drv, "dimensionality") == two_d
        posted = runs(drv, calc)
        assert posted and all(b["answers"] == want for b in posted), posted
        deck = s["deck"] or ""
        assert "PBE0" in deck.splitlines()[0] and deck.splitlines()[1] == keyword, deck[:300]
        assert not [t for t in toasts(drv) if t.startswith("Reset for")], toasts(drv)
    U.no_errors(drv)


def test_an_opt_only_row_is_named_dropped_and_undo_brings_it_back(fresh):
    drv = fresh[0]
    sch = schema(fresh)
    open_setup(drv, "structures/MgO.cif")
    if st(drv)["calc"] != "OPT":
        click_calc(drv, "OPT")
    other = next(v for v, t in options(drv, "opt_type") if v != row_value(drv, "opt_type"))
    set_field(drv, "opt_type", other)
    assert "opt_type" in st(drv)["answers"] and not kept(sch, "cif2d12", "SP", "opt_type")
    label = next(f["label"] for f in sch["fields"] if f["id"] == "opt_type")
    click_calc(drv, "SP")
    assert runs(drv, "SP") and all("opt_type" not in b["answers"] for b in runs(drv, "SP")), runs(drv, "SP")
    assert f"Reset for SP: {label}." in " ".join(toasts(drv)), toasts(drv)
    after_run(drv, lambda: drv.execute_script("window.__mace.setup.undo()"), "OPT")
    s = st(drv)
    assert s["calc"] == "OPT" and s["answers"].get("opt_type") == other, s
    assert row_value(drv, "opt_type") == other
    U.no_errors(drv)


def test_an_other_questions_answer_is_dropped_and_counted(fresh):
    drv = fresh[0]
    # the converter asks the chain a menu of its own (ruling 1d: the form is its run; hBN asks none)
    open_setup(drv, "chain/polyacetylene.cif")
    if st(drv)["calc"] != "OPT":
        click_calc(drv, "OPT")
    set_field(drv, "dimensionality", "POLYMER")
    # a row of the "Other questions" section (its key is q:<the CLI's question>), answered with another option
    keys = drv.execute_script(f"""return [...document.querySelectorAll('{D.section("other")} .sf-field[data-key^="q:"]')].map((r) => r.dataset.key)""")
    q = next(([k, v] for k in keys for v, _ in options(drv, k) if v != row_value(drv, k)), None)
    assert q, "no Other questions row with a menu under OPT"
    set_field(drv, q[0], q[1])
    assert any(k.startswith("q:") for k in st(drv)["answers"]), st(drv)
    click_calc(drv, "SP")
    assert runs(drv, "SP") and all(not any(k.startswith("q:") for k in b["answers"]) for b in runs(drv, "SP")), runs(drv, "SP")
    # the chain starts as one (S-39): POLYMER is the start, not an answer, and the SP deck is still a POLYMER deck
    assert all("dimensionality" not in b["answers"] for b in runs(drv, "SP")), runs(drv, "SP")
    assert st(drv)["deck"].splitlines()[1] == "POLYMER", st(drv)["deck"][:300]
    t = [x for x in toasts(drv) if "Reset for SP:" in x]
    assert t and "1 answer under Other questions" in t[0], toasts(drv)
    U.no_errors(drv)


def test_a_mode_change_clears_everything_without_a_toast(fresh):
    drv = fresh[0]
    open_setup(drv, "outputs/Si_sp.out")
    assert st(drv)["mode"] == "opt2d12"
    if st(drv)["calc"] != "OPT":
        click_calc(drv, "OPT")
    # a functional other than the parent's (an answer equal to the default is not kept as an answer)
    other = next(v for v, _ in options(drv, "functional") if v and v != row_value(drv, "functional"))
    set_field(drv, "functional", other)
    assert st(drv)["answers"].get("functional") == other, st(drv)
    click_calc(drv, "BAND")
    s = st(drv)
    assert s["mode"] == "opt2d3" and s["answers"] == {} and s["patches"] == {}, s
    posted = runs(drv, "BAND")
    assert posted and all(b["answers"] == {} and b["patches"] == {} for b in posted), posted
    assert not [x for x in toasts(drv) if "Reset for" in x], toasts(drv)
    U.no_errors(drv)


def test_spin_orbit_settings_are_dropped_on_the_way_to_opt(fresh):
    drv = fresh[0]
    sch = schema(fresh)
    soc_keys = {k for k, v in sch["patch_fields"].items() if v.get("kind") == "soc"}
    assert "smear" in soc_keys and "soc" in soc_keys
    open_setup(drv, "structures/MgO.cif")
    click_calc(drv, "SP")
    after_run(drv, lambda: drv.execute_script(
        "const s = document.querySelector(arguments[0]); s.checked = true; s.dispatchEvent(new Event('change', {bubbles: true}));", D.control("soc")))
    assert st(drv)["patches"].get("soc") is True, st(drv)
    click_calc(drv, "OPT")
    posted = runs(drv, "OPT")
    assert posted and all(not (soc_keys & set(b["patches"])) for b in posted), posted
    t = [x for x in toasts(drv) if "Reset for OPT:" in x]
    assert t and "Spin-orbit coupling" in t[0], toasts(drv)
    s = st(drv)
    assert s["deck"] and not s["refused"], s
    U.no_errors(drv)
