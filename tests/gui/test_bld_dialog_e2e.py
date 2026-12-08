"""The Builder's GUI entry (BUILDER BK87-BK92, PB-A5a): one command per kind of the kind manifest, in the
Build menu by category and in the palette, grayed with the reason when the kind cannot run here; the
generic dialog for each (the shared frame on the open structure, or a document-free panel for a kind
that builds from nothing); and the guismoke on the real `nano.tube` from the welcome screen. Checked
through the real `mace gui` child process in Firefox and, when a chromedriver is found, in Chromium.
Kinds no W19 module has (a kind on the open structure, a selection kind, a seeded kind, a report kind,
a kind needing a tool environment) come from tests/gui/bld_dialog_fake_kinds.py.

Sources of the expected values (V2):
- `nano.tube`'s atoms per cell by hand from the chirality formula N = 4(n² + nm + m²)/d_R with
  d_R = gcd(2n + m, 2m + n) (BUILDER §14's PB-A5a row; PB-N2 §1.3): (6, 6): 4·108/18 = 24;
  (5, 5): 4·75/15 = 20. Its armchair period T = √3·|C_h|/d_R with |C_h| = a√(3n²) and d_R = 3n gives
  T = a = √3·bond = √3 · 1.42 Å = 2.4595 Å (bond 1.42 Å, the kind's default, read from the manifest).
- The budget constant (20 × 1024 bytes gzip -9) is read from tests/gui/test_builder_entry_e2e.py, never
  retyped; reasons and titles are read from the manifest the server answers and from the modules'
  constants (`mace.builder.deps.MISSING_PACKAGE`, `MISSING_ENV`); a refusal's text from the run route
  itself; the fake kinds' results are known by construction (bld_fake_kinds.H2_BOND_A, the fakes'
  report text, the seed handed back by the preview). The GUI's atom numbers start at 1
  (mace/codes/schema.py, the `atoms` type on a non-plan surface), the record's at 0.
- The grayed text of a kind with a field the form cannot draw (a `file`) is REV-W19 finding 15's; which
  kinds have one is read from the manifest's forms. `fragment.remove` keeps the host's atoms in order and
  appends its caps (PB-F1 §1.7), so the result is checked against the open structure itself.
"""
import gzip
import json
import math
import os
import re
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

GUI_DIR = Path(__file__).resolve().parent
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
FAKE = "bld_dialog_fake_kinds"
MGO = "structures/MgO.cif"
NO_FILE = "The GUI cannot choose a file for this kind yet"        # REV-W19 finding 15


def _extra(kinds=FAKE):
    return dict(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                MACE_GUI_TEST_BUILDER_KINDS=kinds, PYTHONPATH=str(GUI_DIR))


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("blddlg")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    # a data folder of its own, with no tool environment in it: the grayed-kinds case asserts that test.dlgenv's
    # PORMAKE environment is missing, which the runner's XDG_DATA_HOME decided where it had been set up (§5.3 b)
    proc, base, _ = H.start_server(root, xdg, **_extra(), XDG_DATA_HOME=str(tmp / "data"))
    st, _, manifest = U.req(base, "api/builder/manifest")
    assert st == 200, manifest
    yield {"base": base, "root": root, "proc": proc, "manifest": manifest, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"


@pytest.fixture
def page(browser, served):
    drv = browser
    drv.execute_script(CLEAR)
    U.reset(drv)
    wait_kinds(drv)
    return drv


def wait_kinds(drv, timeout=60):
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", timeout)


def kinds(served):
    return {k["id"]: k for k in served["manifest"]["kinds"]}


def entries(served):
    """§1.1: every manifest kind with a placement and no actions of its own, in manifest order."""
    return [k for k in served["manifest"]["kinds"] if k["placement"] and not k["action_ids"]]


def reason(drv, cid):
    return drv.execute_script("return window.__mace.menuReason(arguments[0])", cid)


def menu_tree(drv):
    """The Build menu as drawn: ids, "-" and {label, sub: [ids]} (each submenu opened in turn)."""
    top = _open_menu(drv)
    out = []
    for row in top:
        if row.get("sub") and row["label"] == "Builder":
            # Build › Builder: the Builder's kinds and their submenus, one level further in
            inner = []
            for r in _open_builder(drv):
                inner.append({"label": r["label"], "sub": [x["id"] for x in _open_build_sub(drv, r["label"])]} if r.get("sub")
                             else r["id"] if r.get("id") else r.get("label", "-"))
            out.append({"label": "Builder", "sub": inner})
        elif row.get("sub"):
            subs = _open_build_sub(drv, row["label"])
            out.append({"label": row["label"], "sub": [r["id"] for r in subs]})
        else:
            out.append(row["id"] if row.get("id") else row.get("label", "-"))
    _close_menus(drv)
    return out


def run(drv, cid):
    drv.execute_script("window.__mace.run(arguments[0])", cid)


DLG = "document.getElementById(arguments[0])"


def wait_panel(drv, kind_id, timeout=20):
    H.wait(drv, f"const d = {DLG}; return d && d.open && d.classList.contains('builder-dialog')", timeout, f"builder-{kind_id}")


def readout(drv, kind_id):
    return drv.execute_script(f"const d = {DLG}; return d ? d.querySelector('.bld-readout').textContent : null", f"builder-{kind_id}")


def wait_readout(drv, kind_id, text, timeout=60):
    H.wait(drv, f"const d = {DLG}; return d && d.querySelector('.bld-readout').textContent.includes(arguments[1])",
           timeout, f"builder-{kind_id}", text)


def set_field(drv, kind_id, key, value):
    drv.execute_script(f"""const d = {DLG}, i = d.querySelector('#sf-' + arguments[1].replace(/[^A-Za-z0-9_-]/g, '_'));
      i.value = arguments[2]; i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""",
                       f"builder-{kind_id}", key, value)


def n_docs(drv):
    return drv.execute_script("return window.__mace.docs().length")


def create_new(drv, kind_id, timeout=60):
    before = n_docs(drv)
    drv.execute_script(f"{DLG}.querySelector('.bld-go').click()", f"builder-{kind_id}")
    H.wait(drv, "return window.__mace.docs().length === arguments[0] && window.__mace.doc().structure", timeout, before + 1)
    return drv.execute_script("const d = window.__mace.doc(); return {n: d.structure.numbers.length, cell: d.structure.cell,"
                              " pbc: d.structure.pbc, frac: d.structure.frac, meta: d.meta || null, title: d.title}")


def recipe(doc):
    return json.loads(doc["meta"]["provenance"]["build"]["recipe"])


def open_mgo(drv):
    U.open_doc(drv, MGO)


# ---------------------------------------------------------------- 1. boot and budget (smoke)

def _budget():
    """The constant of test_builder_entry_e2e.py's budget check (`<= 20 * 1024`), read from its source."""
    src = (GUI_DIR / "test_builder_entry_e2e.py").read_text()
    m = re.search(r"assert own \+ frame \+ css <= (\d+) \* (\d+)", src)
    assert m, "the budget line of test_builder_entry_e2e.py moved"
    return int(m.group(1)) * int(m.group(2))


def _gz(rel):
    return len(gzip.compress((STATIC / rel).read_bytes(), 9))


@pytest.mark.guismoke
def test_boot_loads_no_dialog_and_the_manifest_after_first_paint(browser, served):
    drv = browser
    H.load(drv, served["base"])
    wait_kinds(drv)
    res = drv.execute_script("return performance.getEntriesByType('resource').map((r) => [r.name, r.startTime])")
    assert not [n for n, _ in res if "builder_dialog.js" in n], "the dialog loaded at boot"
    man = [t for n, t in res if "/js/lazy/builder_manifest.js" in n]
    api = [t for n, t in res if "/api/builder/manifest" in n]
    assert len(man) == 1 and len(api) == 1, res
    paint = drv.execute_script("return performance.getEntriesByType('paint').map((p) => [p.name, p.startTime])")
    first = min((t for name, t in paint if name in ("first-paint", "first-contentful-paint")), default=None)
    assert first is not None, paint              # both browsers report the page's first paint
    assert man[0] > first and api[0] > first, (man, api, paint)
    U.no_errors(drv)
    dialog, util, css = _gz("js/lazy/builder_dialog.js"), _gz("js/lazy/builder_util.js"), _gz("css/builders.css")
    print(f"BK88 builder_dialog.js {dialog} + builder_util.js {util} + builders.css {css} = {dialog + util + css} "
          f"<= {_budget()} bytes gzip -9")
    print(f"builder_manifest.js {_gz('js/lazy/builder_manifest.js')} bytes gzip -9 (not in BK88's sum)")
    assert dialog + util + css <= _budget()


@pytest.mark.guismoke
def test_a_failed_manifest_is_a_disabled_entry_and_no_console_error(browser, served, tmp_path):
    """A kinds module that cannot be imported makes the manifest route fail (builder_routes.registry)."""
    drv = browser
    root, xdg = H.examples_copy(tmp_path), tmp_path / "xdg"
    proc, base, _ = H.start_server(root, xdg, **_extra("bld_dialog_no_such_module"))
    try:
        H.load(drv, base)
        H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes('The builders could not be listed'))", 60)
        items = drv.execute_script("return window.__mace.menus().find((m) => m.label === 'Build').items")
        assert items[-1]["label"].startswith("The builders could not be listed: "), items
        assert items[-2] == "-"
        assert not drv.execute_script("return window.__mace.commands.some((c) => c.id.startsWith('build.nano.'))")
        U.no_errors(drv)
        fixed = items[:-2]
    finally:
        proc.terminate()
        proc.wait(timeout=15)
        H.load(drv, served["base"])
    wait_kinds(drv)
    # the static Build entries are the same with the kinds' part as without it
    items = drv.execute_script("return window.__mace.menus().find((m) => m.label === 'Build').items")
    assert items[:len(fixed)] == fixed and items[len(fixed)] == "-"
    assert items[len(fixed) + 1:] and not any(isinstance(x, dict) and x["label"].startswith("The builders") for x in items)


# ---------------------------------------------------------------- 2. actions (smoke)

@pytest.mark.guismoke
def test_one_command_per_kind_in_the_menu_and_the_palette(page, served):
    drv = page
    want = entries(served)
    cmds = drv.execute_script("return window.__mace.commands")
    for k in want:
        mine = [c for c in cmds if c["id"] == f"build.{k['id']}"]
        assert len(mine) == 1, k["id"]
        assert mine[0]["category"] == k["placement"]["category"], (k["id"], mine)
        assert mine[0]["title"] == k["placement"]["menu_title"] + (" (needs setup)" if not k["available"] and k["refusals"] and all(r["category"] in ("build", "license") for r in k["refusals"]) and not all(r.get("fix") == "acknowledge" for r in k["refusals"]) else "")
        assert not mine[0]["keys"]
    # the cell kinds keep their Phase 4 commands and get no second one
    for k in served["manifest"]["kinds"]:
        if k["action_ids"]:
            assert not [c for c in cmds if c["id"] == f"build.{k['id']}"], k["id"]
    items = menu_tree(drv)
    cut = items.index("build.symMode") + 1                       # the last static entry (actions.js MENUS)
    assert items[cut] == "-"
    plain = sorted([k for k in want if k["placement"]["category"] == "Build"], key=lambda k: k["placement"]["order"])
    subs = {}
    for k in want:
        cat = k["placement"]["category"]
        if cat.startswith("Build: "):
            subs.setdefault(cat[len("Build: "):], []).append(k)
    # UX-BLD1 §1.3 (BK108's order of the categories), any other category after them
    order = ["Molecule", "Fetch", "Fragments", "Frameworks", "Enumerate", "Generate", "Surfaces", "Nanostructures",
             "Packing", "Polymers", "Biomolecules", "Screen"]
    names = sorted(subs, key=lambda n: (order.index(n) if n in order else len(order), list(subs).index(n)))
    assert names.index("Molecule") < names.index("Fetch") < names.index("Fragments") < names.index("Nanostructures")
    expect = [f"build.{k['id']}" for k in plain] + [
        {"label": name, "sub": [f"build.{k['id']}" for k in sorted(subs[name], key=lambda k: k["placement"]["order"])]}
        for name in names]
    assert items[cut + 1:] == [{"label": "Builder", "sub": expect}]
    nano = next(x for x in expect if isinstance(x, dict) and x["label"] == "Nanostructures")
    assert nano["sub"] == ["build.nano.tube", "build.nano.ribbon", "build.nano.wire", "build.nano.wulff", "build.nano.cluster",
                           "build.nano.carve", "build.nano.roll", "build.nano.compose", "build.nano.orderings"]
    ids = drv.execute_script("return window.__mace.palette.results('Nanotube').map((r) => r.id)")
    assert ids and ids[0] == "build.nano.tube", ids
    U.no_errors(drv)


# ---------------------------------------------------------------- 3. grayed kinds

def _open_menu(drv):
    if not drv.execute_script("return !!document.querySelector('.menu[aria-label=\"Build\"]')"):
        drv.execute_script("""const b = [...document.querySelectorAll('.menu-top')].find((x) => x.textContent.trim() === 'Build');
            b.focus(); b.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', bubbles: true, cancelable: true}))""")
        H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Build\"]')", 10)
    return drv.execute_script("""return [...document.querySelector('.menu[aria-label="Build"]').children].filter((e) => !e.hidden).map((e) =>
        e.classList.contains('menu-sep') ? {} : {id: e.dataset.cmdId || null, sub: e.dataset.sub !== undefined, label: e.querySelector('.lbl') ? e.querySelector('.lbl').textContent : ''})""")


def _open_builder(drv):
    """Build › Builder, opened (once): its rows, as _open_menu gives Build's."""
    _open_menu(drv)
    if not drv.execute_script("return !!document.querySelector('.menu[aria-label=\"Builder\"]')"):
        drv.execute_script("[...document.querySelectorAll('.menu[aria-label=\"Build\"] .menu-item')].find((b) => b.textContent.trim() === 'Builder').click()")
        H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Builder\"]')", 10)
    return drv.execute_script("""return [...document.querySelector('.menu[aria-label="Builder"]').children].filter((e) => !e.hidden).map((e) =>
        e.classList.contains('menu-sep') ? {} : {id: e.dataset.cmdId || null, sub: e.dataset.sub !== undefined, label: e.querySelector('.lbl') ? e.querySelector('.lbl').textContent : ''})""")


def _open_build_sub(drv, label):
    """A submenu of Build (Point Defect) or of Build › Builder (the Builder's categories), opened: its rows."""
    rows = _open_menu(drv)
    menu = "Build" if any(r.get("sub") and r.get("label") == label for r in rows) else "Builder"
    if menu == "Builder":
        _open_builder(drv)
    drv.execute_script("[...document.querySelectorAll('.menu[aria-label=\"' + arguments[1] + '\"] .menu-item')].find((b) => b.textContent.trim() === arguments[0]).click()", label, menu)
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"' + arguments[0] + '\"]')", 10, label)
    return drv.execute_script("""return [...document.querySelectorAll('.menu[aria-label="' + arguments[0] + '"] .menu-item')].map((b) =>
        ({id: b.dataset.cmdId, disabled: b.getAttribute('aria-disabled') === 'true', title: b.title}))""", label)


def _close_menus(drv):
    for _ in range(3):
        drv.execute_script("const a = document.activeElement || document.body; a.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
    H.wait(drv, "return !document.querySelector('.menu')", 10)


def test_grayed_kinds_show_their_reason_and_stay_listed(page, served):
    from mace.builder import deps
    drv = page
    K = kinds(served)
    rdkit = deps.COMPONENTS["rdkit"]
    mol = [k for k in entries(served) if k["id"].startswith("molecule.")]
    assert len(mol) == 6
    rows = {r["id"]: r for r in _open_build_sub(drv, "Molecule")}
    _close_menus(drv)
    files = [k["id"] for k in entries(served) if any(f["type"] == "file" for f in k["form"]["fields"])]
    screen = sorted(k["id"] for k in entries(served) if k["id"].startswith("screen."))
    assert screen == ["screen.dedupe", "screen.dedupe_matcher", "screen.mlip", "screen.rank"]
    assert sorted(files) == ["funnel.to_workflow", "merge.insert", "merge.stack", "molecule.from_file", *screen, "surface.interface", "surface.moire"]
    for k in mol:
        cid = f"build.{k['id']}"
        assert cid in rows, rows                                   # listed, never hidden
        assert reason(drv, cid) != NO_FILE, cid          # PB-A5b's file control lifts finding 15's gray
        if k["available"]:
            # the optional-deps interpreter: RDKit is there (decided from the manifest, not the interpreter)
            want = "" if k["placement"]["when"] == "always" else "Needs a structure"
            assert reason(drv, cid) == want, cid
            assert rows[cid]["disabled"] is bool(want)
        else:
            text = deps.MISSING_PACKAGE.format(kind=k["title"], package=rdkit.target, hint=rdkit.hint)
            assert k["refusals"][0]["reason"] == text
            assert reason(drv, cid) == "", cid
            assert not rows[cid]["disabled"] and rows[cid]["title"] == text
    # the screening kinds read a job file (the dialog's file control): listed under Build > Screen, never grayed for
    # the file; a kind whose package is missing here is grayed with the install reason of its first missing one
    import importlib.util
    from mace.builder.kinds import screen as screen_kinds
    comps = {k.id: k.components for k in screen_kinds.KINDS}
    rows = {r["id"]: r for r in _open_build_sub(drv, "Screen")}
    _close_menus(drv)
    for kid in screen:
        k, cid = K[kid], f"build.{kid}"
        assert cid in rows, rows
        assert reason(drv, cid) != NO_FILE, cid
        if k["available"]:
            assert k["placement"]["when"] == "always"
            assert reason(drv, cid) == "", cid
            assert not rows[cid]["disabled"]
        else:
            comp = next(deps.COMPONENTS[c] for c in comps[kid]
                        if importlib.util.find_spec(deps.COMPONENTS[c].target) is None)
            text = deps.MISSING_PACKAGE.format(kind=k["title"], package=comp.target, hint=comp.hint)
            assert k["refusals"][0]["reason"] == text
            assert reason(drv, cid) == "", cid
            assert not rows[cid]["disabled"] and rows[cid]["title"] == text
    env = K["test.dlgenv"]
    assert not env["available"]
    assert reason(drv, "build.test.dlgenv") == ""
    assert reason(drv, "build.nano.wire") == "Needs a structure"          # the welcome screen
    assert reason(drv, "build.nano.tube") == ""
    open_mgo(drv)
    assert reason(drv, "build.nano.wire") == ""
    U.no_errors(drv)


# ---------------------------------------------------------------- 4. the guismoke on nano.tube (smoke)

def _tube_atoms(n, m):
    d_r = math.gcd(2 * n + m, 2 * m + n)
    return 4 * (n * n + n * m + m * m) // d_r


@pytest.mark.guismoke
def test_nanotube_from_the_welcome_screen(page, served):
    drv = page
    tube = kinds(served)["nano.tube"]
    defaults = {f["key"]: f["default"]["value"] for f in tube["form"]["fields"]}
    assert defaults["tube.kind"] == "armchair" and defaults["tube.n"] == 6
    period = math.sqrt(3) * defaults["tube.bond"]                              # armchair: T = a = √3·bond
    assert abs(period - 2.4595) < 1e-4
    assert n_docs(drv) == 0
    drv.execute_script("[...document.querySelectorAll('.menu-top')].find((b) => b.textContent.trim() === 'Build').focus()")
    run(drv, "build.nano.tube")
    wait_panel(drv, "nano.tube")
    assert drv.execute_script("return !!document.activeElement.closest('dialog.builder-dialog')")
    form = drv.execute_script(f"""const d = {DLG}; const s = [...d.querySelectorAll('#sf-tube_kind [data-seg-i]')];
        const on = s.find((b) => b.getAttribute('aria-checked') === 'true');
        return {{kind: on ? on.dataset.segI : null, kindText: on ? on.textContent : '', n: d.querySelector('#sf-tube_n').value,
                 nph: d.querySelector('#sf-tube_n').placeholder, def: s.some((o) => o.textContent.startsWith('Default')),
                 result: [...d.querySelectorAll('.bld-result [data-r]')].map((b) => b.textContent.trim())}}""", "builder-nano.tube")
    # UX-4a §1.6: the default selected (no "Default:" entry), the number prefilled with its display text; the type is
    # a segmented control (UX-BLD1 §1.1, B4)
    assert form["kind"] == "0" and "Armchair" in form["kindText"] and form["n"] == "6", form
    assert form["nph"] == "" and form["def"] is False, form
    assert form["result"] == []                       # UX-BLD2 §1.8 (B11): no Result row when New tab is the only result
    wait_readout(drv, "nano.tube", f"{_tube_atoms(6, 6)} atoms")
    assert _tube_atoms(6, 6) == 24
    doc = create_new(drv, "nano.tube")
    assert doc["n"] == 24
    assert abs(math.sqrt(sum(x * x for x in doc["cell"][0])) - 2.4595) < 1e-4, doc["cell"]
    assert sum(1 for p in doc["pbc"] if p) == 1, doc["pbc"]
    assert drv.execute_script(f"return !{DLG}", "builder-nano.tube") or not drv.execute_script(f"return {DLG}.open", "builder-nano.tube")
    run(drv, "build.nano.tube")
    wait_panel(drv, "nano.tube")
    set_field(drv, "nano.tube", "tube.n", "5")
    wait_readout(drv, "nano.tube", f"{_tube_atoms(5, 5)} atoms")
    assert _tube_atoms(5, 5) == 20
    assert create_new(drv, "nano.tube")["n"] == 20
    # Esc closes and focus goes back; the dialog fits 1024 x 640 with Create in sight
    H.set_viewport(drv, 1024, 640)
    drv.execute_script("[...document.querySelectorAll('.menu-top')].find((b) => b.textContent.trim() === 'Build').focus()")
    run(drv, "build.nano.tube")
    wait_panel(drv, "nano.tube")
    r = drv.execute_script(f"const r = {DLG}.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom, innerWidth, innerHeight]", "builder-nano.tube")
    assert r[0] >= 0 and r[1] >= 0 and r[2] <= r[4] and r[3] <= r[5], r
    assert drv.execute_script(f"const r = {DLG}.querySelector('.bld-go').getBoundingClientRect(); return r.bottom <= innerHeight && r.width > 0", "builder-nano.tube")
    drv.execute_script("document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
    H.wait(drv, "return !document.querySelector('dialog.builder-dialog[open]')", 10)
    H.wait(drv, "return document.activeElement && document.activeElement.classList.contains('menu-top') && document.activeElement.textContent.trim() === 'Build'", 10)
    U.no_errors(drv)


def test_a_refused_value_lists_the_route_reasons_and_keeps_the_dialog(page, served):
    drv = page
    st, _, ans = U.post(served["base"], "api/builder/run/nano.tube", {"params": {"tube.n": 0}, "preview": True})
    assert st == 400, ans
    want = [r["reason"] for r in ans["refusals"]]
    run(drv, "build.nano.tube")
    wait_panel(drv, "nano.tube")
    set_field(drv, "nano.tube", "tube.n", "0")
    H.wait(drv, f"return {DLG}.querySelectorAll('.bld-field-refusal').length > 0", 30, "builder-nano.tube")
    # UX-BLD1 §1.1 (B9): each reason under the field its axis names, its leading quoted key replaced by the field's label (U-061)
    assert [r["axis"] for r in ans["refusals"]] == ["tube.n"] * len(want)
    under = drv.execute_script(f"""return [...{DLG}.querySelectorAll('.sf-field[data-key="tube.n"] .bld-field-refusal')]
        .map((p) => p.textContent)""", "builder-nano.tube")
    lead = "'tube.n' "
    assert all(w.startswith(lead) for w in want), want
    assert under == ["n " + w[len(lead):] for w in want]
    assert not [t for t in under if "'" in t or "tube.n" in t]
    assert drv.execute_script(f"return {DLG}.querySelector('.bld-refusals').hidden", "builder-nano.tube")
    # UX-BLD2 §1.7: with a refusal Create is disabled, the first reason its tooltip
    assert drv.execute_script(f"const b = {DLG}.querySelector('.bld-go'); return [b.disabled, b.title]", "builder-nano.tube") == [True, want[0]]
    drv.execute_script(f"{DLG}.querySelector('.bld-go').click()", "builder-nano.tube")
    assert drv.execute_script(f"return {DLG}.open", "builder-nano.tube")
    assert n_docs(drv) == 0
    U.no_errors(drv)


# ---------------------------------------------------------------- 5-9. the fakes

def test_a_source_kind_opens_on_the_frame_as_a_new_document(page, served):
    drv = page
    open_mgo(drv)
    before = U.ed_state(drv)
    run(drv, "build.test.dlgsource")
    H.wait(drv, "const f = window.__mace.builderFrame(); return f && f.id === 'test.dlgsource' && !f.busy && !f.goDisabled", 30)
    labels = drv.execute_script("return [...document.querySelectorAll('dialog.builder-dialog[open] .bld-result [data-r]')].map((b) => b.textContent.trim())")
    assert labels == []                                 # UX-BLD2 §1.8 (B11): no Result row when New tab is the only result
    H.wait(drv, "return window.__mace.builderFrame().readout.includes(arguments[0])", 30, f"{before['n']} atoms")
    doc = create_new(drv, "test.dlgsource")
    assert doc["n"] == before["n"]
    assert recipe(doc)["kind"] == "test.dlgsource"
    drv.execute_script("window.__mace.activate(0)")
    H.wait(drv, "return window.__mace.doc().title === 'MgO.cif'", 10)
    after = U.ed_state(drv)
    assert after["rows"] == before["rows"] and after["frac"] == before["frac"]
    U.no_errors(drv)


def test_a_pool_kind_previews_and_builds_through_a_task(page, served):
    import bld_fake_kinds as A4
    drv = page
    run(drv, "build.test.fakepool")
    wait_panel(drv, "test.fakepool")
    wait_readout(drv, "test.fakepool", "2 atoms")
    assert drv.execute_script("return window.__mace.tasks().some((t) => t.kind === 'builder.run.test.fakepool')")
    doc = create_new(drv, "test.fakepool")
    assert doc["n"] == 2
    cart = [[sum(f[i] * doc["cell"][i][x] for i in range(3)) for x in range(3)] for f in doc["frac"]]
    assert abs(math.dist(cart[0], cart[1]) - A4.H2_BOND_A) < 1e-4
    U.no_errors(drv)


def test_a_seeded_kind_builds_what_it_previewed(page, served):
    drv = page
    run(drv, "build.test.dlgseed")
    wait_panel(drv, "test.dlgseed")
    # UX-BLD2 §1.5: the readout shows the seed only while the Seed row is shown; the pane keeps the last one
    H.wait(drv, f"const b = {DLG}.__bp; return b && b.seed !== null && b.seed !== undefined", 60, "builder-test.dlgseed")
    seed = int(drv.execute_script(f"return {DLG}.__bp.seed", "builder-test.dlgseed"))
    doc = create_new(drv, "test.dlgseed")
    assert recipe(doc)["seed"] == seed
    U.no_errors(drv)


def test_a_selection_kind_starts_from_the_selected_atoms(page, served):
    drv = page
    open_mgo(drv)
    assert reason(drv, "build.test.dlgselect") == "Select atoms first"
    drv.execute_script("window.__mace.editor.select([0, 1], 'replace')")
    H.wait(drv, "return window.__mace.menuReason('build.test.dlgselect') === ''", 10)
    run(drv, "build.test.dlgselect")
    H.wait(drv, "const f = window.__mace.builderFrame(); return f && f.id === 'test.dlgselect' && !f.busy && !f.goDisabled", 30)
    shown = drv.execute_script("return document.querySelector('dialog.builder-dialog[open] #sf-dlgselect_atoms').value")
    assert shown == "1, 2"                                         # atoms 0 and 1, numbered from 1 in the GUI
    doc = create_new(drv, "test.dlgselect")
    assert recipe(doc)["params"]["dlgselect.atoms"] == [0, 1]
    U.no_errors(drv)


def test_fragment_remove_takes_the_selected_atoms(page, served):
    """REV-W19 nit 29: a real fragment kind from the selection: atoms 1-2 (0 and 1) removed, the rest kept in
    order with their positions, the caps appended as H, and the record."""
    drv = page
    open_mgo(drv)
    before = U.ed_state(drv)
    drv.execute_script("window.__mace.editor.select([0, 1], 'replace')")
    H.wait(drv, "return window.__mace.menuReason('build.fragment.remove') === ''", 10)
    run(drv, "build.fragment.remove")
    H.wait(drv, "const f = window.__mace.builderFrame(); return f && f.id === 'fragment.remove' && !f.busy && !f.goDisabled", 30)
    shown = drv.execute_script("return document.querySelector('dialog.builder-dialog[open] #sf-remove_atoms').value")
    assert shown == "1, 2"
    drv.execute_script("""const c = document.querySelector('dialog.builder-dialog[open] #sf-remove_clean');
        c.checked = false; c.dispatchEvent(new Event('input', {bubbles: true})); c.dispatchEvent(new Event('change', {bubbles: true}))""")
    H.wait(drv, "const f = window.__mace.builderFrame(); return f && !f.busy && !f.goDisabled", 30)
    drv.execute_script("document.querySelector('dialog.builder-dialog[open] .bld-result [data-r=new]').click()")  # This structure is the default
    doc = create_new(drv, "fragment.remove")
    numbers = drv.execute_script("return Array.from(window.__mace.doc().structure.numbers)")
    kept = before["n"] - 2
    assert doc["n"] > kept and set(numbers[kept:]) == {1}               # the caps, after the kept atoms
    for a, b in zip(doc["frac"][:kept], before["frac"][2:]):
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-9
    r = recipe(doc)
    assert r["kind"] == "fragment.remove" and r["params"]["remove.atoms"] == [0, 1]
    assert r["params"]["remove.clean"] is False
    U.no_errors(drv)


def test_a_report_kind_shows_its_report_and_opens_no_document(page, served):
    import bld_dialog_fake_kinds as F
    drv = page
    open_mgo(drv)
    n = U.doc(drv)["n"]
    docs = n_docs(drv)
    run(drv, "build.test.dlgreport")
    # UX-BLD2 §1.8: a report kind's output is the live preview (no Create)
    H.wait(drv, "return !!document.querySelector('dialog.builder-dialog[open] .bld-report pre')", 30)
    text = drv.execute_script("return document.querySelector('dialog.builder-dialog[open] .bld-report pre').textContent")
    assert text == F.REPORT_TEXT.format(n=n)
    assert drv.execute_script("return document.querySelector('dialog.builder-dialog[open] [data-act=\"copy\"]').dataset.copy") == text
    sel = drv.execute_script("""const s = [...document.querySelectorAll('dialog.builder-dialog[open] #sf-dlgreport_format [data-seg-i]')];
        const i = s.findIndex((o) => o.textContent.startsWith('SVG')); if (i >= 0) s[i].click(); return i""")
    assert sel > 0
    H.wait(drv, "return !!document.querySelector('dialog.builder-dialog[open] .bld-report img')", 30)
    src = drv.execute_script("return document.querySelector('dialog.builder-dialog[open] .bld-report img').src")
    assert src.startswith("data:image/svg+xml")
    assert not drv.execute_script("return !!document.querySelector('dialog.builder-dialog[open] .bld-report svg')")
    assert n_docs(drv) == docs
    U.no_errors(drv)


# ---------------------------------------------------------------- PB-A5b: the file control and the material key

TAB_KINDS = "bld_tab_fake_kinds"
MATERIAL_REASON = "Select a material in the Database view"      # builder_manifest.js WHEN.material (REV-W19 :280)


@pytest.fixture(scope="module")
def served_tab(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("blddlgtab")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    proc, base, _ = H.start_server(root, xdg, **_extra(TAB_KINDS))
    yield {"base": base, "root": root}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture
def page_tab(browser, served, served_tab):
    """The browser on the server with the Build tab's fakes; back on the module's server afterwards."""
    drv = browser
    H.load(drv, served_tab["base"])
    drv.execute_script(CLEAR)
    U.reset(drv)
    wait_kinds(drv)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.test.dlgfile')", 60)
    yield drv
    drv.execute_script("window.__mace.closeAll()")
    H.load(drv, served["base"])


def test_a_file_field_takes_a_served_file_from_choose(page_tab, served_tab):
    drv = page_tab
    assert reason(drv, "build.test.dlgfile") == ""
    run(drv, "build.test.dlgfile")
    wait_panel(drv, "test.dlgfile")
    ctl = drv.execute_script(f"""const d = {DLG}, i = d.querySelector('#sf-dlgfile_input');
        const b = d.querySelector('[data-sf-choose="dlgfile.input"]');
        return {{tag: i && i.tagName, type: i && i.type, choose: b && b.textContent, ro: !!d.querySelector('.sf-ro')}}""", "builder-test.dlgfile")
    assert ctl == {"tag": "INPUT", "type": "text", "choose": "Choose…", "ro": False}, ctl
    drv.execute_script(f"{DLG}.querySelector('[data-sf-choose=\"dlgfile.input\"]').click()", "builder-test.dlgfile")
    H.wait(drv, "const p = document.getElementById('palette'); return p && p.open && document.querySelectorAll('#palette .pal-row').length > 0", 10)
    drv.execute_script("""const i = document.querySelector('#palette input'); i.value = arguments[0];
        i.dispatchEvent(new Event('input', {bubbles: true}))""", MGO)
    H.wait(drv, "const r = document.querySelector('#palette .pal-row'); return r && r.textContent.includes(arguments[0])", 10, MGO)
    drv.execute_script("document.querySelector('#palette input').dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true, cancelable: true}))")
    H.wait(drv, f"return {DLG}.querySelector('#sf-dlgfile_input').value === arguments[1]", 10, "builder-test.dlgfile", MGO)
    wait_readout(drv, "test.dlgfile", "2 atoms")
    doc = create_new(drv, "test.dlgfile")
    assert doc["n"] == 2
    value = recipe(doc)["params"]["dlgfile.input"]
    assert value["path"] == MGO, value                                   # the served-relative path, kept as chosen
    import hashlib
    assert value["sha256"] == hashlib.sha256((served_tab["root"] / MGO).read_bytes()).hexdigest()
    U.no_errors(drv)


def test_a_material_kind_enables_while_a_material_is_selected(page_tab, served_tab):
    drv = page_tab
    assert reason(drv, "build.test.dlgmaterial") == MATERIAL_REASON
    U.open_doc(drv, "materials.db", wait_atoms=False)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)
    assert reason(drv, "build.test.dlgmaterial") == MATERIAL_REASON          # the view alone selects nothing
    drv.execute_script("document.querySelector('#tab-db .dbv-tr[data-id]').click()")
    H.wait(drv, "return window.__mace.menuReason('build.test.dlgmaterial') === ''", 30)
    assert drv.execute_script("return window.__mace.ctx().selectedMaterial") is True
    open_mgo(drv)
    H.wait(drv, "return window.__mace.menuReason('build.test.dlgmaterial') === arguments[0]", 10, MATERIAL_REASON)
    U.no_errors(drv)


# ---------------------------------------------------------------- UX-BLD1 §1.3b: kinds that need a molecule

METHANOL = """6
methanol
C -0.0467 0.6629 0.0
O -0.0467 -0.7590 0.0
H -1.0869 0.9751 0.0
H 0.4377 1.0700 0.8892
H 0.4377 1.0700 -0.8892
H 0.8694 -1.0628 0.0
"""
NEEDS_MOLECULE = "Needs a molecule (a 0D structure)"                  # UX-BLD1 §1.3b


def test_molecule_kinds_are_grayed_on_a_crystal_and_fragment_kinds_are_not(page, served):
    drv = page
    K = kinds(served)
    mol = ("molecule.embed", "molecule.perceive", "molecule.depict")
    open_mgo(drv)
    for kid in mol:
        want = NEEDS_MOLECULE if K[kid]["available"] else K[kid]["refusals"][0]["reason"]
        assert reason(drv, f"build.{kid}") == want, kid
    rows = {r["id"]: r for r in _open_build_sub(drv, "Molecule")}
    _close_menus(drv)
    for kid in mol:
        assert rows[f"build.{kid}"]["disabled"], kid                          # listed, grayed
    # the fragment kinds take every periodicity: no pre-start check, only the selection
    drv.execute_script("window.__mace.editor.select([0], 'replace')")
    H.wait(drv, "return window.__mace.menuReason('build.fragment.remove') === ''", 10)
    (served["root"] / "structures" / "methanol.xyz").write_text(METHANOL)
    drv.execute_script("window.__mace.closeAll()")
    H.load(drv, served["base"])                                  # the folder's listing with the new file
    wait_kinds(drv)
    assert U.open_doc(drv, "structures/methanol.xyz") == "structure"
    per = drv.execute_script("const s = window.__mace.doc().structure; return [!!s.cell, s.pbc]")
    for kid in mol:
        want = "" if K[kid]["available"] else K[kid]["refusals"][0]["reason"]
        got = drv.execute_script("return window.__mace.menuReason(arguments[0])", f"build.{kid}")
        assert got == want, (kid, got, per)
    U.no_errors(drv)


def test_the_dialog_titles_are_the_menu_titles_without_the_ellipsis(page, served):
    drv = page
    for kid in ("nano.tube", "nano.cluster"):
        k = kinds(served)[kid]
        run(drv, f"build.{kid}")
        wait_panel(drv, kid)
        title = drv.execute_script(f"const d = {DLG}; const h = d.querySelector('.dlg-title, h2, header'); return h ? h.textContent.trim() : ''",
                                   f"builder-{kid}")
        assert title.startswith(k["placement"]["menu_title"][:-1]) and "…" not in title, (title, k["placement"])
        assert k["title"] != title or kid == "nano.tube"                       # the kind's own title is unchanged
        drv.execute_script(f"{DLG}.querySelector('[data-act=cancel]').click()", f"builder-{kid}")
    U.no_errors(drv)
