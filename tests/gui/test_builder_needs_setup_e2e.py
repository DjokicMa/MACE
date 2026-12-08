"""A Builder kind that waits on a setup is an enabled "(needs setup)" entry whose Needs Setup dialog says what to do.

- Every kind refused by a missing package, program, setup, key or license is enabled as "<title>… (needs setup)" in
  any document; its dialog lists exactly the kind's refusals from the manifest, one row each with one action: Set Up
  <tool>… for a Builder setup, Acknowledge… for a license, Acknowledge and Download… where one tool needs both, the
  command (with Copy) for a package or a program, where to set the key for a key. When the open document does not
  fit the kind, the dialog says so in the menu's own words.
- Opening the dialog sends nothing. Set Up asks the setup for its plan (size, files, GPU, license, where) and runs
  nothing before Start; an academic acknowledgment is sent only after the user's click on its statement, and is then
  recorded as given in the GUI (no academic-only component is reachable without it).
- Recheck asks for the manifest again and closes the dialog with a notice once the kind is offered.

Through the real ``mace gui`` child process in Firefox and Chromium (when a chromedriver is found). No test installs,
downloads or keeps anything: the setups are driven to their plan only, or to a stand-in hook (tests/gui/bld_fake_kinds.py)
that records an acknowledgment in the test's own folder; a package is made present by a stand-in folder of the test.
"""
import json
import os
import re
import shlex
import shutil
import uuid
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

GUI_DIR = Path(__file__).resolve().parent
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
MGO = "structures/MgO.cif"
DLG = "document.getElementById('builder-needs')"
#: the page's API requests from here on: method, path and body (installed once per page)
NET = """if (!window.__bnsNet) { const log = window.__bnsNet = [], f0 = window.fetch;
  window.fetch = (u, o) => { const s = String(u); if (/(^|\\/)api\\//.test(s)) log.push([(o && o.method) || (o && o.body ? 'POST' : 'GET'),
    s.replace(/^(.*\\/)?api\\//, '').replace(/\\?.*$/, ''), (o && typeof o.body === 'string') ? o.body : '']); return f0(u, o); }; }
  window.__bnsNet.length = 0;"""


def _extra(kinds=None, path=None):
    return dict(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                PYTHONPATH=path or str(GUI_DIR), **({"MACE_GUI_TEST_BUILDER_KINDS": kinds} if kinds else {}))


def _driver(name):
    if name == "firefox":
        return H.firefox()
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)), None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found")
    return H.chromium()


def _serve(tmp, kinds=None, path=None):
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    proc, base, _ = H.start_server(root, xdg, **_extra(kinds, path), XDG_DATA_HOME=str(tmp / "data"))
    st, _, manifest = U.req(base, "api/builder/manifest")
    assert st == 200, manifest
    return {"base": base, "manifest": manifest, "proc": proc, "xdg": xdg, "data": tmp / "data"}


def _stop(s):
    s["proc"].terminate()
    s["proc"].wait(timeout=15)


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    s = _serve(tmp_path_factory.mktemp("bldneeds"))
    yield s
    _stop(s)


@pytest.fixture
def faked(tmp_path):
    """The real kinds with the stand-in setup hooks of bld_fake_kinds (epinet: records the acknowledgment only), a
    server and its folders of its own for each browser."""
    s = _serve(tmp_path, "bld_fake_kinds")
    yield s
    _stop(s)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request):
    drv = _driver(request.param)
    try:
        yield drv
    finally:
        drv.quit()


def _page(drv, s, doc=MGO):
    H.load(drv, s["base"])
    H.set_viewport(drv, 1280, 800)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 90)
    if doc:
        U.open_doc(drv, doc)
    drv.execute_script(NET)


def _needs(s):
    """The manifest's kinds that are "(needs setup)" entries: a placement, no actions, refused only by components,
    keys or licenses, and not by licenses' acknowledgments alone."""
    out = []
    for k in s["manifest"]["kinds"]:
        refs = k["refusals"]
        if not k["placement"] or k["action_ids"] or k["available"] or not refs:
            continue
        if all(r.get("fix") == "acknowledge" for r in refs):
            continue
        if all(r["category"] in ("build", "license") for r in refs):
            out.append(k)
    return out


def _open(drv, kid):
    drv.execute_script("window.__mace.run(arguments[0])", f"build.{kid}")
    H.wait(drv, f"const d = {DLG}; return !!d && d.open", 20)
    return drv.execute_script(f"""const d = {DLG}; return {{title: d.querySelector('h2').textContent,
        doc: (d.querySelector('.bns-doc') || {{}}).textContent || '',
        rows: [...d.querySelectorAll('.bns-row')].map((li) => ({{route: li.dataset.route, why: li.querySelector('.bns-why').textContent,
          acts: li.querySelectorAll('.bns-act > *').length, button: (li.querySelector('[data-act]') || {{}}).textContent || '',
          code: (li.querySelector('code') || {{}}).textContent || '', text: li.querySelector('.bns-act').textContent,
          copy: !!li.querySelector('[data-copy]'), link: (li.querySelector('.bns-act a[href]') || {{}}).href || ''}}))}}""")


def _close(drv):
    drv.execute_script(f"const d = {DLG}; if (d && d.open) d.close(); for (const x of document.querySelectorAll('dialog[open]')) x.close();")


def _net(drv):
    """The Builder's API requests logged since the page was set up (other panels' polls left out)."""
    return [r for r in drv.execute_script("return window.__bnsNet.slice()") if r[1].startswith("builder/")]


def test_every_needs_setup_entry_opens_its_dialog_and_sends_nothing(browser, served):
    drv = browser
    _page(drv, served)
    kinds = _needs(served)
    assert kinds, "no kind needs a setup in this Python"
    titles = {c["id"]: c["title"] for c in drv.execute_script("return window.__mace.commands.map((c) => ({id: c.id, title: c.title}))")}
    for k in kinds:
        cid = f"build.{k['id']}"
        assert titles[cid].endswith("… (needs setup)"), (cid, titles[cid])
        assert drv.execute_script("return window.__mace.menuReason(arguments[0])", cid) == "", cid
        got = _open(drv, k["id"])
        assert [r["why"] for r in got["rows"]] == [r["reason"] for r in k["refusals"]], (k["id"], got)
        for row, ref in zip(got["rows"], k["refusals"]):
            how = ref["how"]
            assert row["acts"] >= 1, (k["id"], row)
            if row["route"] == "setup":
                assert row["button"] == f"Set Up {how['tool']}…", row
            elif row["route"] == "acksetup":
                assert row["button"] == "Acknowledge and Download…" and how["route"] == "acknowledge", row
            elif row["route"] == "acknowledge":
                assert row["button"] == "Acknowledge…", row
            elif row["route"] in ("pip", "program", "julia"):
                assert row["code"] == how["command"] and how["where"] in row["text"], (row, how)
                assert row["copy"] is bool(how["command"]), (row, how)          # a Copy field only for a command
                for line in row["code"].splitlines():
                    tok = shlex.split(line)
                    assert os.path.basename(tok[0]) in ("pip", "conda", "mamba", "julia", "mace") or tok[1:3] == ["-m", "pip"], line
                if row["route"] != "pip" and not how["command"]:
                    assert row["link"] == how["link"] and row["link"].startswith("https://"), (row, how)
            elif row["route"] == "key":
                assert "MP_API_KEY" in row["text"] and "start mace gui again" in row["text"], row
            else:
                assert row["route"] == "covered" and row["text"], row
        if any(r["value"] == "pdbfixer" for r in k["refusals"]) and k["id"] == "bio.repair":
            cmds = [r["code"] for r in got["rows"] if r["route"] == "pip"]
            assert len(cmds) == 1, got                                     # one command for both packages
        _close(drv)
    assert _net(drv) == [], _net(drv)                                     # opening a dialog asks nothing
    # a kind for another document: the dialog says so in the menu's words
    narrow = [k for k in kinds if k["accepts"] and 3 not in k["accepts"] and k["placement"]["when"] == "structure"]
    for k in narrow:
        got = _open(drv, k["id"])
        assert re.fullmatch(r"Needs a .*structure\)?", got["doc"]), (k["id"], got["doc"])
        _close(drv)
    U.no_errors(drv)


def test_set_up_shows_the_plan_and_runs_nothing_before_start(browser, served):
    drv = browser
    kinds = {k["id"] for k in _needs(served)}
    if "framework.build" not in kinds:
        pytest.skip("PORMAKE's environment exists here")
    _page(drv, served)
    _open(drv, "framework.build")
    drv.execute_script(f"{DLG}.querySelector('[data-act]').click()")
    H.wait(drv, "const d = document.getElementById('builder-needs-plan'); return !!d && d.open", 60)
    plan = drv.execute_script("return document.getElementById('builder-needs-plan').textContent.replace(/\\s+/g, ' ')")
    for part in ("1,100 MB", "32,000 files", "MIT"):
        assert part in plan, (part, plan)
    # the quota before the click: the use against the quota where it can be read, else said in words
    assert re.search(r"(Your quota on \S+: .* used|No quota could be read for \S.*)[;:] this setup adds about 1,100 MB and "
                     r"32,000 files\.", plan), plan
    assert _net(drv) == [["POST", "builder/setup/pormake", json.dumps({"plan": True}, separators=(",", ":"))]], _net(drv)
    drv.execute_script("document.querySelector('#builder-needs-plan [data-r=\"no\"]').click()")
    H.wait(drv, "return !document.getElementById('builder-needs-plan').open", 10)
    assert len(_net(drv)) == 1
    assert not [p for p in served["data"].rglob("*") if "pormake" in p.name], "an environment folder was made"
    _close(drv)
    U.no_errors(drv)


def test_an_academic_acknowledgment_is_sent_only_after_its_click(browser, faked):
    from mace.utils import license_ack
    drv = browser
    _page(drv, faked)
    ack = lambda name: license_ack.read(name, directory=Path(faked["xdg"]) / "mace" / "licenses", filename=f"{name}.json")
    assert ack("epinet") is None
    got = _open(drv, "topology.epinet")
    assert [r["route"] for r in got["rows"]].count("acksetup") == 1, got
    assert _net(drv) == []
    drv.execute_script(f"{DLG}.querySelector('.bns-row[data-route=\"acksetup\"] [data-act]').click()")
    H.wait(drv, "const d = document.getElementById('builder-needs-plan'); return !!d && d.open", 60)
    shown = drv.execute_script("return document.getElementById('builder-needs-plan').textContent")
    assert "NON-COMMERCIAL" in shown.upper(), shown
    assert all("accept" not in body for _, _, body in _net(drv)), _net(drv)       # nothing accepted before the click
    assert ack("epinet") is None
    drv.execute_script("document.querySelector('#builder-needs-plan [data-r=\"yes\"]').click()")
    H.wait(drv, "return window.__bnsNet.some((r) => r[1].startsWith('builder/setup/') && r[2].includes('accept_academic'))", 30)
    posted = [json.loads(b) for m, p, b in _net(drv) if p == "builder/setup/epinet" and "accept" in b]
    assert posted and posted[0]["accept"] is True and posted[0]["accept_academic"] is True, posted
    H.wait(drv, "return /Still needed|available now/.test((document.querySelector('#builder-needs .bns-say') || {}).textContent || '') || !document.getElementById('builder-needs').open", 60)
    rec = ack("epinet")
    assert rec is not None and rec["how"] == "gui", rec
    _close(drv)
    # Materials Project, all data: the key's place and the acknowledgment of its non-commercial data, nothing sent
    drv.execute_script("window.__bnsNet.length = 0")
    got = _open(drv, "fetch.mp_all")
    routes = [r["route"] for r in got["rows"]]
    assert "acknowledge" in routes and "key" in routes, got
    drv.execute_script(f"{DLG}.querySelector('.bns-row[data-route=\"acknowledge\"] [data-act]').click()")
    H.wait(drv, "const d = document.getElementById('builder-acknowledge'); return !!d && d.open", 30)
    drv.execute_script("document.querySelector('#builder-acknowledge [data-r=\"no\"], #builder-acknowledge .tb-btn-text:not(.danger)').click()")
    H.wait(drv, "return !document.getElementById('builder-acknowledge').open", 10)
    assert [p for _, p, _ in _net(drv)] == ["builder/acknowledge/materials-project-nc"], _net(drv)
    assert ack("materials-project-nc") is None
    _close(drv)
    U.no_errors(drv)


STAND_IN = '''"""A stand-in kind needing the component {comp!r} (tests/gui/test_builder_needs_setup_e2e.py)."""
from mace.builder.base import Built, BuilderKind, Placement


def build(values, *, ctx, seed=None):
    return Built(structure=None, summary="never run")


KINDS = (BuilderKind(id="test.needs", title="Stand-in kind", group="molecule", fn={mod!r} + ":build", produces=(0,),
                     components=({comp!r},), pool=True, placement=Placement(category="Build: Molecule", order=900, when="always")),)
'''


def test_recheck_offers_the_kind_once_its_package_is_there(browser, tmp_path):
    import importlib.util
    from mace.builder import deps
    comp = next((n for n, p in deps.COMPONENTS.items() if p.kind == "python" and importlib.util.find_spec(p.target) is None), None)
    if comp is None:
        pytest.skip("every Builder python package is installed here")
    drv = browser
    kinds_dir, pkg_dir = tmp_path / "kinds", tmp_path / "site"
    kinds_dir.mkdir()
    pkg_dir.mkdir()
    mod = "bld_needs_kinds_" + uuid.uuid4().hex[:8]
    (kinds_dir / f"{mod}.py").write_text(STAND_IN.format(comp=comp, mod=mod))
    s = _serve(tmp_path, mod, os.pathsep.join([str(kinds_dir), str(pkg_dir), str(GUI_DIR)]))
    try:
        _page(drv, s, doc=None)
        got = _open(drv, "test.needs")
        assert len(got["rows"]) == 1, got
        target = deps.COMPONENTS[comp].target
        (pkg_dir / target).mkdir()
        (pkg_dir / target / "__init__.py").write_text('"""A stand-in package."""\n')
        drv.execute_script(f"{DLG}.querySelector('[data-r=\"recheck\"]').click()")
        H.wait(drv, f"return !{DLG}.open", 60)
        H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes('Stand-in kind is available now.'))", 20)
        assert drv.execute_script("return window.__mace.commands.find((c) => c.id === 'build.test.needs').title") == "Stand-in kind…"
        U.no_errors(drv)
    finally:
        _stop(s)


def test_no_sleep_and_no_color_literal():
    """Colors only from css/tokens.css in the dialog's files and the menu's reason line; no fixed sleep in this file."""
    me = Path(__file__).read_text()
    assert "time." + "sleep" not in me
    lit = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(")
    for p in ("js/lazy/builder_needs.js", "css/builder_needs.css"):
        assert not lit.search((STATIC / p).read_text()), p
    shell = (STATIC / "css" / "shell.css").read_text()
    rule = shell[shell.index(".menu-item .menu-why"):]
    assert not lit.search(rule[:rule.index("}")])


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_dialog_and_the_menu_rows_read_in_light_and_dark(browser, served, theme):
    axe_mod = pytest.importorskip("axe_selenium_python")
    from test_uxr2_f_view_e2e import CONTRAST
    kinds = {k["id"] for k in _needs(served)}
    if "bio.repair" not in kinds:
        pytest.skip("Repair Protein runs here")
    drv = browser
    _page(drv, served)
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
    H.wait(drv, "return document.documentElement.dataset.theme === arguments[0]", 10, theme)
    _open(drv, "bio.repair")
    low = drv.execute_script(CONTRAST, "#builder-needs")
    assert low == [], low
    axe = axe_mod.Axe(drv)
    axe.inject()
    res = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                   "axe.run({include: [['#builder-needs']]}, {runOnly: {type: 'tag', values: ['wcag2a', 'wcag2aa']}})"
                                   ".then((r) => done(r), (e) => done({error: String(e)}))")
    assert "error" not in res, res
    assert [v["id"] for v in res["violations"] if v.get("impact") in ("serious", "critical")] == [], res["violations"]
    _close(drv)
    drv.execute_script("""const b = [...document.querySelectorAll('.menu-top')].find((x) => x.textContent.trim() === 'Build');
        b.focus(); b.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', bubbles: true, cancelable: true}))""")
    for menu, label in (("Build", "Builder"), ("Builder", "Biomolecules")):
        H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"' + arguments[0] + '\"]')", 10, menu)
        drv.execute_script("[...document.querySelectorAll('.menu[aria-label=\"' + arguments[1] + '\"] .menu-item')].find((b) => b.querySelector('.lbl').textContent.trim() === arguments[0]).click()", label, menu)
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Biomolecules\"]')", 10)
    low = drv.execute_script(CONTRAST, '.menu[aria-label="Biomolecules"]')
    assert low == [], low
    res = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                   "axe.run({include: [['.menu[aria-label=\"Biomolecules\"]']]}, {runOnly: {type: 'tag', values: ['wcag2a', 'wcag2aa']}})"
                                   ".then((r) => done(r), (e) => done({error: String(e)}))")
    assert [v["id"] for v in res.get("violations", []) if v.get("impact") in ("serious", "critical")] == [], res
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
