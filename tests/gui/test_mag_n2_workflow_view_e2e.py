"""The choice among a structure's magnetic orderings in the Workflows view and on the Database's "Magnetic orderings"
card (MAG-SPEC §12.4 "Where it is seen"), in headless Firefox (and the chosen case in Chromium) at 1280x800.

Under the steps the view shows one entry per structure whose orderings are chosen among: its state, its line (the
chosen ordering and the others' ΔE) and its notes as a list, each the text ``mace workflow --status`` prints under
"Orderings:" (the status's ``orderings``); a warning carries a mark named "Warning" (not color alone); a command is
selectable text with the view's copy control, the same command the status text names. A workflow without such a
structure shows no block (its view is otherwise as before: ``tests/gui/test_mag_n2a_workflow_view_e2e.py``). Nothing
is cut at 1280x800. The card carries "Workflow <label> continued with AFM-2." under its tables.

The workflows are ``tests/test_mag_n1_gate.py``'s, run through ``mace_cli`` with the fake SLURM, their jobs ended
through the completion step on the example suite's real NiO outputs: the choice made (Quantum ESPRESSO), held (the
decision replaced in the completion step's process, as that file does) and waiting on a screening job the scheduler
killed (CRYSTAL; its row dated an hour back so it is not taken for one just submitted; the server runs with that
workflow's fake SLURM, whose queue no longer lists the job).

MACE_MAG_N2_SHOTS=<dir>: ``test_captures`` saves the three cases' screens there at 1280x800 and 1920x1200 in Light and
Dark (``MACE_MAG_N2_SHOTS_BROWSER``, Firefox by default); before the block existed they show the view without it.
"""
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import guiharness as H

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")


@pytest.fixture(scope="module")
def flows(tmp_path_factory):
    """Under one served folder: ``chosen/wf``, ``held/wf``, ``gone/wf`` and the two workflows without orderings of
    the orderings-naming test (``frames``, ``plain``)."""
    pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the orderings are searched with spglib")
    import test_mag_n1_gate as G
    import test_mag_n1_killed as K
    from test_mag_n2a_workflow_view_e2e import _seed_without_orderings
    tmp = tmp_path_factory.mktemp("mag_n2")
    root = tmp / "srv"
    root.mkdir()
    chosen = G.qe(root / "chosen", archive=False)
    for oid in G.IDS:
        G.end_qe(chosen, oid)
    held = G.qe(root / "held", archive=False)
    G.end_qe(held, "FM")
    G.end_qe(held, "AFM-1")
    change = {"state": "held", "chosen": [], "chosen_branches": [], "starts": {}, "reason": "a stub holds it",
              "near": []}
    G.end_qe(held, "AFM-2", patch=f"CHANGE = {change!r}\n" + G.STUB_DECIDE)
    gone = G.crystal(root / "gone", archive=False)
    G.end_crystal(gone, "FM")
    G.end_crystal(gone, "AFM-1")
    killed = K.kill(gone, "AFM-2")
    back = (datetime.now() - timedelta(hours=1)).replace(microsecond=0).isoformat()
    with sqlite3.connect(str(gone.db)) as con:
        con.execute("UPDATE calculations SET submitted_at = ?, created_at = ? WHERE calc_id = ?",
                    (back, back, killed["calc_id"]))
    _seed_without_orderings(root)
    return {"tmp": tmp, "root": root, "chosen": chosen, "held": held, "gone": gone}


def _serve(tmp_path, flows, browser, w=1280, h=800):
    """The served folder with the killed workflow's fake SLURM as the queue (its squeue lists the jobs still queued)."""
    env = dict(flows["gone"].fake.env, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG="none",
               MACE_HOSTNAME="ws1.example.org")
    proc, base, _ = H.start_server(flows["root"], tmp_path / "xdg", **env)
    drv = H.firefox(w, h) if browser == "firefox" else H.chromium(w, h)
    H.load(drv, base)
    return {"drv": drv, "proc": proc, "browser": browser}


def _stop(app):
    try:
        app["drv"].quit()
    finally:
        app["proc"].terminate()
        app["proc"].wait(timeout=15)


@pytest.fixture(params=["firefox", "chromium"])
def view(request, tmp_path, flows):
    a = _serve(tmp_path, flows, request.param)
    try:
        yield a
    except BaseException:
        H.save_failure(a["drv"], f"mag-n2-{a['browser']}")
        raise
    finally:
        _stop(a)


@pytest.fixture
def view_ff(tmp_path, flows):
    a = _serve(tmp_path, flows, "firefox")
    try:
        yield a
    except BaseException:
        H.save_failure(a["drv"], "mag-n2-firefox")
        raise
    finally:
        _stop(a)


def _key(w):
    return f"{w.root.parent.name}/wf::{w.wid}"


def _open(drv, key):
    drv.execute_script("window.__mace.run('view.workflows')")
    H.wait(drv, "return document.querySelectorAll('#workflow-host .wfv-item').length >= 5", 90)
    el = H.wait(drv, f"return document.querySelector(\".wfv-item[data-key='{key}']\")", 30)
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
    el.click()
    H.wait(drv, f"const t = document.querySelector('.wfv-meta'); return t && t.innerText.includes({key.split('::')[1]!r})"
                " && document.querySelector('.wfv-grid .wfv-node')", 60)


def _block(drv):
    """The view's orderings block: per entry its state's label, its line and its notes (text without the copy
    button's word, whether it has the warning mark, its command's text)."""
    return drv.execute_script("""return [...document.querySelectorAll('#workflow-host .wfv-ord-entry')].map((e) => ({
        mid: e.dataset.mid, state: e.dataset.state,
        badge: e.querySelector('.wfv-ord-line .wfv-badge').innerText.trim(),
        line: e.querySelector('.wfv-ord-head').textContent,
        notes: [...e.querySelectorAll('.wfv-ord-note')].map((n) => ({
          text: n.querySelector('.wfv-ord-text').textContent.replace(/Copy/g, ''),
          warning: !!n.querySelector('.wfv-ord-mark[role="img"][aria-label="Warning"]'),
          command: n.querySelector('code.wfv-ord-cmd') ? n.querySelector('code.wfv-ord-cmd').textContent : null,
          copy: n.querySelector('[data-copy]') ? n.querySelector('[data-copy]').dataset.copy : null}))}))""")


def _status_lines(w):
    """The workflow's ``orderings`` as the status gives them (the command line's own run, with its fake SLURM)."""
    return json.loads(w.status("--json").stdout)["orderings"]


def _same(got, want):
    assert [(g["mid"], g["state"], g["line"]) for g in got] == [(e["material"], e["state"], e["line"]) for e in want]
    for g, e in zip(got, want):
        assert [(n["text"], n["warning"], n["command"]) for n in g["notes"]] == \
            [(n["text"], n["warning"], n["command"]) for n in e["notes"]], (g, e)
        for n in g["notes"]:
            assert n["copy"] == n["command"]


def _not_cut(drv):
    """Sideways overflow of the page and of the block, and the notes drawn with a list marker (a marker sits left of
    the note, outside the view's scroll box, and is cut there: the warning mark is the notes' only mark)."""
    return drv.execute_script("""const d = document.documentElement, b = document.querySelector('#workflow-host .wfv-ord');
      const marked = [...document.querySelectorAll('#workflow-host .wfv-ord-note')]
        .filter((n) => getComputedStyle(n).listStyleType !== 'none').length;
      return {page: d.scrollWidth - d.clientWidth, block: b ? b.scrollWidth - b.clientWidth : null, marked}""")


def test_the_chosen_ordering_reads_as_the_status_prints_it(view, flows):
    drv, w = view["drv"], flows["chosen"]
    _open(drv, _key(w))
    got, want = _block(drv), _status_lines(w)
    _same(got, want)
    assert got[0]["badge"] == "Chosen"
    assert got[0]["line"] == "NiO SP: chose AFM-2 of 3 (FM +265.3, AFM-1 +305.6 meV per formula unit)"
    assert [n["warning"] for n in got[0]["notes"]] == [True]
    assert _not_cut(drv) == {"page": 0, "block": 0, "marked": 0}
    assert H.errors(drv) == []


def test_waiting_on_a_job_that_left_the_queue_names_resume(view_ff, flows):
    drv, w = view_ff["drv"], flows["gone"]
    _open(drv, _key(w))
    # the note needs the server's own read of the queue: Refresh until the view shows it
    H.wait(drv, "const e = document.querySelector('#workflow-host .wfv-ord-note');"
                "if (!e) document.querySelector('.wfv-refresh').click(); return e", 90)
    got = _block(drv)
    cmd = f"mace workflow --resume {w.wid}"
    assert got[0]["line"] == "NiO SP: 2 of 3 orderings finished; the choice waits for AFM-2"
    assert got[0]["notes"] == [{"text": f"AFM-2's job is no longer in the queue: {cmd} records how it ended",
                                "warning": False, "command": cmd, "copy": cmd}]
    _same(got, _status_lines(w))
    assert _not_cut(drv) == {"page": 0, "block": 0, "marked": 0}
    assert H.errors(drv) == []


def test_a_held_structure_and_a_workflow_without_orderings(view_ff, flows):
    drv = view_ff["drv"]
    _open(drv, _key(flows["held"]))
    (e,) = _block(drv)
    assert (e["badge"], e["line"]) == ("On hold", "NiO SP: not continued: a stub holds it; kept in place: NiO waits for "
                                                  "your choice")
    _same([e], _status_lines(flows["held"]))
    from test_mag_n2a_workflow_view_e2e import WID_PLAIN
    _open(drv, f"plain::{WID_PLAIN}")
    assert drv.execute_script("return document.querySelector('#workflow-host .wfv-ord')") is None
    assert H.errors(drv) == []


def test_the_database_card_names_the_workflows_choice(tmp_path, flows):
    """The chosen workflow's database, copied beside the served folder's files, on its Material page."""
    import p4util as U
    from test_uxr2_h1_explorer_e2e import _open as open_db
    root = tmp_path / "root"
    (root / "db").mkdir(parents=True)
    shutil.copy2(flows["chosen"].db, root / "db" / "materials.db")
    from mace.gui import db as gdb
    from mace.properties import rows
    (want,) = gdb.read(root / "db" / "materials.db", lambda conn: rows.orderings(conn, "NiO"))["workflow_choice"]
    assert want["line"] == f"Workflow {flows['chosen'].wid} continued with AFM-2."
    a = U.start_app(tmp_path, width=1280, height=800, root=root)
    try:
        drv = a[0]
        open_db(drv, "db/materials.db")
        drv.execute_script("window.__mace.dbView.openMaterial('NiO')")
        H.wait(drv, "return document.querySelector('#tab-db .dbm-ord .dbm-ord-wf')", 60)
        assert drv.execute_script("return [...document.querySelectorAll('#tab-db .dbm-ord .dbm-ord-wf')]"
                                  ".map((p) => p.textContent)") == [want["line"]]
        assert H.errors(drv) == []
    finally:
        U.stop_app(a)


@pytest.mark.parametrize("size", [(1280, 800), (1920, 1200)])
def test_captures(tmp_path, flows, size):
    out = os.environ.get("MACE_MAG_N2_SHOTS")
    if not out:
        pytest.skip("MACE_MAG_N2_SHOTS not set")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    browser = os.environ.get("MACE_MAG_N2_SHOTS_BROWSER", "firefox")
    a = _serve(tmp_path, flows, browser, *size)
    try:
        drv = a["drv"]
        for theme in ("light", "dark"):
            drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
            H.wait(drv, "return document.documentElement.dataset.theme === arguments[0]", 10, theme)
            for name in ("chosen", "gone", "held"):
                _open(drv, _key(flows[name]))
                drv.execute_script("const b = document.querySelector('#workflow-host .wfv-ord');"
                                   "if (b) b.scrollIntoView({block: 'center'})")
                drv.save_screenshot(str(out / f"{name}-{size[0]}x{size[1]}-{theme}-{browser}.png"))
    finally:
        _stop(a)
    # the Database card's line, on the chosen workflow's database copied into a served folder
    import p4util as U
    from test_uxr2_h1_explorer_e2e import _open as open_db
    root = tmp_path / "card"
    (root / "db").mkdir(parents=True)
    shutil.copy2(flows["chosen"].db, root / "db" / "materials.db")
    a = U.start_app(tmp_path / "cardapp", width=size[0], height=size[1], root=root)
    try:
        drv = a[0]
        for theme in ("light", "dark"):
            drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
            H.wait(drv, "return document.documentElement.dataset.theme === arguments[0]", 10, theme)
            open_db(drv, "db/materials.db", *size)
            drv.execute_script("window.__mace.dbView.openMaterial('NiO')")
            H.wait(drv, "return document.querySelector('#tab-db .dbm-ord')", 60)
            drv.execute_script("const p = document.querySelector('#tab-db .dbm-ord-wf') ||"
                               "document.querySelector('#tab-db .dbm-ord'); p.scrollIntoView({block: 'center'})")
            drv.save_screenshot(str(out / f"card-{size[0]}x{size[1]}-{theme}-{browser}.png"))
    finally:
        U.stop_app(a)
