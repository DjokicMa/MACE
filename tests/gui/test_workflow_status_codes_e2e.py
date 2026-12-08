"""The workflow view and the Properties tab's run strip of a mixed-code workflow, in headless Firefox and Chromium
(the mixed-code workflow contract §5 rows `docs/workflow.js` and "bottom tab run header", §7 "status node").

The workflow is ``tests/test_status_codes.py``'s sampled plan (LAMMPS MD -> QE SP with ``sample:3`` -> QE SP2, rows
written as the engine writes them): each cell shows its step's code, the sampled steps one entry per frame, and a
frame's details say where its geometry came from. The Properties tab of a QE run whose row holds a hand-off record
shows the record's lines (``status.handoff_lines``, the same lines as ``mace workflow --status``) in its run strip;
a CRYSTAL run's row with a record shows them too once the tab builds the strip for every row that has one."""
import json
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

import guiharness as H

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import test_status_codes as T  # noqa: E402

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

BROWSERS = ["firefox", "chromium"]
PANE = ".bottom-pane.properties"


def _record_on(db, calc_id, *, source=None):
    """Store the hand-off record and flags of ``tests/test_status_codes.py`` on a row, as the engine stores them."""
    with sqlite3.connect(str(db)) as conn:
        settings = json.loads(conn.execute("SELECT settings_json FROM calculations WHERE calc_id = ?",
                                           (calc_id,)).fetchone()[0] or "{}")
        settings["handoff"] = T.HANDOFF
        conn.execute("UPDATE calculations SET settings_json = ?, flags_json = ?, geometry_source_calc_id = ? "
                     "WHERE calc_id = ?", (json.dumps(settings), json.dumps(T.FLAGS), source, calc_id))
    return settings


def _qe_child(root):
    """A registered QE run (F03) whose row holds the record (its parent: another code's run)."""
    from test_qe_results_parity import register, stage
    inp, out = stage("F03_diamond_pbe_scf", root / "qe")
    db = root / "qe" / "materials.db"
    calc = register(db, inp)
    return out, _record_on(db, calc, source="md")


def _crystal_child(root):
    """A CRYSTAL run (diamond OPT) recorded with the record: a CRYSTAL child of another code's run."""
    from mace.database.materials import MaterialDatabase
    src = H.REPO_ROOT / "tests" / "data" / "existing_calcs" / "dia_opt"
    folder = root / "cry"
    folder.mkdir(parents=True)
    out = folder / "dia_opt.out"
    shutil.copyfile(src.with_suffix(".out"), out)
    shutil.copyfile(src.with_suffix(".d12"), folder / "dia_opt.d12")
    db = folder / "materials.db"
    MaterialDatabase(str(db))
    with sqlite3.connect(str(db)) as conn:
        conn.execute("INSERT INTO calculations (calc_id, material_id, calc_type, status, created_at, input_file, "
                     "output_file, work_dir, settings_json) VALUES ('cry1', 'dia_opt', 'OPT', 'completed', ?, ?, ?, ?, "
                     "'{}')", (T.DONE, str(folder / "dia_opt.d12"), str(out), str(folder)))
    return out, _record_on(db, "cry1", source="q1")


@pytest.fixture(params=BROWSERS)
def app(request, tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    T._sampled(root / "wf")
    qe_out, qe_settings = _qe_child(root)
    cry_out, cry_settings = _crystal_child(root)
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1",
                                   MACE_SITE_CONFIG="none")
    drv = None
    try:
        drv = (H.firefox if request.param == "firefox" else H.chromium)(1440, 900)
        H.load(drv, base)
        yield {"drv": drv, "root": root, "qe": (qe_out, qe_settings), "cry": (cry_out, cry_settings)}
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def _click(drv, css, timeout=15):
    el = H.wait(drv, f"return document.querySelector({css!r})", timeout)
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
    el.click()
    return el


def _text(drv, css):
    return drv.execute_script(f"const e = document.querySelector({css!r}); "
                              "return e ? e.innerText.replace(/\\s+/g, ' ').trim() : null")


def test_the_workflow_view_shows_codes_and_one_entry_per_frame(app):
    drv = app["drv"]
    drv.execute_script("window.__mace.run('view.workflows')")
    H.wait(drv, "return document.querySelector('.wfv-grid .wfv-node')", 30)
    # the code of each step, by the product names the Setup pane uses
    from mace.workflow.status import code_label
    assert code_label("lammps", product=True) in _text(drv, ".wfv-node[data-mid='dia'][data-step='MD_1']")
    sp = _text(drv, ".wfv-cell-frames[data-step='SP_2']")
    assert code_label("qe", product=True) in sp and "2/3" in sp
    # one entry per frame, in the order of the frame index
    steps = drv.execute_script("return [...document.querySelectorAll(\".wfv-node[data-step^='SP_2#f']\")]"
                               ".map((b) => b.dataset.step)")
    assert steps == [f"SP_2#f{i}" for i in T.FRAMES]
    # a frame's details: where its geometry came from, its hand-off record
    _click(drv, ".wfv-node[data-mid='dia'][data-step='SP_2#f70']")
    H.wait(drv, "return document.querySelector('.wfv-node-detail table')")
    det = _text(drv, ".wfv-node-detail")
    assert f"Geometry from LAMMPS {T.md_ensemble()}, frame 70" in det and "Not carried: magnetic moments" in det
    assert "sp_md_f70" in det
    # a later step's frame in a failed branch: blocked, with the reason
    _click(drv, ".wfv-node[data-mid='dia'][data-step='SP2_3#f100']")
    H.wait(drv, "return document.querySelector('.wfv-node-detail').innerText.includes('SP (step 2), frame 100 failed')")


def _as_text(drv, rel):
    drv.execute_async_script("const done = arguments[1]; window.__mace.openAsText(arguments[0]).then(() => done(1))",
                             rel)


def _strip_lines(drv, rel, timeout=60):
    drv.execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '420px')")
    _as_text(drv, rel)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, f"return document.querySelectorAll('{PANE} .prp-run-handoff li').length > 0", timeout)
    return drv.execute_script(f"return [...document.querySelectorAll('{PANE} .prp-run-handoff li')]"
                              ".map((x) => x.textContent)")


def test_the_run_strip_of_a_qe_child_shows_its_hand_off(app):
    from mace.workflow.status import handoff_lines
    out, settings = app["qe"]
    lines = _strip_lines(app["drv"], out.relative_to(app["root"]).as_posix())
    assert lines == handoff_lines(settings, T.FLAGS)
    # the strip's other items are unchanged: the code's name is the first
    assert app["drv"].execute_script(f"return document.querySelector('{PANE} .prp-run-item').textContent").startswith(
        "Code Quantum ESPRESSO")


def test_the_run_strip_of_a_crystal_child_shows_its_hand_off(app):
    from mace.workflow.status import handoff_lines
    out, settings = app["cry"]
    lines = _strip_lines(app["drv"], out.relative_to(app["root"]).as_posix(), timeout=20)
    assert lines == handoff_lines(settings, T.FLAGS)


def test_a_completed_frame_with_files_shows_its_file_buttons(app):
    """FIX-P3 F3-17 (PX-G's deviation (3)): a frame entry carries its deck, output and job script as a node does, so
    a Completed frame with files shows their buttons; "No job or files yet." only for a frame with none."""
    drv, root = app["drv"], app["root"]
    run = root / "wf" / "runs"
    run.mkdir()
    db = root / "wf" / f".mace_context_{T.WID}" / "materials.db"
    with sqlite3.connect(str(db)) as conn:
        stem = run / "sp_md_f40"
        for ext in (".pwi", ".pwo", ".sh"):
            stem.with_suffix(ext).write_text("x\n")
        conn.execute("UPDATE calculations SET input_file = ?, output_file = ? WHERE calc_id = 'sp_md_f40'",
                     (str(stem.with_suffix(".pwi")), str(stem.with_suffix(".pwo"))))
    drv.execute_script("window.__mace.run('view.workflows')")
    H.wait(drv, "return document.querySelector('.wfv-grid .wfv-node')", 30)
    _click(drv, ".wfv-node[data-mid='dia'][data-step='SP_2#f40']")
    H.wait(drv, "return document.querySelector('.wfv-node-detail table')")
    opens = drv.execute_script("return [...document.querySelectorAll('.wfv-node-detail [data-open]')]"
                               ".map((b) => [b.dataset.kind, b.dataset.open])")
    assert opens == [["out", "wf/runs/sp_md_f40.pwo"], ["deck", "wf/runs/sp_md_f40.pwi"],
                     ["script", "wf/runs/sp_md_f40.sh"]], opens
    assert "No job or files yet." not in _text(drv, ".wfv-node-detail")
    # a frame with no files (the failed f100 branch's SP): the sentence, no button
    _click(drv, ".wfv-node[data-mid='dia'][data-step='SP_2#f100']")
    H.wait(drv, "return document.querySelector('.wfv-node-detail').innerText.includes('No job or files yet.')")
    assert drv.execute_script("return document.querySelectorAll('.wfv-node-detail [data-open]').length") == 0
