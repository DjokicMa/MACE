"""U-203 (G2b-08) and two opens UXR2-p1 left: a phonon run's PHONBANDS.DAT or PHONDOS.DAT, a Builder record's parent
below the four folder levels the Explorer lists, and a workflow database opened by its path.

- A .PHONBANDS.DAT or .PHONDOS.DAT says "MACE plots a phonon run from its .f25." and, when the run's .f25 is in the
  same folder, the toast's button "Open <name>.f25" opens it; without it, the sentence alone.
- The Build tab's Parent link (the shell's openPath, as the Builder's gallery uses it) opens a file at any depth.
- A workflow's own database opened by its path (Recent, an open by name) is titled with its workflow, as the
  Explorer titles it.

The real `mace gui` on a copy of examples/gui with hBN's phonon band folder (examples/suite), examples/suite's MgO
supercell build record whose parent was moved five folders down, and a workflow database written as the CLI writes
it; MACE_GUI_BROWSER's browser."""
import json
import shutil

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")
from test_uxr2_p1_workflow_db_e2e import WID, _db, _plan  # noqa: E402

BAND = "phonon/hBN_phonon_band.PHONBANDS.DAT"
DOS = "dos/hBN_phonon_dos.PHONDOS.DAT"
DEEP = "deep/l2/l3/l4/l5/MgO.extxyz"
CTX = f"wf/.mace_context_{WID}/materials.db"
SENTENCE = "MACE plots a phonon run from its .f25."
PARENT = '.bottom-pane.build tr[data-label="Parent"] .bt-link'


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p2_open")
    root = H.examples_copy(tmp)
    suite = H.REPO_ROOT / "examples" / "suite"
    (root / "phonon").mkdir()
    for name in ("hBN_phonon_band.PHONBANDS.DAT", "hBN_phonon_band.f25", "hBN_phonon_band.d12"):
        shutil.copy(suite / "3-slab-2d" / "hBN" / "PHONON_BAND" / name, root / "phonon" / name)
    (root / "dos").mkdir()
    shutil.copy(suite / "3-slab-2d" / "hBN" / "PHONON_DOS" / "hBN_phonon_dos.PHONDOS.DAT", root / DOS)
    rec = suite / "builder" / "cell" / "mgo-supercell"
    (root / DEEP).parent.mkdir(parents=True)
    shutil.copy(rec / "MgO.extxyz", root / DEEP)
    shutil.copy(rec / "Mg8O8_supercell.cif", root / "Mg8O8_supercell.cif")
    r = json.loads((rec / "Mg8O8_supercell.build.json").read_text())
    recipe = json.loads(r["record"]["recipe"])
    recipe["inputs"][0]["path"] = DEEP
    r["record"]["recipe"] = json.dumps(recipe, sort_keys=True, separators=(",", ":"))     # the record's canonical form
    (root / "Mg8O8_supercell.build.json").write_text(json.dumps(r))
    wf = root / "wf"
    wf.mkdir()
    _plan(wf, WID, ["OPT"], ["diamond"], label="diamond chain")
    _db(wf, WID, [{"id": "diamond_OPT_1", "mat": "diamond", "type": "OPT", "status": "completed"}])
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _open(drv, path):
    return drv.execute_async_script("window.__mace.open(arguments[0]).then((d) => arguments[1](d ? d.kind : null), "
                                    "(e) => arguments[1]('ERR ' + e.message))", path)


def _toasts(drv):
    return drv.execute_script("return [...document.querySelectorAll('#toasts .toast2')].map((t) => [t.querySelector('.msg').textContent,"
                              " [...t.querySelectorAll('.acts button:not(.toast-close)')].map((b) => b.textContent)])")


def test_a_phonon_band_dat_points_to_its_f25(app):
    drv = app[0]
    U.reset(drv)
    assert _open(drv, BAND) is None
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2').length > 0", 15)
    assert _toasts(drv) == [[f"hBN_phonon_band.PHONBANDS.DAT: {SENTENCE}", ["Open hBN_phonon_band.f25"]]], _toasts(drv)
    drv.execute_script("[...document.querySelectorAll('#toasts .toast2 .acts button')].find((b) => b.textContent === 'Open hBN_phonon_band.f25').click()")
    H.wait(drv, "const d = window.__mace.doc(); return !!d && d.path === 'phonon/hBN_phonon_band.f25'", 60)
    assert not drv.execute_script("return document.querySelectorAll('#toasts .toast2').length")
    U.no_errors(drv)


def test_a_phonon_dos_dat_without_its_f25_says_the_sentence_alone(app):
    drv = app[0]
    U.reset(drv)
    assert _open(drv, DOS) is None
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2').length > 0", 15)
    assert _toasts(drv) == [[f"hBN_phonon_dos.PHONDOS.DAT: {SENTENCE}", []]], _toasts(drv)
    U.no_errors(drv)


def test_other_kinds_keep_their_refusal(app):
    drv, base = app[0], app[1]
    st, _, r = U.req(base, "api/file?path=" + BAND)
    assert st == 400 and r["error"] == "MACE does not open hBN_phonon_band.PHONBANDS.DAT files", r   # the server's words stay
    U.reset(drv)
    (app[2] / "phonon" / "ELASINFO.DAT").write_text("ELASTIC\n")
    _open(drv, "phonon/ELASINFO.DAT")
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2').length > 0", 15)
    assert _toasts(drv) == [["ELASINFO.DAT: MACE does not open ELASINFO.DAT files", []]], _toasts(drv)


def test_a_build_records_parent_opens_below_four_levels(app):
    drv = app[0]
    U.reset(drv)
    _open(drv, "Mg8O8_supercell.build.json")
    H.wait(drv, "return [...document.querySelectorAll('button')].some((b) => b.offsetParent !== null && /Show Build Record/.test(b.textContent + b.title))", 30)
    drv.execute_script("[...document.querySelectorAll('button')].find((b) => b.offsetParent !== null && /Show Build Record/.test(b.textContent + b.title)).click()")
    H.wait(drv, "return !!document.querySelector(arguments[0])", 30, PARENT)
    drv.execute_script("document.querySelector(arguments[0]).click()", PARENT)
    H.wait(drv, "const d = window.__mace.doc(); return !!d && d.path === arguments[0] && d.kind === 'structure'", 30, DEEP)
    assert not [t for t in _toasts(drv) if "below the four folder levels" in t[0]], _toasts(drv)
    U.no_errors(drv)


def test_a_workflow_database_opened_by_path_is_titled_by_its_workflow(app):
    drv = app[0]
    U.reset(drv)
    assert _open(drv, CTX) == "db"
    d = drv.execute_script("const d = window.__mace.doc(); return [d.title, document.querySelector('.doc-tab.active').textContent.trim(), document.title]")
    assert d[0] == "diamond chain (workflow database)", d
    assert d[1].endswith("diamond chain (workflow database)") and d[2].startswith("diamond chain (workflow database)"), d
    U.no_errors(drv)
