"""U-183 (UXR-G3 G3-10), in Firefox and Chromium: a build record (<name>.build.json) and a run record (<name>.mace.json)
opened from the folder showed their JSON as one unwrapped line with "Open in Setup", which means nothing for a record.
They now open as text with the JSON indented by two spaces (the file is not changed); a build record's document has
"Show Build Record", which shows the record in the bottom Build tab (route builder/record); neither has "Open in Setup"."""
import hashlib
import json
import shutil

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

SUITE = H.REPO_ROOT / "examples" / "suite"
BUILD = "records/Mg8O8_supercell.build.json"
RUN = "records/SOD_ff_lmp_sp_UFF4MOF.mace.json"


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o2rec")
    root = H.examples_copy(tmp)
    (root / "records").mkdir()
    for src in (SUITE / "builder/cell/mgo-supercell/Mg8O8_supercell.build.json", SUITE / "builder/cell/mgo-supercell/MgO.extxyz",
                SUITE / "lammps/1-porous/SOD/SP/SOD_ff_lmp_sp_UFF4MOF.mace.json"):
        shutil.copy(src, root / "records" / src.name)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    d = None
    try:
        d = H.browser(request.param, width=1280, height=800)
        d.set_script_timeout(120)
        H.load(d, base)
        yield d, root
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def open_text(drv, path):
    kind = drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", path)
    assert kind == "text", kind
    return H.wait(drv, """const d = window.__mace.doc(); if (!d || d.srcPath !== arguments[0]) return null;
        const v = document.querySelector('#text-view'), b = document.querySelector('#text-body');
        const t = (v && !v.hidden ? v.innerText : b && !b.hidden ? b.innerText : '');
        return t.includes('{') && {text: t, acts: [...document.querySelectorAll('#text-acts button')].map((x) => x.textContent.trim())}""", 30, path)


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def test_a_build_record_is_indented_and_shows_in_the_build_tab(app):
    drv, root = app
    before = md5(root / BUILD)
    got = open_text(drv, BUILD)
    want = json.dumps(json.loads((root / BUILD).read_text()), indent=2)
    assert want.splitlines()[1].startswith('  "') and want.splitlines()[1] in got["text"], got["text"][:300]
    assert got["acts"] == ["Show Build Record"], got["acts"]
    drv.execute_script("document.querySelector('#text-acts [data-text=buildRecord]').click()")
    title = H.wait(drv, """const p = document.querySelector('.bottom-pane.build'); const t = p && p.offsetParent && p.querySelector('.bt-title');
        return t && p.querySelectorAll('.bt-rows tr').length > 0 && t.textContent""", 30)
    assert title == "Build record of Mg8O8_supercell.build.json", title
    assert md5(root / BUILD) == before
    assert not H.errors(drv), H.errors(drv)


def test_a_run_record_is_indented_with_no_setup_button(app):
    drv, root = app
    got = open_text(drv, RUN)
    want = json.dumps(json.loads((root / RUN).read_text()), indent=2)
    assert want.splitlines()[1] in got["text"], got["text"][:300]
    assert got["acts"] == [], got["acts"]
    assert not H.errors(drv), H.errors(drv)
