"""The workflow builder's file list with files that give one material name (PLAN-NAMES N-41, section 3.8; S-55,
S-70), in headless Firefox and Chromium at 1280x800.

1. Two CIFs of one name: the list shows the table File, Runs as, Why; a name typed in Runs as is taken ("named by
   you"); a name the CLI would read as another material is refused under the table and the list stays as it was.
2. An OPT and an SP deck of one structure: one material in two steps (T-N14's Why), "1 material to run".
3. A pair MACE cannot show to hold one structure: the sentence that names both, and Submit off with it as its reason.
4. A folder without repeated names: no table, the list as before.
"""
import shutil

import pytest

import guiharness as H
import submit_util as SU
from test_names_builder_api import OPT, _sp

pytestmark = [pytest.mark.gui, H.needs_ase]
pytest.importorskip("selenium.webdriver")


@pytest.fixture(params=["firefox", "chromium"])
def app(request, tmp_path):
    from fake_slurm import FakeSlurm
    root = tmp_path / "proj"
    for folder in ("cifs", "pair", "other", "plain"):
        (root / folder).mkdir(parents=True)
    shutil.copy2(H.EXAMPLES / "structures" / "NaCl.cif", root / "cifs" / "NiO_PBE.cif")
    shutil.copy2(H.EXAMPLES / "structures" / "LiF.cif", root / "cifs" / "NiO_HSE06.cif")
    (root / "pair" / "NiO_opt.d12").write_text(OPT)
    (root / "pair" / "NiO_sp.d12").write_text(_sp())
    (root / "other" / "NiO_opt.d12").write_text(OPT)
    (root / "other" / "NiO_sp.d12").write_text(_sp(scale=1.25))
    shutil.copy2(H.EXAMPLES / "structures" / "NaCl.cif", root / "plain" / "A.cif")
    shutil.copy2(H.EXAMPLES / "structures" / "LiF.cif", root / "plain" / "B.cif")
    fake = FakeSlurm(tmp_path / "fs")
    env = SU.fake_env(fake, tmp_path)
    env.pop("XDG_CACHE_HOME")
    env.update(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG="none")
    proc, base, _ = H.start_server(root, tmp_path / "xdg", **env)
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        H.load(drv, base)
        yield drv
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def _open(drv, folder):
    drv.execute_script("window.__mace.run('explorer.workflow', arguments[0])", {"dir": folder})
    H.wait(drv, "return document.querySelector('#wfb-dialog[open]')", 120)
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.inputs && s.inputs.files.length === 2", 60)


def _close(drv):
    drv.execute_script("document.querySelector('#wfb-dialog [data-close]').click()")
    H.wait(drv, "return !document.querySelector('#wfb-dialog[open]')", 30)


def _table(drv):
    return drv.execute_script("const t = document.querySelector('#wfb-dialog [data-part=names]'); return t ? "
                              "[...t.querySelectorAll('tbody tr')].map((r) => [...r.cells].map((c) => { "
                              "const i = c.querySelector('input'); return i ? i.value : c.innerText.trim(); })) : null")


def _type(drv, file, value):
    el = H.wait(drv, f"return document.querySelector('[data-runas=\"{file}\"]')", 30)
    drv.execute_script("arguments[0].value = arguments[1]; arguments[0].dispatchEvent(new Event('change', {bubbles: true}))",
                       el, value)


def test_the_file_list_names_files_of_one_name(app):
    drv = app
    _open(drv, "cifs")
    why = "2 files are named NiO: each gets the rest of its file name"
    assert _table(drv) == [["NiO_HSE06.cif", "NiO-HSE06", why], ["NiO_PBE.cif", "NiO-PBE", why]]
    assert drv.execute_script("return document.querySelector('#wfb-names-h').innerText") == "Inputs: 2 files."
    _type(drv, "cifs/NiO_HSE06.cif", "NiOhse")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return (s.inputs.names || []).some((x) => x.given)", 60)
    assert ["NiO_HSE06.cif", "NiOhse", "named by you"] in _table(drv)
    _type(drv, "cifs/NiO_HSE06.cif", "NiO_opt")
    err = H.wait(drv, "const e = document.querySelector('[data-part=names-error]'); return e && e.innerText", 60)
    assert err == 'the name "NiO_opt" would be read as the material "NiO"; choose another'
    assert ["NiO_HSE06.cif", "NiOhse", "named by you"] in _table(drv)          # the list as it was
    _close(drv)

    _open(drv, "pair")
    assert _table(drv) == [["NiO_opt.d12", "NiO", "OPT: the first step"],
                           ["NiO_sp.d12", "NiO", "SP: the settings of the SP step; it runs on the optimized structure"]]
    assert drv.execute_script("return document.querySelector('#wfb-names-h').innerText") == \
        "Inputs: 2 files, 1 material to run."
    assert not drv.execute_script("return document.querySelector('[data-runas]')")      # a deck's name is its own
    _close(drv)

    _open(drv, "other")
    line = drv.execute_script("return document.querySelector('[data-part=names-refusal]').innerText")
    assert line.startswith("NiO_opt.d12 (OPT) and NiO_sp.d12 (SP) are two steps of the material NiO, but MACE "
                           "cannot show they hold one structure")
    sub = drv.execute_script("const b = document.querySelector('#wfb-dialog [data-act=submit]'); return [b.disabled, b.title]")
    assert sub == [True, line]
    _close(drv)

    _open(drv, "plain")
    assert _table(drv) is None and not drv.execute_script("return document.querySelector('[data-part=names-refusal]')")
    text = drv.execute_script("return document.querySelector('.wfb-sec').innerText")
    assert "named A in MACE" in text and "named B in MACE" in text and "2 CIF files picked" in text
