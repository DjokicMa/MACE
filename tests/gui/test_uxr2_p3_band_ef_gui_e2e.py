"""The GUI's band figure of a lone BAND.DAT whose Fermi level is not known (CRYSTAL wrote -1.0, SPINLOCK, and no .out
is beside it): the energy axis says "Energy (eV), E_F not known" (E<sub>F</sub>, a real subscript) and no E_F line
is drawn, as `mace plotting --band` does (tests/test_uxr2_p3_band_ef_unknown.py); with its .out beside it the axis
stays "E − E_F (eV)" with the dotted line. The real `mace gui`; MACE_GUI_BROWSER's browser."""
import lzma
import shutil

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

BAND = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "BAND"
FIG = """const p = document.querySelector('#plot-host .pv-plot'); if (!p || !p.layout) return null;
  return {title: p.layout.yaxis.title.text, fermi: (p.layout.shapes || []).filter((s) => s.name === 'fermi').length}"""


def _put(folder, *names):
    folder.mkdir(parents=True)
    for name in names:
        src = BAND / name
        if src.exists():
            shutil.copy(src, folder / name)
        else:
            (folder / name).write_bytes(lzma.decompress((BAND / (name + ".xz")).read_bytes()))


@pytest.fixture(scope="module")
def drv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3_band_ef")
    root = tmp / "root"
    _put(root / "alone", "diamond_band.BAND.DAT")
    _put(root / "run", "diamond_band.BAND.DAT", "diamond_band.out")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    d = None
    try:
        d = H.browser(width=1280, height=800)
        d.set_script_timeout(120)
        H.load(d, base)
        yield d
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def _show(drv, path):
    drv.execute_script("window.__mace.closeAll()")
    r = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                 "window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", path)
    assert not str(r).startswith("ERR"), r
    H.wait(drv, "const v = window.__mace.plotView, s = v && v.state(); return !!(s && s.drawn) && v.el().dataset.drawn === arguments[0]", 60, path)
    return drv.execute_script(FIG)


def test_a_lone_band_file_does_not_call_its_zero_e_f(drv):
    got = _show(drv, "alone/diamond_band.BAND.DAT")
    assert got and got["title"] == "Energy (eV), E<sub>F</sub> not known" and got["fermi"] == 0, got
    assert not H.errors(drv), H.errors(drv)


def test_with_its_output_beside_it_the_axis_is_e_minus_e_f(drv):
    got = _show(drv, "run/diamond_band.BAND.DAT")
    assert got and "not known" not in got["title"] and "E<sub>F</sub>" in got["title"] and got["fermi"] == 1, got
    assert not H.errors(drv), H.errors(drv)
