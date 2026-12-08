"""U-109 (UXR-G2 G2-01): a plot's open menu or options popover closes when another document is shown.

Reference ▾ opened on a band plot stayed over the next document (its Fermi shift and Energy zero floating over a
transport plot). On the real ``mace gui`` with the example suite's diamond band and transport runs, in Firefox and
Chromium: Reference ▾, the ⋯ Plot Options popover and the Export ▾ menu, each opened on the band plot, are gone once the
transport plot is shown, and their buttons say they are closed (aria-expanded false)."""
import lzma
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")

BROWSERS = ("firefox", "chromium")
DIAMOND = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
FILES = ("BAND/diamond_band.BAND.DAT", "BAND/diamond_band.d3", "BAND/diamond_band.out",
         "TRANSPORT/diamond_transport.SEEBECK.DAT", "TRANSPORT/diamond_transport.d3", "TRANSPORT/diamond_transport.out")


def copy_suite(root):
    for rel in FILES:
        dst = root / "diamond" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = DIAMOND / rel
        if src.exists():
            shutil.copyfile(src, dst)
        else:
            dst.write_bytes(lzma.decompress((DIAMOND / (rel + ".xz")).read_bytes()))


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2j_switch_{request.param}")
    root = tmp / "root"
    copy_suite(root)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
        H.set_viewport(drv, 1280, 800)
        yield drv
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def show(drv, path):
    r = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                 "window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", path)
    assert not str(r).startswith("ERR"), r
    H.wait(drv, "const v = window.__mace.plotView; const s = v && v.state(); return !!(s && s.drawn && document.querySelector('#plot-host .pv-title').textContent.includes(arguments[0]))",
           60, path.split("/")[-1])


@pytest.mark.parametrize("button, opened", [(".pk-catpop[data-cat=ref]", ".pk-pop"), (".pk-more", ".pk-pop"), (".pk-export", ".pk-menu")],
                         ids=["reference", "plot-options", "export"])
def test_an_open_popover_closes_when_another_document_is_shown(app, button, opened):
    drv = app
    show(drv, "diamond/BAND/diamond_band.BAND.DAT")
    drv.find_element("css selector", f"#plot-host {button}").click()
    H.wait(drv, f"return !!document.querySelector('{opened}')", 10, "opened")
    show(drv, "diamond/TRANSPORT/diamond_transport.SEEBECK.DAT")
    left = drv.execute_script(f"return [...document.querySelectorAll('{opened}')].map((e) => e.innerText.slice(0, 80))")
    assert left == [], left
    expanded = drv.execute_script("return [...document.querySelectorAll('#plot-host [aria-expanded=true]')].map((b) => b.textContent.trim())")
    assert expanded == [], expanded
    U.no_errors(drv)
