"""U-127, the GUI half (UXR-G2b G2b-16): a 2D map's log color axis reads in round values.

On the real ``mace gui`` with the example suite's diamond POTENTIAL map (log scale, the default), in Firefox and
Chromium: the color bar's ticks are 1 and 3 of each decade within the range (0.03, 0.1, 0.3, 1, 3, 10, ...) placed at
their logarithms, their text the values, and its title names the quantity and its unit with no "log₁₀"; Export ▾ ›
CSV names the value column by its quantity and unit, ``x_A,y_A,potential_Ha_per_e`` (1.1.6: ``value``)."""
import lzma
import math
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.support.ui import WebDriverWait  # noqa: E402
pytest.importorskip("plotly")

BROWSERS = ("firefox", "chromium")
SUITE = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "CHARGE+POTENTIAL"


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2j_map_{request.param}")
    root, dl = tmp / "root", tmp / "downloads"
    (root / "map").mkdir(parents=True)
    dl.mkdir()
    for f in ("diamond_potential.f25", "diamond_potential.d3", "diamond_potential.out"):
        if (SUITE / f).exists():
            shutil.copyfile(SUITE / f, root / "map" / f)
        else:
            (root / "map" / f).write_bytes(lzma.decompress((SUITE / (f + ".xz")).read_bytes()))
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800, download_dir=dl)
        drv.set_script_timeout(120)
        H.load(drv, base)
        H.set_viewport(drv, 1280, 800)
        r = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                     "window.__mace.open('map/diamond_potential.f25').then((d) => done(d && d.kind), (e) => done('ERR ' + e))")
        assert not str(r).startswith("ERR"), r
        H.wait(drv, "const v = window.__mace.plotView, s = v && v.state(); return !!(s && s.drawn)", 60, "drawn")
        yield drv, dl
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def test_log_color_axis_has_round_ticks(app):
    drv, _ = app
    cb = drv.execute_script("const t = window.__mace.plotView.el().data[0]; return {log: window.__mace.plotView.state().opts.log, zmin: t.zmin, zmax: t.zmax, "
                            "title: t.colorbar.title.text, vals: t.colorbar.tickvals || null, text: t.colorbar.ticktext || null}")
    assert cb["log"] is True
    want = [math.log10(m) + e for e in range(-6, 7) for m in (1, 3) if cb["zmin"] - 1e-9 <= math.log10(m) + e <= cb["zmax"] + 1e-9]
    # $BASE: no tickvals (plotly's own ticks on the exponent: 1.144, 0.872, ...) and "log₁₀ Electrostatic potential"
    assert cb["vals"] and len(cb["vals"]) == len(want) >= 2 and all(abs(a - b) < 1e-9 for a, b in zip(cb["vals"], want)), cb
    assert cb["text"] == [str(float(f"{10 ** v:.1g}")).removesuffix(".0") for v in want], cb["text"]
    assert cb["title"].startswith("Electrostatic potential") and "log" not in cb["title"] and "Ha" in cb["title"], cb["title"]
    # what the color bar shows: its tick labels as drawn
    shown = drv.execute_script("return [...document.querySelectorAll('#plot-host .colorbar .cbaxis text, #plot-host .colorbar g.ycbtick text, #plot-host .colorbar .ytick text')].map((t) => t.textContent)")
    assert set(cb["text"]) <= set(shown), (shown, cb["text"])
    U.no_errors(drv)


def test_csv_names_the_quantity_and_its_unit(app):
    drv, dl = app
    for f in dl.iterdir():
        f.unlink()
    drv.find_element("css selector", "#plot-host .pk-export").click()
    H.wait(drv, "return !!document.querySelector('.pk-menu [data-v=csv]')", 10, "menu")
    drv.execute_script("document.querySelector('.pk-menu [data-v=csv]').click()")
    p, seen = dl / "diamond_potential_data.csv", {}

    def done(_):
        if not p.exists() or any(f.name.endswith((".part", ".crdownload")) for f in dl.iterdir()):
            return False
        n = p.stat().st_size
        ok = n > 0 and seen.get("n") == n
        seen["n"] = n
        return ok
    WebDriverWait(None, 60, poll_frequency=0.25).until(done)
    lines = p.read_text(encoding="utf-8").splitlines()
    # $BASE: x_A,y_A,value
    assert lines[0] == "x_A,y_A,potential_Ha_per_e", lines[0]
    assert len(lines[1].split(",")) == 3 and float(lines[1].split(",")[2]) > 0
    U.no_errors(drv)
