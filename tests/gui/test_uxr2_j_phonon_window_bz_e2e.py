"""U-114 (UXR-G2 G2-39): a phonon plot's frequency window, and the Brillouin-zone sketch's point labels.

On the real ``mace gui`` with the example suite's runs, in Firefox and Chromium:
* the diamond phonon dispersion (fort.25) has "Frequency from / to" rows in the unit shown, in Plot options and in the
  ⋯ Plot Options popover; 0 to 1500 cm⁻¹ draws that axis range; Units ▾ › THz shows the same window in THz (the
  rows and the axis), as Units converts;
* the sketch of the zone (diamond's, hBN's and the phonon run's) draws each point's label beside its point: the
  label's box lies inside the sketch and its center within 14 px of the point, and the box holds the label's ink."""
import io
import lzma
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")
Image = pytest.importorskip("PIL.Image")

BROWSERS = ("firefox", "chromium")
SUITE = H.REPO_ROOT / "examples" / "suite"
FILES = ("2-dense-3d/diamond/BAND/diamond_band.BAND.DAT", "2-dense-3d/diamond/BAND/diamond_band.d3", "2-dense-3d/diamond/BAND/diamond_band.out",
         "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.f25", "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.d12",
         "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.out",
         "3-slab-2d/hBN/BAND/hBN_band.BAND.DAT", "3-slab-2d/hBN/BAND/hBN_band.d3", "3-slab-2d/hBN/BAND/hBN_band.out")
PHONON = "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.f25"
BANDS = ["2-dense-3d/diamond/BAND/diamond_band.BAND.DAT", "3-slab-2d/hBN/BAND/hBN_band.BAND.DAT", PHONON]


def copy_suite(root):
    for rel in FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if (SUITE / rel).exists():
            shutil.copyfile(SUITE / rel, dst)
        else:
            dst.write_bytes(lzma.decompress((SUITE / (rel + ".xz")).read_bytes()))


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2j_phonon_{request.param}")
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


def type_into(drv, sel, value):
    drv.execute_script("const i = document.querySelector(arguments[0]); i.value = arguments[1]; i.dispatchEvent(new Event('change', {bubbles: true}))", sel, value)


def yrange(drv):
    H.wait(drv, "return window.__mace.plotView.state().drawn", 30)
    return drv.execute_script("return window.__mace.plotView.el().layout.yaxis.range")


def test_phonon_frequency_rows_in_the_unit_shown(app):
    drv = app
    show(drv, PHONON)
    rows = drv.execute_script("""return ['po-fmin', 'po-fmax'].map((id) => { const i = document.getElementById(id); const l = i && i.closest('.po-row');
      return l ? [l.querySelector('span').textContent, l.querySelector('.po-u').textContent] : null; })""")
    assert rows == [["Frequency from", "cm⁻¹"], ["Frequency to", "cm⁻¹"]], rows
    type_into(drv, "#po-fmin", "0")
    H.wait(drv, "return document.getElementById('po-fmax') && window.__mace.plotView.state().opts.fmin === 0", 10, "from")
    type_into(drv, "#po-fmax", "1500")
    H.wait(drv, "const r = window.__mace.plotView.el().layout.yaxis.range; return r && Math.abs(r[1] - 1500) < 1e-6", 30, "range in cm-1")
    assert [round(v, 6) for v in yrange(drv)] == [0, 1500]
    # Units ▾ › THz: the window stays, in THz
    drv.find_element("css selector", "#plot-host .pk-units").click()
    H.wait(drv, "return !!document.querySelector('.pk-menu')", 10)
    drv.execute_script("[...document.querySelectorAll('.pk-menu button')].find((b) => b.textContent.trim() === 'THz').click()")
    H.wait(drv, "return window.__mace.plotView.state().opts.unit === 'THz' && document.querySelector('#po-fmax').closest('.po-row').querySelector('.po-u').textContent === 'THz'", 30, "THz")
    r = yrange(drv)
    shown = float(drv.execute_script("return document.getElementById('po-fmax').value"))
    assert abs(r[1] - shown) < 1e-3 * shown, (r, shown)
    assert abs(shown - 1500 / 33.35641) < 0.01, shown          # 1 THz = 33.35641 cm⁻¹
    # the popover has the same rows
    drv.find_element("css selector", "#plot-host .pk-more").click()
    H.wait(drv, "return !!document.querySelector('.pk-pop')", 10)
    pop = drv.execute_script("return document.querySelector('.pk-pop').innerText")
    assert "Axes & Ranges" in pop and "Frequency from" in pop and "Frequency to" in pop, pop
    drv.execute_script("document.querySelector('.pk-pop').close()")
    U.no_errors(drv)


@pytest.mark.parametrize("path", BANDS, ids=["diamond", "hBN", "phonon"])
def test_zone_labels_sit_by_their_points_inside_the_sketch(app, path):
    drv = app
    show(drv, path)
    drv.execute_script("const s = document.querySelector('details.po-cat[data-cat=bz]'); s.open = true; s.scrollIntoView({block: 'center'})")
    H.wait(drv, "const b = window.__mace.plotView.bz(); return !!(b && b.loaded && b.fitted && (b.labels || []).length === b.points.length)", 40, "zone")
    # drawn again at the size it settled at
    drv.execute_async_script("const d = arguments[arguments.length - 1]; requestAnimationFrame(() => requestAnimationFrame(d))")
    st = drv.execute_script("return window.__mace.plotView.bz()")
    gl = drv.find_element("css selector", ".po-bz .kp-bz-gl")
    W, Hh = drv.execute_script("const g = document.querySelector('.po-bz .kp-bz-gl'); return [g.clientWidth, g.clientHeight]")
    img = Image.open(io.BytesIO(gl.screenshot_as_png)).convert("RGB")
    sx, sy = img.size[0] / W, img.size[1] / Hh
    bg = img.getpixel((2, 2))
    assert len(st["labels"]) == len(st["points"]) >= 3, st
    for lab in st["labels"]:
        l, t, r, b = lab["box"]
        px, py = lab["point"]
        assert l >= 0 and t >= 0 and r <= W and b <= Hh, lab
        cx, cy = (l + r) / 2, (t + b) / 2
        assert ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 <= 14, lab
        # the label's ink in its box, the point's own sphere (within 5 px of it) left out
        ink = sum(1 for x in range(int(l * sx), int(r * sx) + 1) for y in range(int(t * sy), int(b * sy) + 1)
                  if 0 <= x < img.size[0] and 0 <= y < img.size[1] and ((x / sx - px) ** 2 + (y / sy - py) ** 2) ** 0.5 > 5
                  and sum(abs(img.getpixel((x, y))[i] - bg[i]) for i in range(3)) > 120)
        assert ink >= 6, (lab, ink)
    U.no_errors(drv)
