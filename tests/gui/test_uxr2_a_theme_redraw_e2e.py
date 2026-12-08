"""U-001 (UXR-G3b G3b-01): a theme change keeps the whole structure in the 3D view, in Firefox and Chromium.

With atom labels on, a distance measurement, polyhedra or a pore overlay, a theme change left only part of the
structure on screen (atoms and bonds gone, a few labels left): ``applyTheme`` rendered each viewer and dispatched
``mace-theme`` in the same task, and the editor answered with a redraw; a render followed by a redraw in one task, or
two redraws in one task, lost the structure layer (G3b's isolated steps E5, E6, E9; the trigger, not its cause inside
the drawing). The structure view now redraws once, in a microtask, for the two events of one change, and
``applyTheme`` does not render it first.

Each state, on the real ``mace gui``: Light, then Dark, then Light again through the theme setting (the View › Theme
command's own call), then an element color changed in Element Colors (``mace-colors``). After each change, measured on
a screenshot of the 3D view (what was painted): the count of pixels that are not the view's background is at least
80 % of the count before; the pixel at one atom's projected center is not the background; and back in Light the
picture is the one before the change (under 1 % of its pixels differ). Then Export Image (PNG) after a theme change
draws the bonds: it is the picture exported after the view is drawn again from scratch. An isosurface document
through the same theme change keeps its surface (reported, not a pin of this row: the volume view is its own)."""
import base64
import io
import lzma
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
Image = pytest.importorskip("PIL.Image")

BROWSERS = ("firefox", "chromium")
SUITE = H.REPO_ROOT / "examples" / "suite"
SOD = SUITE / "1-porous" / "SOD" / "structure" / "SOD.cif"
CUBE = SUITE / "2-dense-3d" / "diamond" / "CHARGE+POTENTIAL" / "diamond_charge+potential_DENS.CUBE.xz"
# the 3D views' paints settled: 20 animation frames in a row without a "mace-painted" (at most 900 frames), read in the
# page, no fixed wait (tests/test_health_ratchet.py counts those)
QUIET = """const done = arguments[arguments.length - 1]; let n = 0, last = -1, still = 0, frames = 0;
const on = () => { n += 1; }; document.addEventListener('mace-painted', on);
const tick = () => { frames += 1; if (n === last) still += 1; else { still = 0; last = n; }
  if (still >= 20 || frames > 900) { document.removeEventListener('mace-painted', on); done(n); } else requestAnimationFrame(tick); };
requestAnimationFrame(tick);"""


def quiet(drv):
    return drv.execute_async_script(QUIET)


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2a_theme_{request.param}")
    root = H.examples_copy(tmp)
    (root / "porous").mkdir()
    shutil.copyfile(SOD, root / "porous" / "SOD.cif")
    (root / "cubes").mkdir()
    (root / "cubes" / "diamond_DENS.CUBE").write_bytes(lzma.decompress(CUBE.read_bytes()))
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(300)
        H.load(drv, base)
        yield drv, request.param
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    theme(drv, "light")
    drv.execute_script("window.__mace.settings.set('labels', 'none')")
    return app


def theme(drv, t):
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", t)
    H.wait(drv, "return document.documentElement.dataset.theme === arguments[0]", 10, t)
    quiet(drv)


def bg(drv):
    return tuple(drv.execute_script("""const c = document.createElement('canvas').getContext('2d');
        c.fillStyle = window.__mace.viewState().background; c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data].slice(0, 3)"""))


def view(drv):
    """The 3D view as painted: a screenshot cropped to the canvas, and the canvas's top left in the screenshot."""
    r = drv.execute_script("const b = document.querySelector('#viewer-main canvas').getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]")
    box = tuple(int(round(x)) for x in r)
    return Image.open(io.BytesIO(drv.get_screenshot_as_png())).convert("RGB").crop(box)


def far(p, q, d=40):
    return abs(p[0] - q[0]) + abs(p[1] - q[1]) + abs(p[2] - q[2]) > d


def fg(img, b):
    return sum(1 for p in img.getdata() if far(p, b))


def differ(a, b):
    pa, pb = list(a.getdata()), list(b.getdata())
    return sum(1 for p, q in zip(pa, pb) if far(p, q)) / max(1, len(pa))


def atom_pixel(drv, img, i=0):
    p = H.atom_screen(drv, i)
    return img.getpixel((int(p["x"]), int(p["y"])))


def check(drv, before, what):
    img, b = view(drv), bg(drv)
    n0, n1 = fg(before[0], before[1]), fg(img, b)
    assert n1 >= 0.8 * n0, (what, n1, n0)
    assert far(atom_pixel(drv, img), b), (what, atom_pixel(drv, img), b)
    return img, b


def set_state(drv, state):
    drv.execute_script("window.__mace.closeAll()")
    if state == "pores":
        U.open_doc(drv, "porous/SOD.cif")
        drv.execute_script("window.__mace.run('analysis.structure.porosity')")
        H.wait(drv, "return !![...document.querySelectorAll('dialog[open] button')].find((b) => /Compute Pores/.test(b.textContent))", 30)
        drv.execute_script("[...document.querySelectorAll('dialog[open] button')].find((b) => /Compute Pores/.test(b.textContent)).click()")
        H.wait(drv, "const d = document.querySelector('dialog[open]'); return d && /Largest included sphere/.test(d.innerText)", 300)
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    else:
        U.open_doc(drv, "structures/MgO.cif")
        if state == "labels":
            drv.execute_script("window.__mace.run('view.labels.element')")
        elif state == "measure":
            from selenium.webdriver.common.keys import Keys
            H.click_atom(drv, 0)
            H.click_atom(drv, 4, mods=(Keys.SHIFT,))
            drv.execute_script("window.__mace.run('tool.measureSelection')")
            H.wait(drv, "return window.__mace.viewport.labels().length >= 1", 20)
            drv.execute_script("window.__mace.run('select.none')")
            H.wait(drv, "return window.__mace.viewport.labels().length >= 1", 20)
        elif state == "poly":
            drv.execute_script("window.__mace.run('view.polyhedra')")
            H.wait(drv, "const p = window.__mace.viewport.polyhedra(); return p && p.on && p.count > 0", 60)
    quiet(drv)


def recolor(drv):
    """Element Colors: O drawn in another color (a live draft, mace-colors). The dialog covers the view: it is made
    invisible (not closed) for the measurement that follows; closing it drops the draft (mace-colors again)."""
    drv.execute_script("window.__mace.run('view.elementColors')")
    H.wait(drv, "return document.getElementById('palette-editor') && document.getElementById('palette-editor').open", 20)
    drv.execute_script("""document.querySelector('#palette-editor .pe-cell[data-sym="O"]').click();
        const c = document.getElementById('pe-color'); c.value = '#2050d0'; c.dispatchEvent(new Event('input', {bubbles: true}))""")
    H.wait(drv, "return !!window.MACE.state.paletteDraft", 20)
    quiet(drv)
    drv.execute_script("""const s = document.createElement('style'); s.id = 'uxr2a-hide';
        s.textContent = '#palette-editor, #palette-editor::backdrop { visibility: hidden !important; }'; document.head.appendChild(s);""")
    quiet(drv)


def uncover(drv):
    drv.execute_script("const s = document.getElementById('uxr2a-hide'); if (s) s.remove();")


@pytest.mark.parametrize("state", ["labels", "measure", "poly", "pores"])
def test_a_theme_change_keeps_the_whole_structure(fresh, state):
    drv = fresh[0]
    set_state(drv, state)
    first = (view(drv), bg(drv))
    assert fg(*first) > 2000, "nothing drawn before the change"
    theme(drv, "dark")
    dark = check(drv, first, (state, "dark"))
    theme(drv, "light")
    light = check(drv, dark, (state, "light again"))
    assert differ(first[0], light[0]) < 0.01, (state, "light again differs from light", differ(first[0], light[0]))
    recolor(drv)
    check(drv, light, (state, "element colors"))
    uncover(drv)
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    H.wait(drv, "return !window.MACE.state.paletteDraft", 20)
    quiet(drv)
    check(drv, light, (state, "element colors closed"))
    U.no_errors(drv)


def export_png(drv):
    drv.execute_script("window.__mace.run('file.exportImage')")
    H.wait(drv, "const d = document.getElementById('export-image'); return !!d && d.open", 20)
    drv.execute_script("""const d = document.getElementById('export-image');
        d.querySelector('[data-k="size"]').value = '1';            // Viewport
        const t = d.querySelector('[data-k="transparent"]'); if (t) t.checked = false;
        d.dispatchEvent(new Event('change', {bubbles: true}));""")
    url = drv.execute_async_script("""const done = arguments[0];
        window.__maceExportHook = (url) => done(url);
        document.querySelector('#export-image [data-v="export"]').click();""")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def test_export_image_after_a_theme_change_draws_the_bonds(fresh):
    """MgO with a measurement, Light to Dark, Export Image (PNG, Viewport): the picture is the one exported after
    the view is drawn again from scratch (Bonds off and on), so it holds the bonds and the measurement; the broken
    view's picture had the atoms and the cell only (UXR2-a probe p1b: 9.8 % of its pixels differ)."""
    drv = fresh[0]
    set_state(drv, "measure")
    light = (view(drv), bg(drv))
    theme(drv, "dark")
    img, b = export_png(drv), bg(drv)
    assert fg(img, b) >= 0.8 * fg(*light), (fg(img, b), fg(*light))
    drv.execute_script("window.__mace.run('view.bonds')")
    quiet(drv)
    drv.execute_script("window.__mace.run('view.bonds')")
    quiet(drv)
    redrawn = export_png(drv)
    assert img.size == redrawn.size and differ(img, redrawn) < 0.01, ("export after the theme change", differ(img, redrawn))
    theme(drv, "light")
    U.no_errors(drv)


def test_an_isosurface_keeps_its_surface_through_a_theme_change(fresh):
    """Reported, not this row's pin: the volume view (js/docs/volume.js) answers mace-theme with its own draw.
    The suite's diamond density at its default level is small lobes, and carbon's dark spheres are close to the Dark
    background (a count against it is not a loss: UXR2-a's captures), so Dark keeps half of the count only, and the
    measure is Light again: the first picture (the same render-then-redraw pair runs on that change too)."""
    drv = fresh[0]
    drv.execute_script("window.__mace.closeAll()")
    drv.execute_async_script("const d = arguments[1]; window.__mace.open(arguments[0]).then(() => d(1), () => d(0))", "cubes/diamond_DENS.CUBE")
    H.wait(drv, "const s = window.__mace.volumeView && window.__mace.volumeView.state(); return s && s.surfaces > 0", 120)
    quiet(drv)
    sel = "const c = [...document.querySelectorAll('.views .panel.active canvas')].find((x) => x.getBoundingClientRect().width > 100); const b = c.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]"

    def shot():
        box = tuple(int(round(x)) for x in drv.execute_script(sel))
        return Image.open(io.BytesIO(drv.get_screenshot_as_png())).convert("RGB").crop(box)
    before = shot()
    b0 = before.getpixel((2, 2))
    U.shot(drv, f"uxr2a_iso_{fresh[1]}_light")
    theme(drv, "dark")
    after = shot()
    b1 = after.getpixel((2, 2))
    U.shot(drv, f"uxr2a_iso_{fresh[1]}_dark")
    assert fg(after, b1) > 0.5 * fg(before, b0), (fg(after, b1), fg(before, b0))
    theme(drv, "light")
    again = shot()
    assert differ(before, again) < 0.01, ("light again differs from light", differ(before, again))
    U.no_errors(drv)
