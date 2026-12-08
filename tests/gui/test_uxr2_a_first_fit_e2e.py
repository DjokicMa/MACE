"""U-004, U-005 (UXR-116 116-01, UXR-116b 116b-01, 116b-02): the default view fits the structure on every open,
with Reduce motion on or off, in Firefox and Chromium at 1280x800 and 1920x1080.

The fit (js/editor/main.js ``fitDrawn``) read the pane's size from the canvas element, which under Reduce motion still
had its old size: on the first open of a session 670 px (the structure overflowed the pane, Chromium), on later opens
0 (the fit stopped at 63 % of the designed size, both browsers; 1.1.6 too). The viewer is now sized to its element
once per fit, before anything projects, and the fit reads the viewer's own size.

A fresh profile with ``reduceMotion`` "on" (then the default motion setting) opens SOD.cif, diamond_opt.cif and
SOD.cif again; after each open every atom's projected center is inside the 3D pane and the drawing (each atom at its
drawn radius and the cell's corners, measured from the pane's center as the fit does) fills 80 to 92 % of the pane's
limiting side (the design is 88 %, ``FIT_FILL``).

The first-open overflow shows only while the first structure request is slow (UXR-116b §3a item 3: the setting rows
took most of it, U-007); once that request is quick the first open may fit without this row's change. The later
opens are the lasting pin of this row."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

SUITE = H.REPO_ROOT / "examples" / "suite"
SOD = SUITE / "1-porous" / "SOD" / "structure" / "SOD.cif"
DIAMOND = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
CASES = [(b, w, h, m) for b in ("firefox", "chromium") for (w, h) in ((1280, 800), (1920, 1080)) for m in ("on", "default")]
LO, HI = 0.80, 0.92

# the drawing's extent as the fit measures it: every displayed atom at its drawn radius, from the pane's center
FILL = """const vp = window.__mace.viewport, cam = vp.camera(), sc = vp.scene(), d = sc && sc.display;
if (!d || !d.n) return null;
cam.invalidate();
const c = cam.calibrate(), R = sc.drawnRadii, host = document.getElementById('viewer-main');
const W = host.clientWidth, Hh = host.clientHeight, cx = W / 2, cy = Hh / 2;
let hw = 0, hh = 0, inside = true;
for (let k = 0; k < d.n; k++) {
  const [x, y] = cam.screenOf([d.cart[3 * k], d.cart[3 * k + 1], d.cart[3 * k + 2]]), r = (R && R[k] ? R[k] : 0.5) * c.s;
  if (!(x >= 0 && x <= W && y >= 0 && y <= Hh)) inside = false;
  hw = Math.max(hw, Math.abs(x - cx) + r); hh = Math.max(hh, Math.abs(y - cy) + r);
}
// the drawn cell's corners (Display Range 1x1x1: the unit cell), as the fit counts them
const s = window.__mace.doc().structure, L = s && s.cell;
if (L && L.length === 3 && window.__mace.viewState().cell) for (const i of [0, 1]) for (const j of [0, 1]) for (const k of [0, 1]) {
  const p = [0, 1, 2].map((t) => i * L[0][t] + j * L[1][t] + k * L[2][t]), [x, y] = cam.screenOf(p);
  hw = Math.max(hw, Math.abs(x - cx)); hh = Math.max(hh, Math.abs(y - cy));
}
return {fill: Math.max(hw / cx, hh / cy), inside, pane: [W, Hh], n: d.n};"""

# the 3D views' paints settled: 20 animation frames in a row without a "mace-painted" (at most 900 frames), read in the
# page, no fixed wait (tests/test_health_ratchet.py counts those)
QUIET = """const done = arguments[arguments.length - 1]; let n = 0, last = -1, still = 0, frames = 0;
const on = () => { n += 1; }; document.addEventListener('mace-painted', on);
const tick = () => { frames += 1; if (n === last) still += 1; else { still = 0; last = n; }
  if (still >= 20 || frames > 900) { document.removeEventListener('mace-painted', on); done(n); } else requestAnimationFrame(tick); };
requestAnimationFrame(tick);"""


def quiet(drv):
    return drv.execute_async_script(QUIET)


@pytest.fixture(params=CASES, ids=[f"{b}-{w}x{h}-motion-{m}" for b, w, h, m in CASES])
def session(request, tmp_path):
    name, w, h, motion = request.param
    root = tmp_path / "data"
    root.mkdir()
    shutil.copyfile(SOD, root / "SOD.cif")
    shutil.copyfile(DIAMOND, root / "diamond_opt.cif")
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(name, width=w, height=h)
        drv.set_script_timeout(120)
        H.load(drv, base)
        if motion == "on":
            drv.execute_script("window.__mace.settings.set('reduceMotion', 'on')")
        yield drv, request.param
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def open_and_measure(drv, path):
    U.open_doc(drv, path)
    # the fit follows the pane's settled size (watchFit): the reading once the paints have settled
    quiet(drv)
    return drv.execute_script(FILL)


def test_every_open_fits_the_structure(session):
    drv, (name, w, h, motion) = session
    seen = []
    for path in ("SOD.cif", "diamond_opt.cif", "SOD.cif"):
        m = open_and_measure(drv, path)
        seen.append((path, m))
        assert m and m["inside"] and LO <= m["fill"] <= HI, (name, w, h, motion, seen)
    U.no_errors(drv)
