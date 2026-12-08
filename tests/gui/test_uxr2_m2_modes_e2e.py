"""The normal modes document (js/docs/freq.js) in Firefox and Chromium, on the example suite's diamond QHA and FREQ
outputs and the ethylene carbonate FREQ output.

U-153 (UXR-G2 G2-34): a QHA output opens as its normal modes, and its modes document has a button "Quasi-harmonic
Results" (where a FREQ output's document has "Dielectric") that opens the quasi-harmonic results document; a FREQ
output's modes document has no such button."""
import lzma
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

BROWSERS = ("firefox", "chromium")
SUITE = H.REPO_ROOT / "examples" / "suite"
FILES = {
    "diamond/QHA": [SUITE / "2-dense-3d/diamond/QHA" / f for f in ("diamond_qha.out.xz", "diamond_qha.d12", "diamond_qha.EOSINFO.DAT")],
    "diamond/FREQ": [SUITE / "2-dense-3d/diamond/FREQ" / f for f in ("diamond_freq.out.xz", "diamond_freq.d12")],
    "EC/FREQ": [SUITE / "5-molecule-0d/EC/FREQ" / f for f in ("EC_freq.out.xz", "EC_freq.d12")],
}
QHA, FREQ, EC = "diamond/QHA/diamond_qha.out", "diamond/FREQ/diamond_freq.out", "EC/FREQ/EC_freq.out"


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2m2_modes_{request.param}")
    root = H.examples_copy(tmp)
    for sub, files in FILES.items():
        (root / sub).mkdir(parents=True)
        for f in files:
            if f.suffix == ".xz":
                (root / sub / f.stem).write_bytes(lzma.decompress(f.read_bytes()))
            else:
                shutil.copyfile(f, root / sub / f.name)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
        yield drv, request.param
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


@pytest.fixture
def fresh(app):
    U.reset(app[0])
    app[0].execute_script("window.__mace.closeAll(); window.__mace.settings.set('reduceMotion', 'on')")
    return app


def open_modes(drv, path):
    """The output as a user opens it (Explorer › open: a QHA or FREQ output opens as its modes)."""
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))", path)
    H.wait(drv, "const v = window.__mace.freqView, s = v && v.state(); const d = window.__mace.activeDoc();"
                " return !!(s && s.mode && d && d.kind === 'freq' && d.path === arguments[0])", 120, path)


def listed(drv, path):
    """The Explorer has read the output's calculation (its details), as when a user sees it listed."""
    H.wait(drv, "const d = window.MACE.state.details && window.MACE.state.details[arguments[0]]; return !!(d && d.refined && d.calc)", 120, path)


QHA_BUTTON = """return [...document.querySelectorAll('#freq-host .fv-head button')].filter((b) => !b.hidden && b.offsetParent !== null)
  .map((b) => b.textContent.trim())"""


def test_a_qha_outputs_modes_lead_to_its_quasi_harmonic_results(fresh):
    drv = fresh[0]
    listed(drv, QHA)
    assert drv.execute_script("return window.MACE.state.details[arguments[0]].calc", QHA) == "QHA"
    open_modes(drv, QHA)
    shown = drv.execute_script(QHA_BUTTON)
    assert "Quasi-harmonic Results" in shown, shown
    assert "Dielectric" not in shown, shown
    drv.execute_script("[...document.querySelectorAll('#freq-host .fv-head button')].find((b) => b.textContent.trim() === 'Quasi-harmonic Results').click()")
    H.wait(drv, "const d = window.__mace.activeDoc(); return !!(d && d.kind === 'mech' && d.path === arguments[0])", 60, QHA)
    # the results document shows the run's quasi-harmonic results (no error in its place)
    H.wait(drv, "const h = document.getElementById('mech-host'); return !!h && !h.hidden && /Quasi-harmonic/.test(h.innerText) && !/No elastic/.test(h.innerText)", 120)
    U.no_errors(drv)


def test_a_freq_outputs_modes_have_no_quasi_harmonic_button(fresh):
    drv = fresh[0]
    listed(drv, FREQ)
    open_modes(drv, FREQ)
    shown = drv.execute_script(QHA_BUTTON)
    assert "Quasi-harmonic Results" not in shown, shown
    U.no_errors(drv)


def modes_tab(drv):
    drv.execute_script("const t = [...document.querySelectorAll('[role=tab]')].find((x) => /^Modes$/.test(x.textContent.trim())); t.click()")
    H.wait(drv, "const g = document.querySelector('.bottom-pane.modes .fm-grid'); return !!g && g.offsetParent !== null && g.querySelectorAll('.fm-row').length > 0", 30)


STRIP = """const s = document.querySelector('.bottom-pane.modes .fm-spec'), b = s.getBoundingClientRect();
  const box = (e) => { const r = e.getBoundingClientRect(); return [r.left - b.left, r.top - b.top, r.right - b.left, r.bottom - b.top]; };
  return {w: b.width, h: b.height,
    ticks: [...s.querySelectorAll('text.tick')].map((t) => [t.textContent, box(t)]),
    unit: [...s.querySelectorAll('text')].filter((t) => /cm⁻¹/.test(t.textContent)).map((t) => [t.textContent, box(t)]),
    sticks: [...s.querySelectorAll('line.ir, line.ra')].map((l) => box(l))}"""


def test_the_modes_tab_has_a_wavenumber_axis_units_and_no_activity_for_zero_modes(fresh):
    """U-154, the modes half (UXR-G2 G2-36): the IR ↑ / Raman ↓ strip has a wavenumber axis (round ticks, cm⁻¹)
    below its sticks; the table heads give the units ("IR (km/mol)", "Raman (arb. units)"), whole; the zero modes
    (translations and rotations, |ν| < 1 cm⁻¹) show "—" for activity."""
    drv = fresh[0]
    open_modes(drv, EC)
    modes_tab(drv)
    heads = drv.execute_script("return [...document.querySelectorAll('.bottom-pane.modes .fm-head [role=columnheader]')].map((h) => [h.textContent.trim(), h.scrollWidth, h.clientWidth])")
    assert [h[0] for h in heads] == ["#", "cm⁻¹", "Irrep", "IR (km/mol)", "Raman (arb. units)", "Active"], heads
    assert all(sw <= cw + 1 for _, sw, cw in heads), heads
    rows = drv.execute_script("return [...document.querySelectorAll('.bottom-pane.modes .fm-row')].map((r) => [...r.querySelectorAll('[role=gridcell]')].map((c) => c.textContent.trim()))")
    zero = [r for r in rows if abs(float(r[1])) < 1]
    assert zero and all(r[5] == "—" for r in zero), zero
    assert all(r[5] != "—" for r in rows if abs(float(r[1])) >= 1), rows
    s = drv.execute_script(STRIP)
    vals = [float(t[0].replace(",", "")) for t in s["ticks"]]
    assert len(vals) >= 3 and vals == sorted(vals) and vals[0] == 0, s["ticks"]
    assert all(round(v) == v and v % 100 == 0 for v in vals), vals                 # round values
    xs = [(t[1][0] + t[1][2]) / 2 for t in s["ticks"]]
    assert xs == sorted(xs), s["ticks"]
    assert s["unit"], s
    bottom_of_sticks = max(l[3] for l in s["sticks"])
    for _, (x0, y0, x1, y1) in s["ticks"] + s["unit"]:
        assert x0 >= -1 and x1 <= s["w"] + 1 and y1 <= s["h"] + 1, s       # inside the strip
        assert y0 >= bottom_of_sticks - 1, s                                 # under the sticks, not over them
    U.no_errors(drv)


def test_the_mode_sections_amplitude_sentence_takes_the_sections_width(fresh):
    """U-159, its first half (UXR-G3 G3-29): Inspector › Mode's sentence under the Exaggeration slider ("True size:
    the largest atom moves …") runs across the section's width, not down a 120 px label column beside empty space."""
    drv = fresh[0]
    open_modes(drv, FREQ)
    H.wait(drv, "const n = document.querySelector('.fo-amp-note'); return !!n && /True size/.test(n.textContent) && n.offsetParent !== null", 30)
    m = drv.execute_script("""const n = document.querySelector('.fo-amp-note'), r = document.createRange(); r.selectNodeContents(n);
      const rs = [...r.getClientRects()], sec = n.parentElement.getBoundingClientRect();
      const tops = new Set(rs.map((x) => Math.round(x.top)));
      return {text: Math.max(...rs.map((x) => x.right)) - Math.min(...rs.map((x) => x.left)), section: sec.width, lines: tops.size}""")
    assert m["text"] >= 0.8 * m["section"], m
    assert m["lines"] <= 3, m
    U.no_errors(drv)
