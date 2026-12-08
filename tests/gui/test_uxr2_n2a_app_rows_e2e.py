"""UXR2-n2a, the app.js rows granted in wave 9 (UXR2-m1 hand-off "For the later holder of app.js"; UXR2-p3 hand-off
"Kind chips"), in Firefox and Chromium:

- the Timeline's energy card (drawEnergy) and the Inspector's SCF card of a single point (renderScfCard) on a log
  axis: ticks at whole decades only, labeled "1", "10" or 10 with a raised exponent and a true minus ("10−5" as text), never "1e-5";
  horizontal; consecutive labels the same pixel step apart; the linear view keeps plain numbers;
- the Explorer's kind chips are one Tab stop: Tab reaches the chosen kind's chip, the arrow keys move between the
  chips, and the next Tab leaves the row.

Expected values: the label forms are k's rule for the figures (UXR-G2b G2b-13: "1e0", "1e-5" are the defect); the
optimization is the demo folder's own output, the single point the example suite's diamond SP (7 SCF cycles)."""
import lzma

import pytest

import guiharness as H
import test_uxr2_n2a_frame_e2e as F

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

DECADE = r"^(1|10|10−?\d+|[25]|[25]0|[25]×10(−\d+|[2-9]|\d{2,}))$"   # decadeLabel: a decade, or 2 or 5 times one
PLAIN = r"^[−-]?\d+(\.\d+)?$"


@pytest.fixture(scope="module", params=F.BROWSERS)
def app(request, tmp_path_factory):
    a = F.start(tmp_path_factory.mktemp(f"n2a_app_{request.param}"), request.param)
    try:
        yield a
    finally:
        F.stop(a)


@pytest.fixture
def drv(app):
    F.reset(app.drv)
    return app.drv


TICKS = r"""
const c = document.querySelector(arguments[0]), svg = c && c.querySelector('svg.echart');
if (!svg) return null;
const t = [...svg.querySelectorAll('text.tick[text-anchor=end]')];
if (!t.length) return null;
return t.map((e) => [e.textContent, +e.getAttribute('y'), e.getAttribute('transform') || '']);"""


def _log10_of(label):
    """The log10 of the value a log-axis label stands for: "1", "10", "10−5", "2", "50", "2×10−5"."""
    import math
    m, _, ten = label.rpartition("×")
    if not m and ten in ("2", "5", "20", "50"):
        return math.log10(int(ten))
    k = {"1": 0, "10": 1}.get(ten)
    k = int(ten[2:].replace("−", "-")) if k is None else k
    return (math.log10(int(m)) if m else 0) + k


def check_log(ticks):
    import re
    assert len(ticks) >= 1, ticks
    assert all(re.match(DECADE, x[0]) and "rotate" not in x[2] for x in ticks), ticks
    # every label at its value's place: pixels per decade the same between each pair of ticks (1, 2, 5 or decades)
    per = [(b[1] - a[1]) / (_log10_of(b[0]) - _log10_of(a[0])) for a, b in zip(ticks, ticks[1:])]
    assert not per or max(per) - min(per) <= 0.01 * max(abs(x) for x in per), ticks


def check_plain(ticks):
    import re
    assert ticks and all(re.match(PLAIN, x[0]) for x in ticks), ticks


def test_the_energy_card_on_a_log_axis(drv):
    F.open_doc(drv, "outputs/Ag2Br3_opt_unfinished.out", atoms=False)
    drv.execute_script("document.querySelector(\".bottom-tab[data-bottom='timeline']\").click()")
    check_plain(H.wait(drv, TICKS, 60, "#o-energy"))
    btn = H.wait(drv, "return document.getElementById('o-e-log')", 10)
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", btn)
    ActionChains(drv).move_to_element(btn).click().perform()
    H.wait(drv, "return document.getElementById('o-e-log').getAttribute('aria-pressed') === 'true'", 10)
    check_log(H.wait(drv, "const t = (() => {" + TICKS + "})(); return t && !t.some((x) => /e/.test(x[0])) && t", 20, "#o-energy"))
    F.no_errors(drv)


SP = F.SUITE / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.out.xz"
SCF = '#inspector .insp-section[data-key="scf"] .scf-card'


def test_the_scf_card_on_a_log_axis(app, drv):
    (app.root / "sp").mkdir(exist_ok=True)
    (app.root / "sp" / "diamond_sp.out").write_bytes(lzma.decompress(SP.read_bytes()))
    drv.execute_script("Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.scfcard.'))"
                       ".forEach((k) => localStorage.removeItem(k))")
    F.open_doc(drv, "sp/diamond_sp.out", atoms=False)
    check_log(H.wait(drv, TICKS, 60, SCF))
    # the element's own click, as test_scf_timeline_e2e.py does (a pointer move into the Inspector's scrolled column
    # missed the button in Firefox)
    H.wait(drv, "return document.querySelector(arguments[0] + ' [data-s=\"log\"]')", 10, SCF).click()
    check_plain(H.wait(drv, "const r = document.querySelector(arguments[0]); if (!r || r.querySelector('[data-s=\"log\"]')"
                            ".getAttribute('aria-pressed') !== 'false') return null; return (() => {" + TICKS + "})()", 20, SCF))
    F.no_errors(drv)


def test_the_kind_chips_are_one_tab_stop(drv):
    drv.execute_script("window.MACE.state.filter = 'all'; window.MACE.state.text = ''; window.MACE.renderFiles()")
    H.wait(drv, "return document.querySelectorAll('#kind-chips .kind-chip').length > 2", 30)
    chips = drv.execute_script("return [...document.querySelectorAll('#kind-chips .kind-chip')].map((b) => b.dataset.f)")
    # start just before the row: the element that precedes it in the page's order
    drv.execute_script("const s = document.getElementById('file-filter') || document.querySelector('#explorer input');"
                       " if (s) s.focus();")
    on = lambda: drv.execute_script("const a = document.activeElement; return a && a.classList.contains('kind-chip') ? a.dataset.f : null")  # noqa: E731
    for _ in range(4):
        if on():
            break
        ActionChains(drv).send_keys(Keys.TAB).perform()
    assert on() == "all", on()
    ActionChains(drv).send_keys(Keys.ARROW_RIGHT).perform()
    assert on() == chips[1]
    ActionChains(drv).send_keys(Keys.END).perform()
    assert on() == chips[-1]
    ActionChains(drv).send_keys(Keys.TAB).perform()
    assert on() is None, "Tab stayed in the chips"
    F.no_errors(drv)
