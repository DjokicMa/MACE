"""Compare Convergence (plan E12 fallback) in headless Firefox with real
clicks: Ctrl-click several outputs in the Explorer, right-click › Compare
Convergence opens one plot with a trace per run (energy per atom above the
lowest final energy of the set, each run's stop sentence in its legend).
The shipped demo outputs only (runs in CI)."""
import time

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

RUNS = ["outputs/Ag2Br3_opt_unfinished.out", "outputs/Si_sp.out", "outputs/graphene_slab_sp.out"]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("convergence"))
    try:
        yield a
    finally:
        U.stop_app(a)


def row(drv, path):
    drv.execute_script("window.MACE.state.filter = 'all'; window.MACE.state.text = ''; window.MACE.renderFiles()")
    el = drv.find_element(By.CSS_SELECTOR, f'#file-list .file[data-path="{path}"]')
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
    return el


def test_ctrl_click_and_compare_convergence(app):
    drv = app[0]
    U.reset(drv)
    H.wait(drv, "return window.MACE.state.details && window.MACE.state.details['outputs/Si_sp.out']", 60)
    for p in RUNS:
        ActionChains(drv).key_down(Keys.CONTROL).click(row(drv, p)).key_up(Keys.CONTROL).perform()
        time.sleep(0.15)
    picked = drv.execute_script("return [...window.MACE.state.selected]")
    assert sorted(picked) == sorted(RUNS)
    assert not drv.execute_script("return window.__mace.activeDoc()")           # picking opened nothing
    ActionChains(drv).context_click(row(drv, RUNS[0])).perform()
    item = H.wait(drv, "return [...document.querySelectorAll('.menu [role=menuitem]')].find((m) => m.textContent.includes('Compare Convergence'))", 10)
    ActionChains(drv).move_to_element(item).click().perform()
    H.wait(drv, "const s = window.__mace.plotView && window.__mace.plotView.state(); return s && s.kind === 'convergence' && s.drawn", 60)
    fig = drv.execute_script("return window.__mace.plotView.figure()")
    assert len(fig["traces"]) == 3
    names = [t["name"] for t in fig["traces"]]
    assert any(n.startswith("Ag2Br3_opt_unfinished.out · ") for n in names)
    ys = drv.execute_script("return window.__mace.plotView.el().data.map((t) => t.y[t.y.length - 1])")
    assert min(ys) == 0                                                          # the lowest final energy is the reference
    U.shot(drv, "convergence_compare")
    U.no_errors(drv)


def test_the_corrected_energies_are_drawn_and_listed(app):
    """An optimization with D3 and a single point at its final cell. The first point lacked the D3 term: it was drawn
    311 meV per atom too high, and the table of the two runs had no energy difference."""
    drv, root = app[0], app[2]
    data = H.REPO_ROOT / "tests" / "data"
    (root / "cmp").mkdir()
    runs = ["cmp/dia_opt.out", "cmp/dia_sp.out"]
    for name, src in zip(runs, ("existing_calcs/dia_opt.out", "hpcc_116/strain/dia_sp_dp_x_p0pct.out")):
        (root / name).write_bytes((data / src).read_bytes())
    U.reset(drv)
    drv.execute_async_script("const done = arguments[1]; window.__mace.openConvergence(arguments[0]).then(() => done(1))", runs)
    H.wait(drv, "const s = window.__mace.plotView && window.__mace.plotView.state(); return s && s.kind === 'convergence' && s.drawn"
                " && window.__mace.plotView.el().data.length === 2", 60)
    ys = drv.execute_script("return window.__mace.plotView.el().data.map((t) => Array.from(t.y))")
    lowest = -76.217187747023
    want = [(e - lowest) / 2 * 27211.386245988 for e in
            (-76.217159957139, -76.217205447083, -76.217215565143, -76.217187737807, -76.21718773781)]
    assert ys[0] == pytest.approx(want, abs=1e-6) and ys[1] == [0]
    assert max(ys[0]) < 0.4                                                      # meV per atom; it was 311
    U.shot(drv, "convergence_corrected")
    U.open_doc(drv, runs[0], wait_atoms=False)
    H.wait(drv, "return !!(window.MACE.state.traj && window.MACE.state.cmp)", 30)
    drv.execute_async_script("const done = arguments[1]; window.__mace.compareWith(arguments[0]).then(() => done(1))", runs[1])
    H.wait(drv, "return window.MACE.state.traj && window.MACE.state.traj.frames.length === 2", 30)
    drv.find_element(By.CSS_SELECTOR, ".cmp-subs [data-sub='energy']").click()
    # the chart draws both runs, and Copy as TSV gives its table
    drawn = H.wait(drv, "const c = document.querySelectorAll('#o-energy circle[data-frame] title'); return c.length === 2 && [...c].map((x) => x.textContent)", 15)
    drv.execute_script("document.querySelector('.cmp-copy').click()")
    head, *rows = [ln.split("\t") for ln in drv.execute_script("return window.__maceLastCopy").strip().split("\n")]
    e = [float(r[head.index("E (Ha)")]) for r in rows]
    assert e == pytest.approx([-76.21718773781, lowest], abs=1e-8), (head, rows)
    assert abs(float(rows[1][head.index("ΔE (meV)")])) < 0.01, rows              # the same cell: the same energy
    assert drawn == ["POINT 1, frame 0: 0 meV", "POINT 2, frame 1: -2.51e-4 meV"]
    U.shot(drv, "compare_corrected")
    U.no_errors(drv)
