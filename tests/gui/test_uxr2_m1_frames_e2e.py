"""The Frames view (js/results/thermo.js drawFrames, the frame player alone; UXR-G2 G2-32): the `mace animate ...`
command is one line of monospace text across the player's width with its Copy Command button (it wraps only at
spaces), not a narrow column of broken lines beside the 3D view; the 3D view takes the width the column held.
On a staged Quantum ESPRESSO relax (tests/test_qe_results_parity.stage), in the Properties tab at 1280x800 and
1920x1080."""
import sys

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
sys.path.insert(0, str(H.REPO_ROOT / "tests"))

PANE = ".bottom-pane.properties"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from test_qe_results_parity import stage
    tmp = tmp_path_factory.mktemp("m1_frames")
    root = tmp / "root"
    stage("F04_diamond_relax", root / "f04")
    a = U.start_app(tmp, root=root)
    a[0].execute_script("window.__mace.settings.set('reduceMotion', 'on')")
    try:
        yield a
    finally:
        U.stop_app(a)


BOXES = f"""const q = (s) => document.querySelector('{PANE} .frm-player ' + s);
  const b = (e) => {{ const r = e.getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }};
  const c = q('.thm-cli'), lh = parseFloat(getComputedStyle(c).lineHeight) || 1.2 * parseFloat(getComputedStyle(c).fontSize);
  return {{cli: b(c), lh, text: c.textContent, row: b(q('.thm-cli-row')), view: b(q('.thm-view')), ctl: b(q('.thm-ctl')),
    player: b(document.querySelector('{PANE} .frm-player')), mono: getComputedStyle(c).fontFamily}}"""


@pytest.mark.parametrize("size", [(1280, 800), (1920, 1080)])
def test_the_animate_command_is_one_line_across_the_player(app, size):
    drv = app[0]
    H.set_viewport(drv, *size)
    U.open_doc(drv, "f04/F04_diamond_relax.pwo", wait_atoms=False)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, f"return document.querySelectorAll('{PANE} [data-pview]').length > 0", 30)
    drv.execute_script(f"document.querySelector('{PANE} [data-pview=frames]').click()")
    H.wait(drv, f"return !!document.querySelector('{PANE} .frm-player .thm-cli') && !!document.querySelector('{PANE} .thm-view canvas')", 60)
    g = drv.execute_script(BOXES)
    assert g["text"] == "mace animate f04/F04_diamond_relax.pwo", g
    assert "mono" in g["mono"].lower(), g
    assert g["cli"][3] < 1.6 * g["lh"], f"the command takes {g['cli'][3]:.0f} px, more than one line of {g['lh']:.0f} px: {g}"
    # the row starts under the 3D view, at the player's left edge, and spans the player
    assert abs(g["row"][0] - g["player"][0]) <= 1 and g["row"][2] >= 0.9 * g["player"][2], g
    # the 3D view is wider than the controls' column: it took the width the command's column held
    assert g["view"][2] >= 1.5 * g["ctl"][2], g
