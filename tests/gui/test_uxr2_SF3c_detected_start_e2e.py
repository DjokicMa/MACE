"""UXR2-SF3c row 7 in the browser: Calculation Setup on the suite's hBN starts its Dimensionality row at the detected
kind, "2 - 2D (slab) (detected): SLAB", with the line "2D (slab): SLAB · detected from the structure"; a 3D
crystal's row (the suite's diamond) at "1 - 3D (bulk) (detected): CRYSTAL", its line naming the structure too.
Run in Firefox and Chromium (``MACE_GUI_BROWSER``)."""
import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import open_setup

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

HBN = "suite/3-slab-2d/hBN/structure/hBN.cif"
DIAMOND = "suite/2-dense-3d/diamond/OPT/diamond_opt.cif"
# the Dimensionality row of CRYSTAL's form as a user sees it: the entry shown, the line under it
ROW = """const r = document.querySelector('#inspector .sf-field[data-key="dimensionality"]'); if (!r) return null;
  const s = r.querySelector('select'), m = r.querySelector(':scope > .sf-meta');
  return {shown: s ? s.options[s.selectedIndex].textContent.trim() : null, line: m ? m.textContent.trim() : null,
          marked: s ? [...s.options].filter((o) => o.textContent.includes('(detected)')).length : null}"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    import shutil
    tmp = tmp_path_factory.mktemp("sf3c_start")
    root = tmp / "root"
    for rel in (HBN, DIAMOND):                 # the two CIFs only: a whole examples copy is listed too late on a busy node
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(H.REPO_ROOT / "examples" / rel, root / rel)
    a = U.start_app(tmp, width=1280, height=800, root=root)
    try:
        for rel in (HBN, DIAMOND):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 60, rel)
        yield a
    finally:
        U.stop_app(a)


@pytest.mark.parametrize("path,shown,line", [
    (HBN, "2 - 2D (slab) (detected): SLAB", "2D (slab): SLAB · detected from the structure"),
    (DIAMOND, "1 - 3D (bulk) (detected): CRYSTAL", "3D (bulk): CRYSTAL · detected from the structure")],
    ids=["hBN", "diamond"])
def test_the_dimensionality_row_starts_at_the_detected_kind(app, path, shown, line):
    drv = app[0]
    U.reset(drv, 1280, 800)
    open_setup(drv, path)
    got = H.wait(drv, ROW, 120)
    assert got == {"shown": shown, "line": line, "marked": 1}, got
