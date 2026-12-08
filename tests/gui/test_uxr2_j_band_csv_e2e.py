"""U-120 (UXR-G2b G2b-05): a band structure's CSV names each column with its quantity and unit, and holds its DOS.

On the real ``mace gui`` with ``tests/data/spin_fe`` (a spin-polarized band structure with its DOS), in Firefox and
Chromium, Export ▾ › CSV writes into the download folder, and the file read back has: ``k_distance_bohr-1`` (the
BAND.DAT's own k column), ``band<k>_up_E-EF_eV`` and ``band<k>_down_E-EF_eV``, values of at most 6 decimals (the
first band's first value is the file's, in eV), then after one empty line the DOS block headed
``E-EF_eV,dos_..._states/eV``; a DOS shown alone writes the DOS block only."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.support.ui import WebDriverWait  # noqa: E402
pytest.importorskip("plotly")

BROWSERS = ("firefox", "chromium")
FE = H.REPO_ROOT / "tests" / "data" / "spin_fe"
HARTREE_EV = 27.211386245988


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2j_csv_{request.param}")
    root, dl = tmp / "root", tmp / "downloads"
    (root / "fe").mkdir(parents=True)
    dl.mkdir()
    for f in ("fe_band.BAND.DAT", "fe_band.d3", "fe_doss.DOSS.DAT", "fe_doss.d3"):
        shutil.copyfile(FE / f, root / "fe" / f)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800, download_dir=dl)
        drv.set_script_timeout(120)
        H.load(drv, base)
        H.set_viewport(drv, 1280, 800)
        yield drv, dl
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def show(drv, path):
    drv.execute_script("window.__mace.closeAll(); Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.plot.')).forEach((k) => localStorage.removeItem(k))")
    r = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                 "window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", path)
    assert not str(r).startswith("ERR"), r
    H.wait(drv, "const v = window.__mace.plotView, s = v && v.state(); return !!(s && s.drawn) && v.el().dataset.drawn === arguments[0]", 60, path)


def export_csv(drv, dl, name):
    for f in dl.iterdir():
        f.unlink()
    drv.find_element("css selector", "#plot-host .pk-export").click()
    H.wait(drv, "return !!document.querySelector('.pk-menu [data-v=csv]')", 10, "menu")
    drv.execute_script("document.querySelector('.pk-menu [data-v=csv]').click()")
    p, seen = dl / name, {}

    def done(_):
        if not p.exists() or any(f.name.endswith((".part", ".crdownload")) for f in dl.iterdir()):
            return False
        n = p.stat().st_size
        ok = n > 0 and seen.get("n") == n
        seen["n"] = n
        return ok
    WebDriverWait(None, 30, poll_frequency=0.25).until(done)
    return p.read_text(encoding="utf-8")


def alpha_block(path):
    """The BAND.DAT's alpha rows (k, band 1 ...) in hartree, and its E_F."""
    rows, ef = [], None
    for line in path.read_text().splitlines():
        if line.startswith("# EFERMI (HARTREE)"):
            ef = float(line.split()[-1])
            break
        if line.startswith(("#", "@")) or not line.strip():
            continue
        rows.append([float(v) for v in line.split()])
    return rows, ef


def test_band_and_dos_csv(app):
    drv, dl = app
    show(drv, "fe/fe_band.BAND.DAT")
    H.wait(drv, "const l = window.__mace.plotView.el().layout; return !!(l && l.xaxis2)", 30, "band + DOS")
    text = export_csv(drv, dl, "fe_band_data.csv")
    lines = text.split("\n")
    head = lines[0].split(",")
    # $BASE: path,band1_up_eV,...: no unit for k, no energy zero, and no DOS block
    assert head[0] == "k_distance_bohr-1" and head[1] == "band1_up_E-EF_eV" and "band1_down_E-EF_eV" in head, head[:3]
    blank = lines.index("")
    band = [r.split(",") for r in lines[1:blank]]
    dos_head = lines[blank + 1].split(",")
    assert dos_head[0] == "E-EF_eV" and dos_head[1].startswith("dos_") and all(c.endswith("states/eV") for c in dos_head[1:]), dos_head[:4]
    assert all(len(v.split(".")[1]) <= 6 for r in band[:50] for v in r if "." in v and "e" not in v.lower()), band[1][:4]
    raw, ef = alpha_block(FE / "fe_band.BAND.DAT")
    assert float(band[1][0]) == pytest.approx(raw[1][0], abs=1e-6) and float(band[-1][0]) == pytest.approx(raw[-1][0], abs=1e-6)
    # CRYSTAL's BAND.DAT holds E - E_F in hartree (its "# EFERMI" line is the level they are measured from)
    assert float(band[0][1]) == pytest.approx(raw[0][1] * HARTREE_EV, abs=0.02), (band[0][:3], raw[0][:3], ef)
    U.no_errors(drv)


def test_dos_alone_is_the_dos_block(app):
    drv, dl = app
    show(drv, "fe/fe_doss.DOSS.DAT")
    if drv.execute_script("return !!document.getElementById('po-autopair') && document.getElementById('po-autopair').checked"):
        drv.execute_script("const s = document.getElementById('po-autopair'); s.click()")
    H.wait(drv, "const l = window.__mace.plotView.el().layout; return !!l && !l.xaxis2 && window.__mace.plotView.state().drawn", 30, "DOS alone")
    text = export_csv(drv, dl, "fe_doss_data.csv")
    lines = text.rstrip("\n").split("\n")
    head = lines[0].split(",")
    assert head[0] == "E-EF_eV" and all(c.startswith("dos_") and c.endswith("states/eV") for c in head[1:]) and "" not in lines, (head[:4], lines.count(""))
    U.no_errors(drv)
