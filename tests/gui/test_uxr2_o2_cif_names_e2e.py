"""U-225 (S-50), in Firefox and Chromium: File › Export Structure downloaded both CIF forms as <name>.cif. A CIF now says
its form in its name: CIF (P1) as <name>_P1.cif, CIF (Symmetrized) as <name>_<space group>_<number>.cif, the group read
from the CIF the server wrote (its Hermann-Mauguin symbol without spaces, "/" and "_": P6_3/mmc is P63mmc). The bytes
are the server's, as before; POSCAR keeps <name>.vasp. Each export is a real click on its menu entry (Chromium lets a
page download a second file only after a user input since the first)."""
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o2cif")
    root = H.examples_copy(tmp)
    downloads = tmp / "downloads"
    downloads.mkdir()
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    d = None
    try:
        d = H.browser(request.param, width=1280, height=800, download_dir=downloads)
        d.set_script_timeout(120)
        H.load(d, base)
        yield d, base, downloads
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def menu_pick(drv, cmd):
    """File › Export Structure › the entry, with real pointer input (as test_files_e2e.py does)."""
    ActionChains(drv).move_to_element(H.wait(drv, "return [...document.querySelectorAll('#menus .menu-top')]"
                                                  ".find((b) => b.textContent.trim() === 'File')", 5)).click().perform()
    row = H.wait(drv, "return [...document.querySelectorAll('.menu .menu-item[aria-haspopup]')].find((b) => b.textContent.trim() === 'Export Structure')", 5)
    ActionChains(drv).move_to_element(row).pause(0.05).perform()
    r, it = H.wait(drv, """const row = [...document.querySelectorAll('.menu .menu-item[aria-haspopup]')].find((b) => b.textContent.trim() === 'Export Structure');
        const it = document.querySelector('.menu [data-cmd-id="' + arguments[0] + '"]');
        return row && it && [row.getBoundingClientRect().toJSON(), it.getBoundingClientRect().toJSON()]""", 5, cmd)
    x0, y0 = int(r["left"] + r["width"] / 2), int(r["top"] + r["height"] / 2)
    x1, y1 = int(it["left"] + 16), int(it["top"] + it["height"] / 2)
    ActionChains(drv).move_by_offset(x1 - x0, 0).pause(0.05).move_by_offset(0, y1 - y0).pause(0.05).click().perform()


def download(folder, name):
    p = Path(folder) / name
    got = H._poll(lambda: p.exists() and p.stat().st_size > 0 and not [x for x in Path(folder).iterdir() if x.suffix in (".part", ".crdownload")], 20)
    assert got, f"no download {name}: {sorted(x.name for x in Path(folder).iterdir())}"
    return p


@pytest.mark.parametrize("path,cases", [
    ("structures/MgO.cif", [("file.export.CIF", "p1", "MgO_P1.cif"), ("file.export.CIFSym", "symmetrized", "MgO_Fm-3m_225.cif"),
                            ("file.export.POSCAR", None, "MgO.vasp")]),
    ("structures/hBN.cif", [("file.export.CIFSym", "symmetrized", "hBN_P63mmc_194.cif")]),
])
def test_a_cif_is_named_by_its_form(app, path, cases):
    drv, base, downloads = app
    for p in downloads.iterdir():
        p.unlink()
    drv.execute_script("window.__mace.closeAll()")
    assert U.open_doc(drv, path) == "structure"
    for cmd, mode, name in cases:
        menu_pick(drv, cmd)
        got = download(downloads, name)
        H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes('Downloaded ' + arguments[0]))", 10, name)
        if mode:
            st, _, ref = U.post(base, "api/structure/export", {"source": {"path": path, "frame": -1}, "format": "cif", "cif_mode": mode})
            assert st == 200 and got.read_bytes() == (ref if isinstance(ref, bytes) else ref.encode()), name
    assert sorted(p.name for p in downloads.iterdir()) == sorted(c[2] for c in cases)
    assert not H.errors(drv), H.errors(drv)
