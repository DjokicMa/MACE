"""A failed run in the Database explorer, Firefox and Chromium (FIX-P456c: round 145; DBV-SPEC §12.1 WO-4 (4),
§3.3, §3.5), through the real `mace gui` child process.

The folder holds three runs that did not complete (a QE SCF stopped at its iteration limit, a LAMMPS minimization
at its step limit, a CRYSTAL deck refused by its input check), recorded by a real folder build
(``tests/test_db_build_failed_runs.py``'s staging; each class read from the output's own line there). The
Calculations view's status cell says "failed · <class>" with the stored message as its tooltip, and the Calculation
page's line under its header says "Failed: <class>. <message>" and that the folder build recorded it. Every text is
compared with the stored row (V2)."""
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_db_build_failed_runs as B  # noqa: E402
from test_fix_p3d_db_e2e import _chromium_or_skip, _calc, _open, _text  # noqa: E402

REC = " Recorded by Update from Folder…; MACE did not track this run."
# a serial CRYSTAL23 HSEsol-3c run of an odd-electron molecule that crashed (tests/data/charged_runs): its class
# screened_hybrid_odd_error is the longest name the classifiers store for these runs
ODD = B.DATA / "charged_runs" / "odd_hsesol3c_0d_crash"


def _stage(tmp):
    root = tmp / "root"
    folder = root / "runs"
    B._qe_failed(folder)
    B._lammps_failed(folder)
    (folder / "box.out").write_bytes(B.BOX.read_bytes())
    shutil.copyfile(ODD.with_suffix(".out"), folder / "LiFSI_EC_sp.out")
    shutil.copyfile(ODD.with_suffix(".deck"), folder / "LiFSI_EC_sp.d12")
    B._build(tmp, folder)
    with sqlite3.connect(folder / "materials.db") as c:
        c.row_factory = sqlite3.Row
        rows = [dict(r) for r in c.execute("SELECT calc_id, code, status, error_type, error_message FROM calculations")]
    assert len(rows) == 4 and "screened_hybrid_odd_error" in {r["error_type"] for r in rows}, rows
    return root, rows


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fix_p456c_gui")
    root, rows = _stage(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    yield {"base": base, "rows": rows}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("size", [(1280, 800), (1920, 1080)])
def test_the_calculations_view_cell_and_the_calculation_page_line(browser, served, size, theme):
    drv = browser
    U.reset(drv, *size)
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
    _open(drv, "runs/materials.db")
    drv.execute_script("document.querySelector('#tab-db [data-seg=calcs]').click()")
    for row in served["rows"]:
        H.wait(drv, "return !!document.querySelector(`#tab-db .dbl-table tr[data-calc=\"${arguments[0]}\"]`)", 30,
               row["calc_id"])
    cells = drv.execute_script("""return arguments[0].map((c) => { const s = document.querySelector(
        `#tab-db .dbl-table tr[data-calc="${c}"] td.c-status`); return s ? [s.innerText.trim(), s.title] : null; })""",
                               [r["calc_id"] for r in served["rows"]])
    U.shot(drv, f"fix_p456c_calcs_view_{size[0]}_{theme}_{drv.capabilities['browserName']}")
    # the status word as the view shows every status (capitalized by its style), the class in words (UXR2-h row 16)
    from mace.recovery import failure_text
    assert cells == [[f"Failed · {failure_text.sentence(r['error_type'])}", r["error_message"]] for r in served["rows"]], \
        cells
    qe = next(r for r in served["rows"] if r["code"] == "qe")
    _calc(drv, qe["calc_id"])
    line = _text(drv, "#tab-db .dbc .dbc-status")
    U.shot(drv, f"fix_p456c_calc_page_{size[0]}_{theme}_{drv.capabilities['browserName']}")
    # the stored message, closed with a period when it has none
    # the class in words, as the lists print it (failure_text)
    assert line == f"Failed: {failure_text.sentence(qe['error_type'])}. {qe['error_message']}.{REC}", line
    color = drv.execute_script("const s = document.querySelector('#tab-db .dbc .dbc-status .status'); "
                               "return getComputedStyle(s).color")
    danger = drv.execute_script("const p = document.createElement('span'); p.style.color = 'var(--danger)'; "
                                "document.body.appendChild(p); const c = getComputedStyle(p).color; p.remove(); return c")
    assert color == danger, (color, danger)
    U.no_errors(drv)


def _dejavu_only(tmp):
    """A fontconfig whose only fonts are DejaVu Sans, so the GUI's stack resolves to it as on a Linux without Noto
    (the HPCC dev nodes); the stand-in of ``tests/gui/test_shell_e2e.py`` (FIX-P456a2). None without DejaVu Sans."""
    try:
        listed = subprocess.run(["fc-list", ":family=DejaVu Sans", "file"], capture_output=True, text=True,
                                timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    files = [f.strip().rstrip(":") for f in listed.splitlines() if f.strip().rstrip(":").endswith((".ttf", ".otf"))]
    if not files:
        return None
    fonts = tmp / "fonts"
    fonts.mkdir()
    for f in dict.fromkeys(files):
        if not (fonts / Path(f).name).exists():
            (fonts / Path(f).name).symlink_to(f)
    conf = tmp / "fonts.conf"
    conf.write_text('<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">\n<fontconfig>\n'
                    f'  <dir>{fonts}</dir>\n  <cachedir>{tmp / "fccache"}</cachedir>\n'
                    '  <include ignore_missing="yes">/etc/fonts/conf.d</include>\n</fontconfig>\n')
    return conf


# each status cell and the status line: drawn whole (no text cut by its box) and no page scroll
CUT = """const cells = [...document.querySelectorAll('#tab-db .dbl-table td.c-status')];
  return {cells: cells.length, cut: cells.filter((td) => td.scrollWidth > td.clientWidth + 1).map((td) => td.innerText),
    page: document.documentElement.scrollWidth - innerWidth,
    family: getComputedStyle(cells[0]).fontFamily}"""


@pytest.mark.parametrize("name", ["firefox", "chromium"])
def test_the_longest_class_is_not_cut_at_the_narrowest_window_in_dejavu_sans(tmp_path, monkeypatch, name):
    conf = _dejavu_only(tmp_path)
    if conf is None:
        H._unavailable("DejaVu Sans is not installed here (fc-list)")
    if name == "chromium" and not ((os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver"))):
        pytest.skip("[needs Chromium] no chromedriver (set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    monkeypatch.setenv("FONTCONFIG_FILE", str(conf))
    root, rows = _stage(tmp_path)
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(name, width=1024, height=640)
        H.load(drv, base)
        _open(drv, "runs/materials.db")
        drv.execute_script("document.querySelector('#tab-db [data-seg=calcs]').click()")
        H.wait(drv, "return document.querySelectorAll('#tab-db .dbl-table td.c-status').length === arguments[0]", 30,
               len(rows))
        got = drv.execute_script(CUT)
        U.shot(drv, f"fix_p456c_calcs_view_1024_dejavu_{name}")
        assert "DejaVu" in got["family"] or "sans-serif" in got["family"], got
        assert got["cut"] == [] and got["page"] == 0, got
        odd = next(r for r in rows if r["error_type"] == "screened_hybrid_odd_error")
        _calc(drv, odd["calc_id"])
        line = drv.execute_script("const p = document.querySelector('#tab-db .dbc .dbc-status'); "
                                  "return [p.innerText, p.scrollWidth - p.clientWidth, "
                                  "document.documentElement.scrollWidth - innerWidth]")
        U.shot(drv, f"fix_p456c_calc_page_1024_dejavu_{name}")
        from mace.recovery import failure_text
        assert line[0].startswith(f"Failed: {failure_text.sentence('screened_hybrid_odd_error')}. ") and line[1:] == [0, 0], line
        U.no_errors(drv)
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)
