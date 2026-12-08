"""U-117 (UXR-G2b G2b-02): Copy CLI Command of a COOP plot is a command that runs.

The COOP document's Export ▾ › Copy CLI Command wrote ``mace plotting --dos 'diamond_coop.f25 · COOP' ...`` (the
document's title as the file: "No such file"). On the real ``mace gui`` with the example suite's diamond COOP run, in
Firefox and Chromium: the menu entry copies ``mace plotting --coop diamond_coop.f25 --coop-quantity=coop ...`` (the
toast shows it), and that text, run with ``mace_cli`` in the file's folder, exits 0 and writes a figure."""
import lzma
import os
import shlex
import shutil
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")

BROWSERS = ("firefox", "chromium")
DIR = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "COOP"
FILES = ("diamond_coop.f25", "diamond_coop.d3", "diamond_coop.out")


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2j_coop_{request.param}")
    root = tmp / "root"
    (root / "COOP").mkdir(parents=True)
    for f in FILES:
        if (DIR / f).exists():
            shutil.copyfile(DIR / f, root / "COOP" / f)
        else:
            (root / "COOP" / f).write_bytes(lzma.decompress((DIR / (f + ".xz")).read_bytes()))
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
        H.set_viewport(drv, 1280, 800)
        yield drv, root, tmp
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def run_copied(text, cwd, home):
    words = shlex.split(text)
    assert words[:2] == ["mace", "plotting"], text
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MPLBACKEND="Agg", HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"))
    return subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *words[1:]], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=600)


def test_copy_cli_command_of_a_coop_plot_runs(app):
    drv, root, tmp = app
    r = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                 "window.__mace.open('COOP/diamond_coop.f25').then((d) => done(d && d.kind), (e) => done('ERR ' + e))")
    assert r == "plot", r
    H.wait(drv, "const v = window.__mace.plotView; const s = v && v.state(); return !!(s && s.drawn)", 60, "drawn")
    drv.find_element("css selector", "#plot-host .pk-export").click()
    H.wait(drv, "return !!document.querySelector('.pk-menu')", 10, "export menu")
    drv.execute_script("[...document.querySelectorAll('.pk-menu button')].find((b) => b.textContent.trim() === 'Copy CLI Command').click()")
    H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => /mace plotting/.test(t.textContent))", 10, "toast")
    toast = drv.execute_script("return [...document.querySelectorAll('#toasts > *')].map((t) => t.textContent).find((t) => /mace plotting/.test(t))")
    text = drv.execute_script("return window.__mace.plotView.cliText()")
    assert text in toast, (text, toast)
    assert text.startswith("mace plotting --coop diamond_coop.f25 --coop-quantity=coop"), text
    before = set(p.name for p in (root / "COOP").iterdir())
    p = run_copied(text, root / "COOP", tmp / "clihome")
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    made = sorted(set(p.name for p in (root / "COOP").iterdir()) - before)
    assert any(n.endswith((".png", ".svg", ".pdf")) for n in made), (made, p.stdout[-800:])
    U.no_errors(drv)
