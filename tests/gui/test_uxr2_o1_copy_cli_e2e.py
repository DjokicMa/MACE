"""U-191 (UXR-CLIb CLIb-38): the Run card's Copy CLI copies `mace analyze --convergence <path>` only, a command that
runs: the clipboard is read back in the browser and the text is run through mace_cli in the served folder (exit 0).
`mace check` is no command of mace_cli."""
import lzma
import shlex
import subprocess
import sys

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

OPT = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.out.xz"
CLIP = {"dom.events.testing.asyncClipboard": True, "dom.events.asyncClipboard.clipboardItem": True,
        "dom.events.asyncClipboard.readText": True}


@pytest.mark.parametrize("name", ["firefox", "chromium"])
def test_copy_cli_copies_a_command_that_runs(name, tmp_path):
    root = H.examples_copy(tmp_path)
    (root / "suite").mkdir()
    (root / "suite" / "diamond_opt.out").write_bytes(lzma.decompress(OPT.read_bytes()))
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.firefox(1280, 800, prefs=CLIP) if name == "firefox" else H.browser(name, width=1280, height=800)
        drv.set_script_timeout(60)
        H.load(drv, base)
        if name != "firefox":
            drv.execute_cdp_cmd("Browser.grantPermissions", {"origin": base.split("/s/")[0],
                                                             "permissions": ["clipboardReadWrite", "clipboardSanitizedWrite"]})
        drv.execute_async_script("const d = arguments[1]; window.__mace.open(arguments[0]).then(() => d(1), () => d(0))", "suite/diamond_opt.out")
        H.wait(drv, "return !!document.querySelector('#inspector [data-rc=cli]')", 90)
        drv.execute_script("document.querySelector('#inspector [data-rc=cli]').focus(); document.querySelector('#inspector [data-rc=cli]').click()")
        H.wait(drv, "return [...document.querySelectorAll('#toasts .msg')].some((t) => /^Copied/.test(t.textContent))", 10)
        text = drv.execute_async_script("const done = arguments[0]; navigator.clipboard.readText().then(done, (e) => done('ERR ' + e))")
        assert text == "mace analyze --convergence suite/diamond_opt.out", text
        toast = drv.execute_script("return [...document.querySelectorAll('#toasts .msg')].map((t) => t.textContent)")
        assert "Copied the CLI command" in toast, toast
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)
    args = shlex.split(text)
    assert args[0] == "mace"
    r = subprocess.run([sys.executable, str(H.MACE_CLI), "--no-banner", *args[1:]], cwd=root, capture_output=True, text=True,
                       timeout=300, env=H.env(tmp_path / "xdg2"))
    assert r.returncode == 0, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
