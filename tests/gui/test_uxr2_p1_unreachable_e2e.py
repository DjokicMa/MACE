"""U-182 (a): a request that never reaches the server says so in one sentence, "The MACE server is not reachable.
Nothing was changed.", once, never the browser's "NetworkError when attempting to fetch resource" or "Failed to
fetch". The real `mace gui`, stopped by its own pid; MACE_GUI_BROWSER's browser."""
import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")

SENTENCE = "The MACE server is not reachable. Nothing was changed."


def test_a_click_after_the_server_stopped(tmp_path):
    a = U.start_app(tmp_path)
    drv, proc = a[0], a[4]
    try:
        H.wait(drv, "return document.querySelector('#file-list .file[data-path=\"structures/NaCl.cif\"]')", 30)
        drv.execute_script("document.querySelectorAll('#toasts > *').forEach((t) => t.remove())")
        proc.terminate()
        proc.wait(timeout=15)
        drv.execute_script("document.querySelector('#file-list .file[data-path=\"structures/NaCl.cif\"]').click()")
        H.wait(drv, "return document.querySelectorAll('#toasts .toast2').length > 0", 20)
        msgs = drv.execute_script("return [...document.querySelectorAll('#toasts .toast2 .msg')].map((m) => m.textContent)")
        assert msgs == [SENTENCE], msgs
        assert drv.execute_script("return window.MACE.UNREACHABLE") == SENTENCE
    finally:
        try:
            drv.quit()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)
