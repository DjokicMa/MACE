"""The two sentences about a CIF that lacks atoms, in the Inspector: the warning in the warning color, the note about
hydrogen in the panel's own; a complete file has neither."""
import pytest

import guiharness as H
from test_cif_incomplete import HNOTE, MAY, _hydrogens, stated
from test_gui_browser import _click, _errors, _wait
from test_gui_examples import TOKEN, _start

pytestmark = pytest.mark.gui


@pytest.mark.parametrize("name", ["firefox", "chromium"])
def test_the_sentences_of_a_cif_that_lacks_atoms(tmp_path, name):
    folder = tmp_path / "p" / "structures"
    folder.mkdir(parents=True)
    (folder / "cut.cif").write_text(stated("NiO", "Ni O", 4, drop=2), encoding="utf-8")
    (folder / "a.cif").write_text(stated("NiO", "H2 Ni O", 4, edit=_hydrogens(4)), encoding="utf-8")
    (folder / "whole.cif").write_text(stated("NiO", "Ni O", 4), encoding="utf-8")
    proc, base, _ = _start(tmp_path / "p")
    try:
        drv = H.browser(name)
        try:
            drv.get(H.login_url(base, TOKEN))
            _wait(drv, "return document.documentElement.dataset.appReady === '1'")
            _wait(drv, "return document.querySelectorAll('#file-list .file').length >= 3")
            shown = "const e = document.querySelector('%s'); return !!e && e.getClientRects().length > 0"
            text = "const e = document.querySelector('%s'); return e ? [e.innerText, getComputedStyle(e).color] : null"
            _click(drv, '.file[data-path="structures/cut.cif"]')
            _wait(drv, shown % "#s-source-warning")
            warning, color = drv.execute_script(text % "#s-source-warning")
            assert MAY in warning and drv.execute_script(text % "#s-source-note") is None
            _click(drv, '.file[data-path="structures/a.cif"]')
            _wait(drv, shown % "#s-source-note")
            note, plain = drv.execute_script(text % "#s-source-note")
            assert note == HNOTE and plain != color and drv.execute_script(text % "#s-source-warning") is None
            _click(drv, '.file[data-path="structures/whole.cif"]')
            _wait(drv, "return !document.querySelector('#s-source-note, #s-source-warning')")
            assert not _errors(drv), _errors(drv)
        finally:
            drv.quit()
    finally:
        proc.terminate()
        proc.wait(timeout=15)
