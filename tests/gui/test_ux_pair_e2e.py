"""UX-PAIR in the GUI (Firefox headless): a band plot opened from the example suite's BAND/ draws the DOS of
DOSS/ with it (results.partners, checked by bandos-pair), Plot options › Band structure + DOS switches it off
(kept per document, undone and redone), a refused sibling draws the bands alone with the reason in the note
line, the phonon pair of PHONON_BAND/ and PHONON_DOS/ draws combined with the phonon note, a same-folder pair
whose Fermi levels differ is drawn shifted with the warning, Add DOS… lists the route's partners first, and
Copy CLI Command names the figure the plot shows: run as a subprocess it draws the same figure."""
import shlex
import subprocess
import sys

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")

sys.path.insert(0, str(H.REPO_ROOT / "tests"))
import test_ux_pair as P  # noqa: E402  (the suite layout and the constructed cases)

BAND = "diamond/BAND/diamond_band.BAND.DAT"
DOS = "diamond/DOSS/diamond_doss.DOSS.DAT"
PH_BAND = "diamond/PHONON_BAND/diamond_phonon_band.f25"
MIS = "mis/BAND/diamond_band.BAND.DAT"
SHIFT = "shift/x/diamond_band.BAND.DAT"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("uxpair")
    root = H.examples_copy(tmp)
    P.suite_layout(root)
    P.mismatched_dos(P.suite_layout(root / "mis_", ("BAND", "DOSS")))
    (root / "mis_" / "diamond").rename(root / "mis")
    (root / "mis_").rmdir()
    P._same_folder_shifted(root / "shift")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser("firefox", width=1400, height=900)
        drv.set_script_timeout(240)
        H.load(drv, base)
        drv.execute_script("window.__mace.settings.set('reduceMotion', 'on');"
                           "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.plot.')).forEach((k) => localStorage.removeItem(k))")
        yield drv, root, tmp
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def open_plot(drv, path):
    drv.execute_script("window.__mace.closeAll()")
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done())", path)
    H.wait(drv, "const v = window.__mace.plotView, s = v && v.state(); return s && s.drawn && v.el().dataset.drawn === arguments[0]", 60, path)


def drawn(drv):
    H.wait(drv, "const v = window.__mace.plotView; return v.state().drawn && !!v.el().layout", 60)


def two_axes(drv):
    return drv.execute_script("const l = window.__mace.plotView.el().layout; return !!(l && l.xaxis2)")


def pair_note(drv):
    return drv.execute_script("const s = document.querySelector('#plot-host .pv-pair-note'); return s ? s.textContent : null")


def switch(drv):
    H.wait(drv, "return !!document.querySelector('#po-autopair')", 30)     # the plot options are drawn after the plot
    return drv.execute_script("const s = document.querySelector('#po-autopair'); return s ? [s.checked, s.getAttribute('aria-checked'), "
                              "document.querySelector('#po-autopair-l').textContent] : null")


def buttons(drv):
    return drv.execute_script("return [...document.querySelectorAll('#plot-host .pv-acts > button')].map((b) => b.textContent.trim())")


def run_cli(text, cwd, tmp):
    """Copy CLI Command's text run in the data file's folder, as a user does (SVG only); the figures it wrote."""
    words = shlex.split(text)
    assert words[:2] == ["mace", "plotting"], text
    before = set(P.figures(cwd))
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "plotting", *words[2:], "--format", "svg"],
                       cwd=str(cwd), env=P.env_for(tmp), capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    return sorted(set(P.figures(cwd)) - before), p.stdout


def test_suite_band_opens_with_its_sibling_dos_and_the_switch(app):
    drv, root, tmp = app
    open_plot(drv, BAND)
    assert two_axes(drv)
    assert switch(drv) == [True, "true", "Band structure + DOS"]
    assert "with ../DOSS/diamond_doss.DOSS.DAT" in drv.execute_script("return document.querySelector('#plot-host .pv-chips').textContent")
    cli = drv.execute_script("return window.__mace.plotView.cliText()")
    assert cli.startswith("mace plotting --band-dos diamond_band.BAND.DAT"), cli
    assert "--partner" not in cli and "--no-band-dos" not in cli, cli
    made, _ = run_cli(cli, root / "diamond" / "BAND", tmp)
    assert made == ["diamond.BAND_DOS.svg"], made          # the band + DOS figure, its DOS found the same way
    (root / "diamond" / "BAND" / "diamond.BAND_DOS.svg").unlink()
    assert not H.errors(drv), H.errors(drv)


def test_the_switch_off_draws_the_bands_alone_and_undoes(app):
    drv, root, tmp = app
    open_plot(drv, BAND)
    assert switch(drv)[0] is True
    drv.execute_script("document.querySelector('#po-autopair').click()")
    H.wait(drv, "const l = window.__mace.plotView.el().layout; return window.__mace.plotView.state().drawn && l && !l.xaxis2", 60)
    assert drv.execute_script("return window.__mace.plotView.state().opts.auto_pair") is False
    assert switch(drv) == [False, "false", "Band structure + DOS"]
    assert drv.execute_script("return document.querySelector('#plot-host .pv-title').textContent") == "diamond_band.BAND.DAT"
    assert "Add DOS…" in buttons(drv)
    cli = drv.execute_script("return window.__mace.plotView.cliText()")
    assert cli.startswith("mace plotting --band diamond_band.BAND.DAT --no-band-dos"), cli
    made, _ = run_cli(cli, root / "diamond" / "BAND", tmp)
    assert made == ["diamond.BANDS.svg"], made             # the bands alone, as the plot shows them
    (root / "diamond" / "BAND" / "diamond.BANDS.svg").unlink()
    # kept per document
    open_plot(drv, BAND)
    assert not two_axes(drv)
    drv.execute_script("window.__mace.plotView.undo()")
    H.wait(drv, "const l = window.__mace.plotView.el().layout; return window.__mace.plotView.state().drawn && l && !!l.xaxis2", 60)
    drv.execute_script("window.__mace.plotView.redo()")
    H.wait(drv, "const l = window.__mace.plotView.el().layout; return window.__mace.plotView.state().drawn && l && !l.xaxis2", 60)
    # the Add DOS… chooser: the route's partners first
    drv.find_element("css selector", "#plot-host .pk-own").click()
    H.wait(drv, "const d = document.getElementById('plot-pair'); return !!(d && d.open)", 10)
    listed = drv.execute_script("return [...document.querySelectorAll('#plot-pair [data-pair]')].map((b) => b.dataset.pair)")
    assert listed[0] == DOS, listed
    drv.execute_script("document.getElementById('plot-pair').close()")
    drv.execute_script("window.__mace.plotView.reset()")
    H.wait(drv, "const l = window.__mace.plotView.el().layout; return window.__mace.plotView.state().drawn && l && !!l.xaxis2", 60)
    assert not H.errors(drv), H.errors(drv)


def test_a_refused_sibling_draws_the_bands_alone_with_the_reason(app):
    drv, root, tmp = app
    open_plot(drv, MIS)
    drawn(drv)
    assert not two_axes(drv)
    note = pair_note(drv)
    assert note and note.strip(" ·").endswith("not the same system"), note
    assert "Add DOS…" in buttons(drv)
    cli = drv.execute_script("return window.__mace.plotView.cliText()")
    assert cli.startswith("mace plotting --band diamond_band.BAND.DAT --no-band-dos"), cli
    assert not H.errors(drv), H.errors(drv)


def test_the_phonon_pair_draws_combined_with_the_phonon_note(app):
    drv, root, tmp = app
    open_plot(drv, PH_BAND)
    drawn(drv)
    assert two_axes(drv)
    assert switch(drv)[2] == "Phonon bands + DOS"
    # the phonon note in the pair chip's tooltip, as for a pair added with Add Phonon DOS…
    chip = drv.execute_script("const c = document.querySelector('#plot-host .pv-chips .pv-chip'); return c ? c.title : ''")
    assert "Phonon frequencies" in chip, chip
    assert not H.errors(drv), H.errors(drv)


def test_a_same_folder_pair_with_another_fermi_level_is_shifted_and_warned(app):
    drv, root, tmp = app
    open_plot(drv, SHIFT)
    drawn(drv)
    assert two_axes(drv)
    # hand calculation (tests/test_ux_pair.py): (-0.0743 + 0.0780) Ha x 27.211386 eV/Ha = +0.10068 eV
    assert "DOS +0.10 eV" in drv.execute_script("return document.querySelector('#plot-host .pv-chips').textContent")
    assert "The Fermi levels differ by +0.101 eV" in pair_note(drv), pair_note(drv)
    assert not H.errors(drv), H.errors(drv)
