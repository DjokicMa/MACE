"""The small rows of shell.js, in Firefox and Chromium: Open as Text on a LAMMPS dump (U-181), Volume Difference's
second volume (U-453), the grow dialog's first sentence (U-223 a), About's focus (U-214 d) and the View-along button
(U-173)."""
import lzma

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

SUITE = H.REPO_ROOT / "examples" / "suite"
DUMP = "md/diamond_md.lammpstrj"
CUBE_A, CUBE_B, CUBE_C = ("cubes/diamond_charge+potential_DENS.CUBE", "cubes/SOD_charge+potential_DENS.CUBE",
                          "cubes/graphene_charge+potential_DENS.CUBE")


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def drv(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o2small")
    root = H.examples_copy(tmp)
    (root / "md").mkdir()
    (root / "cubes").mkdir()
    (root / DUMP).write_bytes(lzma.decompress((SUITE / "lammps/2-dense-3d/diamond/MD/diamond_md_lmp_nvt298p15K_UFF4MOF.lammpstrj.xz").read_bytes()))
    for rel, src in ((CUBE_A, "2-dense-3d/diamond"), (CUBE_B, "1-porous/SOD"), (CUBE_C, "3-slab-2d/graphene")):
        (root / rel).write_bytes(lzma.decompress((SUITE / src / "CHARGE+POTENTIAL" / (rel.split("/")[1] + ".xz")).read_bytes()))
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    d = None
    try:
        d = H.browser(request.param, width=1280, height=800)
        d.set_script_timeout(120)
        H.load(d, base)
        yield d
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def opened(drv, path):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll()")
    return drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", path)


def test_open_as_text_is_enabled_on_a_dump(drv):
    """U-181's clause: Open as Text is enabled for a .lammpstrj (the Explorer's row command)."""
    assert drv.execute_script("return window.__mace.menuReason('explorer.openAsText', {path: arguments[0]})", DUMP) == ""


def test_volume_difference_never_takes_an_unrelated_cube(drv):
    """U-453: with two unrelated cubes in the folder and no other volume open, the second row starts at "—"."""
    assert opened(drv, CUBE_A) == "volume"
    drv.execute_script("window.__mace.run('analysis.volumeDiff')")
    rows = H.wait(drv, "const d = document.querySelector('#vdiff-dialog[open]'); return d && [...d.querySelectorAll('.vd-path')].map((s) => s.value)", 20)
    assert rows == [CUBE_A, "", ""], rows
    drv.execute_script("document.querySelector('#vdiff-dialog [data-close]').click()")
    assert not H.errors(drv), H.errors(drv)


@pytest.mark.parametrize("opened_before,second", [((CUBE_B,), CUBE_B), ((CUBE_B, CUBE_C), "")])
def test_volume_difference_takes_the_one_other_open_volume(drv, opened_before, second):
    """U-453: one other volume open: it is the second row; two or more: none is picked ("—")."""
    opened(drv, opened_before[0])
    for p in opened_before[1:] + (CUBE_A,):
        drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))", p)
    H.wait(drv, "const d = window.__mace.doc(); return d && d.path === arguments[0]", 30, CUBE_A)
    drv.execute_script("window.__mace.run('analysis.volumeDiff')")
    rows = H.wait(drv, "const d = document.querySelector('#vdiff-dialog[open]'); return d && [...d.querySelectorAll('.vd-path')].map((s) => s.value)", 20)
    assert rows == [CUBE_A, second, ""], rows
    drv.execute_script("document.querySelector('#vdiff-dialog [data-close]').click()")


def test_the_grow_dialog_starts_with_its_sentence(drv):
    """U-223 a: no paragraph margin above the first sentence (the body's own padding only), which starts with a capital."""
    assert opened(drv, "structures/MgO.cif") == "structure"
    drv.execute_script("window.__mace.shellApi().confirmGrow({referenceGroup: {international: 'Fm-3m'}}, "
                       "{message: 'moving Mg1 off its special position grows its orbit from 4 to 192 atoms (the composition changes)'})")
    got = H.wait(drv, """const d = document.querySelector('#grow-confirm[open]'); if (!d) return null; const b = d.querySelector('.dlg-body'), p = b.firstElementChild;
        return {gap: Math.round(p.getBoundingClientRect().top - b.getBoundingClientRect().top), pad: Math.round(parseFloat(getComputedStyle(b).paddingTop)),
                text: p.textContent, title: d.querySelector('h2').textContent,
                apart: Math.round(p.nextElementSibling.getBoundingClientRect().top - p.getBoundingClientRect().bottom)}""", 10)
    assert got["title"] == "Leave the special position?", got
    assert got["text"] == "Moving Mg1 off its special position grows its orbit from 4 to 192 atoms (the composition changes).", got
    assert got["gap"] == got["pad"], got
    assert got["apart"] >= 8, got          # the hint keeps its distance from the sentence
    drv.execute_script("document.querySelector('#grow-confirm [data-r=cancel]').click()")


def test_about_focuses_its_button(drv):
    """U-214 d: About opens with the focus on its first button (Copy Diagnostics), not on the dialog box."""
    drv.execute_script("window.__mace.run('help.about')")
    H.wait(drv, "return !!document.querySelector('dialog#about[open]')", 10)
    assert drv.execute_script("return document.activeElement.id") == "about-diag"
    drv.execute_script("document.querySelector('dialog#about').close()")


def test_the_view_along_button(drv):
    """U-173: the eye icon (it was the view-a glyph), the last axis as its label, and a tooltip that says what a click offers."""
    assert opened(drv, "structures/MgO.cif") == "structure"
    b = drv.execute_script("const b = document.getElementById('tb-along'); return {html: b.innerHTML, label: b.querySelector('#tb-along-label').textContent, tip: b.dataset.tip}")
    assert "#eye" in b["html"] and "#view-a" not in b["html"], b["html"]
    assert b["label"] == "a" and b["tip"] == "View along a (click for b, c, [uvw] and rotation options)", b
    drv.execute_script("window.__mace.run('view.alongB')")
    tip = H.wait(drv, "const b = document.getElementById('tb-along'); return b.querySelector('#tb-along-label').textContent === 'b' && b.dataset.tip", 10)
    assert tip == "View along b (click for a, c, [uvw] and rotation options)", tip
    assert not H.errors(drv), H.errors(drv)
