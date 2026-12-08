"""U-184 (UXR-G3 G3-12), in Firefox and Chromium: a run's 101-frame _traj.extxyz and a Quantum ESPRESSO relaxation
output opened as one structure with no Timeline and no word of their other frames. Now a run's multi-frame extended
XYZ opens as a trajectory the Timeline steps through, as the run's dump does, and a .pwo opens at its last frame with
a line in the Inspector that says so. A file the frames route reads as another (a QE run's one-frame .final.extxyz)
still opens as a structure. The same files without MACE's run record beside them play too (the frames route reads
the file alone): the Timeline says "No run record: energies and times are not shown"."""
import lzma
import shutil

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

SUITE = H.REPO_ROOT / "examples" / "suite"
TRAJ = "md/diamond_md_lmp_nvt298p15K_UFF4MOF_traj.extxyz"
PWO = "qe/diamond_dft_qe_opt_HSE06-D3_pdnc04.pwo"
FINAL = "qe/diamond_dft_qe_opt_HSE06-D3_pdnc04.final.extxyz"
ALONE = "alone/diamond_md_traj.extxyz"
ALONE_PWO = "alone/F04_diamond_relax.pwo"
TIMELINE = """const v = document.getElementById('opt-view'), f = document.getElementById('o-frame'); const d = window.__mace.doc();
  return d && d.path === arguments[0] && v && !v.classList.contains('hidden') && {kind: d.kind, frames: Number(f.max) + 1,
  status: document.getElementById('o-status').textContent, frame: document.getElementById('o-frame-out').textContent}"""
LINE = "Frame 3 of 3; this file's other frames are not shown yet"


def unpack(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.suffix == ".xz":
            (dst / f.name[:-3]).write_bytes(lzma.decompress(f.read_bytes()))
        elif f.is_file():
            shutil.copy(f, dst / f.name)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def drv(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o2frames")
    root = H.examples_copy(tmp)
    unpack(SUITE / "lammps/2-dense-3d/diamond/MD", root / "md")
    unpack(SUITE / "qe/2-dense-3d/diamond/OPT-atoms-only", root / "qe")
    (root / "alone").mkdir()
    shutil.copy(root / TRAJ, root / ALONE)
    shutil.copy(H.REPO_ROOT / "tests/data/qe/F04_diamond_relax/F04_diamond_relax.pwo", root / ALONE_PWO)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    d = None
    try:
        d = H.browser(request.param, width=1280, height=800)
        d.set_script_timeout(180)
        H.load(d, base)
        yield d
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def opened(drv, path):
    drv.execute_script("window.__mace.closeAll()")
    return drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", path)


def steps_in_the_timeline(drv, path, line):
    assert opened(drv, path) == "trajectory"
    t = H.wait(drv, TIMELINE, 60, path)
    assert t["kind"] == "trajectory" and t["frames"] == 101, t
    assert t["status"].startswith("Extended XYZ · 101 frames"), t
    assert (line in t["status"]) if line else ("No run record" not in t["status"]), t
    assert t["frame"].startswith("Frame 101 of 101"), t
    # the frames table lists them with the energies their labels give, and a click on its first row shows frame 1
    e = drv.execute_script("return document.querySelector('#o-dump-table tbody tr[data-frame=\"0\"] td:nth-child(2)').textContent.trim()")
    assert e not in ("", "–") and abs(float(e.replace("−", "-")) - 54.904) < 0.01, e
    drv.execute_script("document.querySelector('#o-dump-table tbody tr[data-frame=\"0\"]').click()")
    H.wait(drv, "return document.getElementById('o-frame-out').textContent.startsWith('Frame 1 of 101')", 20)
    # back to it from another tab: the frames are kept (no structure in their place)
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))", "structures/MgO.cif")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.path === 'structures/MgO.cif'", 30)
    drv.execute_script("window.__mace.activate(0)")
    assert H.wait(drv, TIMELINE, 30, path)["frames"] == 101
    assert not H.errors(drv), H.errors(drv)


def test_a_runs_extended_xyz_steps_in_the_timeline(drv):
    steps_in_the_timeline(drv, TRAJ, None)


def test_an_extended_xyz_without_its_run_record(drv):
    steps_in_the_timeline(drv, ALONE, "No run record: energies and times are not shown")


def test_a_file_read_as_another_is_a_structure(drv):
    assert opened(drv, FINAL) == "structure"


def test_a_relaxation_output_says_which_frame_it_shows(drv):
    assert opened(drv, PWO) == "structure"
    text = H.wait(drv, "const t = document.querySelector('#inspector').textContent; return t.includes('this file') && t", 30)
    assert LINE in text, text[:600]
    assert not H.errors(drv), H.errors(drv)


def test_a_relaxation_output_without_its_run_record(drv):
    assert opened(drv, ALONE_PWO) == "structure"
    H.wait(drv, "return document.querySelector('#inspector').textContent.includes('Frame 6 of 6; this file')", 20)
