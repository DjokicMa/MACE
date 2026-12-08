"""QE and LAMMPS files in the explorer (UX-5 brief §1.7), opened as a user opens them: a .pwi, a .pwo, a
.lmp and a .lammpstrj open as a structure (their code's reader), log.lammps and a dump without its run
record open as text (the second with a note saying why)."""
import re
import shutil
from pathlib import Path

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def served(tmp_path):
    root, xdg = H.examples_copy(tmp_path), tmp_path / "xdg"
    (xdg / "mace").mkdir(parents=True)
    shutil.copytree(DATA / "qe" / "F03_diamond_pbe_scf", root / "qe")
    shutil.copytree(DATA / "lammps" / "h2-ph3-85", root / "ph3")
    shutil.copy(DATA / "lammps" / "h2-ph3-85" / "job.log", root / "ph3" / "log.lammps")
    (root / "norecord").mkdir()
    # the dump without its element column: with one, a dump without its record opens in the Timeline (U-200)
    (root / "norecord" / "job.lammpstrj").write_text(re.sub(r"(?m)^(ITEM: ATOMS id type) element|^(\d+ \d+) [A-Z][a-z]? ",
        lambda m: m.group(1) or f"{m.group(2)} ", (DATA / "lammps" / "h3-EC-opt" / "job.lammpstrj").read_text()))
    proc, base, _ = H.start_server(root, xdg, MACE_SITE_CONFIG=str(tmp_path / "site.toml"))
    drv = H.firefox(1400, 900)
    try:
        H.load(drv, base)
        yield drv
    finally:
        drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def opened(drv, path):
    return drv.execute_async_script("""const d = arguments[1];
        window.__mace.open(arguments[0]).then((x) => d(x ? [x.kind, x.fileKind] : null), (e) => d(['error', String(e)]))""", path)


def test_qe_and_lammps_files_open(served):
    drv = served
    H.wait(drv, "return !!document.querySelector('#file-list .file[data-path=\"qe/F03_diamond_pbe_scf.pwi\"]')", 30)
    chips = drv.execute_script("""return Object.fromEntries(['qe/F03_diamond_pbe_scf.pwi', 'qe/F03_diamond_pbe_scf.pwo',
        'ph3/job.lmp', 'ph3/job_final.lammpstrj', 'ph3/log.lammps'].map((p) => {
          const el = document.querySelector(`#file-list .file[data-path="${p}"] .kb`);
          return [p, el ? el.textContent : null]; }))""")
    assert chips == {"qe/F03_diamond_pbe_scf.pwi": "pwi", "qe/F03_diamond_pbe_scf.pwo": "pwo", "ph3/job.lmp": "lmp",
                     "ph3/job_final.lammpstrj": "trj", "ph3/log.lammps": "log"}, chips
    # each new chip has a background of the palette's (its white label reads in the light theme too)
    bgs = drv.execute_script("""return ['pwi', 'pwo', 'lmp', 'trj'].map((k) =>
        getComputedStyle(document.querySelector(`#file-list .kb.${k}`)).backgroundColor)""")
    assert all(b not in ("transparent", "rgba(0, 0, 0, 0)") for b in bgs), bgs
    # the Structures filter lists them (log.lammps is a log, under Logs & data)
    drv.execute_script("window.MACE.state.filter = 'struct'; window.MACE.renderFiles()")
    st = drv.execute_script("return [...document.querySelectorAll('#file-list .file')].map((b) => b.dataset.path)")
    assert {"qe/F03_diamond_pbe_scf.pwi", "qe/F03_diamond_pbe_scf.pwo", "ph3/job.lmp", "ph3/job_final.lammpstrj"} <= set(st), st
    assert "ph3/log.lammps" not in st, st
    drv.execute_script("window.MACE.state.filter = 'all'; window.MACE.renderFiles()")
    for path, kind in (("qe/F03_diamond_pbe_scf.pwi", "pwi"), ("qe/F03_diamond_pbe_scf.pwo", "pwo"),
                       ("ph3/job.lmp", "lmp"), ("ph3/job_final.lammpstrj", "trj")):
        assert opened(drv, path) == ["structure", kind], path
    assert opened(drv, "ph3/log.lammps") == ["text", "log"]
    # no run record beside the dump: the reader's reason, and the text
    assert opened(drv, "norecord/job.lammpstrj") == ["text", "trj"]
    H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes('opened as text'))", 10)
    assert not H.errors(drv), H.errors(drv)


def test_a_dump_without_its_run_record_is_listed_and_opened_as_text(served):
    """FIX-W20 c5d and b26 (REV-W20b 26 ruling: fix): a .lammpstrj with no <run>.mace.json beside it is listed
    with the text files (Logs & data), not under Structures, and opens as text with what it is; a dump with
    its record stays a structure."""
    drv = served
    H.wait(drv, "return !!document.querySelector('#file-list .file[data-path=\"norecord/job.lammpstrj\"]')", 30)
    try:
        drv.execute_script("window.MACE.state.filter = 'struct'; window.MACE.renderFiles()")
        st = drv.execute_script("return [...document.querySelectorAll('#file-list .file')].map((b) => b.dataset.path)")
        assert "ph3/job_final.lammpstrj" in st and "norecord/job.lammpstrj" not in st, st
        drv.execute_script("window.MACE.state.filter = 'logs'; window.MACE.renderFiles()")
        logs = drv.execute_script("return [...document.querySelectorAll('#file-list .file')].map((b) => b.dataset.path)")
        assert "norecord/job.lammpstrj" in logs, logs
    finally:
        drv.execute_script("window.MACE.state.filter = 'all'; window.MACE.renderFiles()")
    assert opened(drv, "norecord/job.lammpstrj") == ["text", "trj"]
    want = "job.lammpstrj: a LAMMPS trajectory without its run record or an element column; opened as text"
    H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes(arguments[0]))", 10, want)
    assert not [t for t in drv.execute_script("return [...document.querySelectorAll('#toasts > *')].map((t) => t.textContent)")
                if "mace convert" in t]
    assert not H.errors(drv), H.errors(drv)
