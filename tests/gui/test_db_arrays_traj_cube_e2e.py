"""The cubes and trajectories materials.db stores, on the Database explorer's Calculation page in a browser:

11. a CHARGE+POTENTIAL run whose cube files were deleted lists its cubes under Volume, from the database, and opens
    one as a Volume document (the isosurface drawn from the stored grid);
12. a LAMMPS MD run whose dump and trajectory file were deleted plays its stored frames under Frames.

The runs: the example suite's hBN CHARGE+POTENTIAL run (stored by `mace analyze --extract-properties --register`,
the real build), tests/data/lammps h5-EC-md (11 dump frames, stored by its store path). Firefox, and Chromium with
MACE_GUI_BROWSER=chromium (CHROMIUM-LANE).
"""
import json
import lzma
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
TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
SUITE_RUN = H.REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "CHARGE+POTENTIAL"
DB = "materials.db"


def _cli(cwd, *args):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG=str(cwd / "site.toml"), MACE_FOLDER_SETTINGS="none", XDG_DATA_HOME=str(cwd / "xdg-data"))
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *map(str, args)],
                       capture_output=True, text=True, env=e, cwd=str(cwd), timeout=1200)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p


def _row(db: Path, sql: str):
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute(sql).fetchone())


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("ase")
    from test_codes_lammps_read import assemble
    from mace.codes.lammps import extract, read
    from mace.database.materials import MaterialDatabase
    tmp = tmp_path_factory.mktemp("db_arrays_e2e")
    root = tmp / "root"
    run = root / "hBN"
    run.mkdir(parents=True)
    # the run's own files: the suite's folder also holds hBN_charge_pato.out (cd47a8264) and hBN_potential.out
    # (dce34d10a), two more CHARGE+POTENTIAL runs of hBN; the Material page folds runs of one type to the newest,
    # which hid this run's node (V1-456-2)
    for f in SUITE_RUN.glob("hBN_charge+potential*"):
        if f.name.endswith(".xz"):
            with lzma.open(f) as zin, open(run / f.name[:-3], "wb") as out:
                shutil.copyfileobj(zin, out)
        else:
            shutil.copyfile(f, run / f.name)
    _cli(root, "analyze", "--extract-properties", run, "--db-path", root / DB, "--register")
    for p in run.glob("*.CUBE"):
        p.unlink()
    log = assemble("h5-EC-md", root / "h5-EC-md")
    mid = json.loads(log.with_suffix(".mace.json").read_text(encoding="utf-8"))["material_id"]
    db = MaterialDatabase(str(root / DB), str(root / "structures.db"))
    if db.get_material(mid) is None:
        db.create_material(mid, "X")
    cid = db.create_calculation(mid, read.Run(log).kind, input_file=str(log.with_suffix(".lmp")), work_dir=str(log.parent))
    db.update_calculation_status(cid, "completed", output_file=str(log))
    extract.store(db, log, calc_id=cid)
    log.with_name("job_traj.extxyz").unlink()
    log.with_name("job.lammpstrj").unlink()
    a = U.start_app(tmp, width=1280, height=800, root=root)
    try:
        yield a, {"cube": _row(root / DB, "SELECT calc_id, material_id FROM calculations WHERE output_file LIKE "
                                          "'%charge+potential.out'"), "md": {"calc_id": cid, "material_id": mid}}
    finally:
        U.stop_app(a)


def _calc_plots(drv, mid, calc_id):
    U.reset(drv, 1280, 800)
    U.open_doc(drv, DB, wait_atoms=False)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)
    drv.execute_script(f"document.querySelector('#tab-db .dbv-tr[data-id=\"{mid}\"]').dispatchEvent("
                       "new MouseEvent('dblclick', {bubbles: true}))")
    H.wait(drv, f"return !!document.querySelector('#tab-db .dbm-view [data-calc=\"{calc_id}\"]')", 30)
    drv.execute_script(f"document.querySelector('#tab-db .dbm-view [data-calc=\"{calc_id}\"]').click()")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc [data-tab=Plots]')", 30)
    drv.execute_script("document.querySelector('#tab-db .dbc [data-tab=Plots]').click()")


# --- 11 --------------------------------------------------------------------------------------------------------------
def test_a_charge_potential_run_lists_its_stored_cubes(app):
    (drv, base, root, *_), ids = app
    c = ids["cube"]
    _calc_plots(drv, c["material_id"], c["calc_id"])
    H.wait(drv, "const s = document.querySelector('#tab-db .dbc-plot[data-hook=cube] .dbc-fig'); return s && s.dataset.cubes", 30)
    got = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbc-plot[data-hook=cube] tbody tr')]"
                             ".map((r) => [...r.cells].slice(0, 3).map((c) => c.textContent))")
    assert sorted(got) == [["hBN_charge+potential_DENS.CUBE", "density", "the database"],
                           ["hBN_charge+potential_POT.CUBE", "potential", "the database"]], got
    assert drv.execute_script("return document.querySelector('#tab-db .dbc-plot[data-hook=cube] h4').textContent") == "Volume"
    U.no_errors(drv)


def test_a_stored_cube_opens_as_a_volume_document(app):
    """Open Volume on a cube whose file is gone: the Volume document draws the grid the database stored."""
    (drv, base, root, *_), ids = app
    c = ids["cube"]
    _calc_plots(drv, c["material_id"], c["calc_id"])
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc-plot[data-hook=cube] [data-volume]')", 30)
    drv.execute_script("[...document.querySelectorAll('#tab-db .dbc-plot[data-hook=cube] [data-volume]')]"
                       ".find((b) => b.dataset.volume.endsWith('_DENS.CUBE')).click()")
    path = "hBN/hBN_charge+potential_DENS.CUBE"
    H.wait(drv, "const s = window.__mace.volumeView && window.__mace.volumeView.state(); "
                "return s && s.path === arguments[0] && s.surfaces > 0", 90, path)
    st = drv.execute_script("return window.__mace.volumeView.state()")
    assert st["type"] == "density" and st["surfaces"] == 1 and st["vertices"] > 100, st
    status, _, r = U.req(base, "api/volume?path=hBN/hBN_charge%2Bpotential_DENS.CUBE&wait=60")
    assert status == 200 and r.get("source") == "database", r
    assert not (root / path).exists()
    U.no_errors(drv)


# --- 12 --------------------------------------------------------------------------------------------------------------
def test_a_lammps_md_run_plays_its_stored_frames(app):
    (drv, base, root, *_), ids = app
    c = ids["md"]
    _calc_plots(drv, c["material_id"], c["calc_id"])
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc-plot[data-hook=trajectory] .thm-frame')", 60)
    assert drv.execute_script("return document.querySelector('#tab-db .dbc-plot[data-hook=trajectory] .thm-frame').max") == "10"
    label = drv.execute_script("return document.querySelector('#tab-db .dbc-plot[data-hook=trajectory] .thm-frame-out').textContent")
    assert label.startswith("Frame 1 of 11"), label
    drv.execute_script("document.querySelector('#tab-db .dbc-plot[data-hook=trajectory] .thm-play').click()")
    H.wait(drv, "return document.querySelector('#tab-db .dbc-plot[data-hook=trajectory] .thm-frame').value !== '0'", 10)
    U.no_errors(drv)
