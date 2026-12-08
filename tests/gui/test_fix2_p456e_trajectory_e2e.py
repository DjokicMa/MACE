"""F456-66 (round 209 item 6, option 2): a LAMMPS dump of two frames or more opens as a trajectory document whose
main viewport Timeline plays, pauses, steps forward and back and reaches the first and the last frame, with the
frames of the one reader (properties/frames: animexport.frames_from_path, materials.db's stored frames when the file
is gone). Marcus, verbatim: "6 options 2 but make sure it can play or cycle through the steps or pause and so on."

The runs: tests/data/lammps h3-EC-opt (an OPT dump, 5 frames) and h5-EC-md (an MD dump, 11 frames), both stored in
one materials.db; a second copy of h5-EC-md stored and then its dump deleted; h2-ph3-85 (a one-frame dump); a CRYSTAL
optimization (examples/gui/outputs). Positions and times are read from the dump's own lines in the test (V2).
Firefox, and Chromium with MACE_GUI_BROWSER=chromium (CHROMIUM-LANE). MACE_GUI_SHOTS: captures.
"""
import os
import re
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
LAMMPS = H.REPO_ROOT / "tests" / "data" / "lammps"
BR = "chromium" if os.environ.get("MACE_GUI_BROWSER", "firefox").startswith("chrom") else "firefox"
OPT, MD, GONE, ONE = "h3-EC-opt/job.lammpstrj", "h5-EC-md/job.lammpstrj", "gone/h5-EC-md/job.lammpstrj", \
    "ph3/job_final.lammpstrj"
CRYSTAL_OPT = "outputs/Ag2Br3_opt_unfinished.out"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("ase")
    from test_codes_lammps_read import assemble
    from test_results_thermo import _store_all
    from mace.codes.lammps import extract, read
    from mace.database.materials import MaterialDatabase
    import json
    tmp = tmp_path_factory.mktemp("f2e_traj")
    root = tmp / "root"
    root.mkdir()
    _store_all(root, ("h3-EC-opt", "h5-EC-md"))
    # a stored MD run whose dump is gone afterwards: its frames come from materials.db
    log = assemble("h5-EC-md", root / "gone" / "h5-EC-md")
    mid = json.loads(log.with_suffix(".mace.json").read_text(encoding="utf-8"))["material_id"]
    db = MaterialDatabase(str(root / "materials.db"), str(root / "structures.db"))
    if db.get_material(mid) is None:
        db.create_material(mid, "X")
    cid = db.create_calculation(mid, read.Run(log).kind, input_file=str(log.with_suffix(".lmp")),
                                work_dir=str(log.parent))
    db.update_calculation_status(cid, "completed", output_file=str(log))
    extract.store(db, log, calc_id=cid)
    for name in ("job.lammpstrj", "job_traj.extxyz"):
        if (log.parent / name).exists():
            (log.parent / name).unlink()
    shutil.copytree(LAMMPS / "h2-ph3-85", root / "ph3")
    (root / "outputs").mkdir()
    shutil.copyfile(H.REPO_ROOT / "examples" / "gui" / "outputs" / "Ag2Br3_opt_unfinished.out", root / CRYSTAL_OPT)
    a = U.start_app(tmp / "app", width=1280, height=800, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _dump_frames(path: Path):
    """Each frame of a dump as (timestep, [(x, y, z) of atoms 1..n in id order]), from its own lines."""
    lines = path.read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith("ITEM: TIMESTEP"):
            step, n = int(lines[i + 1]), int(lines[i + 3])
            head = lines[i + 8].split()[2:]
            ix, iy, iz = head.index("x"), head.index("y"), head.index("z")
            rows = sorted((r.split() for r in lines[i + 9:i + 9 + n]), key=lambda r: int(r[0]))
            out.append((step, [(float(r[ix]), float(r[iy]), float(r[iz])) for r in rows]))
            i += 9 + n
        else:
            i += 1
    return out


def _bond(atoms, a=0, b=1):
    return [atoms[b][k] - atoms[a][k] for k in range(3)]


def _state(drv):
    return drv.execute_script(
        "const M = window.MACE, t = M.state.traj, f = document.getElementById('o-frame');"
        "const v = M.state.viewers['viewer-before'], m = v && v.getModel();"
        "const at = m ? m.selectedAtoms({}) : [];"
        "return {dump: !!(t && t.dump), n: t && t.frames.length, frame: M.state.frame, slider: f && Number(f.value),"
        " max: f && Number(f.max), label: (document.getElementById('o-frame-out') || {}).textContent,"
        " tip: (document.getElementById('o-frame-out') || {dataset: {}}).dataset.tip,"
        " playing: window.__mace.commandChecked('traj.play'),"
        " drawn: at.slice(0, 2).map((a) => [a.x, a.y, a.z])}")


def _shown(drv, sel):
    return drv.execute_script("const e = document.querySelector(arguments[0]); return !!(e && e.offsetParent !== null"
                              " && getComputedStyle(e).visibility !== 'hidden')", sel)


def _click(drv, sel):
    H.wait(drv, "const e = document.querySelector(arguments[0]); return !!(e && e.offsetParent !== null && !e.disabled)",
           10, sel)
    drv.execute_script("document.querySelector(arguments[0]).click()", sel)


def _at(drv, k, timeout=10):
    H.wait(drv, "return window.MACE.state.frame === arguments[0] && Number(document.getElementById('o-frame').value)"
                " === arguments[0]", timeout, k)
    return _state(drv)                   # a dump's frame is drawn in the slider's own input handler


def _requests(drv):
    return drv.execute_script("return performance.getEntriesByType('resource').map((e) => e.name)")


def _open(drv, path):
    U.reset(drv, 1280, 800)
    drv.execute_script("performance.clearResourceTimings()")
    k = U.open_doc(drv, path, wait_atoms=False)
    return k


# --- the OPT dump ----------------------------------------------------------------------------------------------------
def test_an_opt_dump_plays_pauses_and_steps_in_the_timeline(app):
    drv, base, root = app[0], app[1], app[2]
    file = _dump_frames(root / OPT)
    assert len(file) == 5
    assert _open(drv, OPT) == "trajectory"
    H.wait(drv, "const t = document.querySelector('.bottom-tab.active'); return !!t && t.dataset.bottom === 'timeline'", 20)
    s = _state(drv)
    assert s["dump"] and s["n"] == 5 and s["max"] == 4 and s["frame"] == 4, s
    assert s["label"].startswith("Step 5 of 5"), s
    assert _bond(s["drawn"]) == pytest.approx(_bond(file[-1][1]), abs=1e-6)
    # First: frame 0 is the dump's first frame (its own lines)
    _click(drv, "#o-first")
    s = _at(drv, 0)
    assert s["label"].startswith("Step 1 of 5"), s
    assert _bond(s["drawn"]) == pytest.approx(_bond(file[0][1]), abs=1e-6)
    assert max(abs(x - y) for x, y in zip(_bond(file[0][1]), _bond(file[-1][1]))) > 1e-4     # the frames differ
    # Next and Previous step by one; Last reaches the end
    _click(drv, "#o-next")
    assert _at(drv, 1)["label"].startswith("Step 2 of 5")
    _click(drv, "#o-next")
    _at(drv, 2)
    _click(drv, "#o-prev")
    assert _bond(_at(drv, 1)["drawn"]) == pytest.approx(_bond(file[1][1]), abs=1e-6)
    _click(drv, "#o-last")
    _at(drv, 4)
    # the keyboard's Previous Step (,) is the same step
    drv.execute_script("document.body.focus()")
    U.keys(drv, ",")
    _at(drv, 3)
    # Play advances the frame; Pause stops it
    _click(drv, "#o-first")
    _at(drv, 0)
    _click(drv, "#o-play")
    H.wait(drv, "return window.MACE.state.frame > 0", 10)
    assert drv.execute_script("return document.getElementById('o-play').textContent.trim()") == "Pause"
    _click(drv, "#o-play")
    held = _state(drv)["frame"]
    drv.execute_async_script("setTimeout(arguments[0], 1600)")         # two play ticks (700 ms) later, in the page
    s = _state(drv)
    assert s["frame"] == held and not s["playing"], s
    assert drv.execute_script("return document.getElementById('o-play').textContent.trim()") == "Play"
    # Play from the last frame starts again at the first and stops at the end
    _click(drv, "#o-last")
    _at(drv, 4)
    _click(drv, "#o-play")
    _at(drv, 4, timeout=20)
    H.wait(drv, "return !window.__mace.commandChecked('traj.play')", 10)
    # the frames table of the bottom Timeline tab: a row per frame, a click shows it
    assert drv.execute_script("return document.querySelectorAll('#o-dump tbody tr').length") == 5
    drv.execute_script("document.querySelectorAll('#o-dump tbody tr')[2].click()")
    _at(drv, 2)
    # the looks, the arrows and their scale, the stats, the comparison chips, the cell table and the energy card (its run
    # record has the energies) show the dump's frames; the SCF card is off
    for sel in (".opt-head .seg", "#o-arrows", "#o-scale", "#o-stats", ".cmp-subs", "#o-energy-card", "#o-cell"):
        assert _shown(drv, sel), sel
    assert not _shown(drv, "#o-scf-card")
    reqs = _requests(drv)
    for route in ("trajectory/compare", "out/step", "out/summary", "out/convergence", "out/live"):
        assert not any(route in r for r in reqs), (route, reqs)
    assert any("properties/frames" in r for r in reqs), reqs
    U.no_errors(drv)


# --- the MD dump -----------------------------------------------------------------------------------------------------
def test_an_md_dump_plays_with_each_frames_time(app):
    drv, root = app[0], app[2]
    from test_results_thermo import _times
    file, times = _dump_frames(root / MD), _times(root / "h5-EC-md")
    assert len(file) == 11 == len(times)
    assert _open(drv, MD) == "trajectory"
    s = _state(drv)
    assert s["n"] == 11 and s["frame"] == 10, s
    _click(drv, "#o-first")
    s = _at(drv, 0)
    assert s["label"].startswith("Frame 1 of 11") and f"t = {times[0]:.6g} ps" in s["tip"], s
    assert _bond(s["drawn"]) == pytest.approx(_bond(file[0][1]), abs=1e-6)
    for _ in range(5):
        _click(drv, "#o-next")
    s = _at(drv, 5)
    assert s["label"].startswith("Frame 6 of 11") and f"t = {times[5]:.6g} ps" in s["tip"], s
    assert _bond(s["drawn"]) == pytest.approx(_bond(file[5][1]), abs=1e-6)
    _click(drv, "#o-play")
    H.wait(drv, "return window.MACE.state.frame > 5", 10)
    _click(drv, "#o-play")
    U.no_errors(drv)


def test_a_dump_whose_file_is_gone_plays_its_stored_frames(app):
    drv, root = app[0], app[2]
    assert not (root / GONE).exists()
    assert _open(drv, GONE) == "trajectory"
    s = _state(drv)
    assert s["dump"] and s["n"] == 11, s
    assert "materials.db" in drv.execute_script("return document.getElementById('o-status').textContent")
    _click(drv, "#o-first")
    s = _at(drv, 0)
    file = _dump_frames(root / MD)                     # the same run's dump, kept in its stored copy's twin
    assert _bond(s["drawn"]) == pytest.approx(_bond(file[0][1]), abs=1e-5)
    _click(drv, "#o-play")
    H.wait(drv, "return window.MACE.state.frame > 0", 10)
    _click(drv, "#o-play")
    U.no_errors(drv)


def test_a_one_frame_dump_stays_one_structure(app):
    drv = app[0]
    assert _open(drv, ONE) == "structure"
    assert not _shown(drv, "#o-play")


def test_a_crystal_optimization_keeps_its_timeline_after_a_dump(app):
    drv = app[0]
    assert _open(drv, OPT) == "trajectory"
    k = U.open_doc(drv, CRYSTAL_OPT, wait_atoms=False)
    assert k == "trajectory"
    H.wait(drv, "const t = window.MACE.state.traj; return !!(t && !t.dump && window.MACE.state.cmp)", 30)
    for sel in (".opt-head .seg", "#o-arrows", ".cmp-subs", "#o-stats"):
        assert _shown(drv, sel), sel
    assert not _shown(drv, "#o-dump")
    for sel in ("#o-play", "#o-first"):                 # U-195: the five buttons step a CRYSTAL run too
        assert _shown(drv, sel), sel
    assert re.match(r"^Step \d+ of \d+", drv.execute_script("return document.getElementById('o-frame-out').textContent"))
    # back on the dump (an unfinished CRYSTAL run is live): its Timeline, without the run's live chip
    assert _shown(drv, "#o-live")
    drv.execute_script("window.__mace.activate(0)")
    H.wait(drv, "const t = window.MACE.state.traj; return !!(t && t.dump)", 30)
    assert _shown(drv, "#o-play") and _shown(drv, "#o-dump") and not _shown(drv, "#o-live")
    assert _shown(drv, ".opt-head .seg")
    U.no_errors(drv)


# --- captures (MACE_GUI_SHOTS) ---------------------------------------------------------------------------------------
def _painted(drv):
    """The page painted twice since the last change (the 3D view draws on the next frame)."""
    drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => d(1)))")


@pytest.mark.parametrize("size,theme", [((1280, 800), "light"), ((1280, 800), "dark"), ((1920, 1080), "light"),
                                        ((1920, 1080), "dark")])
def test_captures(app, size, theme):
    drv = app[0]
    if not os.environ.get("MACE_GUI_SHOTS"):
        pytest.skip("captures only with MACE_GUI_SHOTS")
    U.reset(drv, *size)
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
    tag = f"{BR}-{size[0]}-{theme}"
    assert U.open_doc(drv, MD, wait_atoms=False) == "trajectory"
    _click(drv, "#o-first")
    _at(drv, 0)
    _painted(drv)
    U.shot(drv, f"F66-md-frame0-{tag}")
    _click(drv, "#o-play")
    H.wait(drv, "return window.MACE.state.frame >= 4", 15)
    _click(drv, "#o-play")
    H.wait(drv, "return !window.__mace.commandChecked('traj.play')", 10)
    _painted(drv)
    U.shot(drv, f"F66-md-paused-{tag}")
    assert U.open_doc(drv, OPT, wait_atoms=False) == "trajectory"
    H.wait(drv, "const t = window.MACE.state.traj; return !!(t && t.dump && t.path === arguments[0])", 30, OPT)
    _painted(drv)
    U.shot(drv, f"F66-opt-dump-{tag}")
    assert U.open_doc(drv, CRYSTAL_OPT, wait_atoms=False) == "trajectory"
    H.wait(drv, "return !!document.querySelector('.bottom-pane.timeline.active #o-energy svg')", 60)
    _painted(drv)
    U.shot(drv, f"F66-crystal-opt-{tag}")
    U.no_errors(drv)
