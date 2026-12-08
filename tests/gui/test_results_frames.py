"""The frame player on Quantum ESPRESSO optimizations (every .pwo step) and LAMMPS dumps (OPT and MD), each read by
its code's own reader: the route properties/frames, Animate's reader (animexport.frames_from_path, ``mace animate``)
and the Properties tab's Frames view in headless Firefox; the MD player keeps a drifting molecule in view.

V2 sources: QE steps are the input geometry, then the ``ATOMIC_POSITIONS`` blocks of each ``.pwo`` (hand-counted;
F04: :203 :283 :366 :441 :528), and the energies the first "!" line for the start (F04 :158 "-24.07526795 Ry"), the
"!" lines printed after each block (F04 :237 "-24.07566257 Ry" for the first block, the
"Final energy = -24.0758130570 Ry" line :523 for the last), times ``HARTREE_TO_EV / 2`` (``mace.constants``);
F05's first volume is its "new unit-cell volume = ... ( 11.10293 Ang^3 )" line (:274). LAMMPS frame counts are the
``ITEM: TIMESTEP`` blocks of each ``job.lammpstrj`` and the energies the log's ``pe`` (h3-EC-opt/job.log :102
"0 1.31018881534069"); MD times are the dump's timestep times ``timestep 0.001`` (ps, ``job.lmp``). The texts are
PL-I's (the one-structure text is animexport's, the missing-file text the route's).
"""
import json
import os
import subprocess
import sys
import urllib.parse
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
from mace.constants import HARTREE_TO_EV

pytestmark = [pytest.mark.gui]

PANE = ".bottom-pane.properties"
RY = HARTREE_TO_EV / 2
LMP = ("h3-EC-opt", "h3-polyacetylene-opt", "h3-hBN-opt", "h3-diamond-opt", "h7-diamond-opt-boxrelax-uff", "h5-EC-md")
QE_RUNS = {"f04": "F04_diamond_relax", "f05": "F05_diamond_vcrelax", "f08a": "F08a_hbn_relax_2d",
           "f03": "F03_diamond_pbe_scf"}


def _timesteps(dump: Path):
    lines = dump.read_text().splitlines()
    return [int(lines[i + 1]) for i, line in enumerate(lines) if line.strip() == "ITEM: TIMESTEP"]


def _project(root: Path):
    """QE runs (registered and extracted as ``mace run --track`` does) and LAMMPS runs (stored by PL-G's path) in one
    ``root/materials.db``; ``loose/h5-EC-md``: an MD run in no database."""
    from test_codes_lammps_read import assemble
    from test_qe_results_parity import register, stage, store
    from test_results_thermo import _store_all
    stored = _store_all(root, LMP)
    db = root / "materials.db"
    for folder, fid in QE_RUNS.items():
        inp, out = stage(fid, root / folder)
        # a minimal pseudopotential for each ATOMIC_SPECIES file (stage writes C_std.upf; F08a names B and N)
        for el in ("B", "N"):
            (root / folder / "pseudo" / f"{el}_std.upf").write_text(
                f'<UPF version="2.0.1">\n<PP_HEADER element="{el}" pseudo_type="NC" z_valence="3.0"/>\n</UPF>\n')
        stored[folder] = (out, store(db, out, register(db, inp)))
    assemble("h5-EC-md", root / "loose" / "h5-EC-md")
    return stored


@pytest.fixture(scope="module")
def proj(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("frames_gui")
    root = tmp / "root"
    root.mkdir()
    return tmp, root, _project(root)


@pytest.fixture(scope="module")
def server(proj):
    tmp, root, stored = proj
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1")
    try:
        yield base, root, stored
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def _get(base, route, **q):
    return U.req(base, f"api/{route}?" + urllib.parse.urlencode(q))


# --- (4) the route and Animate's reader --------------------------------------------------------------------------
def test_a_qe_relax_plays_every_step_with_its_energy(server):
    base, root, _ = server
    st, _, r = _get(base, "properties/frames", path="f04/F04_diamond_relax.pwo")
    assert st == 200, r
    # F04_diamond_relax.pwo: "!" :237 :317 :405 :484 after the first four blocks, "Final energy" :523 before the last
    ry = [-24.07526795, -24.07566257, -24.07581306, -24.07581306, -24.07581306, -24.0758130570]      # :158 first
    assert [f["label"] for f in r["frames"]] == [f"Step {k + 1} of 6 · E = {e * RY:.6f} eV" for k, e in enumerate(ry)]
    assert r["path"] == "f04/F04_diamond_relax.pwo" and r["every"] == 1 and r["time_ps"] == [None] * 6
    f = r["frames"][0]
    assert set(f) == {"numbers", "symbols", "cart", "cell", "pbc", "label"}
    assert f["symbols"] == ["C", "C"] and f["pbc"] == [True, True, True] and len(f["cell"]) == 3
    # its input and its final structures reach the same run (rule ii, rule iii; the extraction writes them with ASE)
    finals = [p for p in ("f04/F04_diamond_relax.final.cif", "f04/F04_diamond_relax.final.extxyz") if (root / p).is_file()]
    for p in ["f04/F04_diamond_relax.pwi"] + finals:
        st, _, r2 = _get(base, "properties/frames", path=p)
        assert st == 200 and r2["frames"] == r["frames"], p
    st, _, r = _get(base, "properties/frames", path="f04/F04_diamond_relax.pwo", every=2)
    assert st == 200 and [f["label"].split(" · ")[0] for f in r["frames"]] == ["Step 1 of 6", "Step 3 of 6", "Step 5 of 6", "Step 6 of 6"]


def test_a_qe_vc_relax_shows_the_cell_volume_and_a_2d_run_its_periodicity(server):
    base, *_ = server
    st, _, r = _get(base, "properties/frames", path="f05/F05_diamond_vcrelax.pwo")
    assert st == 200 and len(r["frames"]) == 6
    # F05_diamond_vcrelax.pwo:274 "new unit-cell volume = 74.92629 a.u.^3 ( 11.10293 Ang^3 )"; "!" :317
    assert r["frames"][1]["label"] == f"Step 2 of 6 · E = {-24.07505434 * RY:.6f} eV · V = 11.103 Å³"
    # the start: F05_diamond_vcrelax.pwi's cell (rows (0, 1.8, 1.8) ...: 2 x 1.8³ = 11.664 Å³), "!" :229
    assert r["frames"][0]["label"] == f"Step 1 of 6 · E = {-24.07524137 * RY:.6f} eV · V = 11.664 Å³"
    st, _, r = _get(base, "properties/frames", path="f08a/F08a_hbn_relax_2d.pwo")
    assert st == 200 and len(r["frames"]) == 5 and {tuple(f["pbc"]) for f in r["frames"]} == {(True, True, False)}
    assert set(r["frames"][0]["symbols"]) == {"B", "N"}


def test_a_single_point_has_nothing_to_animate(server):
    base, *_ = server
    st, _, r = _get(base, "properties/frames", path="f03/F03_diamond_pbe_scf.pwo")
    assert st == 400 and r["error"] == "F03_diamond_pbe_scf.pwo holds one structure: nothing to animate", r


@pytest.mark.parametrize("rid,n,dim", [("h3-EC-opt", 5, 0), ("h3-polyacetylene-opt", 2, 1), ("h3-hBN-opt", 2, 2)])
def test_a_lammps_optimization_plays_its_dump(server, rid, n, dim):
    base, root, _ = server
    dump = root / rid / "job.lammpstrj"
    assert len(_timesteps(dump)) == n
    st, _, r = _get(base, "properties/frames", path=f"{rid}/job.log")
    assert st == 200, r
    assert r["path"] == f"{rid}/job.lammpstrj" and len(r["frames"]) == n and r["time_ps"] == [None] * n
    assert [f["label"].split(" · ")[0] for f in r["frames"]] == [f"Step {k + 1} of {n}" for k in range(n)]
    assert {sum(f["pbc"]) for f in r["frames"]} == {dim}
    record = json.loads((root / rid / "job.mace.json").read_text())
    assert set(r["frames"][0]["symbols"]) == {t["element"] for t in record["lammps"]["type_map"]}
    # the dump itself, opened as a document, is the same run
    st, _, r2 = _get(base, "properties/frames", path=f"{rid}/job.lammpstrj")
    assert st == 200 and r2["frames"] == r["frames"]
    st, _, run = _get(base, "properties/run", path=f"{rid}/job.lammpstrj")
    assert st == 200 and run["state"] == "db" and run["run"] == f"{rid}/job.log", run


def test_lammps_opt_energies_are_the_logs(server):
    base, *_ = server
    st, _, r = _get(base, "properties/frames", path="h3-EC-opt/job.log")
    # h3-EC-opt/job.log :102-106, pe at steps 0, 10, 20, 30, 34 (the dump's timesteps)
    pe = [1.31018881534069, 1.0169055043637, 0.99245194708965, 0.989347148742172, 0.989255417548601]
    assert [f["label"] for f in r["frames"]] == [f"Step {k + 1} of 5 · timestep {s} · E = {e:.4f} eV"
                                                 for k, (s, e) in enumerate(zip([0, 10, 20, 30, 34], pe))]


def test_a_run_with_one_frame_or_none_says_so(server):
    base, *_ = server
    # h3-diamond-opt wrote no OPT dump, only job_final.lammpstrj (one frame)
    st, _, r = _get(base, "properties/frames", path="h3-diamond-opt/job.log")
    assert st == 400 and r["error"] == "job_final.lammpstrj holds one structure: nothing to animate", r
    # h7-diamond-opt-boxrelax-uff wrote no dump at all (job_final.data, job.log)
    st, _, r = _get(base, "properties/frames", path="h7-diamond-opt-boxrelax-uff/job.log")
    assert st == 400 and r["error"] == "the trajectory file job.lammpstrj is not here", r


def test_an_md_run_in_no_database_plays_its_dump_with_times(server):
    base, root, _ = server
    folder = root / "loose" / "h5-EC-md"
    st, _, r = _get(base, "properties/frames", path="loose/h5-EC-md/job.log", every=2)
    assert st == 200, r
    steps = _timesteps(folder / "job.lammpstrj")[::2]
    assert r["path"] == "loose/h5-EC-md/job.lammpstrj"
    assert r["time_ps"] == pytest.approx([s * 0.001 for s in steps], abs=1e-12)
    # h5-EC-md/job.log :106 "0  0 298.15 1.31018881534069 ..." (step, time, temp, pe)
    assert r["frames"][0]["label"] == "Frame 1 of 11 · timestep 0 · E = 1.3102 eV · t = 0 ps"
    assert r["frames"][1]["label"].startswith("Frame 3 of 11 · timestep 200 · E = ") and r["frames"][1]["label"].endswith(" · t = 0.2 ps")


def test_animate_reads_the_same_frames(server, tmp_path):
    from mace.gui import animexport
    base, root, _ = server
    for rel, route_path in (("f04/F04_diamond_relax.pwo", "f04/F04_diamond_relax.pwo"),
                            ("h3-EC-opt/job.lammpstrj", "h3-EC-opt/job.log")):
        doc = animexport.frames_from_path(root / rel)
        st, _, r = _get(base, "properties/frames", path=route_path)
        assert st == 200
        assert [f["label"] for f in doc["frames"]] == [f["label"] for f in r["frames"]]
        assert [f["cart"].tolist() for f in doc["frames"]] == [f["cart"] for f in r["frames"]]
        assert [list(f["numbers"]) for f in doc["frames"]] == [f["numbers"] for f in r["frames"]]
    pytest.importorskip("PIL")
    pytest.importorskip("ase", reason="mace animate draws the frames with ASE's element data (render_frames); the "
                                      "frames themselves are read without it (above)")
    for rel, n in (("f04/F04_diamond_relax.pwo", 6), ("h3-EC-opt/job.lammpstrj", 5)):
        out = tmp_path / (Path(rel).stem + ".gif")
        p = _animate(tmp_path, str(root / rel), "-o", str(out), "--size", "160x120")
        assert p.returncode == 0, p.stdout + p.stderr
        assert f"({n} frames," in p.stdout and out.is_file() and out.stat().st_size > 0, p.stdout


def _animate(tmp_path, *args):
    """``mace animate`` through mace_cli, as a user runs it (isolated site file and home)."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path / "xdg"))
    return subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "animate", *args],
                          cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=300)


def test_mace_animate_help_names_the_qe_and_lammps_files(tmp_path):
    p = _animate(tmp_path, "--help")
    assert p.returncode == 0, p.stderr
    out = " ".join(p.stdout.split())
    assert "Quantum ESPRESSO relax or vc-relax .pwo" in out and "LAMMPS dump (.lammpstrj" in out, p.stdout


def test_the_caption_font_draws_the_labels_characters():
    # a vc-relax label holds "Å³" (animexport's QE label); Pillow's default font draws them as its missing-glyph box
    pytest.importorskip("PIL")
    pytest.importorskip("matplotlib")
    from mace.gui import animexport
    font = animexport.caption_font(26)
    missing = font.getmask("").getbbox()            # a private-use character: no font has it
    for ch in "Å³·×":
        assert font.getmask(ch).getbbox() != missing, ch


# --- (5) the Frames view in the browser ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app(proj):
    pytest.importorskip("selenium.webdriver")
    tmp, root, stored = proj
    a = U.start_app(tmp / "app", width=1400, height=900, root=root)
    a[0].execute_script("window.__mace.settings.set('reduceMotion', 'on')")
    a[0].execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '460px')")
    try:
        yield a, stored
    finally:
        U.stop_app(a)


def _open(drv, path):
    U.open_doc(drv, path, wait_atoms=False)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, f"return document.querySelector('{PANE}').classList.contains('active')", 5)
    H.wait(drv, f"return document.querySelectorAll('{PANE} [data-pview]').length > 0", 30)
    return drv.execute_script(f"return [...document.querySelectorAll('{PANE} [data-pview]')].map((b) => b.textContent)")


def _frames_view(drv, n):
    drv.execute_script(f"document.querySelector('{PANE} [data-pview=frames]').click()")
    H.wait(drv, f"return document.querySelector('{PANE} .frm-player .thm-frame')?.max === '{n - 1}'", 60)
    H.wait(drv, f"return !!document.querySelector('{PANE} .thm-view canvas')", 30)


def _load_thermo_frames(drv):
    """The Thermo view reads its frames on first use of the player: a press on its slider reads them, not playing."""
    H.wait(drv, f"return !!document.querySelector('{PANE} .thm-frame')", 60)
    drv.execute_script(f"document.querySelector('{PANE} .thm-frame').dispatchEvent(new PointerEvent('pointerdown', "
                       "{bubbles: true}))")


def _line(drv):
    return drv.execute_script(f"return document.querySelector('{PANE} .thm-frame-out').textContent")


@pytest.mark.guismoke
def test_the_frames_chip_plays_a_qe_relax_by_keyboard(app):
    from selenium.webdriver.common.keys import Keys
    (drv, *_), _ = app
    assert _open(drv, "f04/F04_diamond_relax.pwo") == ["Properties", "Frames"]
    _frames_view(drv, 6)
    assert _line(drv) == f"Step 1 of 6 · E = {-24.07526795 * RY:.6f} eV"     # F04_diamond_relax.pwo:158
    slider = drv.find_element("css selector", f"{PANE} .thm-frame")
    slider.send_keys(Keys.ARROW_RIGHT)
    H.wait(drv, f"return document.querySelector('{PANE} .thm-frame-out').textContent.startsWith('Step 2 of 6')", 10)
    play = drv.find_element("css selector", f"{PANE} .thm-play")
    play.send_keys(Keys.ENTER)
    H.wait(drv, f"return document.querySelector('{PANE} .thm-play').textContent === 'Pause'", 10)    # no aria-pressed
    H.wait(drv, f"return !document.querySelector('{PANE} .thm-frame-out').textContent.startsWith('Step 2 of 6')", 10)
    drv.find_element("css selector", f"{PANE} .thm-play").send_keys(Keys.SPACE)
    H.wait(drv, f"return document.querySelector('{PANE} .thm-play').textContent === 'Play'", 10)
    cli = drv.execute_script(f"return document.querySelector('{PANE} .frm-player .thm-cli').textContent")
    assert cli == "mace animate f04/F04_diamond_relax.pwo"
    U.no_errors(drv)


def test_export_animation_renders_a_pwo_and_a_dump_from_the_file(app):
    # the GUI's Export Animation offers "Rendered by MACE from the file" (anim/render: frames_from_path, as mace
    # animate) for a Quantum ESPRESSO output and a LAMMPS dump, as for a CRYSTAL output
    (drv, *_), _ = app
    for path in ("f04/F04_diamond_relax.pwo", "h3-EC-opt/job.lammpstrj"):
        U.open_doc(drv, path, wait_atoms=False)
        drv.execute_script("window.__mace.run('file.exportAnimation')")
        d = H.wait(drv, "const d = document.getElementById('export-animation'); return d && d.open && d", 20)
        opts = drv.execute_script("return [...arguments[0].querySelectorAll('[data-k=source] option')].map((o) => o.value)", d)
        assert "file" in opts, (path, opts)
        drv.execute_script("arguments[0].close()", d)
    U.no_errors(drv)


@pytest.mark.guismoke
def test_the_frames_chip_plays_a_lammps_optimization(app):
    (drv, *_), _ = app
    assert _open(drv, "h3-EC-opt/job.log") == ["Properties", "Series", "Thermo", "Frames"]
    _frames_view(drv, 5)
    assert _line(drv) == "Step 1 of 5 · timestep 0 · E = 1.3102 eV"        # h3-EC-opt/job.log:102
    # an MD run keeps PL-I's player in its Thermo view and has no Frames chip; a single point neither
    assert _open(drv, "h5-EC-md/job.log") == ["Properties", "Thermo"]
    assert _open(drv, "f03/F03_diamond_pbe_scf.pwo") == ["Properties"]
    U.no_errors(drv)


def _screen(drv, k):
    """Frame ``k`` of the Thermo player: the atoms' screen points (the viewer's own projection) and the view's box."""
    drv.execute_script(f"const s = document.querySelector('{PANE} .thm-frame'); s.value = {k}; s.dispatchEvent(new Event('input'))")
    H.wait(drv, f"return document.querySelector('{PANE} .thm-frame-out').textContent.startsWith('Frame {k + 1} of')", 10)
    return drv.execute_async_script(f"""const done = arguments[arguments.length - 1];
        fetch('api/properties/frames?path=h5-EC-md%2Fjob.log', {{headers: {{'X-Requested-With': 'mace-gui'}}}})
          .then((r) => r.json()).then((d) => requestAnimationFrame(() => {{
            const v = window.MACE.viewer('thm-view-gl'), el = document.querySelector('{PANE} .thm-view');
            const r = el.getBoundingClientRect();
            const pts = v.modelToScreen(d.frames[{k}].cart.map((c) => ({{x: c[0], y: c[1], z: c[2]}})));
            done({{box: [r.left, r.top, r.width, r.height], pts: pts.map((p) => [p.x, p.y])}});
          }}), (e) => done(String(e)))""")


@pytest.mark.guismoke
def test_the_md_player_keeps_the_molecule_in_view(app):
    pytest.importorskip("ase")
    (drv, *_), _ = app
    _open(drv, "h5-EC-md/job.log")
    drv.execute_script(f"document.querySelector('{PANE} [data-pview=thermo]').click()")
    _load_thermo_frames(drv)
    H.wait(drv, f"return document.querySelector('{PANE} .thm-frame')?.max === '10'", 60)
    H.wait(drv, f"return !!document.querySelector('{PANE} .thm-view canvas')", 30)
    seen = [_screen(drv, k) for k in range(11)]
    x0, y0, w, h = seen[0]["box"]
    cents = [[sum(p[i] for p in s["pts"]) / len(s["pts"]) for i in (0, 1)] for s in seen]
    out = [k for k, s in enumerate(seen) if not all(x0 <= x <= x0 + w and y0 <= y <= y0 + h for x, y in s["pts"])]
    dx = max(abs(c[0] - cents[0][0]) for c in cents)
    dy = max(abs(c[1] - cents[0][1]) for c in cents)
    move = max(((c[0] - cents[0][0]) ** 2 + (c[1] - cents[0][1]) ** 2) ** 0.5 for c in cents)
    diag = (w * w + h * h) ** 0.5
    print(f"centroid moves at most {move:.1f} px ({dx:.1f} across, {dy:.1f} down); view {w:.0f} x {h:.0f} px "
          f"({move / diag:.1%} of its diagonal, {dx / w:.1%} of its width, {dy / h:.1%} of its height); "
          f"frames with an atom outside the view: {out}")
    # every atom of every frame inside the view (the camera is fitted to all the frames). The centroid itself moves:
    # the molecule drifts about 1.3 Å in the dump (h5-EC-md/job.lammpstrj, the 10 atoms' mean y 22.31 -> 20.99 Å,
    # z 21.51 -> 20.20 Å, frames 1 -> 11), and the frames are drawn as read (no re-centering), so the bound is the view
    assert out == [], (out, cents)
    assert dx < 0.5 * w and dy < 0.5 * h, (dx, dy, w, h, cents)
    U.no_errors(drv)


def _play_in_sight(drv, path, view):
    """At 1280 x 800 (the bottom pane 460 px high, as PL-I's captures): whether ``view``'s Play button and the frame
    line are inside the pane's scroll box without scrolling."""
    U.reset(drv, 1280, 800)
    drv.execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '460px')")
    try:
        _open(drv, path)
        drv.execute_script(f"document.querySelector('{PANE} [data-pview={view}]').click()")
        if view == "thermo":
            _load_thermo_frames(drv)
        H.wait(drv, f"return !!document.querySelector('{PANE} .thm-play') && !!document.querySelector('{PANE} .thm-view canvas')", 60)
        seen = drv.execute_script(f"""const body = document.querySelector('{PANE} .prp-body'), c = body.getBoundingClientRect();
            const r = (s) => document.querySelector('{PANE} ' + s).getBoundingClientRect();
            return {{play: [r('.thm-play').top, r('.thm-play').bottom], line: [r('.thm-frame-out').top, r('.thm-frame-out').bottom],
                     box: [c.top, c.bottom], scroll: body.scrollTop}}""")
        return all(seen["box"][0] <= a and b <= seen["box"][1] for a, b in (seen["play"], seen["line"])) \
            and seen["scroll"] == 0, seen
    finally:
        U.reset(drv, 1400, 900)
        drv.execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '460px')")


def test_the_frames_view_shows_play_without_scrolling_at_1280x800(app):
    (drv, *_), _ = app
    ok, seen = _play_in_sight(drv, "f04/F04_diamond_relax.pwo", "frames")
    assert ok, seen


def test_play_is_visible_without_scrolling_at_1280x800(app):
    (drv, *_), _ = app
    ok, seen = _play_in_sight(drv, "h5-EC-md/job.log", "thermo")
    assert ok, seen
