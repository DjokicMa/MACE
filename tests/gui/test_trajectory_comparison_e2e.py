"""A trajectory's comparison views and its picks, in Firefox and in Chromium (MACE_GUI_BROWSER).

The optimization's looks (Overlay, Two-tone, Side by side, Displacement map), its arrows, legend and stats compare the
frame on a trajectory's Step slider with a reference frame: the first, the last, or one the user pins (Reference,
Compare with This Step; Settings' Trajectory reference for the first choice). The page builds the comparison from the
two frames it holds, with the comparison route's definition, and its numbers equal the route's: positions as read
where the dump unwraps them, else at the nearest image with that limit said; no number where the two frames do not
hold the same atoms or the dump has no ids, a sentence instead; arrows while playing only up to "Arrows while a
trajectory plays" atoms. The reference frame read on demand is never dropped from the frames the page keeps. Show
Boundary Atoms draws the atoms on the cell's faces in both views of the Side by side look.

Its comparison tables (Δcell, Δbond, Displacements, Δsymmetry) compare the same two frames when the shown frame stops,
by the comparison route, never asked while the trajectory plays; the Displacements are the page's own comparison, drawn
at most 1,000 rows at a time. Its energy card plots the frames the open's reply holds against their timestep.

A trajectory's views pick atoms: the picks are the document's, kept while the frames change; Select All, Select
None, Frame Selection and Center Rotation on Selection act on them, and the Measure tool and Measure Current Selection
measure them in the shown frame, each atom at the image nearest the one before it.

The made dumps are those of ``tests/test_trajectory_frames_on_demand.py`` (atom 1 of four walking along x through a
10 A box: its true moves are known), written in the run's folder."""
import lzma
import math
import os
import sys

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

sys.path.insert(0, str(H.REPO_ROOT / "tests"))
from mace.gui import properties_routes as PR  # noqa: E402
from test_long_dumps_read_by_index import made  # noqa: E402
from test_trajectory_frames_on_demand import BACK, FWD, SITES, walk, write_dump  # noqa: E402
from test_trajectory_controls_e2e import CLOCK, _fresh, _open, _open_dump, _open_run, _press, _settled  # noqa: E402

IMG, WRAP, BACKW, NPT = "c/img.lammpstrj", "c/wrap.lammpstrj", "c/back.lammpstrj", "c/npt.lammpstrj"
COUNT, SWAP, NOID, KEEP = "c/count.lammpstrj", "c/swap.lammpstrj", "c/noid.lammpstrj", "keep/alone/solo.lammpstrj"
BIG, E11, CRYSTAL_OPT = "big/rec/job.lammpstrj", "e11/rec/job.lammpstrj", "outputs/Ag2Br3_opt_unfinished.out"
K10 = "k10/rec/job.lammpstrj"
# the example suite's SOD optimization dump (48 of its 288 atoms on the cell's faces)
SOD, SOD_XZ = "sod/SOD_ff_lmp_opt_UFF4MOF.lammpstrj", "examples/suite/lammps/1-porous/SOD/OPT/SOD_ff_lmp_opt_UFF4MOF.lammpstrj.xz"
NPT_BOX = (lambda f: 10.0 * 1.01 ** f)
# the page's comparison of the frame shown (app.js state.cmp; null when the frame is drawn alone), its stats and legend
SEEN = """const s = window.MACE.state, c = s.cmp, vb = s.viewers['viewer-before'], lg = document.getElementById('o-legend');
  const models = (v) => { const out = []; for (let i = 0; i < 20; i++) { const m = v && v.getModel(i); if (!m || out.includes(m)) break; out.push(m); } return out.length; };
  return {frame: s.frame, layout: s.layout, ref: c ? c.ref : null, max: c ? c.max_displacement : null, rms: c ? c.rms_displacement : null,
    stats: [...document.querySelectorAll('#o-stats .v')].map((e) => e.textContent), legend: lg.textContent, look: lg.dataset.look,
    arrows: vb ? vb.arrowCount : null, before: models(vb), after: models(s.viewers['viewer-after']),
    shapes: vb ? (vb.shapes || []).length : 0, ref_choice: (document.getElementById('o-ref') || {}).value}"""
ROUTE = """const done = arguments[arguments.length - 1], M = window.MACE;
  M.api('properties/frames/compare?' + M.q({path: arguments[0], i: arguments[1], j: arguments[2]})).then(done, (e) => done({error: String(e)}))"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("trjcmp")
    root = H.examples_copy(tmp)
    write_dump(root / IMG, walk(FWD), "x y z ix iy iz")
    write_dump(root / WRAP, walk(FWD), "x y z")
    write_dump(root / BACKW, walk(BACK), "x y z")
    write_dump(root / NPT, walk(FWD, NPT_BOX), "x y z ix iy iz")
    fewer = walk(FWD)
    fewer[3] = (fewer[3][0], fewer[3][1][:3], fewer[3][2])
    write_dump(root / COUNT, fewer, "x y z ix iy iz")
    swapped = walk(FWD)
    swapped[3] = (swapped[3][0], swapped[3][1][:3] + [(5, swapped[3][1][3][1], swapped[3][1][3][2])], swapped[3][2])
    write_dump(root / SWAP, swapped, "x y z ix iy iz")
    write_dump(root / NOID, walk(FWD, ids=False), "x y z ix iy iz")
    made(root, 100, 401, "keep")
    made(root, 1500, 3, "big")
    made(root, 4, 11, "e11")
    made(root, 10000, 3, "k10")
    (root / SOD).parent.mkdir(parents=True)
    (root / SOD).write_bytes(lzma.decompress((H.REPO_ROOT / SOD_XZ).read_bytes()))
    a = U.start_app(tmp / "app", width=1280, height=800, root=root)
    a[0].set_script_timeout(180)
    try:
        yield a
    finally:
        U.stop_app(a)


def _start(drv, base, path, shown=250000, **settings):
    _fresh(drv, base)
    for k, v in settings.items():
        drv.execute_script("window.__mace.settings.set(arguments[0], arguments[1])", k.replace("__", "."), v)
    _open_dump(drv, path, shown=shown)
    H.wait(drv, "return !!document.getElementById('o-ref')", 30)


def _at(drv, k):
    drv.execute_script("const f = document.getElementById('o-frame'); f.value = String(arguments[0]); f.dispatchEvent(new Event('input'))", k)
    H.wait(drv, "const s = window.MACE.state; return s.frame === arguments[0] && !!s.traj.frames[arguments[0]]", 20, k)
    _settled(drv)
    return drv.execute_script(SEEN)


def _ref(drv, value):
    drv.execute_script("const r = document.getElementById('o-ref'); r.value = arguments[0]; r.dispatchEvent(new Event('change'))", value)
    _settled(drv)
    return drv.execute_script(SEEN)


def _route(drv, path, i, j):
    got = drv.execute_async_script(ROUTE, path, i, j)
    assert "error" not in got, got
    return got


def test_the_looks_compare_the_shown_frame_with_the_first_as_the_dump_unwraps_it(app):
    """C1: atom 1 went 15.0 A (unwrapped by its image flags); the nearest image would say 5.0."""
    drv, base = app[0], app[1]
    _start(drv, base, IMG)
    for sel in (".opt-head .seg", "#o-arrows", "#o-scale", "#o-stats", "#o-legend", "#o-ref-wrap"):
        assert drv.execute_script("const e = document.querySelector(arguments[0]); return !!e && !!e.offsetParent", sel), sel
    s = _at(drv, 20)
    assert s["ref"] == 0 and abs(s["max"] - 15.0) < 1e-9 and s["stats"][0] == "15 Å", s
    r = _route(drv, IMG, 0, 20)
    assert abs(s["max"] - r["max_displacement"]) < 1e-6 and abs(s["rms"] - r["rms_displacement"]) < 1e-6, (s, r)
    assert s["arrows"] == 1 and s["before"] == 2, s           # the moved atom's arrow; the ghost and the frame
    assert "first frame" in s["legend"] and "shown frame" in s["legend"] and "initial" not in s["legend"], s
    seen = []
    for _ in range(4):
        _press(drv, "traj.overlay")
        _settled(drv)
        seen.append(drv.execute_script(SEEN))
    assert [x["layout"] for x in seen] == ["twotone", "side", "dmap", "overlay"], seen
    assert [x["look"] for x in seen] == ["twotone", "side", "dmap", "overlay"], seen
    assert seen[0]["before"] == 2 and seen[1]["before"] == 1 and seen[1]["after"] == 1 and seen[2]["before"] == 1, seen
    # the displacement map: atom 1 at the top of the scale, the three others at its bottom
    for _ in range(3):
        _press(drv, "traj.overlay")
    _settled(drv)
    tint = drv.execute_script("""const v = window.MACE.state.viewers['viewer-before'], m = v.getModel(), M = window.MACE;
        const col = (k) => { const a = m.selectedAtoms({serial: k})[0]; return String(a.style.sphere.colorfunc(a)).toLowerCase(); };
        const hex = (x) => { const d = document.createElement('div'); d.style.color = x; document.body.appendChild(d);
          const c = getComputedStyle(d).color.match(/\\d+/g).slice(0, 3).map(Number); d.remove(); return '#' + c.map((n) => n.toString(16).padStart(2, '0')).join(''); };
        return [col(1), col(2), hex(M.cssVar('--seq-8')), hex(M.cssVar('--seq-0'))]""")
    assert tint[0] == tint[2] and tint[1] == tint[3], tint
    U.no_errors(drv)


def test_boundary_atoms_draw_in_both_views_of_the_side_by_side_look(app):
    """View > Show Boundary Atoms on a dump in Side by side: the first frame's view (left, the one in use) and the shown
    frame's view each draw the atoms on the cell's faces, and drop them again."""
    drv, base = app[0], app[1]
    _start(drv, base, SOD)
    drv.execute_script("document.querySelector('.seg-btn[data-layout=side]').click()")
    _settled(drv)
    atoms = """const s = window.MACE.state, n = (v) => { let k = 0; const seen = []; for (let i = 0; i < 20; i++) {
        const m = v && v.getModel(i); if (!m || seen.includes(m)) break; seen.push(m); k += m.selectedAtoms({}).length; } return k; };
      return {layout: s.layout, on: !!window.MACE.setting('showBoundary'), left: n(s.viewers['viewer-before']), right: n(s.viewers['viewer-after'])}"""
    a = drv.execute_script(atoms)
    _press(drv, "view.boundary")
    _settled(drv)
    b = drv.execute_script(atoms)
    _press(drv, "view.boundary")
    _settled(drv)
    on, off = (b, a) if b["on"] else (a, b)
    assert a["layout"] == b["layout"] == "side" and a["on"] != b["on"], (a, b)
    assert on["left"] > off["left"] and on["right"] > off["right"], (a, b)
    assert drv.execute_script(atoms) == a
    U.no_errors(drv)


@pytest.mark.parametrize("path,frame,true,note", [(WRAP, 20, 5.0, True), (BACKW, 8, 2.0, True), (NPT, 20, None, False)])
def test_the_page_s_numbers_are_the_route_s_and_a_wrapped_dump_says_its_limit(app, path, frame, true, note):
    """C1 with word 2: a dump without image flags is compared at the nearest image (2.0 A backward across the box,
    not 8.0) and the legend says so; a changing cell has the route's one displacement."""
    drv, base = app[0], app[1]
    _start(drv, base, path)
    s = _at(drv, frame)
    r = _route(drv, path, 0, frame)
    assert abs(s["max"] - r["max_displacement"]) < 1e-6 and abs(s["rms"] - r["rms_displacement"]) < 1e-6, (s, r)
    if true is not None:
        assert abs(s["max"] - true) < 1e-9, s
    assert (PR.NOT_UNWRAPPED_DUMP in s["legend"]) == note, s["legend"]
    if path == NPT:
        assert "Cell:" in s["legend"] and s["stats"][2].startswith("+"), s      # the box grew: the cell's change and ΔV
    U.no_errors(drv)


@pytest.mark.parametrize("path,frame,want", [
    (COUNT, 3, "Frame 4 has 3 atoms and the reference 4: the comparison needs the same atoms."),
    (SWAP, 3, "Frame 4 holds other atoms than the reference (frame 1): the comparison needs the same atoms."),
    (NOID, 20, PR.NO_IDS)])
def test_two_frames_of_other_atoms_are_drawn_alone_with_the_reason(app, path, frame, want):
    """Word 2 (a) and (e): no number, the shown frame alone, the sentence in the legend; the next frame compares."""
    drv, base = app[0], app[1]
    _start(drv, base, path)
    s = _at(drv, frame)
    assert s["max"] is None and s["legend"] == want and s["stats"][:2] == ["—", "—"], s
    assert s["arrows"] == 0 and s["before"] == 1, s
    if path != NOID:
        assert _at(drv, frame + 1)["max"] is not None
    U.no_errors(drv)


# the comparison tables as drawn (each row's cells) and the route's reply the page holds for them
TABLES = """const t = window.MACE.state.traj, R = t.cmpRoute;
  const rows = (id) => [...document.querySelectorAll('#' + id + ' tr')].map((r) => [...r.children].map((c) => c.textContent.trim()));
  return {route: R ? {key: R.key, max: R.max_displacement, rms: R.rms_displacement, comparable: R.comparable} : null,
    cell: rows('o-cell'), bonds: rows('o-bonds'), disp: rows('o-disp'), sym: rows('o-sym'),
    asked: performance.getEntriesByType('resource').filter((r) => /properties\\/frames\\/compare/.test(r.name))
      .map((r) => new URL(r.name).searchParams).map((q) => q.get('i') + ':' + q.get('j'))}"""
# the parts a trajectory changes that a CRYSTAL run has as they were
PARTS = """const o = (s) => { const e = document.querySelector(s); return e ? e.outerHTML : null; };
  return [o('#o-e-rel'), o('#o-e-plot'), o('.cmp-subs [data-sub="energy"]'), o('#o-disp-details summary'),
    getComputedStyle(document.getElementById('o-scf-card')).display]"""


def _tables(drv, key=None):
    if key is not None:
        H.wait(drv, "const R = window.MACE.state.traj.cmpRoute; return !!R && R.key === arguments[0]", 30, key)
    _settled(drv)
    return drv.execute_script(TABLES)


def _num(text):
    return float(text.replace("−", "-").replace(",", ""))


def _visible(drv, sel):
    return drv.execute_script("const e = document.querySelector(arguments[0]); return !!e && !!e.offsetParent", sel)


def test_the_tables_compare_the_stopped_frame_by_the_route(app):
    """C2: Δcell, Δbond, Displacements and Δsymmetry of the shown frame against the reference, the route's numbers equal
    to the page's (1e-6 A), the columns named by the reference and the shown frame; no number where the frames differ."""
    drv, base = app[0], app[1]
    _start(drv, base, IMG)
    for sel in (".cmp-subs", "#o-cell", "#o-bonds", "#o-sym"):
        assert _visible(drv, sel), sel
    # a dump without its run record has no energy: no energy card, no Energy chip; the SCF card stays off
    for sel in ("#o-energy-card", '.cmp-subs [data-sub="energy"]', "#o-scf-card"):
        assert not _visible(drv, sel), sel
    s = _at(drv, 10)
    T = _tables(drv, "0:10")
    assert T["route"]["comparable"] is True, T
    assert abs(s["max"] - T["route"]["max"]) < 1e-6 and abs(s["rms"] - T["route"]["rms"]) < 1e-6, (s, T["route"])
    assert T["cell"][0] == ["", "first frame", "shown frame", "Δ", "%"] and len(T["cell"]) == 8, T["cell"]
    assert T["disp"][0] == ["atom", "|Δr| Å", "Δx", "Δy", "Δz"] and T["disp"][1][0] == "Ar1", T["disp"]
    assert abs(_num(T["disp"][1][1]) - s["max"]) < 1e-4 and len(T["disp"]) == 5, T["disp"]
    assert T["bonds"][1] == ["no bonded pairs"], T["bonds"]          # the four atoms are 3 A apart at least
    assert len(T["sym"]) == 4 and T["sym"][1][0] == "first frame" and T["sym"][3][0] == "change", T["sym"]
    _at(drv, 20)
    T = _tables(drv, "0:20")
    assert T["cell"][0][1:3] == ["first frame", "last frame"], T["cell"]
    _at(drv, 13)
    _ref(drv, "pinned")
    _at(drv, 20)
    T = _tables(drv, "13:20")
    assert T["cell"][0][1:3] == ["reference", "last frame"] and T["sym"][1][0] == "reference", T
    _start(drv, base, COUNT)
    _at(drv, 3)
    T = _tables(drv)
    want = "Frame 4 has 3 atoms and the reference 4: the comparison needs the same atoms."
    assert [T[k][1] for k in ("cell", "bonds", "disp", "sym")] == [[want]] * 4, T
    assert "0:3" not in T["asked"] and (T["route"] is None or T["route"]["key"] != "0:3"), T     # no number asked
    U.no_errors(drv)


def test_the_tables_are_never_asked_while_the_trajectory_plays(app):
    """C2: the route is asked once the shown frame stops, never per frame drawn while the trajectory plays."""
    drv, base = app[0], app[1]
    _start(drv, base, IMG)
    _at(drv, 0)
    _tables(drv, "0:0")
    drv.execute_script("performance.clearResourceTimings()")
    drv.execute_script(CLOCK, 1000.0)
    _press(drv, "traj.play")
    t = 1000.0
    for _ in range(40):
        t += 1000 / 60
        drv.execute_script("window.__tickTo(arguments[0])", t)
    frame = drv.execute_script("return window.MACE.state.frame")
    assert drv.execute_script("return window.MACE.state.playing") and frame > 1, frame
    # still playing, longer than the wait after a step before a stopped frame's route is asked
    drv.execute_async_script("const done = arguments[0]; setTimeout(() => done(1), 600)")
    assert drv.execute_script("return window.MACE.state.playing")
    assert drv.execute_script(TABLES)["asked"] == []
    _press(drv, "traj.play")
    T = _tables(drv, f"0:{frame}")
    assert T["asked"] == [f"0:{frame}"] and T["route"]["comparable"], T
    U.no_errors(drv)


def test_the_displacements_table_draws_at_most_a_thousand_rows_and_copies_all(app):
    """C2's bound: 1,500 atoms: the 1,000 largest moves drawn, a line saying so, Copy TSV with every atom; another order
    (by atom) draws its own first 1,000."""
    drv, base = app[0], app[1]
    _start(drv, base, BIG)
    _at(drv, 2)
    T = _tables(drv, "0:2")
    assert len(T["disp"]) == 1 + 1000 + 1, len(T["disp"])
    assert T["disp"][-1] == ["Showing 1,000 of 1,500 rows in this order; Copy as TSV copies them all."], T["disp"][-1]
    lens = [_num(r[1]) for r in T["disp"][1:-1]]
    assert lens == sorted(lens, reverse=True), lens[:5]
    tsv = drv.execute_script("window.MACE.showSub('disp', false); return window.MACE.cmpTsv()").strip().split("\n")
    assert len(tsv) == 1501 and tsv[0].split("\t")[:2] == ["atom", "|Δr| Å"], tsv[:2]
    drv.execute_script("document.querySelector('#o-disp .th-sort[data-key=atom]').click()")
    _settled(drv)
    T = drv.execute_script(TABLES)
    assert [r[0] for r in T["disp"][1:4]] == ["Ar1", "Ar2", "Ar3"] and len(T["disp"]) == 1002, T["disp"][:4]
    drv.execute_script("window.MACE.showSub('all', false)")
    U.no_errors(drv)


LOOK_MS = """const done = arguments[arguments.length - 1], t0 = performance.now();
  document.querySelector(`.seg-btn[data-layout='${arguments[0]}']`).click();
  requestAnimationFrame(() => requestAnimationFrame(() => done(Math.round(performance.now() - t0))))"""


def test_each_look_of_a_10000_atom_frame_is_drawn_within_two_seconds(app):
    """C1's bound at real size: 10,000 atoms, every one moved: each look, its arrows drawn, within 2 s of the click."""
    drv, base = app[0], app[1]
    _start(drv, base, K10)
    _at(drv, 2)
    ms = {look: drv.execute_async_script(LOOK_MS, look) for look in ("twotone", "side", "dmap", "overlay")}
    arrows = drv.execute_script("return window.MACE.state.viewers['viewer-before'].arrowCount")
    assert arrows > 9000 and all(x <= 2000 for x in ms.values()), (ms, arrows)
    U.no_errors(drv)


def test_the_energy_card_plots_a_trajectory_s_frames_against_the_timestep(app):
    """C4: a made run of 11 frames with its run record: 11 points at timesteps 0 ... 10,000, relative to the first frame,
    the last or the pinned reference; a click on a point shows its frame; Copy TSV writes frame, timestep, E and ΔE;
    Segments and Open as Plot are not offered."""
    drv, base = app[0], app[1]
    _start(drv, base, E11)
    H.wait(drv, "return document.querySelectorAll('#o-energy circle.pt').length === 11", 20)
    got = drv.execute_script("""const t = window.MACE.state.traj, pts = [...document.querySelectorAll('#o-energy circle.pt')];
        const shown = (s) => { const e = document.querySelector(s); return !!e && !!e.offsetParent; };
        return {frames: pts.map((p) => Number(p.dataset.frame)), e: t.energy_ev, step: t.step,
          title: [...document.querySelectorAll('#o-energy .axis-title')].map((x) => x.textContent),
          ticks: [...document.querySelectorAll('#o-energy text.tick')].map((x) => x.textContent),
          label: document.getElementById('o-energy-label').textContent, plot: shown('#o-e-plot'), seg: shown('#o-e-seg'),
          chip: shown('.cmp-subs [data-sub="energy"]'), card: shown('#o-energy-card')}""")
    assert got["frames"] == list(range(11)) and got["step"] == [1000 * k for k in range(11)], got
    assert got["title"][0] == "Timestep" and "10,000" in got["ticks"], got
    assert "relative to the first frame" in got["label"] and got["card"] and got["chip"], got
    assert not got["plot"] and not got["seg"], got
    tsv = drv.execute_script("return window.MACE.energyTSV()").strip().split("\n")
    unit = drv.execute_script("return document.getElementById('o-e-unit').value")
    assert tsv[0] == f"frame\ttimestep\tE_eV\tdE_{unit}" and len(tsv) == 12, tsv[:2]
    row = tsv[6].split("\t")
    f = {"eV": 1, "meV": 1000, "Ha": 1 / 27.211386245988, "kJ/mol": 96.48533212331, "kcal/mol": 23.060547830619}[unit]
    assert row[:2] == ["6", "5000"], row
    assert abs(float(row[3]) - (got["e"][5] - got["e"][0]) * f) <= 1e-9 * max(1.0, abs(float(row[3]))), row
    drv.execute_script("document.querySelectorAll('#o-energy circle.pt')[5].dispatchEvent(new MouseEvent('click', {bubbles: true}))")
    H.wait(drv, "return window.MACE.state.frame === 5 && !!document.querySelector('#o-energy circle.sel')", 10)
    # the last frame, then a pinned reference: the card's reference follows
    drv.execute_script("const r = document.getElementById('o-e-rel'); r.value = 'final'; r.dispatchEvent(new Event('change'))")
    _settled(drv)
    assert "relative to the last frame" in drv.execute_script("return document.getElementById('o-energy-label').textContent")
    _press(drv, "traj.reference")
    _settled(drv)
    assert drv.execute_script("return [...document.querySelectorAll('#o-e-rel option')].map((o) => o.value)") == ["first", "final", "ref"]
    drv.execute_script("const r = document.getElementById('o-e-rel'); r.value = 'ref'; r.dispatchEvent(new Event('change'))")
    _settled(drv)
    assert "relative to the reference (frame 6)" in drv.execute_script("return document.getElementById('o-energy-label').textContent")
    drv.execute_script("const r = document.getElementById('o-e-rel'); r.value = 'first'; r.dispatchEvent(new Event('change'))")
    U.no_errors(drv)


def test_a_crystal_run_after_a_trajectory_has_its_tables_and_cards_as_before(app):
    """The parts a trajectory changed are put back for a CRYSTAL run: the Relative to choice, Open as Plot, the Energy
    chip, the Displacements' heading, the SCF card."""
    drv, base = app[0], app[1]
    _fresh(drv, base)
    _open_run(drv, CRYSTAL_OPT)
    before = drv.execute_script(PARTS)
    _start(drv, base, E11)
    _press(drv, "traj.reference")
    _at(drv, 4)
    drv.execute_script("window.__mace.closeAll()")
    _open_run(drv, CRYSTAL_OPT)
    assert drv.execute_script(PARTS) == before
    U.no_errors(drv)


def test_the_reference_is_the_first_the_last_or_a_pinned_frame(app):
    """C3: pin frame 14 (index 13), show frame 21: 15.0 - 9.75 = 5.25 A; the last frame as reference at the first: 15.0;
    Compare with This Step pins the frame shown; Settings' Trajectory reference sets the first choice."""
    drv, base = app[0], app[1]
    _start(drv, base, IMG)
    _at(drv, 13)
    s = _ref(drv, "pinned")
    assert s["ref"] == 13 and s["ref_choice"] == "pinned", s
    assert drv.execute_script("return document.querySelector('#o-ref option[value=pinned]').textContent") == "Frame 14"
    s = _at(drv, 20)
    r = _route(drv, IMG, 13, 20)
    assert s["ref"] == 13 and abs(s["max"] - 5.25) < 1e-9 and abs(s["rms"] - r["rms_displacement"]) < 1e-6, (s, r)
    assert "reference" in s["legend"], s
    _ref(drv, "last")
    s = _at(drv, 0)
    assert s["ref"] == 20 and abs(s["max"] - 15.0) < 1e-9 and "last frame" in s["legend"], s
    _at(drv, 5)
    _press(drv, "traj.reference")
    _settled(drv)
    s = drv.execute_script(SEEN)
    assert s["ref"] == 5 and s["ref_choice"] == "pinned" and s["max"] == 0, s
    _start(drv, base, IMG, trajectory__reference="last")
    s = _at(drv, 0)
    assert s["ref_choice"] == "last" and s["ref"] == 20, s
    drv.execute_script("window.__mace.settings.set('trajectory.reference', 'first')")
    U.no_errors(drv)


def test_the_pinned_reference_read_on_demand_is_never_dropped(app):
    """C3 with B1-b: 401 frames of 100 atoms at 10,000 atom positions shown by Auto (81 kept); the reference pinned
    at frame 3, read on demand, stays while every other frame of the file is read."""
    drv, base = app[0], app[1]
    _start(drv, base, KEEP, shown=10000)
    assert drv.execute_script("return window.MACE.state.traj.ondemand === true && window.MACE.state.traj.index.length") == 81
    _at(drv, 2)
    _press(drv, "traj.reference")
    _settled(drv)
    drv.execute_async_script("""const done = arguments[arguments.length - 1], t = window.MACE.state.traj;
        window.MACE.fetchFrames(t, 3, 400, 1).then(() => done(1), (e) => done(String(e)))""")
    s = _at(drv, 399)
    got = drv.execute_script("const t = window.MACE.state.traj; return [!!t.frames[2], t.fetched.has(2), t.fetched.size]")
    assert got[0] and got[1] and s["ref"] == 2, (got, s)
    r = _route(drv, KEEP, 2, 399)
    assert abs(s["max"] - r["max_displacement"]) < 1e-6, (s, r)
    U.no_errors(drv)


def test_arrows_wait_while_a_trajectory_of_more_atoms_than_the_setting_plays(app):
    """C1: above "Arrows while a trajectory plays" (2 here: the dump has 4 atoms) no arrow is drawn while it plays and
    the legend says FREQ's sentence; Pause draws them again."""
    drv, base = app[0], app[1]
    _start(drv, base, IMG, trajectory__playArrowsAtoms=2)
    _at(drv, 0)
    drv.execute_script(CLOCK, 1000.0)
    _press(drv, "traj.play")
    t = 1000.0
    for _ in range(40):
        t += 1000 / 60
        drv.execute_script("window.__tickTo(arguments[0])", t)
    s = drv.execute_script(SEEN)
    assert drv.execute_script("return window.MACE.state.playing") and s["frame"] > 1, s
    assert s["arrows"] == 0 and "too many moving atoms for arrows during the animation" in s["legend"], s
    _press(drv, "traj.play")
    H.wait(drv, "return !window.MACE.state.playing && window.MACE.state.viewers['viewer-before'].arrowCount === 1", 10)
    assert "too many moving atoms" not in drv.execute_script(SEEN)["legend"]
    drv.execute_script("window.__mace.settings.set('trajectory.playArrowsAtoms', 1000)")
    U.no_errors(drv)


# --- picks ------------------------------------------------------------------------------------------------------------
PICK = """const v = window.MACE.state.viewers['viewer-before'], m = v.getModel(), a = m.selectedAtoms({serial: arguments[0]})[0];
  a.callback(a, v, {shiftKey: !!arguments[1]}); return window.MACE.state.traj.picks.sel.slice()"""


def _min_image(a, b, box):
    return math.sqrt(sum(((y - x) - box * round((y - x) / box)) ** 2 for x, y in zip(a, b)))


def test_picks_are_kept_across_frames_and_the_selection_commands_act_on_them(app):
    drv, base = app[0], app[1]
    _start(drv, base, IMG)
    s0 = _at(drv, 4)
    assert drv.execute_script(PICK, 2) == [1]
    assert drv.execute_script(PICK, 3, True) == [1, 2]
    s1 = drv.execute_script(SEEN)
    assert s1["shapes"] == s0["shapes"] + 2, (s0, s1)           # a ring on each picked atom
    s2 = _at(drv, 9)
    assert drv.execute_script("return window.MACE.state.traj.picks.sel") == [1, 2] and s2["shapes"] == s1["shapes"], s2
    assert drv.execute_script("return window.__mace.menuReason('select.none') || ''") == ""
    _press(drv, "select.none")
    _settled(drv)
    assert drv.execute_script("return window.MACE.state.traj.picks.sel") == []
    assert drv.execute_script("return window.__mace.menuReason('select.none')") == "Nothing is selected"
    _press(drv, "select.all")
    _settled(drv)
    assert drv.execute_script("return window.MACE.state.traj.picks.sel") == [0, 1, 2, 3]
    # Center Rotation on Selection: the view turns about the picks' middle; Frame Selection fits them
    drv.execute_script(PICK, 1)
    _press(drv, "view.pivotSelection")
    view = drv.execute_script("return window.MACE.state.viewers['viewer-before'].getView()")
    x = drv.execute_script("const a = window.MACE.state.viewers['viewer-before'].getModel().selectedAtoms({serial: 1}).find((a) => !a.properties.image); return [a.x, a.y, a.z]")
    assert all(abs(view[k] + x[k]) < 1e-6 for k in range(3)), (view, x)
    before = drv.execute_script("return window.MACE.state.viewers['viewer-before'].getView()")
    _press(drv, "view.frameSelection")
    after = drv.execute_script("return window.MACE.state.viewers['viewer-before'].getView()")
    assert before != after
    U.no_errors(drv)


def test_measure_in_a_trajectory_follows_the_shown_frame(app):
    """The Measure tool on atoms 1 and 2, then frames 5 and 13: each distance at the minimum image in the shown frame
    (atom 1 wraps across the box between them); Measure Current Selection on three picks: an angle."""
    drv, base = app[0], app[1]
    _start(drv, base, IMG)
    _at(drv, 4)
    _press(drv, "tool.measure")
    drv.execute_script(PICK, 1)
    drv.execute_script(PICK, 2)
    assert drv.execute_script("return window.MACE.state.traj.picks.measures") == [[0, 1]]
    for f in (4, 12):
        s = _at(drv, f)
        x1 = [FWD(f) % 10.0, SITES[0][1], SITES[0][2]]
        d = _min_image(x1, SITES[1], 10.0)
        assert "Distance Ar1–Ar2" in s["legend"] and f"{d:.3f} Å" in s["legend"], (f, d, s["legend"])
        assert "each atom at the image nearest the one before it" in s["legend"]
    _press(drv, "tool.select")
    _press(drv, "tool.clearMeasurements")
    _settled(drv)
    assert drv.execute_script("return window.MACE.state.traj.picks.measures") == []
    _at(drv, 4)
    drv.execute_script(PICK, 1); drv.execute_script(PICK, 2, True); drv.execute_script(PICK, 3, True)
    _press(drv, "tool.measureSelection")
    _settled(drv)
    assert "Angle Ar1–Ar2–Ar3" in drv.execute_script(SEEN)["legend"]
    # Show Measurements off: nothing drawn, its checkmark off; on again
    _press(drv, "view.measurements")
    _settled(drv)
    assert "Angle" not in drv.execute_script(SEEN)["legend"] and not drv.execute_script("return window.__mace.commandChecked('view.measurements')")
    _press(drv, "view.measurements")
    U.no_errors(drv)


def test_a_click_on_an_atom_in_the_trajectory_s_view_picks_it(app):
    """The page's own click (3Dmol's pick of the atom under the pointer), not the atom's handler called by the test."""
    from selenium.webdriver.common.action_chains import ActionChains
    drv, base = app[0], app[1]
    _start(drv, base, IMG)
    _at(drv, 0)
    # 3Dmol's modelToScreen gives the page's coordinates: the click is placed from the canvas's center
    xy = drv.execute_script("""const v = window.MACE.state.viewers['viewer-before'], m = v.getModel();
        const a = m.selectedAtoms({serial: 3}).find((x) => !x.properties.image), p = v.modelToScreen({x: a.x, y: a.y, z: a.z});
        const r = document.querySelector('#viewer-before canvas').getBoundingClientRect();
        return [p.x - scrollX - (r.left + r.width / 2), p.y - scrollY - (r.top + r.height / 2)]""")
    canvas = drv.find_element("css selector", "#viewer-before canvas")
    ActionChains(drv).move_to_element_with_offset(canvas, round(xy[0]), round(xy[1])).click().perform()
    H.wait(drv, "const t = window.MACE.state.traj; return !!t.picks && t.picks.sel.length === 1", 10)
    assert drv.execute_script("return window.MACE.state.traj.picks.sel") == [2]
    U.no_errors(drv)
