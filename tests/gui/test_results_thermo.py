"""The Thermo view of an MD run in the Properties tab and its frame player (PL-I; contracts/LAMMPS.md, the PL-I
row): the routes properties/thermo (mace/plotting/thermo.view_model, the model ``mace plotting --thermo`` draws)
and properties/frames, and the view in headless Firefox.

V2 sources: the runs are PL-HP1's committed fixtures assembled by PL-C's rule and stored by PL-G's store path into
a temporary materials.db (tests/test_plotting_thermo.py ``_store``); frame counts and times come from the dumps
and inputs themselves: the ``ITEM: TIMESTEP`` blocks of each ``job.lammpstrj`` (EC: 11, steps 0, 100, ... 1000;
diamond: 2, steps 0 and 1000, although its log has 11 thermo rows) times ``timestep 0.001`` (ps, ``job.lmp``,
LAMMPS metal units); the missing-file text is PL-I's (§1.3); LC4's note is contracts/LAMMPS.md's ("not meaningful
for a {d}D structure"); the ASE message is mace/gui/animexport.py's.
"""
import json
import re
import urllib.parse
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = [pytest.mark.gui]

PANE = ".bottom-pane.properties"
RUNS = ("h5-diamond-md", "h5-EC-md", "h5-hBN-md", "h2-diamond-sp")   # an SP run writes job.final.extxyz
NO_TRAJ = "the trajectory file job_traj.extxyz is not here; the thermo values and series come from materials.db"


def _store_all(root: Path, rids=RUNS):
    """Each of ``rids`` in ``root/<rid>/`` and stored into one ``root/materials.db``."""
    from test_codes_lammps_read import assemble
    from mace.codes.lammps import extract, read
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(root / "materials.db"), str(root / "structures.db"))
    out = {}
    for rid in rids:
        log = assemble(rid, root / rid)
        mid = json.loads(log.with_suffix(".mace.json").read_text(encoding="utf-8"))["material_id"]
        if db.get_material(mid) is None:
            db.create_material(mid, "X")
        cid = db.create_calculation(mid, read.Run(log).kind, input_file=str(log.with_suffix(".lmp")),
                                    work_dir=str(log.parent))
        extract.store(db, log, calc_id=cid)
        out[rid] = (log, cid)
    return out


def _times(folder: Path):
    """Each dump frame's time (ps): the ITEM: TIMESTEP values of job.lammpstrj times job.lmp's timestep."""
    dump = (folder / "job.lammpstrj").read_text().splitlines()
    steps = [int(dump[i + 1]) for i, line in enumerate(dump) if line.startswith("ITEM: TIMESTEP")]
    dt = float(re.search(r"^timestep\s+(\S+)", (folder / "job.lmp").read_text(), re.M).group(1))
    return [s * dt for s in steps]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("thermo_gui")
    root = tmp / "root"
    root.mkdir()
    return tmp, root, _store_all(root)


@pytest.fixture(scope="module")
def server(runs):
    tmp, root, stored = runs
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1")
    try:
        yield base, root, stored
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def _get(base, route, **q):
    return U.req(base, f"api/{route}?" + urllib.parse.urlencode(q))


# --- (1) the routes (no browser) ---------------------------------------------------------------------------------
def test_thermo_route_is_the_view_model(server):
    from mace.plotting import thermo
    base, root, stored = server
    log, cid = stored["h5-diamond-md"]
    st, _, r = _get(base, "properties/thermo", path="h5-diamond-md/job.log")
    assert st == 200, r
    assert r["state"] == "db" and r["run"] == "h5-diamond-md/job.log" and r["db"] == "materials.db"
    want = json.loads(json.dumps(thermo.view_model(root / "materials.db", cid, root=root)))
    assert {k: r[k] for k in want} == want
    assert len(r["time_ps"]) == 11 and [c["key"] for c in r["curves"]][-1] == "pressure_gpa"
    # any file of the run reaches it: its input and its trajectory (rule iii)
    for p in ("h5-diamond-md/job.lmp", "h5-diamond-md/job_traj.extxyz"):
        st, _, r2 = _get(base, "properties/thermo", path=p)
        assert st == 200 and r2["calc_id"] == cid, (p, r2)
    st, _, r3 = _get(base, "properties/thermo", path="h5-EC-md/job.log")
    assert r3["note"] == "not meaningful for a {d}D structure".format(d=0)


def test_frames_route_gives_each_dump_frame_and_its_time(server):
    pytest.importorskip("ase")
    base, root, _ = server
    for rid, n in (("h5-EC-md", 11), ("h5-diamond-md", 2)):
        st, _, r = _get(base, "properties/frames", path=f"{rid}/job.log")
        assert st == 200, r
        times = _times(root / rid)
        assert len(r["frames"]) == len(times) == n and r["time_ps"] == pytest.approx(times, abs=1e-12)
        assert r["path"] == f"{rid}/job_traj.extxyz" and r["every"] == 1
        f = r["frames"][0]
        assert len(f["numbers"]) == len(f["cart"]) and set(f) == {"numbers", "symbols", "cart", "cell", "pbc", "label"}
    st, _, r = _get(base, "properties/frames", path="h5-EC-md/job.log", every=2)
    assert st == 200 and len(r["frames"]) == 6
    assert r["time_ps"] == pytest.approx(_times(root / "h5-EC-md")[::2], abs=1e-12)
    for bad in ("0", "x"):
        st, _, r = _get(base, "properties/frames", path="h5-EC-md/job.log", every=bad)
        assert st == 400 and "whole number of at least 1" in r["error"], r


def test_a_missing_trajectory_says_so_and_the_series_still_answer(tmp_path):
    pytest.importorskip("ase")
    import sqlite3
    root = tmp_path / "root"
    root.mkdir()
    _store_all(root, ("h5-hBN-md",))
    (root / "h5-hBN-md" / "job_traj.extxyz").unlink()
    # a database that holds no frames (made before materials.db stored them, or with the trajectory class off)
    with sqlite3.connect(str(root / "materials.db")) as conn:
        conn.execute("DELETE FROM property_arrays WHERE property_name LIKE 'traj%'")
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1")
    try:
        st, _, r = _get(base, "properties/frames", path="h5-hBN-md/job.log")
        assert st == 400 and r["error"] == NO_TRAJ, r
        st, _, r = _get(base, "properties/thermo", path="h5-hBN-md/job.log")
        assert st == 200 and r["state"] == "db" and len(r["curves"]) == 3
        assert r["note"] == "the in-plane stress per area is in the Properties view"
    finally:
        proc.terminate()
        proc.wait(timeout=15)


# --- (2)-(4) the view in the browser --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app(runs):
    pytest.importorskip("selenium.webdriver")
    tmp, root, stored = runs
    a = U.start_app(tmp / "app", width=1400, height=900, root=root)
    a[0].execute_script("window.__mace.settings.set('reduceMotion', 'on')")
    a[0].execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '460px')")
    try:
        yield a, stored
    finally:
        U.stop_app(a)


def _tab(drv):
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, f"return document.querySelector('{PANE}').classList.contains('active')", 5)


def _open(drv, path):
    U.open_doc(drv, path, wait_atoms=False)
    _tab(drv)
    H.wait(drv, f"return document.querySelectorAll('{PANE} [data-pview]').length > 0", 30)


def _chips(drv):
    return drv.execute_script(f"return [...document.querySelectorAll('{PANE} [data-pview]')].map((b) => b.textContent)")


def _load_frames(drv):
    """The frames are read on first use of the player (F1-45): a press on the frame slider reads them without
    playing."""
    drv.execute_script(f"document.querySelector('{PANE} .thm-frame').dispatchEvent(new PointerEvent('pointerdown', "
                       "{bubbles: true}))")


def _thermo(drv, n):
    drv.execute_script(f"document.querySelector('{PANE} [data-pview=thermo]').click()")
    H.wait(drv, f"return [...document.querySelectorAll('{PANE} .thm-chart')].filter((c) => c.data && "
                f"c.querySelector('.main-svg')).length === {n}", 60)
    return drv.execute_script(f"""return [...document.querySelectorAll('{PANE} .thm-chart')].map((c) => ({{
        key: c.dataset.key, x: [...c.data[0].x], y: [...c.data[0].y], yt: c.layout.yaxis.title.text,
        shapes: (c.layout.shapes || []).map((s) => ({{name: s.name, x: s.x0}}))}}))""")


@pytest.mark.guismoke
def test_the_thermo_view_draws_the_stored_curves_and_averages(app):
    (drv, base, root, *_), stored = app
    _open(drv, "h5-diamond-md/job.log")
    assert _chips(drv) == ["Properties", "Thermo"]
    plots = _thermo(drv, 4)
    st, _, model = _get(base, "properties/thermo", path="h5-diamond-md/job.log")
    assert [p["key"] for p in plots] == [c["key"] for c in model["curves"]]
    for p, c in zip(plots, model["curves"]):
        assert p["yt"] == f"{c['label']} ({c['unit']})"
    # every plotted number is the route's, compared in the page (the browser's own reading of the same answer;
    # the route equals view_model, test_thermo_route_is_the_view_model)
    same = drv.execute_async_script(f"""const done = arguments[arguments.length - 1];
        fetch('api/properties/thermo?path=h5-diamond-md%2Fjob.log', {{headers: {{'X-Requested-With': 'mace-gui'}}}})
          .then((r) => r.json()).then((m) => done([...document.querySelectorAll('{PANE} .thm-chart')].map((c, i) =>
            c.data[0].x.length === m.time_ps.length && c.data[0].x.every((v, k) => v === m.time_ps[k])
            && c.data[0].y.every((v, k) => v === m.curves[i].y[k]))), (e) => done(String(e)))""")
    assert same == [True] * 4, same
    rows = drv.execute_script(f"""return [...document.querySelectorAll('{PANE} .thm-table tr[data-name]')].map((r) =>
        [r.dataset.name, ...[...r.querySelectorAll('td')].map((t) => t.textContent.trim())])""")
    numbers = [s for s in model["scalars"] if s["unit"] != "category"]
    assert [r[0] for r in rows] == [s["key"] for s in numbers]
    for r, s in zip(rows, numbers):
        assert r[2] == s["display"] and r[3] == s["unit_text"], r
    # a text value (the E_tot drift's note) is a sentence under the table
    notes = drv.execute_script(f"return [...document.querySelectorAll('{PANE} .thm-tnote')].map((p) => [p.dataset.name, p.textContent.trim()])")
    texts = [s for s in model["scalars"] if s["unit"] == "category"]
    assert [n[0] for n in notes] == [s["key"] for s in texts], notes
    assert all(n[1].endswith(f": {s['display']}.") for n, s in zip(notes, texts)), notes
    cli = drv.execute_script(f"return document.querySelector('{PANE} .thm-cli').textContent")
    assert cli == "mace plotting --thermo h5-diamond-md/job.log --db materials.db"
    assert not drv.find_elements("css selector", f"{PANE} .thm-note[data-slot=pressure]")
    U.no_errors(drv)

    _open(drv, "h5-EC-md/job.log")
    _thermo(drv, 3)
    note = drv.execute_script(f"return document.querySelector('{PANE} .thm-note[data-slot=pressure]').textContent")
    assert note == "Not meaningful for a 0D structure."     # LC4, sentence case under the slot heading "Pressure"
    U.no_errors(drv)


@pytest.mark.guismoke
def test_the_frame_player_moves_the_cursor_to_each_frames_time(app):
    pytest.importorskip("ase")
    (drv, base, root, *_), stored = app
    _open(drv, "h5-EC-md/job.log")
    _thermo(drv, 3)
    times = _times(root / "h5-EC-md")
    H.wait(drv, f"return !!document.querySelector('{PANE} .thm-frame')", 60)
    _load_frames(drv)
    H.wait(drv, f"return document.querySelector('{PANE} .thm-frame')?.max === '{len(times) - 1}'", 60)

    def go(k):
        drv.execute_script(f"const s = document.querySelector('{PANE} .thm-frame'); s.value = {k};"
                           "s.dispatchEvent(new Event('input'))")
        return H.wait(drv, f"""const c = document.querySelector('{PANE} .thm-chart');
            const s = (c.layout.shapes || []).find((x) => x.name === 'cursor');
            return s && Math.abs(s.x0 - {times[k]}) < 1e-12 ? {{x: s.x0}} : null""", 10)["x"]
    for k in (0, 5, len(times) - 1):
        assert go(k) == pytest.approx(times[k], abs=1e-12)
    # every second frame: 6 frames at the times of frames 0, 2, ... 10
    drv.execute_script(f"const e = document.querySelector('{PANE} .thm-every'); e.value = 2; e.dispatchEvent(new Event('change'))")
    H.wait(drv, f"return document.querySelector('{PANE} .thm-frame')?.max === '5'", 60)
    times = times[::2]
    assert go(3) == pytest.approx(times[3], abs=1e-12)
    # the frame drawn in the pane, and no button into the viewport (its trajectory view reads CRYSTAL outputs only)
    H.wait(drv, f"return !!document.querySelector('{PANE} .thm-view canvas')", 30)
    assert not drv.find_elements("css selector", f"{PANE} [data-a=thermo-viewport]")
    U.shot(drv, "results_thermo_player")
    U.no_errors(drv)

    _open(drv, "h5-diamond-md/job.log")
    _thermo(drv, 4)
    H.wait(drv, f"return !!document.querySelector('{PANE} .thm-frame')", 60)
    _load_frames(drv)
    H.wait(drv, f"return document.querySelector('{PANE} .thm-frame')?.max === '1'", 60)
    out = drv.execute_script(f"return document.querySelector('{PANE} .thm-frame-out').textContent")
    assert out.startswith("Frame 1 of 2") and out.endswith("t = 0 ps"), out   # the dump's first frame, step 0
    U.no_errors(drv)


@pytest.mark.guismoke
def test_a_trajectory_and_a_final_structure_reach_the_runs_tab(app):
    (drv, *_), stored = app
    for p, rid in (("h5-EC-md/job_traj.extxyz", "h5-EC-md"), ("h2-diamond-sp/job.final.extxyz", "h2-diamond-sp")):
        _open(drv, p)
        assert _chips(drv) == (["Properties", "Thermo"] if rid.endswith("-md") else ["Properties", "Series", "Thermo"]), p
        where = drv.execute_script(f"return document.querySelector('{PANE} .prp-where').textContent")
        assert "job.log" in where and stored[rid][1] in where, where
    # views are per code: an SP run has the chip and nothing to draw (the Series view's convention)
    drv.execute_script(f"document.querySelector('{PANE} [data-pview=thermo]').click()")
    H.wait(drv, f"return document.querySelector('{PANE} .thm-empty')?.textContent === "
                "'No thermo series is stored for this run.'", 30)
    U.no_errors(drv)


def test_the_series_view_lists_only_series(app):
    (drv, *_), _ = app
    _open(drv, "h5-diamond-md/job.log")
    # the stored JSON rows of the run are md_thermo_series, ff_forces_ev_per_a, ff_stress_gpa, ff_atom_types and
    # the provenance: only the thermo series is a series, and the Thermo view draws it: no Series view
    assert _chips(drv) == ["Properties", "Thermo"]
    U.no_errors(drv)


# --- (5) FIX-P1: the refusal texts, one read with a default stride, the layout at 1280 x 800, the controls ---------
def test_the_routes_refusal_texts_are_the_clis(server, tmp_path):
    """REVIEW-P1-A finding 19: a run in no database and a file of no run answer the CLI's texts
    (``mace.plotting.thermo.NOT_IN_DB``, ``NOT_A_RUN``; tests/test_plotting_thermo.py checks the CLI's side)."""
    from mace.plotting import thermo
    from test_codes_lammps_read import assemble
    base, root, _ = server
    assemble("h5-EC-md", root / "loose")
    (root / "notes.txt").write_text("not a run\n")
    st, _, r = _get(base, "properties/thermo", path="loose/job.log")
    assert st == 200 and r["state"] == "not-in-db" and r["message"] == thermo.NOT_IN_DB.format(name="job.log"), r
    st, _, r = _get(base, "properties/thermo", path="notes.txt")
    assert st == 200 and r["state"] == "no-run" and r["message"] == thermo.NOT_A_RUN.format(name="notes.txt"), r


class _St:
    """The server state the frames route reads (its root, ``resolve`` and ``rel``)."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel):
        return (self.root / rel).resolve()

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


def test_the_frames_are_read_once_with_a_default_stride(tmp_path, monkeypatch):
    """REVIEW-P1-A finding 21: ``every=auto`` reads every ``ceil(n / 200)``-th frame (about 200 frames shown), in
    one read of the file. The run is h5-EC-md with its trajectory made 451 frames long here (its 11 frames, 41
    times): ceil(451 / 200) = 3, so 151 frames (0, 3, ... 450)."""
    pytest.importorskip("ase")
    import ase.io
    from mace.gui import properties_routes as PR
    root = tmp_path / "root"
    root.mkdir()
    log, _ = _store_all(root, ("h5-EC-md",))["h5-EC-md"]          # the store path writes job_traj.extxyz
    traj = log.with_name("job_traj.extxyz")
    frames = ase.io.read(str(traj), index=":")
    assert len(frames) == 11                                       # the dump's ITEM: TIMESTEP blocks (docstring)
    ase.io.write(str(traj), frames * 41, format="extxyz")
    reads = []
    real = ase.io.read

    def counted(*a, **k):
        reads.append(k.get("index", a[1] if len(a) > 1 else None))
        return real(*a, **k)
    monkeypatch.setattr(ase.io, "read", counted)
    r = PR.frames_view(_St(root), log, None, "auto")
    assert r["every"] == 3 and len(r["frames"]) == 151, (r["every"], len(r["frames"]))
    assert r["frames"][0]["label"].startswith("Frame 1 of 451") and r["frames"][-1]["label"].startswith("Frame 451 of 451")
    assert reads == ["::3"], reads
    reads.clear()
    r = PR.frames_view(_St(root), log, None, 1)                     # a stride given is kept
    assert r["every"] == 1 and len(r["frames"]) == 451 and len(reads) == 1


def _rect(drv, css):
    return drv.execute_script(f"const e = document.querySelector('{PANE} {css}'); if (!e) return null; "
                              "const r = e.getBoundingClientRect(); return {l: r.left, t: r.top, r: r.right, b: r.bottom}")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_at_1280x800_the_stored_values_and_the_player_sit_beside_the_plots(app, theme):
    """REVIEW-P1-A finding 17: at the minimum window the side column (the player and the stored values) stays beside
    the plot column, and its Play button is in view without scrolling; the plot toolbar keeps one line (nit 30)."""
    (drv, base, root, *_), stored = app
    U.reset(drv, 1280, 800)
    drv.execute_script("window.__mace.settings.set('theme', arguments[0]); window.__mace.settings.set('reduceMotion', 'on')",
                       theme)
    drv.execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '460px')")
    try:
        _open(drv, "h5-diamond-md/job.log")
        _thermo(drv, 4)
        # the player beside the plot column (the stored values first in it: nit 15), top to top
        main, side = _rect(drv, ".thm-main"), _rect(drv, ".thm-player")
        first = _rect(drv, ".thm-side > .thm-h")
        assert side["l"] >= main["r"] - 1 and abs(side["t"] - first["t"]) < 4, (main, first, side)
        pane = _rect(drv, ".prp-body")
        play = _rect(drv, ".thm-play")
        assert play and pane["t"] <= play["t"] and play["b"] <= pane["b"], (pane, play)
        heads = drv.execute_script(f"""return [...document.querySelectorAll('{PANE} .thm-plot-h')].map((h) => {{
            const a = h.querySelector('.thm-acts'), t = h.querySelector('.thm-h');
            return a ? Math.abs(a.getBoundingClientRect().top - t.getBoundingClientRect().top) < 12 : true; }})""")
        assert all(heads), heads
        U.shot(drv, f"results_thermo_1280x800_{theme}")
        U.no_errors(drv)
    finally:
        drv.execute_script("window.__mace.settings.set('theme', 'light')")
        U.reset(drv, 1400, 900)
        drv.execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '460px')")


def test_the_frames_load_on_first_play_and_the_controls_fit_the_view(app):
    """REVIEW-P1-A findings 21-23: drawing the view reads no frame (the route is not asked) until Play; then one
    read with the default stride, written into the Every field; the tab's Units and Filter controls are hidden on the
    Thermo view (they do not apply to it); the plots and the frame are images with names; the frame line is not a
    live region while playing; the Play button changes its label and has no aria-pressed (one of the two). The hBN
    run: no other browser case here reads its frames (the page keeps a run's frames once read)."""
    pytest.importorskip("ase")
    (drv, base, root, *_), stored = app
    n = len(_times(root / "h5-hBN-md"))
    _open(drv, "h5-hBN-md/job.log")
    drv.execute_script("performance.clearResourceTimings()")
    _thermo(drv, 3)
    H.wait(drv, f"return !!document.querySelector('{PANE} .thm-play')", 30)
    asked = "return performance.getEntriesByType('resource').filter((e) => e.name.includes('properties/frames')).length"
    assert drv.execute_script(asked) == 0
    hidden = drv.execute_script(f"""return ['.prp-filter', '.prp-units'].map((c) => {{ const e = document.querySelector('{PANE} ' + c);
        return !e || e.offsetParent === null; }})""")
    assert hidden == [True, True], hidden
    roles = drv.execute_script(f"""return [...document.querySelectorAll('{PANE} .thm-chart, {PANE} .thm-view')].map((e) =>
        [e.getAttribute('role'), e.getAttribute('aria-label')])""")
    assert roles and all(r == "img" and a for r, a in roles), roles
    play = drv.find_element("css selector", f"{PANE} .thm-play")
    assert play.get_attribute("aria-pressed") is None and play.text == "Play"
    play.click()
    H.wait(drv, f"return document.querySelector('{PANE} .thm-play')?.textContent === 'Pause'", 60)
    H.wait(drv, f"return document.querySelector('{PANE} .thm-frame')?.max === '{n - 1}'", 60)
    assert drv.execute_script(asked) == 1
    assert n <= 200 and drv.execute_script(f"return document.querySelector('{PANE} .thm-every').value") == "1"   # ceil(n / 200)
    assert drv.execute_script(f"return document.querySelector('{PANE} .thm-frame-out').getAttribute('aria-live')") == "off"
    drv.find_element("css selector", f"{PANE} .thm-play").click()
    H.wait(drv, f"return document.querySelector('{PANE} .thm-play')?.textContent === 'Play'", 30)
    assert drv.execute_script(f"return document.querySelector('{PANE} .thm-frame-out').getAttribute('aria-live')") == "polite"
    assert drv.find_element("css selector", f"{PANE} .thm-play").get_attribute("aria-pressed") is None
    # another view of the run shows the controls again
    drv.execute_script(f"document.querySelector('{PANE} [data-pview=properties]').click()")
    H.wait(drv, f"const e = document.querySelector('{PANE} .prp-filter'); return e && e.offsetParent !== null", 30)
    U.no_errors(drv)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_at_1280x800_the_stored_values_and_the_player_are_in_view_without_scrolling(app, theme):
    """Brief §1.10 (REVIEW-FIX-P1-BC nit 15): at the minimum window with the Explorer and the Inspector open, the
    stored values (heading and table) and the player (view, Play, slider, Every) are inside the Thermo body's visible
    box at the default panel height; the side column stays one region named "Stored MD values and frames"."""
    (drv, base, root, *_), stored = app
    U.reset(drv, 1280, 800)
    drv.execute_script("window.__mace.settings.set('theme', arguments[0]); window.__mace.settings.set('reduceMotion', 'on')",
                       theme)
    try:
        _open(drv, "h5-diamond-md/job.log")
        _thermo(drv, 4)
        drv.execute_script(f"document.querySelector('{PANE} .prp-body').scrollTop = 0")
        pane = _rect(drv, ".prp-body")
        for css in (".thm-side > .thm-h", ".thm-table", ".thm-view", ".thm-play", ".thm-frame", ".thm-every"):
            box = _rect(drv, css)
            assert box and pane["t"] <= box["t"] and box["b"] <= pane["b"] + 0.5 and pane["l"] <= box["l"] \
                and box["r"] <= pane["r"] + 0.5, (css, pane, box)
        side = drv.find_element("css selector", f"{PANE} .thm-side")
        assert (side.aria_role, side.accessible_name) == ("complementary", "Stored MD values and frames")
        U.shot(drv, f"results_thermo_1280x800_in_view_{theme}")
        U.no_errors(drv)
    finally:
        drv.execute_script("window.__mace.settings.set('theme', 'light')")
        U.reset(drv, 1400, 900)
        drv.execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '460px')")
