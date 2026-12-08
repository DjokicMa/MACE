"""Cubes and trajectories in materials.db (mace/database/arrays.py, classes ``cube`` and ``trajectory``), and the
final geometry and relaxation steps of Quantum ESPRESSO and LAMMPS runs.

Every comparison is against the reader the GUI and the CLI use on the file (the cube engine's CubeFile through
mace.gui.volume.read; lammps.read.dump_frames_of; qe.read stdout_steps through animexport.frames_from_path), on
recorded runs: the example suite's hBN CHARGE+POTENTIAL run (its two cubes, decompressed as ``mace examples copy``
does), tests/data/lammps h5-EC-md (11 dump frames) and tests/data/qe/hpcc/d_relax (a pw.x relax). Round 99 item
6, "6 b" (Marcus Djokic, 2026-11-14): "Always keep every frame, no limit": every frame is stored, compressed and
exact, in frame blocks (test 6)."""
import gzip
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MACE_CLI = ROOT / "mace_cli"
SUITE_RUN = ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "CHARGE+POTENTIAL"
QE_RELAX = ROOT / "tests" / "data" / "qe" / "hpcc" / "d_relax"
sys.path.insert(0, str(ROOT / "tests"))


def _bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.uint64)


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(_bits(a), _bits(b))


def _db(folder: Path):
    from mace.database.materials import MaterialDatabase
    return MaterialDatabase(str(folder / "materials.db"), str(folder / "structures.db"))


def _rows(db_path: Path, calc_id: str):
    with sqlite3.connect(str(db_path)) as conn:
        return {r[0]: (r[1], len(r[2])) for r in conn.execute(
            "SELECT property_name, bound, data FROM property_arrays WHERE calc_id = ?", (calc_id,))}


# ------------------------------------------------------------------ the CHARGE+POTENTIAL run and its cubes
@pytest.fixture()
def cube_run(tmp_path):
    """The suite's hBN CHARGE+POTENTIAL run in ``tmp_path/run`` (its .xz cubes decompressed), registered with its
    output in ``tmp_path/run/materials.db`` and its cubes stored (classes cube only)."""
    from mace.database import arrays
    run = tmp_path / "run"
    run.mkdir()
    for f in SUITE_RUN.iterdir():
        if not f.name.startswith("hBN_charge+potential"):      # the run's own files (the folder holds its PATO run too)
            continue
        if f.name.endswith(".xz"):
            with lzma.open(f) as zin, open(run / f.name[:-3], "wb") as out:
                shutil.copyfileobj(zin, out)
        else:
            shutil.copyfile(f, run / f.name)
    out = run / "hBN_charge+potential.out"
    db = _db(run)
    db.create_material("hBN", "BN", dimensionality="SLAB")
    cid = db.create_calculation("hBN", "CHARGE+POTENTIAL", work_dir=str(run))
    db.update_calculation_status(cid, "completed", output_file=str(out))
    with db._get_connection() as conn:
        counts = arrays.write_run(conn, "hBN", cid, out, ("cube",))
    assert counts == {"cube": 2}, counts
    return run, out, cid


# (1) one cube_* row per cube; the grid is the reader's bit for bit; the header gives the same cell and atoms
def test_each_cube_is_stored_whole_and_reads_back_bit_for_bit(cube_run):
    from mace.database import arrays
    from mace.gui import volume
    run, out, cid = cube_run
    assert {n: b for n, (b, _) in _rows(run / "materials.db", cid).items()} == \
        {"cube_density": "cube", "cube_potential": "cube"}
    for name in ("hBN_charge+potential_DENS.CUBE", "hBN_charge+potential_POT.CUBE"):
        c = volume.read(run / name)
        got = arrays.stored_cube(run / name)
        assert got is not None and got.attrs["file"] == name
        assert _same(got.values, c.data), name                       # undecimated, every printed value
        assert got.attrs["nvoxels"] == [int(x) for x in c.nvoxels]
        assert _same(got.attrs["origin"], c.origin) and _same(got.attrs["voxel_vectors"], c.voxel_vectors)
        assert got.attrs["numbers"] == [int(z) for z in c.atomic_numbers]
        assert _same(got.attrs["positions"], np.asarray(c.atomic_positions))


# (2) the cube files removed: the Volume document's load (in process) and mace plotting --cube draw the same
def test_the_volume_document_draws_a_stored_cube(cube_run):
    from mace.gui import volume
    run, out, cid = cube_run
    cube = run / "hBN_charge+potential_DENS.CUBE"
    want = volume.load_job(path=str(cube), quality="low")
    for p in run.glob("*.CUBE"):
        p.unlink()
    got = volume.load_job(path=str(cube), quality="low")
    assert got["meta"].pop("source") == "database"
    assert json.dumps(got["meta"], sort_keys=True, default=str) == json.dumps(want["meta"], sort_keys=True, default=str)
    assert got["grid"] == want["grid"]
    # a cube the database does not hold: the reader's own error, as before
    with pytest.raises(FileNotFoundError):
        volume.read(run / "other_DENS.CUBE")


def _env(tmp, site_text=None):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    site = Path(tmp) / "site.toml"
    if site_text is not None:
        site.write_text(site_text)
    env.update(MACE_SITE_CONFIG=str(site), MACE_FOLDER_SETTINGS="none", NO_COLOR="1", MPLBACKEND="Agg",
               TMPDIR=str(tmp))
    return env


def _cli(args, cwd, env, timeout=600):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)


def test_mace_plotting_cube_draws_a_stored_cube(cube_run, tmp_path):
    pytest.importorskip("plotly")
    run, out, cid = cube_run
    cube = run / "hBN_charge+potential_POT.CUBE"
    env = _env(tmp_path)
    first = _cli(["plotting", "--cube", cube, "--view", "slice", "--format", "html", "-o", tmp_path / "file"], tmp_path, env)
    assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-2000:]
    cube.unlink()
    again = _cli(["plotting", "--cube", cube, "--db", run / "materials.db", "--view", "slice", "--format", "html", "-o",
                  tmp_path / "db"], tmp_path, env)
    assert again.returncode == 0, again.stdout[-2000:] + again.stderr[-2000:]
    assert "not here, drawn from the database" in again.stdout
    a = sorted(p.name for p in (tmp_path / "file").iterdir())
    b = sorted(p.name for p in (tmp_path / "db").iterdir())
    assert a == b and a, (a, b)
    assert not list(tmp_path.glob("mace-stored-cube-*"))          # its temporary copy is gone
    none = _cli(["plotting", "--cube", cube, "--db", "none", "--format", "html", "-o", tmp_path / "none"], tmp_path,
                env)
    assert "not here, drawn from the database" not in none.stdout


# (3) the class switches: [database] arrays and --arrays; site.py's list equals CLASSES
def test_the_site_key_names_the_twelve_classes(tmp_path, monkeypatch):
    from mace.database import arrays
    from mace.submission import site
    assert arrays.CLASSES[-2:] == ("cube", "trajectory")
    p = tmp_path / "site.toml"
    monkeypatch.setenv("MACE_SITE_CONFIG", str(p))
    p.write_text('[database]\narrays = "band,dos"\n')
    assert site.load().db_arrays == ("band", "dos") and arrays.enabled_classes() == ("band", "dos")
    p.write_text('[database]\narrays = ["trajectory", "cube"]\n')
    assert site.load().db_arrays == ("cube", "trajectory")
    p.write_text('[database]\narrays = ["cubes"]\n')
    with pytest.raises(site.SiteConfigError) as e:
        site.load()
    assert "list of " + ", ".join(arrays.CLASSES) in str(e.value)
    # no size key: every frame is kept ("6 b"); the key is an unknown key like any other
    p.write_text('[database]\ntrajectory_max_mb = 64\n')
    s = site.load()
    assert any("unknown keys ignored" in w and "trajectory_max_mb" in w for w in s.warnings), s.warnings
    assert arrays.parse_classes("cube") == ("cube",)


def test_a_class_off_stores_no_cube(cube_run, tmp_path):
    from mace.database import arrays
    run, out, cid = cube_run
    with sqlite3.connect(str(run / "materials.db")) as conn:
        conn.execute("DELETE FROM property_arrays")
    db = _db(run)
    with db._get_connection() as conn:
        assert arrays.write_run(conn, "hBN", cid, out, arrays.parse_classes("band,dos")) == {}
    assert _rows(run / "materials.db", cid) == {}


# ------------------------------------------------------------------ LAMMPS: the dump's frames
def _lammps(root: Path, rid: str = "h5-EC-md"):
    from test_codes_lammps_read import assemble
    from mace.codes.lammps import read
    log = assemble(rid, root / rid)
    mid = json.loads(log.with_suffix(".mace.json").read_text(encoding="utf-8"))["material_id"]
    db = _db(root)
    if db.get_material(mid) is None:
        db.create_material(mid, "X")
    cid = db.create_calculation(mid, read.Run(log).kind, input_file=str(log.with_suffix(".lmp")),
                                work_dir=str(log.parent))
    return db, log, mid, cid


class _St:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel):
        return (self.root / rel).resolve()

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


# (4) a LAMMPS MD run: every dump frame stored; the files gone, the Frames view plays them from the database
def test_a_lammps_md_run_stores_every_dump_frame(tmp_path):
    pytest.importorskip("ase")
    from mace.codes.lammps import extract, read
    from mace.database import arrays
    from mace.gui import animexport, properties_routes as PR
    root = tmp_path / "root"
    root.mkdir()
    db, log, mid, cid = _lammps(root)
    report = extract.store(db, log, calc_id=cid)
    dump = log.with_name("job.lammpstrj")
    recs, structs = read.dump_frames_of(dump)
    assert report["trajectory"] == {"frames": len(recs), "blocks": 1} and len(recs) == 11
    head = arrays.stored_trajectory(log)
    assert head.values.tolist() == list(structs[0].numbers) and head.attrs["frames"] == 11
    frames = list(arrays.stored_frames(log))
    assert [f["index"] for f in frames] == list(range(11))
    for f, r, s in zip(frames, recs, structs):
        assert _same(f["positions"], np.asarray(s.positions)) and f["time"] == r["time_ps"]
        assert int(f["step"]) == r["timestep"]
        assert _same([list(x) if x is not None else [np.nan] * 3 for x in s.lattice], f["cell"])
    want = animexport.frames_from_path(dump)
    file_view = PR.frames_view(_St(root), log, None, 1)
    log.with_name("job_traj.extxyz").unlink()
    dump.unlink()
    got = animexport.frames_from_path(dump)
    assert got.pop("source") == "database"
    assert [f["label"] for f in got["frames"]] == [f["label"] for f in want["frames"]]
    assert all(_same(a["cart"], b["cart"]) for a, b in zip(got["frames"], want["frames"]))
    assert got["time_ps"] == want["time_ps"] and got["title"] == want["title"]
    r = PR.frames_view(_St(root), log, None, 1)
    assert r["source"] == "database" and r["note"] == PR.STORED_TRAJECTORY.format(name="job_traj.extxyz")
    assert r["path"] == "h5-EC-md/job.lammpstrj"           # the player's `mace animate` command draws the same
    assert len(r["frames"]) == len(file_view["frames"]) == 11       # the extxyz prints its times rounded
    assert r["time_ps"] == pytest.approx(file_view["time_ps"], abs=1e-12) and r["time_ps"] == want["time_ps"]
    assert all(np.allclose(a["cart"], b["cart"], rtol=0, atol=1e-9) for a, b in zip(r["frames"], file_view["frames"]))
    # the Database explorer's form: by calculation
    by_calc = PR.frames_view(_St(root), root, "materials.db", "auto", calc_id=cid)
    assert [f["label"] for f in by_calc["frames"]] == [f["label"] for f in r["frames"]]


# (5) a Quantum ESPRESSO relax: its final geometry and every step; the .pwo gone, the same frames
def test_a_qe_relax_stores_its_geometry_and_steps(tmp_path):
    from mace import codes
    from mace.codes.qe import extract
    from mace.database import arrays
    from mace.gui import animexport
    codes.entry("qe")
    run = tmp_path / "d_relax"
    shutil.copytree(QE_RELAX, run)
    pwo = next(run.glob("*.pwo"))
    side = json.loads(pwo.with_suffix(".mace.json").read_text())
    db = _db(tmp_path)
    db.create_material(side["material_id"], "C")
    cid = db.create_calculation(side["material_id"], "OPT", work_dir=str(run))
    db.update_calculation_status(cid, "completed", output_file=str(pwo))
    want = animexport.frames_from_path(pwo)
    report = extract.store(db, pwo, calc_id=cid)
    assert report["trajectory"]["frames"] == len(want["frames"]) >= 2
    names = _rows(tmp_path / "materials.db", cid)
    assert {"geometry_cell", "geometry_cart", "geometry_numbers", "traj_positions", "traj_numbers"} <= set(names)
    assert {b for b, _ in names.values()} == {"geometry", "trajectory", "opt_history", "scf"}
    # the relaxation and SCF histories as pw.x printed them (the file's lines, read here)
    text = pwo.read_text().splitlines()
    bangs = [float(line.split("=")[1].split()[0]) for line in text if line.startswith("!")]
    iters = [line for line in text if line.strip().startswith("iteration #")]
    with sqlite3.connect(str(tmp_path / "materials.db")) as conn:
        hist = {n: arrays.decode(b) for n, b in conn.execute(
            "SELECT property_name, data FROM property_arrays WHERE property_name LIKE 'qe\\_%' ESCAPE '\\'")}
    assert names["qe_opt_history"][0] == "opt_history" and names["qe_scf_history"][0] == "scf"
    assert hist["qe_opt_history"][:, 1].tolist() == bangs and len(hist["qe_scf_history"]) == len(iters)
    forces = [float(line.split("=")[1].split()[0]) for line in text if "Total force =" in line]
    assert hist["qe_opt_history"][:, 2].tolist() == forces
    pwo.unlink()
    got = animexport.frames_from_path(pwo)
    assert got.pop("source") == "database"
    assert got["title"] == want["title"] and [f["label"] for f in got["frames"]] == [f["label"] for f in want["frames"]]
    for a, b in zip(got["frames"], want["frames"]):
        assert _same(a["cart"], b["cart"]) and a["numbers"] == b["numbers"] and a["pbc"] == b["pbc"]
        assert (a["cell"] is None) == (b["cell"] is None) and (a["cell"] is None or _same(a["cell"], b["cell"]))
    with pytest.raises(animexport.AnimError, match="no such file"):
        animexport.frames_from_path(run / "nothing.pwo")


# (6) every frame, no limit: frame blocks, a shorter re-store leaves no stale block, lazy reads, no thinning
def test_frames_are_stored_in_blocks_and_read_lazily(tmp_path, monkeypatch):
    pytest.importorskip("ase")
    from mace.codes.lammps import extract, read
    from mace.database import arrays
    from mace.gui import animexport
    root = tmp_path / "root"
    root.mkdir()
    db, log, mid, cid = _lammps(root)
    natoms = len(read.dump_frames_of(log.with_name("job.lammpstrj"))[1][0].numbers)
    opened = []
    real_tx, real_encode = db.transaction, arrays.encode

    def tx():
        opened.append(True)
        return real_tx()

    def encode(*a, **k):                       # never under the write lock
        assert db._shared_connection() is None, "a frame block was encoded inside a transaction"
        return real_encode(*a, **k)
    monkeypatch.setattr(db, "transaction", tx)
    monkeypatch.setattr(arrays, "TRAJ_BLOCK_BYTES", 24 * natoms * 4)          # 4 frames a block: 11 = 4 + 4 + 3
    with monkeypatch.context() as m:
        m.setattr(arrays, "encode", encode)
        n_tx = len(opened)
        got = arrays.store_frames(db, mid, cid, extract.dump_blocks(log), None)
        assert got == {"frames": 11, "blocks": 3} and len(opened) - n_tx == 3      # one short transaction a block
    names = set(_rows(root / "materials.db", cid))
    assert {"traj_positions", "traj_positions.1", "traj_positions.2", "traj_numbers"} <= names
    assert arrays.stored_trajectory(log).attrs["block_frames"] == [4, 4, 3]
    for name, (_, size) in _rows(root / "materials.db", cid).items():
        assert size <= arrays.TRAJ_BLOCK_BYTES + 4096, name                 # no row over a block
    frames = list(arrays.stored_frames(log))
    assert [f["index"] for f in frames] == list(range(11))                  # every frame, in order, no repeat
    whole = list(arrays.stored_frames(log))
    recs, structs = read.dump_frames_of(log.with_name("job.lammpstrj"))
    assert all(_same(f["positions"], np.asarray(s.positions)) for f, s in zip(whole, structs))
    # a stride and a window decode only the blocks that hold a wanted frame
    loaded = []
    real_block = arrays._load_block
    monkeypatch.setattr(arrays, "_load_block", lambda c, i, k: loaded.append(k) or real_block(c, i, k))
    assert [f["index"] for f in arrays.stored_frames(log, every=4)] == [0, 4, 8]
    assert loaded == [0, 1, 2]
    loaded.clear()
    assert [f["index"] for f in arrays.stored_frames(log, start=8)] == [8, 9, 10] and loaded == [2]
    loaded.clear()
    assert [f["index"] for f in arrays.stored_frames(log, start=1, stop=3)] == [1, 2] and loaded == [0]
    # every=4 of the stored run: every 4th frame of all stored frames, as the file's every=4
    dump = log.with_name("job.lammpstrj")
    want = animexport.frames_from_path(dump, every=4)
    shutil.move(str(dump), str(tmp_path / "away.lammpstrj"))
    got = animexport.frames_from_path(dump, every=4)
    assert [f["label"] for f in got["frames"]] == [f["label"] for f in want["frames"]]
    shutil.move(str(tmp_path / "away.lammpstrj"), str(dump))
    # a shorter re-store: 6 frames a block, 2 blocks; block 2 of the first store is gone
    monkeypatch.setattr(arrays, "TRAJ_BLOCK_BYTES", 24 * natoms * 6)
    assert arrays.store_frames(db, mid, cid, extract.dump_blocks(log), None) == {"frames": 11, "blocks": 2}
    names = set(_rows(root / "materials.db", cid))
    assert "traj_positions.2" not in names and "traj_positions.1" in names
    assert [f["index"] for f in arrays.stored_frames(log)] == list(range(11))
    # the name check: <key>.<k> for the trajectory class only
    with db._get_connection() as conn:
        arrays.store(conn, mid, cid, "traj_positions.7", np.zeros((1, natoms, 3)))
        for bad in ("cube_x.1", "geometry_cell.1", "traj_positions.0", "traj_positions.x", "traj_positions.01"):
            with pytest.raises(KeyError):
                arrays.store(conn, mid, cid, bad, np.zeros(3))
    assert arrays.array_class("traj_cells.3") == "trajectory" and arrays.NAMES.get("traj_cells.3")[0] == "trajectory"
    # no size key and no thinning text anywhere a user reads
    site_text = (ROOT / "mace" / "submission" / "site.py").read_text()
    assert "trajectory_max_mb" not in site_text
    for p in (ROOT / "mace" / "gui").rglob("*"):
        if p.suffix in (".py", ".js"):
            low = p.read_text(encoding="utf-8", errors="replace").lower()
            assert "frame stored" not in low and "frames stored" not in low, p


# (7) the Calculation page: the stored classes and the hooks that draw them
def test_the_calculation_page_names_the_classes_and_has_their_hooks(cube_run):
    from mace.database import arrays
    run, out, cid = cube_run
    js = (ROOT / "mace" / "gui" / "static" / "js" / "docs" / "db" / "calc.js").read_text()
    for cls in ("cube", "trajectory"):
        assert f'cls: "{cls}"' in js
    with sqlite3.connect(str(run / "materials.db")) as conn:
        classes = {arrays.array_class(r[0]) for r in conn.execute("SELECT property_name FROM property_arrays")}
    assert classes == {"cube"}


# (8) decode budgets: the suite's largest cube and one frame block decode in under a second
def test_decode_budgets(cube_run):
    import time
    from mace.database import arrays
    run, out, cid = cube_run
    with sqlite3.connect(str(run / "materials.db")) as conn:
        blobs = [r[0] for r in conn.execute("SELECT data FROM property_arrays")]
    t = time.perf_counter()
    for b in blobs:
        arrays.decode(b)
    assert time.perf_counter() - t < 1.0 * len(blobs)
    n = arrays.TRAJ_BLOCK_BYTES // 24
    block = np.round(np.random.default_rng(7).uniform(-50, 50, size=(n // 100, 100, 3)), 6)
    blob, _ = arrays.encode(block)
    t = time.perf_counter()
    assert _same(arrays.decode(blob), block)
    assert time.perf_counter() - t < 1.0


# (10) nothing at startup imports numpy through these paths
def test_the_store_paths_import_no_numpy_at_import():
    code = ("import sys, mace.codes.qe.extract, mace.codes.lammps.extract, mace.gui.animexport; "
            "print('numpy' in sys.modules)")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "False", r.stdout + r.stderr


# the Calculation page lists a calculation's arrays from their headers: no BLOB's data is read, and a trajectory's
# later blocks are not read at all (counted, never timed)
def test_the_calculation_page_reads_headers_only(tmp_path, monkeypatch):
    pytest.importorskip("ase")
    from mace.codes.lammps import extract, read
    from mace.database import arrays
    from mace.gui import db as gui_db, db_routes
    root = tmp_path / "root"
    root.mkdir()
    db, log, mid, cid = _lammps(root)
    natoms = len(read.dump_frames_of(log.with_name("job.lammpstrj"))[1][0].numbers)
    monkeypatch.setattr(arrays, "TRAJ_BLOCK_BYTES", 24 * natoms * 4)          # 3 blocks
    extract.store(db, log, calc_id=cid)
    with sqlite3.connect(str(root / "materials.db")) as conn:
        names = [r[0] for r in conn.execute("SELECT property_name FROM property_arrays WHERE calc_id = ?", (cid,))]
    blocks = [n for n in names if "." in n]
    assert len(blocks) == 2 * len(arrays.TRAJ_ARRAYS) and len(names) > len(blocks)
    sql, headers = [], []
    real_read, real_header = gui_db.read, arrays.row_header

    def traced(path, fn):
        def run(conn):
            conn.set_trace_callback(sql.append)
            return fn(conn)
        return real_read(path, run)
    monkeypatch.setattr(gui_db, "read", traced)
    monkeypatch.setattr(arrays, "row_header", lambda conn, i: headers.append(i) or real_header(conn, i))
    doc = db_routes.calc_doc(_St(root), root / "materials.db", cid)
    assert "trajectory" in [p["class"] for p in doc["plots"]]
    assert len(headers) == len(names) - len(blocks)                         # one header per row, no block's
    reads = [s for s in sql if "property_arrays" in s and "data" in s]
    assert reads and all("substr(data" in s for s in reads), reads           # never a whole BLOB


# mace slice on a cube that only the database holds: the same plane as from the file
def test_mace_slice_draws_a_stored_cube(cube_run, tmp_path):
    pytest.importorskip("matplotlib")
    run, out, cid = cube_run
    cube = run / "hBN_charge+potential_DENS.CUBE"
    env = _env(tmp_path)
    a = _cli(["slice", cube, "--axis", "c", "-o", tmp_path / "file.csv"], tmp_path, env)
    assert a.returncode == 0, a.stdout[-2000:] + a.stderr[-2000:]
    cube.unlink()
    b = _cli(["slice", cube, "--axis", "c", "-o", tmp_path / "db.csv"], tmp_path, env)
    assert b.returncode == 0 and "not here, drawn from the database" in b.stdout, b.stdout[-2000:] + b.stderr[-2000:]
    assert (tmp_path / "db.csv").read_bytes() == (tmp_path / "file.csv").read_bytes()
    c = _cli(["slice", run / "other_DENS.CUBE", "--axis", "c"], tmp_path, env)
    assert c.returncode == 2 and "no such file" in c.stderr


# (3) --arrays reaches every code's store path: a LAMMPS MD run built with --arrays band,dos stores no frames
def test_the_arrays_flag_reaches_a_lammps_run(tmp_path):
    from test_codes_lammps_read import assemble
    env = _env(tmp_path)
    got = {}
    for flag in (None, "band,dos"):
        root = tmp_path / f"r-{flag or 'all'}"
        assemble("h5-EC-md", root / "h5-EC-md")
        args = ["analyze", "--extract-properties", root, "--db-path", root / "materials.db", "--register"]
        r = _cli(args + (["--arrays", flag] if flag else []), tmp_path, env)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        with sqlite3.connect(str(root / "materials.db")) as conn:
            got[flag] = {b for (b,) in conn.execute("SELECT DISTINCT bound FROM property_arrays")}
    assert "trajectory" in got[None] and got["band,dos"] == set(), got
