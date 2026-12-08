"""Long LAMMPS dumps: a dump's frames are found by one streaming pass (its frame index), its last frame is read from
the file's end, and every reader keeps the run's last frame; the store writes the frames one at a time.

Every bound here is a count (frames parsed, bytes read, rows tried, traced bytes), never a clock. The made dumps
are written in ``tmp_path`` as MACE writes an MD run of Ar atoms in a periodic cube that saved every 1,000th step:
``rec/job.lammpstrj`` beside its run record and log, ``alone/solo.lammpstrj`` the same dump without one. Today's
readers are kept below as the oracles (``_old_*``): a dump that opens today shows the same frames, energies and
times, the run's last frame added.
"""
import builtins
import itertools
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from helpers import REPO_ROOT
from mace.codes.lammps import extract, read
from mace.gui import animexport, structures
from mace.gui import properties_routes as PR
from test_codes_lammps_read import assemble

EVERY_STEP = 1000


# --- the made runs ---------------------------------------------------------------------------------------------------

def _bodies(atoms, k, rng, L):
    g = lambda v: "%.15g" % v                       # noqa: E731
    sites = rng.uniform(0, L, (atoms, 3))
    out = []
    for _ in range(k):
        x = np.mod(sites + rng.normal(0, 0.3, (atoms, 3)), L)
        out.append("".join(f"{i + 1} 1 Ar {g(p[0])} {g(p[1])} {g(p[2])} 0 0 0\n" for i, p in enumerate(x)))
    return out


def made(tmp_path, atoms, frames, name="c", *, tail="", counts=None, triclinic=False, times=None):
    """(rec dump, alone dump) of a made MD run of ``atoms`` Ar atoms and ``frames`` frames (TIMESTEP 0, 1000, ...);
    ``tail`` is appended to the dump as it is; ``counts`` gives some frames another atom count (alone only);
    ``times``: the log's time column (default step x 0.001 ps)."""
    root = tmp_path / name
    rec, alone = root / "rec", root / "alone"
    rec.mkdir(parents=True)
    alone.mkdir()
    tpl = assemble("h5-EC-md", root / "tpl").parent
    L = (atoms / 0.0213) ** (1 / 3)
    rng = np.random.default_rng(300)
    bodies = _bodies(atoms, 8, rng, L)
    box = ("ITEM: BOX BOUNDS xy xz yz pp pp pp\n" + "0 %.16e 0.5\n0 %.16e 0\n0 %.16e 0\n" % (L, L, L)) if triclinic \
        else ("ITEM: BOX BOUNDS pp pp pp\n" + ("0.0000000000000000e+00 %.16e\n" % L) * 3)
    with open(rec / "job.lammpstrj", "w") as fh:
        for f in range(frames):
            n = (counts or {}).get(f, atoms)
            body = bodies[f % len(bodies)] if n == atoms else "".join(bodies[0].splitlines(True)[:n])
            fh.write(f"ITEM: TIMESTEP\n{f * EVERY_STEP}\nITEM: NUMBER OF ATOMS\n{n}\n{box}"
                     "ITEM: ATOMS id type element x y z ix iy iz\n" + body)
        fh.write(tail)
    (alone / "solo.lammpstrj").write_bytes((rec / "job.lammpstrj").read_bytes())
    steps = (frames - 1) * EVERY_STEP
    lmp = (tpl / "job.lmp").read_text()
    lmp = (lmp.replace("boundary        m m m", "boundary        p p p").replace("thermo          10", "thermo          1000")
           .replace("custom 10 job.lammpstrj", f"custom {EVERY_STEP} job.lammpstrj").replace("element C O C H", "element Ar")
           .replace("run             1000", f"run             {steps}"))
    (rec / "job.lmp").write_text(lmp)
    log = (tpl / "job.log").read_text().splitlines(True)
    head = next(i for i, x in enumerate(log) if x.split()[:3] == ["step", "time", "temp"])
    loop = next(i for i in range(head, len(log)) if log[i].startswith("Loop time of"))
    pre = "".join(log[:head]).replace("thermo          10", "thermo          1000").replace(
        "custom 10 job.lammpstrj", f"custom {EVERY_STEP} job.lammpstrj").replace("run             1000", f"run             {steps}")
    pre = re.sub(r"(?m)^MACE fixture trim.*\n", "", pre)
    rest = re.sub(r"(?m)^(\s+)1000(\s)", lambda m: f"{m.group(1)}{steps}{m.group(2)}", "".join(log[loop + 1:]), count=1)
    g = lambda v: "%.15g" % v                       # noqa: E731
    rows = []
    for f in range(frames):
        s = f * EVERY_STEP
        t = times[f] if times is not None else s * 0.001
        pe = -0.08 * atoms + 0.002 * atoms * np.sin(f / 50.0)
        rows.append(f"{s:>10d}  {g(t)} {g(90 + 5 * np.sin(f / 7.0))} {g(pe)} {g(0.0116 * atoms)} "
                    f"{g(pe + 0.0116 * atoms)} {g(400 + 30 * np.cos(f / 9.0))} {g(L ** 3)} 1.41 {g(pe)} 0 0 0 0\n")
    (rec / "job.log").write_text(pre + log[head] + "".join(rows)
                                 + f"Loop time of 3600 on 4 procs for {steps} steps with {atoms} atoms\n" + rest)
    side = json.loads((tpl / "job.mace.json").read_text())
    lk = side["lammps"]
    lk.update(box={"xlo": 0.0, "xhi": L, "ylo": 0.0, "yhi": L, "zlo": 0.0, "zhi": L, "xy": 0.0, "xz": 0.0, "yz": 0.0},
              multiplicity=1, n_input_atoms=atoms, supercell=[1, 1, 1],
              type_map=[{"element": "Ar", "mass": 39.948, "type": 1, "uff_type": "Ar4+4"}], wrap=[[0, 0, 0]] * atoms)
    lk["rule"]["supercell"] = [1, 1, 1]
    side["periodicity"] = 3
    side["material_id"] = f"Ar{atoms}"
    if isinstance(side.get("run"), dict):
        if isinstance(side["run"].get("lammps"), dict):
            side["run"]["lammps"].update(box=lk["box"], supercell=[1, 1, 1], multiplicity=1)
        if isinstance(side["run"].get("md"), dict):
            side["run"]["md"].update(steps=steps, stride=EVERY_STEP)
    (rec / "job.mace.json").write_text(json.dumps(side))
    return rec / "job.lammpstrj", alone / "solo.lammpstrj"


def _cut(p, keep_frames, extra):
    """The dump ``p`` cut after ``keep_frames`` whole frames, then ``extra`` appended."""
    text = p.read_text()
    starts = [m.start() for m in re.finditer(r"(?m)^ITEM: TIMESTEP$", text)]
    p.write_text(text[:starts[keep_frames]] if keep_frames < len(starts) else text)
    with open(p, "a") as fh:
        fh.write(extra)


# --- counters --------------------------------------------------------------------------------------------------------

class _Counted:
    """A file object whose bytes read are added to ``seen[path]``."""

    def __init__(self, fh, seen, key):
        self._fh, self._seen, self._key = fh, seen, key

    def _add(self, data):
        self._seen[self._key] = self._seen.get(self._key, 0) + len(data)
        return data

    def read(self, *a):
        return self._add(self._fh.read(*a))

    def readline(self, *a):
        return self._add(self._fh.readline(*a))

    def __iter__(self):
        return self

    def __next__(self):
        return self._add(next(self._fh))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self._fh.close()

    def __getattr__(self, name):
        return getattr(self._fh, name)


@pytest.fixture
def counts(monkeypatch):
    """{"parsed": frames parsed by read.dump_frames, "bytes": {path: bytes read through read's open}, "opens": n}."""
    c = {"parsed": 0, "bytes": {}, "opens": 0}
    real = read.dump_frames

    def dump_frames(text):
        got = real(text)
        c["parsed"] += len(got)
        return got

    def counting(file, *a, **kw):
        fh = builtins.open(file, *a, **kw)
        if str(file).endswith(".lammpstrj"):
            c["opens"] += 1
            return _Counted(fh, c["bytes"], str(file))
        return fh
    monkeypatch.setattr(read, "dump_frames", dump_frames)
    monkeypatch.setattr(read, "open", counting, raising=False)
    monkeypatch.setattr(PR, "open", counting, raising=False)
    return c


def _reset(c):
    c.update(parsed=0, bytes={}, opens=0)


# --- today's readers, the oracles ------------------------------------------------------------------------------------

def _old_dump_frames_of(path, every=1):
    """The dump reader as it was before the frame index (every ``every``-th complete frame from the first)."""
    path = Path(path)
    run = read.Run(path.with_name(path.name[:-len(".lammpstrj")] + ".log"))
    if not run.path(".mace.json").is_file():
        text = read.read_text(path)
        allf = read.dump_frames(text)
        pbc = read.dump_pbc(text)
        frames, structs = [], []
        for k in range(0, len(allf), every):
            f = allf[k]
            f.update(index=k, count=len(allf), kind=None, time_ps=None, energy_ev=None, record=False)
            frames.append(f)
            structs.append(read.frame_structure_alone(f, pbc))
        return frames, structs
    allf = read.dump_frames(read.read_text(path))
    frames = []
    for k in range(0, len(allf), every):
        allf[k]["index"] = k
        frames.append(allf[k])
    inp = run.lmp or run.log
    dt = read.timestep_ps(inp)
    pe = {}
    for block in run.blocks():
        if "step" in block["columns"] and "pe" in block["columns"]:
            for s, e in zip(read.column(block, "step"), read.column(block, "pe")):
                pe.setdefault(int(s), e)
    structs = []
    for f in frames:
        f.update(count=len(allf), kind=run.kind, time_ps=f["timestep"] * dt, energy_ev=pe.get(f["timestep"]))
        structs.append(read.frame_structure(run, f))
    return frames, structs


def _kept(n, every):
    out = list(range(0, n, every))
    return out + [n - 1] if n and (n - 1) % every else out


def _same_frames(new, old):
    (nf, ns), (of, os_) = new, old
    assert [f["index"] for f in nf] == [f["index"] for f in of]
    for a, b, sa, sb in zip(nf, of, ns, os_):
        for key in ("timestep", "box", "columns", "atoms", "count", "kind", "time_ps", "energy_ev"):
            assert a.get(key) == b.get(key), key
        assert sa.numbers == sb.numbers and np.allclose(sa.positions, sb.positions, atol=0, rtol=0)
        assert [list(v) if v is not None else None for v in sa.lattice] == \
               [list(v) if v is not None else None for v in sb.lattice]


def _all_dumps(tmp_path):
    """Every dump of tests/data/lammps (the gzipped ones written out) and the made ones, with whether a run record
    is beside it."""
    out = []
    data = REPO_ROOT / "tests" / "data" / "lammps"
    import gzip
    for p in sorted(data.rglob("*.lammpstrj*")):
        dest = tmp_path / "data" / p.parent.name
        dest.mkdir(parents=True, exist_ok=True)
        name = p.name[:-3] if p.name.endswith(".gz") else p.name
        (dest / name).write_bytes(gzip.decompress(p.read_bytes()) if p.name.endswith(".gz") else p.read_bytes())
        out.append(dest / name)
    for args in ((100, 13, "m1"), (100, 12, "m2", {"triclinic": True})):
        kw = args[3] if len(args) > 3 else {}
        out.extend(made(tmp_path, *args[:3], **kw))
    rec, alone = made(tmp_path, 100, 12, "half")
    _cut(rec, 12, "ITEM: TIMESTEP\n12000\nITEM: NUMBER OF ATOMS\n100\nITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\n"
         "ITEM: ATOMS id type element x y z ix iy iz\n" + "".join(f"{i} 1 Ar 1 1 1 0 0 0\n" for i in range(1, 51)))
    out += [rec]
    out.append(made(tmp_path, 100, 9, "var", counts={8: 60})[1])
    return out


# --- the last frame is read from the file's end; any other through the index -------------------------------------------

@pytest.mark.parametrize("frames", [200, 2000])
def test_the_listing_and_the_last_frame_read_one_frame_whatever_the_length(tmp_path, counts, frames):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    from mace.gui import builders
    for p in made(tmp_path, 100, frames):
        size = p.stat().st_size
        _reset(counts)
        got = builders.file_details(None, [str(p)])[str(p)]
        assert got.get("formula") == "Ar" and got.get("n") == 100, got
        assert counts["parsed"] <= 1, (p.name, counts["parsed"])
        assert counts["bytes"].get(str(p), 0) <= 256 * 1024, (p.name, counts["bytes"], size)
        _reset(counts)
        assert len(structures.read_structure(p)["numbers"]) == 100
        assert counts["parsed"] <= 1 and counts["bytes"].get(str(p), 0) <= 256 * 1024


def _oracle_payload(p, k):
    """The payload of frame ``k`` as the whole-text reader builds it (no symmetry: it is not compared)."""
    text = read.read_text(p)
    old = read.dump_frames(text)
    run = read.Run(p.with_name(p.name[:-len(".lammpstrj")] + ".log"))
    if not run.path(".mace.json").is_file() and read.dump_has_elements(text):
        s = read.frame_structure_alone(old[k], read.dump_pbc(text))
    else:
        s = read.frame_structure(run, old[k])
    return structures.code_payload(s, {"kind": "lammpstrj", "path": str(p)}, symmetry_data={"available": False})


def test_one_frame_read_equals_the_whole_text_read(tmp_path):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    from mace.gui import builders
    tried = 0
    for p in _all_dumps(tmp_path):
        try:
            n = len(read.dump_frames(read.read_text(p)))
        except (KeyError, ValueError):
            continue
        if not n or not p.name.endswith(".lammpstrj"):
            continue
        for k in sorted({-1, 0, min(1, n - 1), n // 2, -min(2, n)}):
            try:
                want = _oracle_payload(p, k)
            except (KeyError, ValueError) as exc:
                with pytest.raises((type(exc), ValueError)):
                    structures.read_structure(p, k)
                continue
            got = structures.read_structure(p, k)
            for key in ("numbers", "cart", "cell", "pbc", "formula"):
                assert got[key] == want[key], (p, k, key)
            tried += 1
        if n and _oracle_ok(p):
            det = builders.file_details(None, [str(p)])[str(p)]
            assert det.get("formula") == _oracle_payload(p, -1)["reduced_formula"], (p, det)
    assert tried >= 40, tried


def _oracle_ok(p):
    try:
        _oracle_payload(p, -1)
        return True
    except (KeyError, ValueError):
        return False


def test_a_dump_cut_inside_a_row_or_killed_and_appended_reads_its_complete_frames(tmp_path):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    rec, alone = made(tmp_path, 100, 200, "cut")
    text = alone.read_text()
    alone.write_text(text[:text.rindex("\n100 1 Ar ") + len("\n100 1 Ar 3.4")])  # the last row stops in its x
    assert len(structures.read_structure(alone)["numbers"]) == 100
    doc = animexport.frames_from_path(alone)
    assert doc["frames"][-1]["label"] == "Frame 199 of 199 · timestep 198000", doc["frames"][-1]["label"]
    # a killed run restarted with dump_modify append: 50 rows and a part of the 51st glued to the next frame
    frames = re.split(r"(?m)^(?=ITEM: TIMESTEP$)", rec.read_text())[1:]
    cut = "".join(frames[100].splitlines(True)[:9 + 50]) + "51 1 Ar 3.4"
    rec.write_text("".join(frames[:100]) + cut + "".join(frames[100:]))
    assert len(structures.read_structure(rec)["numbers"]) == 100
    doc = animexport.frames_from_path(rec, every=1)
    assert len(doc["frames"]) == 199 and doc["step"][99:101] == [99000, 101000], doc["step"][98:102]
    assert doc["frames"][-1]["label"].startswith("Frame 199 of 199 · timestep 199000 · ")
    # a frame without a z column is still refused in today's words, not as a memory refusal
    rec.write_text(rec.read_text().replace(" x y z ix", " x y q ix"))
    with pytest.raises(ValueError, match="no z in it"):
        structures.read_structure(rec)


def test_a_restarted_dump_labels_each_frame_by_its_own_timestep(tmp_path):
    rec, _ = made(tmp_path, 10, 12, "restart")
    frames = re.split(r"(?m)^(?=ITEM: TIMESTEP$)", rec.read_text())[1:]
    again = frames[8:]                              # restarted from step 8000: its frames written once more
    rec.write_text("".join(frames + again))
    doc = animexport.frames_from_path(rec, every=1)
    assert doc["step"] == [k * 1000 for k in range(12)] + [k * 1000 for k in range(8, 12)]
    assert doc["frames"][12]["label"].startswith("Frame 13 of 16 · timestep 8000 · ")


def test_a_frame_too_large_for_this_machine_is_refused_in_words_by_the_listing(tmp_path):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    if not sys.platform.startswith("linux"):
        pytest.skip("RLIMIT_AS is Linux's")
    _, alone = made(tmp_path, 1000, 1000, "big")
    script = tmp_path / "cap.py"
    script.write_text(textwrap.dedent(f"""
        import json, resource, sys
        sys.path.insert(0, {str(REPO_ROOT)!r})
        from mace.gui import builders, structures
        import numpy
        # the BLAS threads of numpy's build (each with its stack and heap in the address space) start by its first
        # product: made before the address space is read, so the margin is the read's alone, whatever the build
        numpy.ones((512, 512)) @ numpy.ones((512, 512))
        vm = next(int(x.split()[1]) for x in open("/proc/self/status") if x.startswith("VmSize:")) * 1024
        cap = vm + 300 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        p = {str(alone)!r}
        try:
            n = len(structures.read_structure(__import__("pathlib").Path(p))["numbers"])
        except BaseException as exc:
            n = "%s: %s" % (type(exc).__name__, exc)
        print(json.dumps({{"n": n, "details": builders.file_details(None, [p])[p]}}))
    """))
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, cwd=str(tmp_path),
                         timeout=600)
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["n"] == 1000, got
    assert got["details"].get("formula") == "Ar", got


# --- the frame index: one pass, kept by the GUI -------------------------------------------------------------------------

def _state(tmp_path):
    from mace.gui import cache as gui_cache
    root = tmp_path.resolve()
    return SimpleNamespace(root=root, rel=lambda p: os.path.relpath(p, root), resolve=lambda r: root / r,
                           parse_cache=gui_cache.ParseCache())


def test_a_second_open_reads_only_its_kept_frames_and_no_record_parses_only_those(tmp_path, counts):
    st = _state(tmp_path)
    for p in made(tmp_path, 100, 1000):
        size = p.stat().st_size
        _reset(counts)
        first = PR.frames_view(st, p, every="auto")
        kept_bytes = 201 * size / 1000
        assert len(first["frames"]) == 201 and counts["parsed"] == 201, (p.name, counts["parsed"])
        assert counts["bytes"].get(str(p), 0) <= size + 1.05 * kept_bytes, (p.name, counts["bytes"], size)
        _reset(counts)
        again = PR.frames_view(st, p, every="auto")
        assert [f["label"] for f in again["frames"]] == [f["label"] for f in first["frames"]]
        assert counts["parsed"] == 201 and counts["bytes"].get(str(p), 0) <= 1.05 * kept_bytes, \
            (p.name, counts["bytes"], kept_bytes)


def test_the_trajectory_reference_parses_no_frame_and_one_frame_parses_one(tmp_path, counts):
    rec, _ = made(tmp_path, 100, 1000)
    h = SimpleNamespace(work_dir=str(rec.parent), job_name="job", material_id="m", code="lammps")
    _reset(counts)
    ref = read.trajectory_of(h)
    assert ref.n_frames == 1000 and counts["parsed"] == 0
    _reset(counts)
    s = read.frame(h, 500)
    assert counts["parsed"] == 1 and len(s.numbers) == 100
    assert counts["bytes"][str(rec)] <= rec.stat().st_size + 64 * 1024


@pytest.mark.parametrize("every", [1, 2, 3, 7])
def test_every_stride_reads_the_frames_today_reads_and_the_last(tmp_path, every):
    for p in _all_dumps(tmp_path / str(every)):
        try:
            old = _old_dump_frames_of(p, every)
        except (ValueError, KeyError) as exc:
            with pytest.raises(type(exc)):
                read.dump_frames_of(p, every)
            continue
        new = read.dump_frames_of(p, every)
        n = old[0][0]["count"] if old[0] else 0
        if not n or "half" in str(p):
            continue
        assert [f["index"] for f in new[0]] == _kept(n, every), p
        if (n - 1) % every:
            last = _old_dump_frames_of(p, 1)
            old = (old[0] + [last[0][-1]], old[1] + [last[1][-1]])
        _same_frames(new, old)


def test_a_dump_being_written_shows_its_complete_frames_and_the_next_open_the_rest(tmp_path):
    st = _state(tmp_path)
    rec, _ = made(tmp_path, 100, 13, "grow")
    text = rec.read_text()
    starts = [m.start() for m in re.finditer(r"(?m)^ITEM: TIMESTEP$", text)]
    half = starts[11] + (starts[12] - starts[11]) // 2
    rec.write_text(text[:half])
    assert PR._frame_count(rec) == 11                # the count is the reader's: the half frame is not one
    got = PR.frames_view(st, rec, every=1)
    assert len(got["frames"]) == 11 and got["frames"][-1]["label"].startswith("Frame 11 of 11")
    rec.write_text(text)
    os.utime(rec, ns=(rec.stat().st_atime_ns, rec.stat().st_mtime_ns + 10 ** 9))
    got = PR.frames_view(st, rec, every=1)
    assert len(got["frames"]) == 13 and got["frames"][-1]["label"].startswith("Frame 13 of 13")


# --- the last frame is kept by every reader ---------------------------------------------------------------------------

def test_every_reader_keeps_the_last_frame(tmp_path, monkeypatch):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    st = _state(tmp_path)
    rec, alone = made(tmp_path, 100, 11, "c100x11")
    for p in (rec, alone):
        doc = animexport.frames_from_path(p, every=3)
        assert doc["index"] == [0, 3, 6, 9, 10], p
        assert doc["frames"][-1]["label"].startswith("Frame 11 of 11 · "), doc["frames"][-1]["label"]
        assert [f["index"] for f in read.dump_frames_of(p, every=3)[0]] == [0, 3, 6, 9, 10]
        assert [f["index"] for f in read.dump_frames_of(p, every=5)[0]] == [0, 5, 10]
    monkeypatch.setattr(PR, "FRAMES_SHOWN", 4)
    got = PR.frames_view(st, rec, every="auto", shape="structure")
    assert got["every"] == 3 and got["index"] == [0, 3, 6, 9, 10] and got["frames"][-1]["label"].startswith("Frame 11")
    facts = SimpleNamespace(calc_kind="MD", raw={})
    written, _ = extract.write_final_files(rec.with_name("job.log"), {}, facts)
    traj = Path(written[0])
    doc, _ = PR._ase_frames(traj, 3)
    assert doc["index"] == [0, 3, 6, 9, 10] and doc["frames"][-1]["label"].startswith("Frame 11 of 11")


def test_the_frames_stored_for_a_gone_dump_keep_the_last_frame(tmp_path):
    from mace.database import arrays
    from test_db_arrays_traj_cube import _db
    rec, _ = made(tmp_path, 100, 11, "stored")
    root = rec.parent
    log = rec.with_name("job.log")
    db = _db(root)
    mid = json.loads(log.with_suffix(".mace.json").read_text())["material_id"]
    if db.get_material(mid) is None:
        db.create_material(mid, "X")
    cid = db.create_calculation(mid, "MD", input_file=str(log.with_suffix(".lmp")), work_dir=str(root))
    arrays.store_frames(db, mid, cid, extract.dump_blocks(log), None)
    want = animexport.frames_from_path(rec, every=3)
    rec.rename(rec.with_name("moved.lammpstrj"))
    got = animexport.frames_from_path(rec, every=3)
    assert got["source"] == "database" and got["index"] == [0, 3, 6, 9, 10]
    assert [f["label"] for f in got["frames"]] == [f["label"] for f in want["frames"]]
    assert [f["index"] for f in arrays.stored_frames(log, every=4)] == [0, 4, 8]


def test_the_stride_s_last_frame_is_free_against_the_frame_limit(tmp_path, monkeypatch):
    rec, _ = made(tmp_path, 4, 1200, "limit")
    doc = animexport.frames_from_path(rec, every=2)
    assert len(doc["frames"]) == 601 and animexport._counted(doc) == 600
    monkeypatch.setattr(animexport, "MAX_FRAMES", 300)
    with pytest.raises(animexport.AnimError, match=r"at most 300 frames \(this one has 600\)"):
        animexport.animate_file(rec, tmp_path / "x.gif", every=2, size=(16, 16))


# --- the timestep in the label and the reply ---------------------------------------------------------------------------

def test_the_label_and_the_reply_name_the_lammps_timestep(tmp_path):
    st = _state(tmp_path)
    rec, alone = made(tmp_path, 100, 11, "ts")
    got = PR.frames_view(st, rec, every=1)
    assert " · timestep 10000 · " in got["frames"][-1]["label"], got["frames"][-1]["label"]
    assert got["step"] == [k * 1000 for k in range(11)]
    assert animexport.frames_from_path(alone)["frames"][-1]["label"] == "Frame 11 of 11 · timestep 10000"


# --- out of memory: one sentence -------------------------------------------------------------------------------------

def test_a_reader_out_of_memory_says_so_in_one_sentence(tmp_path, monkeypatch):
    st = _state(tmp_path)
    _, alone = made(tmp_path, 100, 20, "oom")

    def no_memory(text):
        raise MemoryError()
    monkeypatch.setattr(read, "dump_frames", no_memory)
    with pytest.raises(ValueError, match=r"^solo\.lammpstrj \(\d+(\.\d+)? kB\) could not be read: this machine ran out "
                                         r"of memory while reading it\. Read fewer frames at once"):
        PR.frames_view(st, alone, every=1)
    with pytest.raises(ValueError, match=r"^solo\.lammpstrj: one frame of 100 atoms is more than this machine's memory"):
        structures.read_structure(alone, 3)
    with pytest.raises(animexport.AnimError, match=r"^solo\.lammpstrj \(.*\) could not be read: this machine ran out"):
        animexport.frames_from_path(alone, every=2)

    from mace.mcp_server.tools import structure as mcp_structure
    with pytest.raises(ValueError, match="^solo.lammpstrj: one frame of 100 atoms"):
        mcp_structure.read(SimpleNamespace(path=lambda p, kind=None: Path(p)), str(alone), frame=3)

    class Handler:
        state = SimpleNamespace(**dict(vars(st), resolve=lambda rel, must_exist=True: Path(rel)))

        def _json(self, obj, status=200):
            return status, obj
    status, obj = PR.get(Handler(), "properties/frames", {"path": [str(alone)], "every": ["1"]})
    assert status == 400 and obj["refused"] == "size" and "ran out of memory" in obj["error"], (status, obj)


def test_mace_animate_out_of_memory_prints_the_sentence_and_no_traceback(tmp_path):
    if not sys.platform.startswith("linux"):
        pytest.skip("RLIMIT_AS is Linux's")
    rec, _ = made(tmp_path, 1000, 1000, "cli")
    wrapper = tmp_path / "w.py"
    wrapper.write_text(textwrap.dedent(f"""
        import resource, runpy, sys
        sys.path.insert(0, {str(REPO_ROOT)!r})
        import mace.gui.animexport, mace.codes.lammps.read
        vm = next(int(x.split()[1]) for x in open("/proc/self/status") if x.startswith("VmSize:")) * 1024
        cap = vm + 300 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        sys.argv = ["mace", "animate", {str(rec)!r}, "--every", "2", "-o", {str(tmp_path / "x.gif")!r},
                    "--size", "16x16"]
        runpy.run_path({str(REPO_ROOT / "mace_cli")!r}, run_name="__main__")
    """))
    out = subprocess.run([sys.executable, str(wrapper)], capture_output=True, text=True, cwd=str(tmp_path),
                         timeout=600)
    assert "Traceback" not in out.stderr, out.stderr[-2000:]
    assert "could not be read: this machine ran out of memory" in out.stderr and out.returncode == 1, \
        (out.returncode, out.stderr[-800:])


# --- the store streams --------------------------------------------------------------------------------------------------

def _old_traj(out, facts):
    """``_traj.extxyz`` as the store wrote it before it streamed (every frame held, the thermo row by a scan)."""
    from mace.core.trajectory import frame as core_frame
    handle = extract._handle(out, None)
    ref = read.trajectory_of(handle)
    dt = read.timestep_ps(read.read_text(out.with_suffix(".lmp")))
    summary = read.thermo_series(handle)
    dumped, structs = _old_dump_frames_of(Path(ref.path))
    frames, infos = [], []
    for i, d in enumerate(dumped):
        frames.append(core_frame(ref, i, lambda _r, k: structs[k]))
        t = d["timestep"] * dt
        info = {"step": d["timestep"], "time_ps": t}
        row = next((k for k, x in enumerate(summary.time_ps) if abs(x - t) <= extract._TIME_TOL_PS), None)
        if row is not None:
            for key, series in (("energy", "potential_energy_ev"), ("temperature_k", "temperature_k")):
                if series in summary.series:
                    info[key] = summary.series[series][row]
        infos.append(info)
    dest = out.with_name("oracle.extxyz")
    read.write_extxyz(frames, dest, info_per_frame=infos)
    return dest.read_bytes()


@pytest.mark.parametrize("frames", [500, 2000])
def test_the_store_matches_each_frame_to_its_thermo_row_in_linear_work(tmp_path, monkeypatch, frames):
    import tracemalloc
    rec, _ = made(tmp_path, 100, frames, "st")
    out = rec.with_name("job.log")
    want = _old_traj(out, SimpleNamespace(calc_kind="MD", raw={}))
    tried = {"n": 0}

    def counting_abs(x):
        tried["n"] += 1
        return builtins.abs(x)
    monkeypatch.setattr(extract, "abs", counting_abs, raising=False)
    written, notes = extract.write_final_files(out, {}, SimpleNamespace(calc_kind="MD", raw={}))
    assert notes == [] and Path(written[0]).read_bytes() == want
    assert tried["n"] <= 4 * (frames + frames), tried


def test_the_store_holds_one_frame_at_a_time(tmp_path):
    import tracemalloc
    peaks = {}
    warm, _ = made(tmp_path, 100, 20, "warm")                  # first-time imports and caches outside the counts
    extract.write_final_files(warm.with_name("job.log"), {}, SimpleNamespace(calc_kind="MD", raw={}))
    for frames in (500, 2000):
        rec, _ = made(tmp_path, 100, frames, f"mem{frames}")
        out = rec.with_name("job.log")
        tracemalloc.start()
        extract.write_final_files(out, {}, SimpleNamespace(calc_kind="MD", raw={}))
        peaks[frames] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    # the log's thermo rows are held as before (linear, about 0.5 kB a row); the frames are not: each added frame may
    # add at most 4 kB to the peak (held whole, one of these frames is about 90 kB)
    assert (peaks[2000] - peaks[500]) / 1500 <= 4096, peaks


def test_rounded_log_times_choose_the_rows_today_chooses(tmp_path):
    times = [k * 1.0 for k in range(40)]
    times[7] = 7.0 + 0.5e-9                         # within the tolerance of two frames' times? of one only
    times[8] = 7.0 - 0.4e-9                         # a second row within 1e-9 of frame 7's time: the first wins
    rec, _ = made(tmp_path, 10, 40, "round", times=times)
    out = rec.with_name("job.log")
    want = _old_traj(out, SimpleNamespace(calc_kind="MD", raw={}))
    written, _ = extract.write_final_files(out, {}, SimpleNamespace(calc_kind="MD", raw={}))
    assert Path(written[0]).read_bytes() == want


# --- the symmetry of a large dump frame ---------------------------------------------------------------------------------

def test_a_large_dump_frame_is_shown_without_its_symmetry_and_offers_it(tmp_path, monkeypatch):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    st = _state(tmp_path)
    rec, alone = made(tmp_path, 100, 5, "sym")
    calls = {"n": 0}
    real = structures.symmetry

    def counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)
    monkeypatch.setattr(structures, "symmetry", counted)
    monkeypatch.setattr(structures, "FRAME_SYMMETRY_MAX", 50, raising=False)
    for p in (rec, alone):
        sym = structures.read_structure(p)["symmetry"]
        assert sym.get("not_computed") is True and "100 atoms" in sym.get("note", ""), sym
    got = PR.frames_view(st, rec, every=1, shape="structure")
    assert all(s["symmetry"].get("not_computed") for s in got["structures"])
    assert calls["n"] == 0, calls
    # a structure file that is not a trajectory frame keeps its symmetry
    xyz = tmp_path / "one.xyz"
    s = structures.read_structure(rec)
    xyz.write_text("%d\n\n" % len(s["numbers"]) + "".join("Ar %r %r %r\n" % tuple(c) for c in s["cart"]))
    structures.read_structure(xyz)
    assert calls["n"] == 1


# --- a reply too large: auto thins by atoms too; an Every over the setting is refused ------------------------------------

def test_auto_thins_by_atom_positions_and_counts_the_last_frame(tmp_path, monkeypatch):
    st = _state(tmp_path)
    rec, _ = made(tmp_path, 100, 11, "auto")
    monkeypatch.setattr(PR, "ATOM_FRAMES_SHOWN", 300, raising=False)
    got = PR.frames_view(st, rec, every="auto")
    labels = [f["label"].split(" · ")[0] for f in got["frames"]]
    assert got["every"] == 5 and labels == ["Frame 1 of 11", "Frame 6 of 11", "Frame 11 of 11"], (got["every"], labels)


def test_an_every_over_the_setting_is_refused_before_a_frame_is_read(tmp_path, monkeypatch, counts):
    conf = tmp_path / "conf"
    (conf / "mace").mkdir(parents=True)
    (conf / "mace" / "gui.json").write_text(json.dumps({"version": 2, "settings": {"files.maxAtomFrames": 100000}}))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(conf))
    st = _state(tmp_path)
    rec, _ = made(tmp_path, 100, 1001, "every")

    class Handler:
        state = SimpleNamespace(**dict(vars(st), resolve=lambda rel, must_exist=True: Path(rel)))

        def _json(self, obj, status=200):
            return status, obj
    _reset(counts)
    status, obj = PR.get(Handler(), "properties/frames", {"path": [str(rec)], "every": ["1"]})
    assert status == 400 and obj.get("refused") == "size", (status, str(obj)[:300])
    assert obj["error"] == ("Every 1 would send 1,001 frames of 100 atoms (100,100 atom positions), more than the "
                            "100,000 set in Settings › Files › Frames sent at once. Every 2 or more fits.")
    assert counts["parsed"] == 0
    status, obj = PR.get(Handler(), "properties/frames", {"path": [str(rec)], "every": ["2"]})
    assert status == 200 and len(obj["frames"]) == 501
