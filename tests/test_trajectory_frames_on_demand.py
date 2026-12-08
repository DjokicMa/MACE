"""A trajectory's frames on demand and the comparison of two of its frames.

A LAMMPS dump that grew is indexed from its last indexed frame on; one frame, or a range, is read through the index
and the run's energies are parsed once for many requests; a timestep finds its nearest frame. Two frames of a
trajectory are compared so that the number is right or a sentence says why there is none: atoms by the dump's id,
positions as read when the dump unwraps them, else at the nearest image with its limit said, one displacement in
the shown frame's cell, each bonded pair at its minimum image. Every bound is a count (bytes read, log reads,
frames), never a clock. The made dumps are written in ``tmp_path``; each true answer is known by construction.
"""
import builtins
import json
import math
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

from mace import codes
from mace.codes.lammps import read
from mace.gui import cache as gui_cache
from mace.gui import properties_routes as PR
from mace.gui import settings as gui_settings
from mace.gui import structures
from test_long_dumps_read_by_index import _Counted, made


# --- made dumps (Ar atoms in a cube, one atom walking along x) -------------------------------------------------------

def write_dump(p, frames, cols):
    """``frames``: (timestep, [(id, (x, y, z) wrapped, (ix, iy, iz))], box length); ``cols`` the position columns
    ("x y z ix iy iz", "xu yu zu" or "x y z"); ``ids`` False writes no id column."""
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as fh:
        for ts, atoms, box in frames:
            head = "id type element" if atoms and atoms[0][0] is not None else "type element"
            fh.write(f"ITEM: TIMESTEP\n{ts}\nITEM: NUMBER OF ATOMS\n{len(atoms)}\nITEM: BOX BOUNDS pp pp pp\n"
                     + f"0 {box:.10g}\n" * 3 + f"ITEM: ATOMS {head} {cols}\n")
            for i, x, im in atoms:
                if cols == "x y z ix iy iz":
                    tail = f"{x[0]:.10g} {x[1]:.10g} {x[2]:.10g} {im[0]} {im[1]} {im[2]}"
                elif cols == "xu yu zu":
                    tail = " ".join(f"{x[c] + im[c] * box:.10g}" for c in range(3))
                else:
                    tail = f"{x[0]:.10g} {x[1]:.10g} {x[2]:.10g}"
                fh.write((f"{i} " if i is not None else "") + f"1 Ar {tail}\n")
    return p


SITES = [[1.0, 5.0, 5.0], [3.0, 2.0, 2.0], [6.0, 7.0, 3.0], [8.0, 4.0, 8.0]]


def walk(x_of, box_of=lambda f: 10.0, frames=21, sites=SITES, ids=True):
    """Atom 1's unwrapped x at frame f is ``x_of(f)``; the others stay at ``sites`` (unwrapped, Å)."""
    out = []
    for f in range(frames):
        box = box_of(f)
        atoms = []
        for k, s in enumerate(sites):
            u = list(s)
            if k == 0:
                u[0] = x_of(f)
            im = [math.floor(u[c] / box) for c in range(3)]
            atoms.append((k + 1 if ids else None, [u[c] - im[c] * box for c in range(3)], im))
        out.append((f * 1000, atoms, box))
    return out


def truth(x_of, box_of, sites, i, j):
    """The displacement of every atom from frame i to frame j by the stated definition (its move in fractions of the
    cell, carried in frame j's cell), from the unwrapped positions the dump was made from."""
    L0, L1 = box_of(i), box_of(j)
    d = []
    for k, s in enumerate(sites):
        u0, u1 = list(s), list(s)
        if k == 0:
            u0[0], u1[0] = x_of(i), x_of(j)
        d.append(float(np.linalg.norm([(u1[c] / L1 - u0[c] / L0) * L1 for c in range(3)])))
    return d


def _state(tmp_path):
    root = tmp_path.resolve()
    return SimpleNamespace(root=root, rel=lambda p: os.path.relpath(p, root),
                           resolve=lambda r, must_exist=True: root / r, parse_cache=gui_cache.ParseCache())


def cmp(st, p, i, j, **kw):
    return PR.frames_compare_view(st, p, None, i, j, **kw)


# --- a fake request handler: the route's own parsing --------------------------------------------------------------

class _Handler:
    def __init__(self, st):
        self.state, self.headers, self.sent = st, {}, []

    def _json(self, obj, status=200):
        self.sent.append((status, json.loads(json.dumps(obj))))

    def _error(self, status, msg):
        self.sent.append((status, {"error": msg}))


def ask(st, route, **query):
    h = _Handler(st)
    PR.handle(h, "GET", route, {k: [str(v)] for k, v in query.items()})
    return h.sent[-1]


@pytest.fixture
def bytes_read(monkeypatch):
    """{path: bytes} read through lammps.read's and properties_routes' ``open``."""
    seen = {}

    def counting(file, *a, **kw):
        fh = builtins.open(file, *a, **kw)
        return _Counted(fh, seen, str(file)) if str(file).endswith(".lammpstrj") else fh
    monkeypatch.setattr(read, "open", counting, raising=False)
    monkeypatch.setattr(PR, "open", counting, raising=False)
    return seen


def _frame_text(p, k):
    text = p.read_bytes()
    starts = [m.start() for m in re.finditer(rb"(?m)^ITEM: TIMESTEP$", text)]
    return text[starts[k]:starts[k + 1] if k + 1 < len(starts) else len(text)]


def _same_index(a, b):
    return (list(a.offsets), list(a.steps), list(a.natoms), a.head) == (list(b.offsets), list(b.steps),
                                                                        list(b.natoms), b.head)


def _index_entries(st, p):
    return [k for k in st.parse_cache.items if k[0] == os.path.realpath(p) and "dumpindex" in k]


# --- B1-0: a dump that grew -----------------------------------------------------------------------------------------

def test_a_dump_grown_by_one_frame_reads_its_last_frame_and_the_new_one(tmp_path, bytes_read):
    rec, _ = made(tmp_path, 100, 1000)
    st = _state(tmp_path)
    first = PR._dump_index(st, rec)
    last, size = _frame_text(rec, 999), rec.stat().st_size
    added = last.replace(b"ITEM: TIMESTEP\n999000\n", b"ITEM: TIMESTEP\n1000000\n", 1)
    with open(rec, "ab") as fh:
        fh.write(added)
    bytes_read.clear()
    grown = PR._dump_index(st, rec)
    got = bytes_read.get(str(rec), 0)
    bound = len(last) + len(added)              # the last indexed frame read again, and the appended bytes
    assert got <= bound, (got, bound, size)
    assert len(first) == 1000 and len(grown) == 1001
    assert _same_index(grown, read.dump_index(rec))
    assert len(_index_entries(st, rec)) == 1, st.parse_cache.items.keys()


@pytest.mark.parametrize("change", ["rewritten-longer", "truncated", "unchanged", "half-then-whole"])
def test_a_changed_dump_is_indexed_as_a_whole_pass_would(tmp_path, bytes_read, change):
    rec, _ = made(tmp_path, 100, 1000)
    st = _state(tmp_path)
    PR._dump_index(st, rec)
    last = _frame_text(rec, 999)
    text = rec.read_bytes()
    if change == "rewritten-longer":            # the last frame's TIMESTEP changed (a new run), the file longer
        rec.write_bytes(text[:-len(last)] + last.replace(b"\n999000\n", b"\n555000\n", 1) + last)
    elif change == "truncated":
        rec.write_bytes(text[:-len(last)])
    elif change == "half-then-whole":
        nxt = last.replace(b"\n999000\n", b"\n1000000\n", 1)
        with open(rec, "ab") as fh:
            fh.write(nxt[:len(nxt) // 2])
        assert len(PR._dump_index(st, rec)) == 1000
        with open(rec, "ab") as fh:
            fh.write(nxt[len(nxt) // 2:])
    bytes_read.clear()
    got = PR._dump_index(st, rec)
    seen = bytes_read.get(str(rec), 0)
    assert _same_index(got, read.dump_index(rec)), change
    if change == "unchanged":
        assert seen == 0
    if change == "half-then-whole":
        assert len(got) == 1001


def test_a_frame_rewritten_in_place_is_read_again_after_a_whole_new_index(tmp_path):
    rec, _ = made(tmp_path, 10, 30)
    st = _state(tmp_path)
    idx = PR._dump_index(st, rec)
    text = rec.read_bytes().replace(b"TIMESTEP\n11000\n", b"TIMESTEP\n77000\n", 1)   # same length, in place
    rec.write_bytes(text + _frame_text(rec, 29).replace(b"\n29000\n", b"\n30000\n", 1))
    recs, _ = read.dump_frames_of(rec, index=idx, at=[11])
    assert recs[0]["timestep"] == 77000 and recs[0]["count"] == 31


# --- B1-a: one frame or a range on demand ---------------------------------------------------------------------------

def test_one_frame_on_demand_is_the_open_s_frame_and_reads_one_frame(tmp_path, bytes_read):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    rec, alone = made(tmp_path, 100, 1000)
    st = _state(tmp_path)
    for p in (rec, alone):
        whole = PR.frames_view(st, p, every=1)
        opened = PR.frames_view(st, p, every="auto", shape="structure")
        assert opened["n"] == 1000 and opened["steps"] == {"first": 0, "stride": 1000}
        for k in (0, 500, 999):
            bytes_read.clear()
            got = PR.frames_view(st, p, at=k)
            assert len(got["frames"]) == 1 and got["index"] == [k] and got["n"] == 1000, (p.name, k)
            assert got["frames"][0] == whole["frames"][k]
            # one frame, and the first bytes every request reads to find the file's run (properties_routes._code_of)
            assert bytes_read.get(str(p), 0) <= 1.05 * p.stat().st_size / 1000 + codes.HEAD_BYTES, (k, bytes_read)
            shaped = PR.frames_view(st, p, at=k, shape="structure")["structures"][0]
            j = opened["index"].index(k)
            mine = {x: v for x, v in shaped.items() if x != "symmetry"}
            assert mine == {x: v for x, v in opened["structures"][j].items() if x != "symmetry"}
            assert shaped["symmetry"] == {"available": False, "note": structures.FRAME_SYMMETRY_NOTE}
        rng = PR.frames_view(st, p, at="0:1000:250")
        assert rng["index"] == [0, 250, 500, 750, 999] and rng["frames"] == PR.frames_view(st, p, every=250)["frames"]


def test_the_run_s_log_is_parsed_once_for_an_open_and_many_frames(tmp_path, monkeypatch):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    rec, _ = made(tmp_path, 100, 200)
    st = _state(tmp_path)
    log = str(rec.with_suffix(".log"))
    reads = []
    real = read.read_text
    monkeypatch.setattr(read, "read_text", lambda p: (reads.append(str(p)) if str(p) == log else None) or real(p))
    rel = os.path.relpath(rec, tmp_path)
    assert ask(st, "properties/frames", path=rel, every="auto", shape="structure")[0] == 200
    answers = [(k, ask(st, "properties/frames", path=rel, at=k, shape="structure")) for k in (3, 77, 150, 151, 199)]
    assert reads.count(log) == 1, reads         # one parse for the open and the five frames
    for k, (status, got) in answers:
        assert status == 200 and got["index"] == [k], got.get("error")
        assert got["energy_ev"][0] is not None and f"timestep {k * 1000}" in got["label"][0]


def test_a_range_over_the_setting_is_refused_before_a_frame_is_read(tmp_path, monkeypatch, bytes_read):
    rec, _ = made(tmp_path, 100, 1001)
    st = _state(tmp_path)
    monkeypatch.setattr(PR, "_setting", lambda key, default: 100_000 if key == "files.maxAtomFrames" else default)
    PR._dump_index(st, rec)
    bytes_read.clear()
    status, got = ask(st, "properties/frames", path=os.path.relpath(rec, tmp_path), at="0:1001:1")
    assert status == 400 and got["refused"] == "size"
    assert got["error"] == ("Every 1 would send 1,001 frames of 100 atoms (100,100 atom positions), more than the "
                            "100,000 set in Settings › Files › Frames sent at once. Every 2 or more fits.")
    assert bytes_read.get(str(rec), 0) == 0


def test_frames_on_demand_are_for_dumps_only(tmp_path):
    p = tmp_path / "w" / "run_traj.extxyz"
    p.parent.mkdir()
    p.write_text("".join(f"1\nLattice=\"5 0 0 0 5 0 0 0 5\" Properties=species:S:1:pos:R:3 pbc=\"T T T\"\nAr {k} 0 0\n"
                         for k in range(3)))
    status, got = ask(_state(tmp_path), "properties/frames", path="w/run_traj.extxyz", at=1)
    assert status == 400 and got["error"] == PR.ON_DEMAND_DUMPS


# --- B2 on the server: a frame by its number or its timestep ---------------------------------------------------------

def test_a_timestep_goes_to_the_nearest_frame_the_earlier_on_a_tie_the_first_of_a_restart():
    steps = list(range(0, 1001000, 1000))
    assert read.nearest_frame(steps, 776500) == 776 and read.nearest_frame(steps, 776501) == 777
    restart = [0, 1000, 2000, 3000, 2000, 3000, 4000]
    assert read.nearest_frame(restart, 2000) == 2 and read.nearest_frame(restart, 2500) == 2
    assert read.nearest_frame(restart, 4000) == 6 and read.nearest_frame(restart, 4001) is None
    assert read.nearest_frame(restart, -1) is None
    assert read.steps_summary(restart) == restart and read.steps_summary([5]) == {"first": 5, "stride": 0}


def test_go_to_by_frame_or_timestep_and_out_of_range_in_words(tmp_path):
    rec, _ = made(tmp_path, 10, 1001)
    st, rel = _state(tmp_path), os.path.relpath(rec, tmp_path)
    status, got = ask(st, "properties/frames", path=rel, step=776500)
    assert status == 200 and got["index"] == [776] and got["label"][0].startswith("Frame 777 of 1001 · timestep 776000")
    assert ask(st, "properties/frames", path=rel, at=1001) == (400, {"error": "No frame 1,002: this trajectory has "
                                                                             "frames 1 to 1,001."})
    assert ask(st, "properties/frames", path=rel, step=2000000) == (400, {"error": "No timestep 2000000: this dump has "
                                                                                    "timesteps 0 to 1000000."})
    for bad in ("1.5", "-1", ""):
        assert ask(st, "properties/frames", path=rel, at=bad)[0] == 400, bad


# --- C2: two frames compared, by the six cases ------------------------------------------------------------------------

FWD = (lambda f: 1.0 + 0.75 * f)            # atom 1 crosses the 10 Å box at frames 12 and 19 (r63)
BACK = (lambda f: 1.0 - 0.25 * f)           # atom 1 crosses backward at frame 5 (1.0 -> -0.25)


@pytest.mark.parametrize("cols", ["x y z ix iy iz", "xu yu zu"])
def test_an_unwrapped_dump_is_compared_as_read(tmp_path, cols):
    pytest.importorskip("ase")         # the comparison names its atoms by ASE's symbols
    st = _state(tmp_path)
    p = write_dump(tmp_path / "u" / "img.lammpstrj", walk(FWD), cols)
    for j, true in ((13, 9.75), (20, 15.0)):
        got = cmp(st, p, 0, j)
        assert got["comparable"] and got["unwrapped"] and got["images"] == "as_read" and got["note"] is None
        assert abs(got["max_displacement"] - true) < 1e-6, (j, got["max_displacement"])
    q = write_dump(tmp_path / "u" / "back.lammpstrj", walk(BACK), cols)
    assert abs(cmp(st, q, 0, 8)["max_displacement"] - 2.0) < 1e-6


def test_a_wrapped_dump_is_compared_at_the_nearest_image_and_says_its_limit(tmp_path):
    pytest.importorskip("ase")         # the comparison names its atoms by ASE's symbols
    st = _state(tmp_path)
    p = write_dump(tmp_path / "w" / "wrap.lammpstrj", walk(FWD), "x y z")
    got = cmp(st, p, 0, 20)
    assert got["comparable"] and not got["unwrapped"] and got["images"] == "nearest"
    assert abs(got["max_displacement"] - 5.0) < 1e-6 and got["note"] == PR.NOT_UNWRAPPED_DUMP
    assert "ix iy iz" in got["note"] and "xu yu zu" in got["note"] and "half the cell" in got["note"]
    q = write_dump(tmp_path / "w" / "back.lammpstrj", walk(BACK), "x y z")
    assert abs(cmp(st, q, 0, 8)["max_displacement"] - 2.0) < 1e-6       # the nearest image is right within its limit


def test_a_changing_cell_has_one_displacement_the_one_the_legend_names(tmp_path):
    pytest.importorskip("ase")         # the comparison names its atoms by ASE's symbols
    st = _state(tmp_path)
    box = (lambda f: 10.0 * 1.01 ** f)
    p = write_dump(tmp_path / "n" / "npt.lammpstrj", walk(FWD, box), "x y z ix iy iz")
    for j in (13, 20):
        got = cmp(st, p, 0, j)
        d = truth(FWD, box, SITES, 0, j)
        assert got["cell_changed"] and got["definition"] == PR.DISPLACEMENT_DEFINITION == "current cell"
        assert abs(got["max_displacement"] - max(d)) < 1e-6, (j, got["max_displacement"], max(d))
        assert abs(got["rms_displacement"] - math.sqrt(sum(x * x for x in d) / len(d))) < 1e-6
        assert "max_displacement_cart" not in got and "displacements" not in got and "before_cart" not in got


def test_a_bonded_pair_is_measured_at_its_minimum_image_in_the_shown_frame(tmp_path):
    pytest.importorskip("ase")         # the comparison names its atoms by ASE's symbols
    st = _state(tmp_path)
    sites = [[3.0, 5.0, 5.0], [5.0, 5.0, 5.0], [8.0, 1.0, 1.0], [8.0, 8.0, 8.0]]
    for cols in ("x y z ix iy iz", "x y z"):
        p = write_dump(tmp_path / "b" / f"{len(cols)}.lammpstrj", walk(lambda f: 3.0 + 0.75 * f, sites=sites), cols)
        got = cmp(st, p, 0, 20)                 # atom 1 at 18.0 (8.0 in the box): 3.0 Å from atom 2 at 5.0
        row = [r for r in got["bonds"] if sorted(r["example"]) == [1, 2]]
        assert row and abs(row[0]["before"] - 2.0) < 1e-6 and abs(row[0]["after"] - 3.0) < 1e-6, (cols, got["bonds"])


def test_frames_of_other_atoms_have_a_sentence_and_no_number(tmp_path):
    st = _state(tmp_path)
    fewer = walk(FWD)
    fewer[3] = (fewer[3][0], fewer[3][1][:3], fewer[3][2])
    p = write_dump(tmp_path / "o" / "count.lammpstrj", fewer, "x y z ix iy iz")
    got = cmp(st, p, 0, 3)
    assert got == {"i": 0, "j": 3, "unwrapped": True, "definition": "current cell", "comparable": False,
                   "note": "Frame 4 has 3 atoms and the reference 4: the comparison needs the same atoms."}
    swapped = walk(FWD)
    swapped[3] = (swapped[3][0], swapped[3][1][:3] + [(5, swapped[3][1][3][1], swapped[3][1][3][2])], swapped[3][2])
    q = write_dump(tmp_path / "o" / "swap.lammpstrj", swapped, "x y z ix iy iz")
    got = cmp(st, q, 0, 3)
    assert not got["comparable"] and got["note"] == ("Frame 4 holds other atoms than the reference (frame 1): the "
                                                     "comparison needs the same atoms.")
    assert "max_displacement" not in got and "bonds" not in got


def test_a_dump_without_ids_opens_and_says_why_it_is_not_compared(tmp_path):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    st = _state(tmp_path)
    p = write_dump(tmp_path / "i" / "noid.lammpstrj", walk(FWD, ids=False), "x y z ix iy iz")
    opened = PR.frames_view(st, p, every="auto", shape="structure")
    assert len(opened["structures"]) == 21
    got = cmp(st, p, 0, 20)
    assert not got["comparable"] and got["note"] == PR.NO_IDS and "dump_modify sort id" in got["note"]


def test_symmetry_is_compared_only_up_to_the_setting(tmp_path, monkeypatch):
    pytest.importorskip("ase")         # the comparison names its atoms by ASE's symbols
    st = _state(tmp_path)
    p = write_dump(tmp_path / "s" / "img.lammpstrj", walk(FWD), "x y z ix iy iz")
    got = cmp(st, p, 0, 20, sym=True)
    assert set(got["symmetry_change"]) == {"before", "after"}
    monkeypatch.setattr(structures, "frame_symmetry_max", lambda: 2)
    got = cmp(st, p, 0, 20, sym=True)
    assert "symmetry_change" not in got and got["symmetry_note"].startswith("Not computed for a trajectory frame of 4")


def test_a_stored_run_and_its_traj_extxyz_compare_as_their_reader_unwrapped_them(tmp_path):
    pytest.importorskip("ase")         # the comparison names its atoms by ASE's symbols
    from test_codes_lammps_read import assemble
    from mace.codes.lammps import extract
    from mace.database.materials import MaterialDatabase
    log = assemble("h5-hBN-md", tmp_path / "hbn")
    dump = log.with_suffix(".lammpstrj")
    lines = dump.read_text().splitlines(True)
    last = max(i for i, x in enumerate(lines) if x.strip() == "ITEM: TIMESTEP")
    cols = lines[last + 8].split()[2:]
    vals = lines[last + 9].split()
    vals[cols.index("ix")] = str(int(vals[cols.index("ix")]) + 1)          # atom 1 crosses the box at the end
    lines[last + 9] = " ".join(vals) + "\n"
    dump.write_text("".join(lines))
    recs, structs = read.dump_frames_of(dump)
    n = len(recs)
    oracle = structures.compare(
        *({"cell": PR._compare_cell(s.lattice, s.pbc), "cart": [list(x) for x in s.positions],
           "numbers": list(s.numbers), "pbc": list(s.pbc)} for s in (structs[0], structs[-1])),
        images="as_read")["max_displacement"]
    st = _state(tmp_path)
    got = cmp(st, dump, 0, n - 1)
    assert got["unwrapped"] and abs(got["max_displacement"] - oracle) < 1e-6 and oracle > 5.0
    db = MaterialDatabase(str(tmp_path / "materials.db"), str(tmp_path / "structures.db"))
    mid = json.loads(log.with_suffix(".mace.json").read_text())["material_id"]
    db.create_material(mid, "X")
    cid = db.create_calculation(mid, read.Run(log).kind, input_file=str(log.with_suffix(".lmp")),
                                work_dir=str(log.parent))
    extract.store(db, log, calc_id=cid)
    stored = PR.frames_compare_view(st, tmp_path / "materials.db", "materials.db", 0, n - 1, calc_id=cid)
    assert stored["unwrapped"] and abs(stored["max_displacement"] - oracle) < 1e-6
    xyz = PR.frames_compare_view(st, log.with_name(log.stem + "_traj.extxyz"), None, 0, n - 1)
    assert xyz["unwrapped"] and abs(xyz["max_displacement"] - oracle) < 1e-6


def test_compare_s_default_is_unchanged_and_a_wrap_across_the_cell_is_no_move():
    pytest.importorskip("ase")         # the comparison names its atoms by ASE's symbols
    a = {"cell": [[5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0]], "frac": [[0.99, 0.5, 0.5], [0.2, 0.2, 0.2]],
         "cart": [[4.95, 2.5, 2.5], [1.0, 1.0, 1.0]], "numbers": [11, 17], "pbc": [True, True, True]}
    b = {**a, "frac": [[0.01, 0.5, 0.5], [0.2, 0.2, 0.2]], "cart": [[0.05, 2.5, 2.5], [1.0, 1.0, 1.0]]}
    assert structures.compare(a, b) == structures.compare(a, b, images="nearest", bonds="carried")
    got = structures.compare_payloads(a, b)
    assert abs(got["max_displacement"] - 0.1) < 1e-9, got["max_displacement"]
    with pytest.raises(ValueError):
        structures.compare(a, b, images="unwrapped")


# --- the settings of a trajectory's Play --------------------------------------------------------------------------------

def test_the_trajectory_settings_refuse_a_value_outside_their_list_with_a_sentence():
    assert gui_settings.check("trajectory.playSpeed", 8) is None and gui_settings.check("trajectory.playSpeed", 0.25) is None
    assert gui_settings.check("trajectory.playSpeed", 3) == ("must be one of 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, "
                                                             "256, 512, 1024")
    assert gui_settings.check("trajectory.reference", "this") == "must be one of first, last"
    assert gui_settings.check("trajectory.playArrowsAtoms", 1000) is None
    assert gui_settings.check("trajectory.playArrowsAtoms", -1) == "must be a number from 0 to 1e+07"
    assert gui_settings.check("trajectory.prefetchFrames", 0) == "must be a number from 1 to 1000"


# --- what the page compares two frames by ---------------------------------------------------------------------------------

def test_each_frame_of_a_dump_carries_the_key_of_its_atom_ids(tmp_path):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    st = _state(tmp_path)
    swapped = walk(FWD)
    swapped[3] = (swapped[3][0], swapped[3][1][:3] + [(5, swapped[3][1][3][1], swapped[3][1][3][2])], swapped[3][2])
    p = write_dump(tmp_path / "k" / "swap.lammpstrj", swapped, "x y z ix iy iz")
    opened = PR.frames_view(st, p, every=1, shape="structure")
    keys = [s["atom_ids"] for s in opened["structures"]]
    assert len(keys) == 21 and len(set(keys[:3] + keys[4:])) == 1 and keys[3] != keys[0], keys
    assert keys[0] == read.atom_ids_key({1: 0, 2: 0, 3: 0, 4: 0}) and keys[3] == read.atom_ids_key({5: 0, 1: 0, 3: 0, 2: 0})
    for at, want in (("3", [keys[3]]), ("0:21:5", [keys[k] for k in (0, 5, 10, 15, 20)])):
        assert [s["atom_ids"] for s in PR.frames_view(st, p, at=at, shape="structure")["structures"]] == want, at
    # the player's frames and the open without its structures are as they were: no key
    assert "atom_ids" not in json.dumps(PR.frames_view(st, p, every=1))
    q = write_dump(tmp_path / "k" / "noid.lammpstrj", walk(FWD, ids=False), "x y z ix iy iz")
    assert {s["atom_ids"] for s in PR.frames_view(st, q, every="auto", shape="structure")["structures"]} == {False}
    assert PR.frames_view(st, q, at="4", shape="structure")["structures"][0]["atom_ids"] is False


def test_the_page_says_the_route_s_sentences_word_for_word():
    """js/lazy/traj_cmp.js builds the comparison in the page and says why two frames have none in the route's words
    (its numbers written by the page with thousands separators, as the route's {:,}), and FREQ's for the arrows."""
    from pathlib import Path
    static = Path(__file__).resolve().parents[1] / "mace" / "gui" / "static" / "js"
    page = (static / "lazy" / "traj_cmp.js").read_text(encoding="utf-8")
    said = dict(re.findall(r'^  (\w+): "(.*)",$', page.split("const SAY = {", 1)[1].split("};", 1)[0], re.M))
    route = {"notUnwrappedDump": PR.NOT_UNWRAPPED_DUMP, "notUnwrapped": PR.NOT_UNWRAPPED, "noIds": PR.NO_IDS,
             "otherCount": PR.OTHER_COUNT.replace(":,}", "}"), "otherAtoms": PR.OTHER_ATOMS.replace(":,}", "}")}
    assert {k: said[k] for k in route} == route
    assert said["arrows"] in (static / "docs" / "freq.js").read_text(encoding="utf-8")
