"""A LAMMPS dump frame shown on demand is built by its columns: the same structure, the same answer.

``read.dump_frames_of(..., columns=True)`` builds the structure of a frame ``dump_frames`` parsed (every row with
every column its ATOMS line names) from its columns with numpy, the sums made in the order the per-atom code makes
them; any other frame is built as before. ``animexport.dump_doc``
hands the structures it built to the frame route, which makes the payload from them instead of building them again.
Every check here compares with the per-atom reader on the same made dump: equal structures, equal errors, the
route's answer equal byte for byte.
"""
import json
import os
import re

import pytest

from mace.codes.lammps import read
from mace.gui import animexport
from mace.gui import properties_routes as PR
from test_long_dumps_read_by_index import made
from test_trajectory_frames_on_demand import _state

IMAGES = re.compile(r"(?m)^(\d*[05] 1 Ar \S+ \S+ \S+) 0 0 0$")


def _edit(p, fn):
    p.write_text(fn(p.read_text()))


def _both(p, ks):
    """(frames, structures) by the per-atom code and by the columns, or the error each raised."""
    out = []
    for columns in (False, True):
        try:
            out.append(read.dump_frames_of(p, at=ks, columns=columns))
        except Exception as exc:  # the error is the answer to compare
            out.append((type(exc).__name__, str(exc)))
    return out


@pytest.fixture(scope="module")
def dumps(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cols")
    got = {}
    rec, alone = made(tmp, 60, 5, name="cube")
    got.update(rec=rec, alone=alone)
    rec, alone = made(tmp, 60, 5, name="tri", triclinic=True)
    for p in (rec, alone):
        _edit(p, lambda t: IMAGES.sub(r"\1 1 -1 2", t))
    got.update(tri_rec=rec, tri_alone=alone)
    rec, alone = made(tmp, 60, 5, name="xu")
    _edit(alone, lambda t: t.replace("element x y z ix iy iz", "element xu yu zu ix iy iz"))
    got.update(xu_alone=alone)
    rec, alone = made(tmp, 60, 5, name="noid")
    for p in (rec, alone):
        _edit(p, lambda t: re.sub(r"(?m)^\d+ 1 Ar ", "1 Ar ", t).replace("ATOMS id type element", "ATOMS type element"))
    got.update(noid_rec=rec, noid_alone=alone)
    return tmp, got


@pytest.mark.parametrize("name", ["rec", "alone", "tri_rec", "tri_alone", "xu_alone", "noid_rec", "noid_alone"])
def test_a_regular_frame_built_by_its_columns_is_the_same_structure(dumps, name):
    p = dumps[1][name]
    (f0, s0), (f1, s1) = _both(p, [0, 2, 4])
    assert s1 == s0 and f1 == f0
    run = read.dump_run(p)
    for f, s in zip(f1, s1):
        built = read._columns_structure(run, f) if f.get("record") is not False else \
            read._columns_structure_alone(f, read.dump_pbc(read.dump_head(p)))
        assert built is not None and built == s


VARIANTS = {
    "a row of another length": lambda t: re.sub(r"(?m)^(7 1 Ar .*)$", r"\1 9", t),
    "an id twice": lambda t: re.sub(r"(?m)^8 1 Ar", "7 1 Ar", t),
    "a row short of its last image flag": lambda t: re.sub(r"(?m)^(7 1 Ar \S+ \S+ \S+ \S+ \S+) \S+$", r"\1", t),
    "an id that is no whole number": lambda t: re.sub(r"(?m)^9 1 Ar", "9.0 1 Ar", t),
    "a name that is no element": lambda t: re.sub(r"(?m)^9 1 Ar", "9 1 Xx", t),
    "no element column": lambda t: re.sub(r"(?m)^(\d+) 1 Ar ", r"\1 1 ", t).replace("id type element", "id type"),
    "a type the record does not map": lambda t: re.sub(r"(?m)^9 1 Ar", "9 3 Ar", t),
    "no x column": lambda t: t.replace("element x y z ix iy iz", "element xs ys zs ix iy iz"),
}


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_any_other_frame_is_read_as_before(tmp_path, variant):
    rec, alone = made(tmp_path, 30, 4, name="v")
    for p in (rec, alone):
        _edit(p, VARIANTS[variant])
        old, new = _both(p, [0, 3])
        if isinstance(old, tuple) and isinstance(old[0], str):
            assert new == old
        else:
            assert new[1] == old[1]


@pytest.mark.parametrize("name", ["rec", "alone", "tri_rec", "tri_alone", "noid_alone"])
def test_the_frame_route_answers_byte_for_byte_as_the_per_atom_reader(dumps, name, monkeypatch):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    from mace.gui.server import _json_default
    tmp, got = dumps
    rel = os.path.relpath(got[name], tmp.resolve())

    def answers():
        out = []
        for q in ({"at": "2", "shape": "structure"}, {"at": "0:5:2", "shape": "structure"}, {"at": "4"},
                  {"step": "3000", "shape": "structure"}, {"every": "1"}):
            sent = []

            class H:
                state, headers = _state(tmp), {}

                def _json(self, obj, status=200):
                    sent.append((status, json.dumps(obj, default=_json_default).encode()))

                def _error(self, status, msg):
                    sent.append((status, msg))
            PR.handle(H(), "GET", "properties/frames", {"path": [rel], **{k: [v] for k, v in q.items()}})
            out.append(sent[-1])
        return out

    now = answers()
    plain = read.dump_frames_of
    monkeypatch.setattr(read, "dump_frames_of", lambda *a, **kw: plain(*a, **{**kw, "columns": False}))
    monkeypatch.setattr(PR, "_payloads_on_demand", lambda frames, n, built=None, f=PR._payloads_on_demand: f(frames, n))
    assert all(s == 200 for s, _ in now)
    assert answers() == now


def test_the_payload_is_made_from_the_structures_the_reader_built(dumps):
    pytest.importorskip("ase")         # the viewer's payload of a structure is built with ASE
    tmp, got = dumps
    p = got["tri_rec"]
    built = []
    doc = animexport.dump_doc(p, 1, read.dump_index(p), at=[1, 3], structures=built)
    assert len(built) == len(doc["frames"]) == 2
    again = PR._payloads_on_demand(doc["frames"], str(p))
    assert json.dumps(PR._payloads_on_demand(doc["frames"], str(p), built)) == json.dumps(again)
