"""A trajectory's frames on demand and the comparison of two frames, through the server (no browser).

A made LAMMPS dump of four Ar atoms in a 10 Å box, atom 1 walking +0.75 Å a frame across the box, with image flags
(``img``) and without (``wrap``); its frames asked one at a time, by a range and by a timestep, and two of its
frames compared, as the Timeline asks them."""
import sys

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("ase")          # the payloads and the comparison are built with ASE
sys.path[:0] = [str(H.REPO_ROOT), str(H.REPO_ROOT / "tests")]
from test_trajectory_frames_on_demand import FWD, walk, write_dump  # noqa: E402

from mace.gui import properties_routes as PR  # noqa: E402


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("trj2")
    root = tmp / "root"
    for cols, name in (("x y z ix iy iz", "img"), ("x y z", "wrap")):
        write_dump(root / "md" / f"{name}.lammpstrj", walk(FWD), cols)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1")
    yield base
    proc.terminate()
    proc.wait(timeout=15)


def test_one_frame_a_range_and_a_timestep_through_the_route(served):
    st, _, got = U.req(served, "api/properties/frames?path=md/img.lammpstrj&every=auto&shape=structure")
    assert st == 200 and got["n"] == 21 and got["steps"] == {"first": 0, "stride": 1000} and got["unwrapped"] is True
    st, _, got = U.req(served, "api/properties/frames?path=md/img.lammpstrj&at=13&shape=structure")
    assert st == 200 and got["index"] == [13] and len(got["structures"]) == 1
    assert got["label"] == ["Frame 14 of 21 · timestep 13000"]
    st, _, got = U.req(served, "api/properties/frames?path=md/img.lammpstrj&at=0:21:10")
    assert st == 200 and got["index"] == [0, 10, 20]
    st, _, got = U.req(served, "api/properties/frames?path=md/img.lammpstrj&step=12500")
    assert st == 200 and got["index"] == [12]
    st, _, got = U.req(served, "api/properties/frames?path=md/img.lammpstrj&at=21")
    assert st == 400 and got["error"] == "No frame 22: this trajectory has frames 1 to 21."


def test_two_frames_compared_through_the_route(served):
    st, _, got = U.req(served, "api/properties/frames/compare?path=md/img.lammpstrj&i=0&j=20&sym=1")
    assert st == 200 and got["comparable"] and abs(got["max_displacement"] - 15.0) < 1e-6
    assert set(got["symmetry_change"]) == {"before", "after"} and "displacements" not in got
    st, _, got = U.req(served, "api/properties/frames/compare?path=md/wrap.lammpstrj&i=0&j=20")
    assert st == 200 and abs(got["max_displacement"] - 5.0) < 1e-6 and got["note"] == PR.NOT_UNWRAPPED_DUMP
    st, _, got = U.req(served, "api/properties/frames/compare?path=md/img.lammpstrj&i=0&j=21")
    assert st == 400 and got["error"] == "No frame 22: this trajectory has frames 1 to 21."
