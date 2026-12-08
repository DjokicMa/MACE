"""U-213 through the real `mace gui`: a magnetic CIF's moments reach the structure payload (`moments`, one signed
number per atom in muB, only when an atom has one), the editor's session reads them, and the session's payload after
an edit still carries them; a file without moments has no such key."""
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("ase")
pytest.importorskip("spglib")

DATA = Path(__file__).resolve().parents[1] / "data" / "mcif"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("r1moments")
    root = tmp / "demo"
    (root / "structures").mkdir(parents=True)
    shutil.copy(H.EXAMPLES / "structures" / "MgO.cif", root / "structures" / "MgO.cif")
    shutil.copy(DATA / "NiO_afm_R-3m.mcif", root / "structures" / "NiO_afm_R-3m.mcif")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    yield base
    proc.terminate()
    proc.wait(timeout=15)


NIO = [1.9, 1.9, 1.9, -1.9, -1.9, -1.9] + [0.0] * 6


def test_a_magnetic_cif_payload_carries_its_moments(served):
    st, _, s = U.req(served, "api/structure?path=structures/NiO_afm_R-3m.mcif")
    assert st == 200, s
    assert s["symbols"] == ["Ni"] * 6 + ["O"] * 6, s["symbols"]
    assert s.get("moments") == NIO, s.get("moments")


def test_a_file_without_moments_has_no_key(served):
    st, _, s = U.req(served, "api/structure?path=structures/MgO.cif")
    assert st == 200 and "moments" not in s, sorted(s)


def test_the_session_keeps_the_moments_after_an_edit(served):
    s = U.req(served, "api/structure?path=structures/NiO_afm_R-3m.mcif")[2]
    st, _, o = U.post(served, "api/edit/open", {"path": "structures/NiO_afm_R-3m.mcif", "expected": s["file"]})
    assert st == 200, o
    assert o.get("moments") == NIO, o.get("moments")
    st, _, o2 = U.post(served, "api/edit/op", {"session": o["session"], "base_rev": o["rev"], "op": "delete",
                                               "args": {"indices": [11]}})
    assert st == 200, o2
    assert o2.get("moments") == NIO[:11], o2.get("moments")
    st, _, o3 = U.post(served, "api/edit/op", {"session": o["session"], "base_rev": o2["rev"], "op": "delete",
                                               "args": {"indices": [0, 1, 2, 3, 4, 5]}})
    assert st == 200 and "moments" not in o3, sorted(o3)
