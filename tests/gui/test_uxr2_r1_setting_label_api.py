"""U-216's one label through the real `mace gui`: a cell whose axes are none of the tables' settings reads
"non-standard axes", in the symmetry payload the Range panel prints ("Setting: ...") and in Transform Cell's step text
(the Builder's move, mace.builder.cell, which `mace build` prints too)."""
import json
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
    tmp = tmp_path_factory.mktemp("r1label")
    root = tmp / "demo"
    (root / "structures").mkdir(parents=True)
    shutil.copy(DATA / "NiO_afm_R-3m.mcif", root / "structures" / "NiO_afm_R-3m.mcif")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    yield base
    proc.terminate()
    proc.wait(timeout=15)


def test_the_range_panels_setting_reads_non_standard_axes(served):
    st, _, s = U.req(served, "api/structure?path=structures/NiO_afm_R-3m.mcif")
    assert st == 200, s
    sym = json.dumps(s["symmetry"])
    assert "non-standard axes" in sym and "not in the tables" not in sym, s["symmetry"]


def test_transform_cells_step_reads_non_standard_axes(served):
    s = U.req(served, "api/structure?path=structures/NiO_afm_R-3m.mcif")[2]
    st, _, o = U.post(served, "api/edit/open", {"path": "structures/NiO_afm_R-3m.mcif", "expected": s["file"]})
    assert st == 200, o
    st, _, r = U.post(served, "api/edit/op", {"session": o["session"], "base_rev": o["rev"], "op": "transform",
                                              "args": {"kind": "setting", "setting": "standard"}})
    assert st == 200, r
    assert r["op_summary"].startswith("non-standard axes -> F m -3 m"), r["op_summary"]
