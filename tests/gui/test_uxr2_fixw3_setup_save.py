"""GUI Setup's Save at a CIF's detected start writes no detected kind (S-39, U3-V1-4 (a)).

A CIF that starts as a slab, chain or molecule takes Setup's own route for that kind (the start is the kind chosen by
hand: ``test_uxr2_fixw3_setup_start.py``), but a detected value is never saved: the options file Save writes holds no
``dimensionality``, so ``mace convert --batch`` detects each CIF's own kind when it runs. With Save's "In place"
layout the printed command converts the CIF's whole folder: a 3D CIF beside the slab is still written as a 3D crystal
(it was refused as a SLAB when the slab's detected kind was saved).
"""
import json
import shutil

import pytest

import guiharness as H
import p4util as U
import setup_routes as R

pytestmark = pytest.mark.gui
pytest.importorskip("ase")
pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")

DATA = H.REPO_ROOT / "tests" / "data"
HBN = H.REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fixw3_save")
    root = H.examples_copy(tmp)
    for d, files in (("ip", (HBN, root / "structures" / "MgO.cif")), ("chain", (DATA / "whole" / "chain_sym.cif",)),
                     ("water", (DATA / "whole" / "water_neg.cif",))):
        (root / d).mkdir()
        for f in files:
            shutil.copyfile(f, root / d / f.name)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    yield root, base
    proc.terminate()
    proc.wait(timeout=15)


def _save(base, path, layout):
    """Setup at the file's start, then Save as the page posts it (the run's settings file, no answers)."""
    st, _, r = U.post(base, "api/setup/run", {"source": {"path": path}, "calc_type": "OPT", "answers": {}, "patches": {},
                                              "preview": True, "wait": 300}, timeout=400)
    assert st == 200 and r.get("json_text"), r
    st, _, s = U.post(base, "api/setup/save", {"source": {"path": path}, "calc_type": "OPT", "json_text": r["json_text"],
                                               "layout": layout, "overwrite": True}, timeout=400)
    assert st == 200, s
    return s


def test_in_place_save_at_a_slab_s_start_saves_no_kind_and_keeps_a_3d_neighbor(served):
    root, base = served
    s = _save(base, "ip/hBN.cif", "inplace")
    assert "dimensionality" not in json.loads((root / s["json"]).read_text()), (root / s["json"]).read_text()[:400]
    r = R.run_printed(["mace", *s["argv"]], root)
    decks = {d.name.split("_")[0]: d.read_text().splitlines()[1] for d in (root / "ip").rglob("*.d12")}
    assert decks == {"hBN": "SLAB", "MgO": "CRYSTAL"}, (decks, (r.stdout + r.stderr)[-3000:])


@pytest.mark.parametrize("path", ["chain/chain_sym.cif", "water/water_neg.cif"])
def test_save_at_a_chain_s_or_molecule_s_start_saves_no_kind(served, path):
    root, base = served
    s = _save(base, path, "own")
    assert "dimensionality" not in json.loads((root / s["json"]).read_text()), (root / s["json"]).read_text()[:400]
