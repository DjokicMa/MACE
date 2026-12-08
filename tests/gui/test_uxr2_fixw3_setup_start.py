"""GUI Setup at a CIF's detected start is Setup at that kind chosen by hand (S-39, U3-V1-3).

The dimensionality row starts at the kind ``mace convert`` detects from the CIF's vacuum (DIM1). Chosen by hand, a
slab, chain or molecule takes Setup's own route for it (``server._setup_low_dim``: the cell oriented the way the deck
writer needs, in P1, with that kind's rows); the start must take the same route, so the form, its rows and the
preview at start are those of the kind chosen by hand: hBN's "Other questions" rows, the water molecule's rejoin
rows, and a deck for a chain in P m (No. 6), which the CLI's own route on the CIF as it is refuses ("space group 6
has no unambiguous POLYMER group"). A 3D file starts as it did. Each expectation is the hand-chosen run's answer
from the same server, never retyped.
"""
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("ase")
pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")

DATA = H.REPO_ROOT / "tests" / "data"
HBN = H.REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
CASES = [("start/hBN.cif", "SLAB"), ("start/chain_sym.cif", "POLYMER"), ("start/water_neg.cif", "MOLECULE"),
         ("structures/MgO.cif", "CRYSTAL")]


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fixw3_start")
    root = H.examples_copy(tmp)
    d = root / "start"
    d.mkdir()
    shutil.copyfile(HBN, d / "hBN.cif")
    shutil.copyfile(DATA / "whole" / "chain_sym.cif", d / "chain_sym.cif")
    shutil.copyfile(DATA / "whole" / "water_neg.cif", d / "water_neg.cif")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    yield root, base
    proc.terminate()
    proc.wait(timeout=15)


def _run(base, path, calc, answers):
    st, _, r = U.post(base, "api/setup/run", {"source": {"path": path}, "calc_type": calc, "answers": answers,
                                              "patches": {}, "preview": True, "wait": 300}, timeout=400)
    assert st == 200, r
    return r


def _rows(r):
    """Every row of the form as the pane lists it: id, section and the value it shows."""
    return [(f["id"], f.get("section"), f.get("value")) for f in r.get("form") or []]


@pytest.mark.parametrize("calc", ["OPT", "SP"])
@pytest.mark.parametrize("path,kind", CASES)
def test_the_detected_start_is_the_kind_chosen_by_hand(served, path, kind, calc):
    _root, base = served
    hand = _run(base, path, calc, {"dimensionality": kind})
    assert hand.get("deck"), (hand.get("refused") or hand.get("error") or "")[:2000]
    start = _run(base, path, calc, {})
    assert start.get("deck"), (start.get("refused") or start.get("error") or "")[:2000]
    assert kind in [x.strip() for x in start["deck"].splitlines()[:4]], start["deck"][:300]
    assert start["deck_name"] == hand["deck_name"]
    assert start["deck"] == hand["deck"]
    assert _rows(start) == _rows(hand)
    assert [p.get("message") for p in start.get("problems") or []] == [p.get("message") for p in hand.get("problems") or []]
    assert start.get("source_label") == hand.get("source_label")
