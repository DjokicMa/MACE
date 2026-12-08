"""GUI Setup's Save at a CIF the converter refuses writes the P1 deck the preview shows (round 267, ruling 1d).

Where ``mace convert`` refuses the file as it is (a chain in P m, No. 6: "space group 6 has no unambiguous POLYMER
group"), the preview is the cell written without symmetry (P1) with one line saying why. Save then writes that P1 deck
too: the copy of the CIF in its own folder is the P1 cell the preview was made from, so the deck "Write decks now"
writes and the deck the printed command writes typed by hand are the preview, byte for byte, and Save's answer and the
command's output carry the line. At the detected start the settings file holds no dimensionality (DIM1, S-39).
"""
import json
import shlex
import shutil

import pytest

import guiharness as H
import p4util as U
import setup_routes as R
from test_builder_decks import wait_task

pytestmark = pytest.mark.gui
pytest.importorskip("ase")
pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")

CHAIN = H.REPO_ROOT / "tests" / "data" / "whole" / "chain_sym.cif"
PATH = "pm/chain_sym.cif"
WHY = "space group 6 has no unambiguous POLYMER group"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("r267_save_p1")
    root = tmp / "root"
    (root / "pm").mkdir(parents=True)
    shutil.copyfile(CHAIN, root / PATH)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    yield root, base
    proc.terminate()
    proc.wait(timeout=15)


def _run(base, answers):
    st, _, r = U.post(base, "api/setup/run", {"source": {"path": PATH}, "calc_type": "OPT", "answers": answers,
                                              "patches": {}, "preview": True, "wait": 300}, timeout=400)
    assert st == 200, r
    assert r.get("deck"), (r.get("refused") or r.get("log") or "")[:2000]
    said = [p["message"] for p in r.get("problems") or [] if p["message"].startswith("mace convert does not write")]
    assert len(said) == 1 and WHY in said[0], r.get("problems")
    return r, said[0]


def _save(base, r, **extra):
    """Save as the page posts it: the run's settings file, no answers."""
    st, _, s = U.post(base, "api/setup/save", {"source": {"path": PATH}, "calc_type": "OPT", "json_text": r["json_text"],
                                               "layout": "own", "overwrite": True, **extra}, timeout=400)
    if st == 202:
        st, _, s = wait_task(base, s, timeout=300)
    return st, s


@pytest.mark.parametrize("answers", [{}, {"dimensionality": "POLYMER"}], ids=["start", "chosen"])
def test_save_writes_the_p1_deck_the_preview_shows_and_says_why(served, tmp_path, answers):
    root, base = served
    r, line = _run(base, answers)
    # Save, then its printed command typed by hand on the folder as Save left it
    st, s = _save(base, r)
    assert st == 200, s
    assert s.get("warning") == line, s
    saved = json.loads((root / s["json"]).read_text())
    if not answers:
        assert "dimensionality" not in saved, (root / s["json"]).read_text()[:400]
    argv = shlex.split(s["command"])
    g = tmp_path / "g"
    shutil.copytree(root, g)
    out = g / argv[argv.index("--output_dir") + 1]
    for old in out.glob("*.d12"):
        old.unlink()
    R.run_printed(argv, g)
    made = sorted(x.name for x in out.glob("*.d12"))
    assert made == [r["deck_name"]], (made, r["deck_name"])
    assert (out / made[0]).read_text() == r["deck"]
    # Write decks now: the same deck in the folder, the line in its answer and first in the command's output
    st, w = _save(base, r, write_decks=True)
    assert st == 200 and w.get("code") == 0, w
    decks = [x for x in w["written"] if x.endswith(".d12")]
    assert decks == [f"{argv[argv.index('--output_dir') + 1]}/{r['deck_name']}"], w["written"]
    assert (root / decks[0]).read_text() == r["deck"]
    assert w.get("warning") == line and w["log"].splitlines()[0] == line, (w.get("warning"), w["log"][:600])


def test_in_place_save_of_a_refused_file_says_why(served):
    _root, base = served
    r, line = _run(base, {})
    st, _, s = U.post(base, "api/setup/save", {"source": {"path": PATH}, "calc_type": "OPT", "json_text": r["json_text"],
                                               "layout": "inplace", "overwrite": True}, timeout=400)
    assert st == 400 and line in str(s), s
