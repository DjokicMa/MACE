"""GUI Setup's preview at a slab, chain or molecule CIF is the deck Save writes (round 267, ruling 1d; U3-V1-4 (b)).

The preview shows the command line's own deck whenever the converter writes one, and falls back to Setup's P1 cell
only where it refuses. So at a CIF that starts as a slab, chain or molecule, the preview is the file Save's printed
command writes, byte for byte, and the deck ``mace convert`` writes typed by hand with every question at its default.
Where the converter refuses the file (a chain in P m, No. 6), the preview is the P1 deck and the pane's answer says
why in one line: the converter's own refusal, then that the cell is written without symmetry.
"""
import shlex
import shutil

import pytest

import guiharness as H
import p4util as U
import setup_routes as R

pytestmark = pytest.mark.gui
pytest.importorskip("ase")
pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")

DATA = H.REPO_ROOT / "tests" / "data"
SUITE = H.REPO_ROOT / "examples" / "suite"
FILES = {"slab/hBN.cif": SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif",
         "chain/polyacetylene.cif": SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif",
         "mol/EC_opt.cif": SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif",
         "water/water_neg.cif": DATA / "whole" / "water_neg.cif",
         "pm/chain_sym.cif": DATA / "whole" / "chain_sym.cif"}
CONVERTED = [("slab/hBN.cif", "SLAB"), ("chain/polyacetylene.cif", "POLYMER"), ("mol/EC_opt.cif", "MOLECULE"),
             ("water/water_neg.cif", "MOLECULE")]


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("r267_preview")
    root = tmp / "root"
    for rel, src in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, root / rel)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    yield root, base
    proc.terminate()
    proc.wait(timeout=15)


def _run(base, path, calc="OPT", answers=None):
    st, _, r = U.post(base, "api/setup/run", {"source": {"path": path}, "calc_type": calc, "answers": answers or {},
                                              "patches": {}, "preview": True, "wait": 300}, timeout=400)
    assert st == 200, r
    return r


def _decks(folder):
    return {p.name for p in folder.iterdir() if p.suffix.lower() == ".d12"} if folder.is_dir() else set()


@pytest.mark.parametrize("calc", ["OPT", "SP"])
@pytest.mark.parametrize("path,kind", CONVERTED)
def test_the_preview_at_the_start_is_the_deck_save_writes(served, tmp_path, path, kind, calc):
    root, base = served
    r = _run(base, path, calc)
    assert r.get("deck"), (r.get("refused") or r.get("log") or "")[:2000]
    assert r["deck"].splitlines()[1].strip() == kind, r["deck"][:300]
    # Save as the page posts it, then its printed command run as printed
    st, _, s = U.post(base, "api/setup/save", {"source": {"path": path}, "calc_type": calc,
                                               "json_text": r["json_text"], "layout": "own", "overwrite": True})
    assert st == 200, s
    argv = shlex.split(s["command"])
    g = tmp_path / "g"
    shutil.copytree(root, g)
    out = g / argv[argv.index("--output_dir") + 1]
    before = _decks(out)
    R.run_printed(argv, g)
    new = sorted(_decks(out) - before)
    assert new and new[0] == r["deck_name"], (s["command"], new, r["deck_name"])
    assert (out / new[0]).read_text() == r["deck"]
    if calc != "OPT":
        return
    # mace convert typed by hand on the CIF, every question at its default (OPT is the default type)
    m = tmp_path / "m"
    (m / "cif").mkdir(parents=True)
    shutil.copy2(root / path, m / "cif" / (root / path).name)
    res = R.run_cli_manual(["convert", "--cif_dir", "cif", "--output_dir", "m_out"], R.ENTER, m)
    made = sorted(_decks(m / "m_out"))
    assert res.returncode == 0 and made, (res.stdout + res.stderr)[-3000:]
    assert (m / "m_out" / made[0]).read_text() == r["deck"]


@pytest.mark.parametrize("path,kind", CONVERTED)
def test_a_kind_chosen_by_hand_previews_the_converters_deck_too(served, path, kind):
    """The same kind chosen in the dimensionality row: the converter writes that kind, so the preview is its deck."""
    _root, base = served
    start, hand = _run(base, path), _run(base, path, answers={"dimensionality": kind})
    assert hand.get("deck") and hand["deck"] == start["deck"], (hand.get("refused") or "")[:2000]


@pytest.mark.parametrize("answers", [{}, {"dimensionality": "POLYMER"}])
def test_a_chain_the_converter_refuses_previews_the_p1_deck_and_says_why(served, answers):
    _root, base = served
    r = _run(base, "pm/chain_sym.cif", answers=answers)
    assert r.get("deck"), (r.get("refused") or r.get("log") or "")[:2000]
    assert r["deck"].splitlines()[1].strip() == "POLYMER", r["deck"][:300]
    said = [p["message"] for p in r.get("problems") or [] if p["message"].startswith("mace convert does not write")]
    assert len(said) == 1, r.get("problems")
    assert "space group 6 has no unambiguous POLYMER group" in said[0], said
    assert said[0].endswith("the cell is written without symmetry (P1) instead."), said
