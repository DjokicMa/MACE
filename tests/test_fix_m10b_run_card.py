"""The run card says what an optimization optimized (FIX-M10b (d), ruling 9: "in the prompts and such it
should be clear what exactly is getting optimized, cell vs atoms vs cell and atoms").

runinfo.meta_job's ``opt_target`` (the card's "Optimizes" row) is d12_constants.opt_target of the
optimization type: read from the run's deck beside the output (``<stem>.d12``, through the settings
extractor the database uses), else from the output's ``INFORMATION **** FULLOPTG ****`` line; an output
with neither but CRYSTAL's NEW DEFAULT line ("OPTGEOM OPTIMIZES BOTH ATOMIC COORDINATES AND CELL
PARAMETERS") is a bare OPTGEOM, CRYSTAL's default. A run that is not an optimization has no row.

The cases are the example suite's 7 CRYSTAL23 OPT outputs (decompressed beside their decks) and an SP.
This module is also the adapter of the listed-change pin M10b-run-card-optimizes.json.
"""
import lzma
import os
import re
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SUITE = REPO_ROOT / "examples" / "suite"
OPT_RUNS = sorted(p for p in SUITE.glob("*/*/OPT/*_opt.out.xz"))
SP_RUN = SUITE / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.out.xz"
TYPE_LINE = re.compile(r"^[ \t]*INFORMATION \*+[ \t]*FULLOPTG[ \t]*\*+.*\n", re.MULTILINE)


def _place(folder, out_xz, deck_text=None, out_edit=None):
    """The output (decompressed) in ``folder`` as ``<stem>.out``, its deck beside it when given."""
    out_xz = Path(out_xz)
    stem = out_xz.name[:-len(".out.xz")]
    text = lzma.decompress(out_xz.read_bytes()).decode("utf-8", errors="replace")
    if out_edit is not None:
        text = out_edit(text)
    out = Path(folder) / f"{stem}.out"
    out.write_text(text)
    if deck_text is not None:
        (Path(folder) / f"{stem}.d12").write_text(deck_text)
    return out


def _card_optimizes(out):
    from mace.gui import runinfo
    return runinfo.meta_job(path=str(out))["opt_target"]


def optimizes(text, out_xz, deck=True):
    """Pin adapter: the card's "Optimizes" value for the repo output ``out_xz`` (repo-relative), with
    ``text`` as its deck beside it (``deck``) or no deck."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as folder:
        return _card_optimizes(_place(folder, REPO_ROOT / out_xz, text if deck else None))


def _deck_type(deck_text):
    from mace.codes.crystal.settings_extractor import _extract_optimization_parameters
    params = _extract_optimization_parameters(deck_text)
    return next((t.upper() for t in ("fulloptg", "cellonly", "atomonly") if params.get(t)), None)


def _opt_target(kind):
    import mace.gui.decks  # noqa: F401 (puts Crystal_d12 on sys.path)
    from mace.codes.crystal.d12.d12_constants import opt_target
    return opt_target(kind)


def test_the_suite_has_its_seven_opt_runs():
    assert len(OPT_RUNS) == 7, OPT_RUNS
    assert all(p.with_name(p.name[:-len(".out.xz")] + ".d12").is_file() for p in OPT_RUNS)


@pytest.mark.parametrize("out_xz", OPT_RUNS, ids=[p.parts[-3] for p in OPT_RUNS])
def test_an_opt_run_with_its_deck_says_what_was_optimized(out_xz, tmp_path):
    deck = out_xz.with_name(out_xz.name[:-len(".out.xz")] + ".d12").read_text()
    got = _card_optimizes(_place(tmp_path, out_xz, deck))
    assert got is not None and got == _opt_target(_deck_type(deck)), got
    assert got == "cell and atoms", got


@pytest.mark.parametrize("out_xz", OPT_RUNS, ids=[p.parts[-3] for p in OPT_RUNS])
def test_without_its_deck_the_type_line_says(out_xz, tmp_path):
    out = _place(tmp_path, out_xz)
    assert TYPE_LINE.search(out.read_text())
    assert _card_optimizes(out) == "cell and atoms"


def test_a_cellonly_deck_wins_over_the_output(tmp_path):
    src = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.out.xz"
    deck = src.with_name("diamond_opt.d12").read_text()
    assert "\nFULLOPTG\n" in deck
    assert _card_optimizes(_place(tmp_path, src, deck.replace("\nFULLOPTG\n", "\nCELLONLY\n"))) == "cell only"


def test_only_the_new_default_line_is_crystals_default(tmp_path):
    src = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.out.xz"
    out = _place(tmp_path, src, out_edit=lambda t: TYPE_LINE.sub("", t))
    text = out.read_text()
    assert not TYPE_LINE.search(text) and "OPTGEOM OPTIMIZES BOTH ATOMIC COORDINATES AND CELL PARAMETERS" in text
    assert _card_optimizes(out) == "cell and atoms (CRYSTAL's default)"


def test_a_single_point_has_no_row(tmp_path):
    deck = SP_RUN.with_name("diamond_sp.d12").read_text()
    assert _card_optimizes(_place(tmp_path, SP_RUN, deck)) is None


def test_the_card_shows_the_row():
    js = (REPO_ROOT / "mace" / "gui" / "static" / "js" / "shell.js").read_text(encoding="utf-8")
    assert 'row("Calculation", m.calc_type)}${row("Optimizes", m.opt_target)}' in js


def test_the_pin_adapter_reads_the_repo_output():
    rel = "examples/suite/3-slab-2d/hBN/OPT/hBN_opt.out.xz"
    deck = (REPO_ROOT / rel).with_name("hBN_opt.d12").read_text()
    assert optimizes(deck, rel) == "cell and atoms"
    assert optimizes(deck, rel, deck=False) == "cell and atoms"
