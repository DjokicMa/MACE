"""CRYSTAL's charge and spin readers belong to the CRYSTAL package (``mace.codes.crystal.charge``).

``mace/codes`` imports ``mace.calculators`` only inside the function bodies of the ML and force-field backends
(CODES §1 L3, ``tests/test_codes_import_order.py``), so ``CrystalBackend.final_structure`` reads a run's net charge
through ``mace.codes.crystal.charge`` itself, and ``mace.calculators.chargespin.from_file`` reads a .d12 or a
CRYSTAL output through the same two functions. One reader: both routes give the same answer on every deck and
output the suite ships, and the backend's charge is the one ``chargespin`` gives.
"""
import shutil

import pytest

from conftest import REPO_ROOT

TESTS = REPO_ROOT / "tests"
DECKS = sorted(TESTS.rglob("*.d12"))
OUTPUTS = sorted(TESTS.rglob("*.out"))
HANDOFF = TESTS / "data" / "handoff_structures"


def _id(path):
    return str(path.relative_to(TESTS))


def test_the_suite_ships_decks_and_outputs():
    assert len(DECKS) >= 50 and len(OUTPUTS) >= 50
    assert any(p.parent.name == "charged_runs" for p in OUTPUTS)


@pytest.mark.parametrize("deck", DECKS, ids=_id)
def test_a_deck_reads_the_same_through_chargespin(deck):
    from mace.calculators import chargespin
    from mace.codes.crystal import charge
    assert chargespin.from_file(deck) == charge.deck(deck)


@pytest.mark.parametrize("out", OUTPUTS, ids=_id)
def test_an_output_reads_the_same_through_chargespin(out):
    pytest.importorskip("ase", reason="an output's atoms are read through mace.gui.structures (ASE)")
    from mace.calculators import chargespin
    from mace.codes.crystal import charge
    assert chargespin.from_file(out) == charge.output(out)


def _charge_by_chargespin(out):
    """The net charge ``final_structure`` took from ``mace.calculators.chargespin`` before the readers moved: the
    deck beside the output decides whether the output is read at all."""
    from mace.calculators import chargespin
    deck = chargespin.from_file(out.with_suffix(".d12"))
    if deck is not None and deck.get("charge") is None:
        read = chargespin.from_file(out)
        return int(read["charge"]) if read and read.get("charge") is not None else 0
    return 0


@pytest.mark.parametrize("out", OUTPUTS, ids=_id)
def test_the_backends_charge_is_chargespins(out):
    pytest.importorskip("ase", reason="an output's atoms are read through mace.gui.structures (ASE)")
    from mace import codes
    got = codes.get("crystal").final_structure(out)
    if got is None:
        pytest.skip("no final structure in this output")
    assert got.charge == _charge_by_chargespin(out)


def test_the_doped_run_is_charged_by_its_mulliken_count(tmp_path):
    """The committed DOPING run (tests/data/handoff_structures/README.md): "N. OF ELECTRONS PER CELL 20"
    (mgo_doping.out:303), "MULLIKEN POPULATION ANALYSIS - NO. OF ELECTRONS   21.000000" (:709); Mg + O = 12 + 8 = 20
    protons, so the net charge is 20 - 21 = -1 (by hand). Without the deck beside it the run reads neutral."""
    pytest.importorskip("ase", reason="an output's atoms are read through mace.gui.structures (ASE)")
    from mace import codes
    from mace.calculators import chargespin
    from mace.codes.crystal import charge
    for name in ("mgo_doping.d12", "mgo_doping.out"):
        shutil.copyfile(HANDOFF / name, tmp_path / name)
    out = tmp_path / "mgo_doping.out"
    assert charge.deck(tmp_path / "mgo_doping.d12")["charge"] is None
    assert charge.output(out)["charge"] == chargespin.from_file(out)["charge"] == -1
    assert codes.get("crystal").final_structure(out).charge == -1
    (tmp_path / "mgo_doping.d12").unlink()
    assert charge.output(out)["charge"] == chargespin.from_file(out)["charge"] == 0
    assert codes.get("crystal").final_structure(out).charge == 0
