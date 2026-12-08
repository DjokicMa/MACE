"""F456-200: a GUESSP child's own follow-up keeps the starting spins of the deck before it.

The workflow engine takes the carried ATOMSPIN out of a follow-up that restarts from its parent's density matrix
(CRYSTAL23 manual p. 99: ATOMSPIN "does not work with GUESSP"). That child's deck then has no ATOMSPIN, so its own
follow-up (made by opt2d12 from the child's deck) started without the spins: an antiferromagnet two steps down
started ferromagnetic. The engine now records the record it took out (``guessp_atomspin`` in the child's settings)
and gives it back to opt2d12 in the work folder's copy of the child's deck, so the grandchild carries it; a
grandchild that restarts from the child's matrix in turn has it taken out and recorded again.

The engine runs as ``tests/test_guessp_engine_chain.py`` drives it; the stand-in for opt2d12 carries the deck's
ATOMSPIN as the real one does (the parent's record before the last END) and keeps the deck it was given.
"""
import json
from pathlib import Path

from test_fix_p3b_workflow_atomspin import ATOMSPIN, CHILD, PARENT
from test_guessp_engine_chain import F9, FREQ_DECK, SP_DECK, _engine, _generate

RECORD = ["ATOMSPIN", "1", "1 1"]


def _carrying_opt2d12(eng, deck_text, given):
    """opt2d12 as the engine calls it: the follow-up carries the ATOMSPIN of the deck it is given (--d12-file)."""
    def run(script_path, work_dir, args=None, input_data=None):
        args = list(args or [])
        target = next(a for a in args if a.endswith("_temp_config.json"))
        base = json.loads(Path(target).read_text())["calculation_type"]
        parent = Path(args[args.index("--d12-file") + 1]).read_text()
        given.append(parent)
        text = deck_text
        if "ATOMSPIN" in parent:
            text = deck_text[:deck_text.rindex("END\n")] + ATOMSPIN + "END\n"
        (Path(work_dir) / f"pto_{base}_generated.d12").write_text(text)
        return True, "", ""
    eng.run_script_in_isolated_directory = run


def _child(tmp_path):
    """The first follow-up: SP from an OPT with ATOMSPIN, restarted from the OPT's matrix (GUESSP, no ATOMSPIN)."""
    (tmp_path / "one").mkdir()
    eng = _engine(tmp_path / "one", source_deck=PARENT, execution_settings={"guessp_restart": True})
    deck, _, settings = _generate(eng, "SP", CHILD)
    assert "ATOMSPIN" not in deck.read_text() and settings["guessp_from"] == "c1"
    return deck, settings


def _grandchild(tmp_path, deck, settings, f9):
    (tmp_path / "two").mkdir()
    eng = _engine(tmp_path / "two", source_type="SP", source_deck=deck.read_text(), f9=f9,
                  execution_settings={"guessp_restart": True})
    eng.db.calc["settings_json"] = json.dumps(dict(settings, workflow_step=2))
    given = []
    _carrying_opt2d12(eng, FREQ_DECK, given)
    assert eng.generate_numbered_calculation("c1", "FREQ")
    created = eng.db.created[-1]
    return Path(created["input_file"]).read_text(), created["settings"], given


def test_the_child_records_the_spins_it_restarted_without(tmp_path):
    _, settings = _child(tmp_path)
    assert settings["guessp_atomspin"] == RECORD


def test_the_grandchild_gets_the_spins_back(tmp_path):
    deck, settings = _child(tmp_path)
    text, _, given = _grandchild(tmp_path, deck, settings, f9=None)
    (parent,) = given
    assert ATOMSPIN in parent                       # opt2d12 read the child's deck with the spins given back
    assert "GUESSP" in [x.strip() for x in parent.splitlines()]
    assert text == FREQ_DECK[:FREQ_DECK.rindex("END\n")] + ATOMSPIN + "END\n"


def test_a_grandchild_that_restarts_too_records_them_again(tmp_path):
    deck, settings = _child(tmp_path)
    text, gsettings, _ = _grandchild(tmp_path, deck, settings, f9=F9)
    assert "ATOMSPIN" not in text and "GUESSP" in [x.strip() for x in text.splitlines()]
    assert gsettings["guessp_atomspin"] == RECORD


def test_a_restart_without_spins_records_none(tmp_path):
    eng = _engine(tmp_path, execution_settings={"guessp_restart": True})
    _, _, settings = _generate(eng, "SP", SP_DECK)
    assert "guessp_atomspin" not in settings
