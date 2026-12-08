"""The workflow route's restart from the parent's density matrix (the plan's ``execution_settings.guessp_restart``)
on a follow-up that carries the parent's ATOMSPIN (listed change FP3-atomspin-follow-up): as on the config route,
the child keeps GUESSP, has no ATOMSPIN (CRYSTAL23 manual p. 99: ATOMSPIN "does not work with GUESSP"), nothing is
refused, and the line saying so is the config route's own text (one helper, ``CRYSTALOptToD12``). When the restart
is not used (no density matrix), the child keeps the parent's ATOMSPIN.

The engine runs as ``tests/test_guessp_engine_chain.py`` drives it: a stand-in for opt2d12 writes the follow-up deck
the real one writes for a parent with ATOMSPIN (the parent's record before the last END).
"""
from test_guessp_engine_chain import OPT_DECK, SP_DECK, _engine, _generate, _staged

ATOMSPIN = "ATOMSPIN\n1\n1 1\n"
CHILD = SP_DECK[:SP_DECK.rindex("END\n")] + ATOMSPIN + "END\n"
PARENT = OPT_DECK[:OPT_DECK.rindex("END\n")] + ATOMSPIN + "END\n"


def _note():
    from mace.codes.crystal.d12.CRYSTALOptToD12 import ATOMSPIN_GUESSP_NOTE
    return ATOMSPIN_GUESSP_NOTE


def test_the_workflow_restart_keeps_guessp_and_drops_the_carried_atomspin(tmp_path, capsys):
    eng = _engine(tmp_path, source_deck=PARENT, execution_settings={"guessp_restart": True})
    path, step_dir, calc_settings = _generate(eng, "SP", CHILD)
    out = capsys.readouterr().out
    assert "GUESSP restart not used" not in out, out
    assert calc_settings["guessp_from"] == "c1"
    assert _staged(step_dir) == [f"{path.stem}.f20"]
    text = path.read_text()
    assert "ATOMSPIN" not in text
    assert text == SP_DECK.replace("SCFDIR\n", "GUESSP\nSCFDIR\n", 1)
    assert _note() in out, out
    assert _note() == ("ATOMSPIN: the parent's starting spins are not written: the deck restarts from the parent's "
                       "density matrix (GUESSP), and ATOMSPIN does not work with GUESSP (CRYSTAL23 manual p. 99)")


def test_without_a_matrix_the_child_keeps_the_parents_atomspin(tmp_path, capsys):
    eng = _engine(tmp_path, source_deck=PARENT, f9=None, execution_settings={"guessp_restart": True})
    path, step_dir, calc_settings = _generate(eng, "SP", CHILD)
    assert path.read_text() == CHILD
    assert "guessp_from" not in calc_settings and _staged(step_dir) == []
    assert _note() not in capsys.readouterr().out
