"""F456-201 (held: FIX2-BRF-P456 notes Q3, PENDING Marcus): a restricted open-shell (ROHF) parent's follow-up keeps
ROHF and the parent's locked spin (the repository's rule: a follow-up defaults to its parent's values). 1.1.6 and the
base wrote a closed-shell RHF deck ``o2_sp_RHF_optimized.d12`` for both parents (FIX2-P456b step 0, v1.1.6
``b2eb67b9e``). The parents are CRYSTAL23 v1.0.1 runs of an O2 triplet (round 1's b9 runs), committed compressed with
their decks; the child deck's records are the ROHF keyword and its record, nalpha - nbeta, as the parent deck gave
them and the output printed them ("ALPHA-BETA ELECTRONS LOCKED TO   2"). A CRYSTAL23 run of the child
deck printed "RESTRICTED OPEN SHELL" and converged (the hand-off quotes it)."""
import pytest

import listed_fix2_p456b as L

pytest.importorskip("ase", reason="mace opt2d12 reads the parent's structure with ase")


@pytest.mark.parametrize("parent", ["deck", "output", "atomspin"])
def test_an_rohf_parents_follow_up_keeps_rohf_and_its_spin(parent):
    assert L.rohf_child(parent) == [0, "ROHF", "2", "ROHF"]


def test_the_child_deck_names_no_other_hamiltonian():
    p, name, lines = L.run("deck")
    assert lines is not None, p.stdout[-2000:] + p.stderr[-2000:]
    assert "UHF" not in lines and "DFT" not in lines and "SPIN" not in lines, lines
    assert lines.count("ROHF") == 1, lines
