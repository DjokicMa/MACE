"""RF456-R2-1 (the part that does not wait for Marcus): ``mace opt2d12``'s piped answers counted exactly, with no
padding, on the diamond suite's optimization parent (``tests/listed_fix_p456b.py``, the F456-92 pin's calls). Enter at
every question writes the deck; one answer fewer ends with F456-93's sentence, exit 1, no deck. The counts are the
reviewer's (REVIEW-FIX-P456-R2 "Exact answer counts, no padding"): 29 without the parent's ``.f9`` beside its output,
30 with it (the GUESSP question, asked only then). Both edges per case."""
import pytest

import listed_fix_p456b as L

pytest.importorskip("ase", reason="mace opt2d12 reads the parent's structure with ase")


@pytest.mark.parametrize("f9, enters", [(False, 29), (True, 30)])
def test_enter_at_every_question_counted_exactly(f9, enters):
    assert L.answers(enters, f9) == [0, True, False]
    assert L.answers(enters - 1, f9) == [2, False, True]
    assert L.enters_needed("", f9)[0] == enters


def test_the_pins_calls_meet_the_end_of_their_answers():
    """The F456-92 record's sentence-remedy answers (its case the-same-answers-in-the-new-order) need the Enter
    answers after them that the session asks for, and no more: one fewer ends without a deck."""
    text = "2\nn\n1\n\ny\n0.25\n0\nn\n2\n4\n1\ny"
    n, (p, deck) = L.enters_needed(text)
    assert n is not None and deck is not None and p.returncode == 0
    assert L.deck_method(text) == [0, "B3LYP-D3", True]
