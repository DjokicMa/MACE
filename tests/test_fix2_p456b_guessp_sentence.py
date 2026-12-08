"""RF456-R2-1 (held: FIX2-BRF-P456 notes Q1, options A, B, C; PENDING Marcus): a 1.1.6 script corrected as the
Upgrading lines say writes its deck. 1.1.6 wrote the diamond suite's optimization follow-up for 24 Enter answers
(REVIEW-FIX-P456-R2); ``mace opt2d12`` now asks questions 1.1.6 did not, and the listed-change records'
``upgrading`` sentence (F456-92-opt2d12-questions) tells a user to add an answer at each one it names. With the parent's ``.f9`` beside its
output (as after a run), 24 Enters plus one per named question must write the deck, and every new question the
session asks must be named. Red at the base: the sentence names five (Target pressure, FRAGMENT, Direct SCF,
dispersion form, gCP), the session also asks "Restart from parent density (GUESSP)?", and 29 answers end with
F456-93's sentence. Option A makes it green by the record's clause (the integrator's), option B by not asking GUESSP
when the answers come from a pipe."""
import json

import pytest

import listed_fix_p456b as L
from helpers import REPO_ROOT

pytest.importorskip("ase", reason="mace opt2d12 reads the parent's structure with ase")

#: 1.1.6's Enter answers on this parent (R2: 23 end in a traceback, 24 write the deck)
V116_ENTERS = 24
#: the questions 1.1.6 did not ask on this parent, as the session prints them, and the words a sentence names each by
NEW = {"Target pressure (GPa, 0 = none)": "Target pressure", "Keep some atoms fixed (FRAGMENT)?": "FRAGMENT",
       "Direct SCF (SCFDIR)?": "SCFDIR", "Select dispersion form": "dispersion form",
       "Select gCP correction": "gCP", "Restart from parent density (GUESSP)?": "GUESSP"}


#: the record of mace opt2d12's new questions and their order (Marcus 5b, 209 item 2a)
RECORD = REPO_ROOT / "tests" / "data" / "listed_changes" / "F456-92-opt2d12-questions.json"


def test_a_116_script_with_an_answer_at_each_named_question_writes_the_deck():
    text = json.loads(RECORD.read_text(encoding="utf-8"))["upgrading"]
    named = [q for q, words in NEW.items() if words in text]
    p, deck = L._run(L._with_enters("", V116_ENTERS + len(named)))
    asked = [q for q in NEW if q in p.stdout]
    assert set(asked) <= set(named), sorted(set(asked) - set(named))
    assert deck is not None and p.returncode == 0, (len(named), p.stderr[-600:])
