"""An organized submission never writes over another input's deck (N-09).

``manager.py --organize --submit-file`` copies a deck to ``<type>/<material>/<material>_<type>.d12``. A second deck
of the same material (the same structure, so it joins the first one's material) from another folder, with other
bytes, would be copied over the first one's copy, under the first one's job: it is refused, nothing is copied, and
the first deck's copy keeps its bytes. The command says why on stderr and exits 2, without a traceback.

Through ``manager.py`` as a command (``mace manager`` does not pass ``--submit-file``) on the logging fake SLURM;
the decks are an SP deck made from the example suite's diamond OPT deck and the same deck with another title.
"""
import hashlib

import pytest

from test_names_manager_decks import OPT_DECK, sp_of
from test_names_manager_outputs import Queue

REFUSED = "A/NiO_sp.d12 and B/NiO_sp.d12 would both write NiO_sp.d12 in sp/NiO"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def two_decks(tmp_path):
    """The queue, the first deck submitted organized, the second deck and the first one's copy."""
    pytest.importorskip("ase")          # the second deck joins the first one's material by its structure
    q = Queue(tmp_path)
    deck = sp_of(OPT_DECK.read_text())
    a, b = q.work / "A" / "NiO_sp.d12", q.work / "B" / "NiO_sp.d12"
    for p, title in ((a, "NiO first"), (b, "NiO second")):
        p.parent.mkdir()
        p.write_text(title + "\n" + deck.split("\n", 1)[1])
    first = q.manager("--organize", "--submit-file", str(a))
    assert first.returncode == 0, first.stdout + first.stderr
    copy = q.work / "sp" / "NiO" / "NiO_sp.d12"
    assert sha(copy) == sha(a)
    return q, a, b, copy


def test_a_second_deck_of_the_material_does_not_replace_the_first_one_s_copy(tmp_path):
    q, a, b, copy = two_decks(tmp_path)
    second = q.manager("--organize", "--submit-file", str(b))
    assert sha(copy) == sha(a), second.stdout + second.stderr
    assert second.returncode != 0
    assert REFUSED in second.stderr, second.stderr


def test_the_refused_command_says_why_and_exits_2_without_a_traceback(tmp_path):
    q, a, b, copy = two_decks(tmp_path)
    second = q.manager("--organize", "--submit-file", str(b))
    text = second.stdout + second.stderr
    assert "Traceback" not in text, text
    assert second.returncode == 2, text
    assert REFUSED in second.stderr, text
    assert sha(copy) == sha(a)
