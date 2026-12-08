"""MAG-c row 6: real CRYSTAL starts of the NiO decks of row 2 and the run behind T-17 (MAG-SPEC §5.1, §8.3).

The outputs under ``tests/data/mag_golden/crystal/starts/`` come from ``mace run`` on a dev node (at most 8 cores;
the README names the node class, the CRYSTAL version and the commands): the FM, AFM-1 and AFM-2 decks with MAXCYCLE
cut to 3 each print the deck's space group and the atomic spins set and stop on no "NEW SYMMETRY"; the default deck
(SPIN, no ATOMSPIN) converged ends with every atomic spin of its last ALPHA-BETA Mulliken block under 0.1 muB, the
pass line T-17 ("... and normally ends nonmagnetic") ships on."""
import re

import pytest

from helpers import REPO_ROOT

STARTS = REPO_ROOT / "tests" / "data" / "mag_golden" / "crystal" / "starts"

# CRYSTAL echoes ATOMSPIN as "ATOMIC SPINS SET TO (ATOM, AT. N., SPIN)" and one line of (atom, Z, spin) triples
SPINS_SET = {"FM": "1 8 0 2 28 1", "AFM-1": "1 8 0 2 8 0 3 28 1 4 28 -1", "AFM-2": "1 8 0 2 8 0 3 28 1 4 28 -1"}


def _text(name):
    return (STARTS / name).read_text(encoding="utf-8", errors="replace")


@pytest.mark.parametrize("ident, symbol", [("FM", "F M 3 M"), ("AFM-1", "P 4/M M M"), ("AFM-2", "R -3 M")])
def test_a_start_keeps_the_decks_group_and_spins(ident, symbol):
    text = _text("NiO_%s.out" % ident)
    assert re.search(r"SPACE GROUP \(\w+\) *: *%s\s*$" % re.escape(symbol), text, re.M), ident
    m = re.search(r"ATOMIC SPINS SET TO \(ATOM, AT\. N\., SPIN\)\n(.*)\n", text)
    assert m, ident
    assert " ".join(m.group(1).replace("-", " -").split()) == SPINS_SET[ident]
    assert "NEW SYMMETRY" not in text.upper()


def _last_alpha_beta(text):
    """The atomic spins (the CHARGE column) of the last ALPHA-BETA Mulliken block, in atom order."""
    blocks = re.split(r"ALPHA-BETA ELECTRONS", text)
    assert len(blocks) > 1, "no ALPHA-BETA Mulliken block"
    spins = []
    for line in blocks[-1].splitlines()[1:]:
        m = re.match(r"\s*\d+\s+[A-Z]{1,2}\s+\d+\s+(-?\d+\.\d+)", line)
        if m:
            spins.append(float(m.group(1)))
        elif spins and not line.strip():
            break
    return spins


@pytest.mark.parametrize("ident, count", [("FM", 2), ("AFM-1", 4), ("AFM-2", 4)])
def test_the_reader_sees_the_starts_moments(ident, count):
    spins = _last_alpha_beta(_text("NiO_%s.out" % ident))
    assert len(spins) == count, spins
    assert max(abs(s) for s in spins) > 1.0, spins
    if ident != "FM":
        assert abs(sum(spins)) < 0.01, spins


def test_the_default_deck_ends_nonmagnetic():
    text = _text("NiO_default.out")
    assert "SCF ENDED - CONVERGENCE ON ENERGY" in text
    assert "ATOMIC SPINS SET TO" not in text
    spins = _last_alpha_beta(text)
    assert len(spins) == 2 and max(abs(s) for s in spins) < 0.1, spins
