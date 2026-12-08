"""What opt2d12 and the workflow planner say about "High-symmetry points only" phonons (REV-W13 finding 2).

The deck for this answer has a 1x1x1 SCELPHONO supercell with DISPERSION and BANDS and no INTERPHESS. In
the CRYSTAL23 manual's phonon dispersion section (8.8, eq. 8.24, p. 233), W_k is the sum over the L = L1 L2 L3
cells g of the SCELPHONO supercell of M^-1/2 H_g M^-1/2 exp(ik.g); with L = 1 only g = 0 is left, so W_k
is the same matrix at every k and the BANDS path (p. 234) shows the Gamma-point frequencies at every point.
The texts now say that instead of "Will calculate at Gamma, X, M, K, etc.". The deck itself is unchanged
(tests/data/listed_changes/B4.json's high-symmetry cases pin it).
"""
import sys
from pathlib import Path

import listed_p6d as P

REPO = Path(__file__).resolve().parent.parent
TEXT = ("A 1×1×1 supercell: the Γ-point frequencies, plotted along the path's high-symmetry points "
        "(the same at every point; use a larger supercell for a real dispersion)")
MENU = "2: High-symmetry points only (quick check) - the Γ-point frequencies, 1×1×1 supercell"


def test_opt2d12_says_what_the_high_symmetry_deck_computes(tmp_path):
    name = P.suite_parent("diamond", tmp_path)
    lines, log = P.opt2d12_deck(tmp_path, name, P.opt2d12_answers("high_symmetry", "3d"))
    assert lines is not None, log[-2000:]
    assert MENU in log and TEXT in log
    assert "Will calculate at" not in log
    # the deck is B4's (B4.json opt2d12-3d-high-symmetry): a 1x1x1 supercell
    assert P.phonon_records(lines)[:4] == ["SCELPHONO", "1 0 0", "0 1 0", "0 0 1"]


def test_the_planner_says_what_the_high_symmetry_step_computes(capsys):
    sys.path.insert(0, str(REPO))
    config = P.planner_step(P.planner_answers("high_symmetry", "3d"))
    out = capsys.readouterr()
    text = out.out + out.err
    assert TEXT in text
    assert "critical points only" not in text and "Typical points" not in text
    assert config["frequency_settings"]["scelphono"] == [1, 1, 1]
