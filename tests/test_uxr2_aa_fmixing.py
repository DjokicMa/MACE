"""scf_fmixing_percentage is the run's own Fock mixing (U-365, EXT-01).

Every CRYSTAL23 run prints the banner "NEW DEFAULT: FOCK/KS MATRIX MIXING SET TO 30 %", and the extractor read that,
so a deck with FMIXING 50 (the suite's diamond) or 80 (graphene) stored 30. The run's own value is its line "WEIGHT OF
F(I) IN F(I+1) 50%"; the banner is used only when no such line is printed. Through mace_cli on the example suite's
outputs; each percentage is read here from the output's own line and from the deck.
"""
import re

import pytest

from test_uxr2_aa_util import SUITE, suite_rows, suite_text


@pytest.mark.parametrize("parts, value", [(("2-dense-3d", "diamond", "SP"), 50), (("3-slab-2d", "graphene", "SP"), 80),
                                          (("2-dense-3d", "diamond", "FREQ"), 50), (("3-slab-2d", "hBN", "SP"), 30)])
def test_the_runs_own_mixing(tmp_path, parts, value):
    text = suite_text(*parts)
    assert re.findall(r"WEIGHT OF F\(I\) IN F\(I\+1\)\s+(\d+)%", text)[-1] == str(value)
    assert "MIXING SET TO 30 %" in text
    deck = next(SUITE.joinpath(*parts).glob("*.d12")).read_text()
    assert re.search(r"^FMIXING\s*\n\s*(\d+)", deck, re.M).group(1) == str(value)
    got, _ = suite_rows(tmp_path, *parts)
    assert got["scf_fmixing_percentage"] == value


def test_the_banner_without_the_runs_line():
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    text = suite_text("2-dense-3d", "diamond", "SP")
    cut = re.sub(r"WEIGHT OF F\(I\) IN F\(I\+1\)\s+\d+%", "", text)
    ex = CrystalPropertyExtractor(enable_tracking=False)
    assert ex._extract_scf_settings(cut)["scf_fmixing_percentage"] == 30
    assert ex._extract_scf_settings(text)["scf_fmixing_percentage"] == 50
