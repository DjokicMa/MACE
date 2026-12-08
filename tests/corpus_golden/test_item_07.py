"""Golden item 7 (classification of every output and deck): each committed case reproduces
its manifest line. The suite cases and tables@static run by default; corpus cases run with
MACE_GOLDEN_CORPUS=1."""
import pytest

from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", golden_params(7))
def test_item_07(case_id, golden):
    golden.check(7, case_id)
