"""Golden item 8 (material ids, four naming rules): each committed case reproduces
its manifest line. The suite case runs by default; corpus cases run with
MACE_GOLDEN_CORPUS=1."""
import pytest

from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", golden_params(8))
def test_item_08(case_id, golden):
    golden.check(8, case_id)
