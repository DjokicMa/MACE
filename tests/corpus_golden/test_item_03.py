"""Golden item 3 (out -> d3): the repo cases run in the default suite; the
corpus cases are tests/corpus_golden/run.py --only 3 (MACE_GOLDEN_CORPUS=1
runs them here too)."""
import pytest

from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", golden_params(3))
def test_item_03(case_id, golden):
    golden.check(3, case_id)
