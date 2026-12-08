"""Golden item 11 (every dimensionality detector's verdict): the repo cases
run in the default suite; the corpus cases are tests/corpus_golden/run.py
--only 11 (MACE_GOLDEN_CORPUS=1 runs them here too)."""
import pytest

from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", golden_params(11))
def test_item_11(case_id, golden):
    golden.check(11, case_id)
