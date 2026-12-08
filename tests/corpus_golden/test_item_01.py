import pytest

from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", golden_params(1))
def test_item_01(case_id, golden):
    golden.check(1, case_id)
