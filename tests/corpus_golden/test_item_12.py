"""Golden item 12 (every k-point function, transport_mesh, fermi_level): the repo cases run in the
default suite; the corpus cases are tests/corpus_golden/run.py --only 12 (MACE_GOLDEN_CORPUS=1
runs them here too)."""
import pytest

from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", golden_params(12))
def test_item_12(case_id, golden):
    golden.check(12, case_id)
