"""Golden item 4: the job scripts `mace submit`, `mace submit --array` and
`mace run` write (calculation type x site setup). Repo-only; regenerate with
MACE_REGEN_GOLDEN=1 and the listed case ids, see corpus_golden/run.py."""
import pytest

from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", golden_params(4))
def test_item_04(case_id, golden):
    golden.check(4, case_id)
