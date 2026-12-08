"""Golden item 9, the batch prepare and workflow builder cases (split from
test_item_09.py: each runs several CLI children)."""
import pytest

from corpus_golden.run import golden_params

PREFIXES = ("builder__", "builder-custom__", "batch@")


@pytest.mark.parametrize("case_id", [p for p in golden_params(9) if str(p.values[0] or "").startswith(PREFIXES)])
def test_item_09_builder(case_id, golden):
    golden.check(9, case_id)
