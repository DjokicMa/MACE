"""Golden item 5: the workflow plans, job scripts and first-step decks
`mace workflow --spec --write-plan` gives each template for a CIF and a deck
start. Repo-only; regenerate with MACE_REGEN_GOLDEN=1 and the listed case ids,
see corpus_golden/run.py."""
import pytest

from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", golden_params(5))
def test_item_05(case_id, golden):
    golden.check(5, case_id)


def test_templates_match_product():
    from corpus_golden.item_05 import TEMPLATES
    from mace.workflow.common.constants import WORKFLOW_TEMPLATES
    assert set(TEMPLATES) == set(WORKFLOW_TEMPLATES)
