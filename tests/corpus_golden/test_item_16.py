"""Golden item 16, the workflow templates from a deck start: what the
workflow engine writes after each step completes (decks, job scripts,
submissions, the trigger map), through the real job callback under a fake
SLURM. Repo-only; regenerate with MACE_REGEN_GOLDEN=1 and the listed case
ids, see corpus_golden/run.py. The CIF starts and the custom sequences are
in test_item_16_cif.py and test_item_16_custom.py."""
import pytest

from corpus_golden.item_16 import file_kind
from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", [p for p in golden_params(16)
                                     if file_kind(str(p.values[0] or "")) == "template"
                                     and p.values[0] is not None])
def test_item_16(case_id, golden):
    golden.check(16, case_id)


def test_templates_match_product():
    from corpus_golden.item_16 import CIF_TEMPLATES, TEMPLATES
    from mace.workflow.common.constants import WORKFLOW_TEMPLATES
    assert set(TEMPLATES) == set(WORKFLOW_TEMPLATES)
    assert set(CIF_TEMPLATES) < set(TEMPLATES)
