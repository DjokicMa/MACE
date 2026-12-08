"""Golden item 16, four workflow templates from a CIF start (a planner plan
with step_configs/ files; ase converts the CIF, so these cases need ase).
See test_item_16.py."""
import pytest

from corpus_golden.item_16 import file_kind
from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", [p for p in golden_params(16)
                                     if file_kind(str(p.values[0] or "")) == "cif"])
def test_item_16_cif(case_id, golden):
    golden.check(16, case_id)
