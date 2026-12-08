"""Golden item 10 (the Setup schema and tables) and the pure tests of its
cli_hash replacement."""
import json
import re

import pytest

from corpus_golden import item_10 as I
from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", golden_params(10))
def test_item_10(case_id, golden):
    golden.check(10, case_id)


def test_the_cli_hash_is_replaced():
    from mace.gui import clirun
    text = I.schema_masked()
    assert json.loads(text)["cli_hash"] == I.CLI_HASH_TOKEN
    assert re.fullmatch(r"[0-9a-f]{16}", clirun.cli_hash())
    assert clirun.cli_hash() not in text
    assert not re.search(r'"cli_hash": "[0-9a-f]{16}"', text)


def test_a_schema_without_cli_hash_fails(monkeypatch):
    from mace.gui import setup as G
    real = G.schema()
    monkeypatch.setattr(G, "schema", lambda: {k: v for k, v in real.items() if k != "cli_hash"})
    with pytest.raises(KeyError):
        I.schema_masked()


def test_the_builders_schema_is_setups():
    from mace.gui import setup as G
    from mace.gui import workflow_build as WB
    s = WB.setup_schema()
    assert s and s == G.schema()


def test_the_cases():
    from corpus_golden.run import REPO_ROOT, Context
    assert [c.id for c in I.cases(Context(REPO_ROOT, None))] == [
        "schema@json", "calc_groups@json", "setup_calc_groups@json", "site_known@json", "setup_tables@json"]
