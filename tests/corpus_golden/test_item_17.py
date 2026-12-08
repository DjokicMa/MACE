"""Golden item 17 (band and DOS arrays of every reader): each committed case reproduces its manifest
line. The 27 repo cases run by default; corpus cases run with MACE_GOLDEN_CORPUS=1."""
from pathlib import Path

import pytest

from corpus_golden.run import CASE_ID_RE, Context, golden_params

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("case_id", golden_params(17))
def test_item_17(case_id, golden):
    golden.check(17, case_id)


def test_pin_keeps_negative_zero_and_dtype():
    import numpy as np
    from corpus_golden.item_17 import pin
    assert pin(-0.0) == float.hex(-0.0) != pin(0.0)
    a = pin(np.array([0.0, 1.0]))
    assert a != pin(np.array([-0.0, 1.0]))
    assert pin(np.array([1.0, 2.0], dtype="<f4"))["dtype"] == "<f4"
    assert pin(np.array([1.0, 2.0], dtype="<f4")) != pin(np.array([1.0, 2.0]))
    assert pin(np.array([1, 2]))["dtype"].startswith(("<i", "|i"))
    assert pin([1.0, -0.0]) != pin([1.0, 0.0])
    assert pin([1.0, None, 2.0])["nulls"] is True
    assert pin(np.float64(0.5)) == float.hex(0.5) and pin(np.int64(3)) == 3
    assert pin([("a", 1)]) == [["a", 1]]
    assert pin("x/mace-f25-ab_12/y") == "x/@F25TMP@/y"


def test_cases_are_unique_and_counted():
    from corpus_golden.item_17 import EXPECTED_REPO, cases
    got = cases(Context(REPO, None))
    ids = [c.id for c in got]
    assert len(ids) == len(set(ids)) == 27 == sum(EXPECTED_REPO.values())
    assert all(CASE_ID_RE.fullmatch(i) and c.source == "repo" for i, c in zip(ids, got))
    kinds = {}
    for c in got:
        kinds[(c.params["kind"], c.params["form"], c.params["src"])] = \
            kinds.get((c.params["kind"], c.params["form"], c.params["src"]), 0) + 1
    assert kinds == {("band", "dat", "suite"): 5, ("band", "f25", "suite"): 5, ("dos", "dat", "suite"): 6,
                     ("dos", "f25", "suite"): 1, ("phonon", "f25", "suite"): 7, ("phonon", "f25", "data"): 1,
                     ("band", "dat", "data"): 1, ("dos", "dat", "data"): 1}


@pytest.mark.skipif(not (REPO / "test" / "BAND").is_dir(), reason="no test/ corpus")
def test_corpus_counts():
    from corpus_golden.item_17 import cases
    got = cases(Context(REPO, REPO / "test"))
    assert len(got) == 339 and len({c.id for c in got}) == 339
    assert sum(c.source == "corpus" for c in got) == 312
