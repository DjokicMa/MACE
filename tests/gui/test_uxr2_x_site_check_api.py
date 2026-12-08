"""GUI Submit's Check (``submit/site-check``) passes the codes of the inputs it submits to ``mace site check``.

The route ran ``mace site check --json --kind both`` whatever was submitted, so a LAMMPS-only submit showed
"Skipped CRYSTAL: ...". With ``codes`` in the body it adds ``--code`` for each one; without it the call is as
before.
"""
import pytest

import submit_util as SU


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("sitecheck"))
    yield s
    s.stop()


def _check(srv, **extra):
    st, res = srv.task_result(srv.req("api/submit/site-check", {"kind": "both", "no_sbatch": True, "wait": 60,
                                                               **extra}))
    assert st == 200, res
    return res


def test_a_lammps_submit_checks_lammps_only(srv):
    res = _check(srv, codes=["lammps"])
    names = [i["item"] for i in res["report"]["items"]]
    assert "CRYSTAL" not in names and "Job script" not in names, names
    assert res["argv"] == ["mace", "site", "check", "--json", "--kind", "both", "--code", "lammps", "--no-sbatch"]


def test_without_codes_the_call_is_as_before(srv):
    res = _check(srv)
    assert res["argv"] == ["mace", "site", "check", "--json", "--kind", "both", "--no-sbatch"]
    assert "CRYSTAL" in [i["item"] for i in res["report"]["items"]]
