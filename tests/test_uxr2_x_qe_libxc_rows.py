"""Quantum ESPRESSO's version table: the 8 libxc methods read on a QE newer than 7.4.1 as the other functionals do.

The 12 functionals the generator writes from the offered list are ``untested`` with ``status_at {"7.4.1":
"validated"}``: no note on 7.4.1 or a newer build, a "not validated" note below it (QC15). The 8 libxc rows of
``tests/data/code_versions/manual_rows.json`` had no ``status_at``, so SCAN on a 7.5 build read "untested" where
vdW-DF2 on 7.5 read nothing (F3-V1-2). The generator now writes them validated at the reference too; their own
status (``untested``) and note (libxc) are unchanged.
"""
import json

import pytest

from helpers import REPO_ROOT
from test_version_tables import _ctx, _sel, _verdict

TABLE = REPO_ROOT / "mace" / "codes" / "qe" / "versions.json"
LIBXC = ("SCAN", "SCAN0", "r2SCAN", "TB09", "HSEsol", "PBESOL0", "WCGGA", "SVWN")


def test_the_libxc_rows_are_validated_at_the_reference():
    rows = json.loads(TABLE.read_text(encoding="utf-8"))["features"]
    for m in LIBXC:
        f = rows["method:" + m]
        assert f["status"] == "untested" and f["status_at"] == {"7.4.1": "validated"}, (m, f)
        assert f["requires"] == ["libxc"] and f["note"] == "%s runs in pw.x through libxc" % m
    # read as the offered functionals are
    assert rows["method:vdW-DF2"]["status_at"] == {"7.4.1": "validated"}


@pytest.mark.parametrize("method", ["SCAN", "vdW-DF2"])
def test_a_newer_qe_gives_no_note_and_an_older_one_does(method):
    from mace.codes.base import NOTE_UNVALIDATED, _what
    sel, extra = _sel("qe", "method:" + method)

    def notes(installed):                    # the method's own note (the SP row has its own on 7.2)
        what = _what("method", method)
        return [n for n in _verdict(sel, _ctx(extra, versions={"qe": installed}))[1] if n.startswith(what + " on ")]

    assert notes("7.5") == []
    assert notes("7.4.1") == []
    assert notes("7.2") == [NOTE_UNVALIDATED.format(
        what=_what("method", method), code="QE", installed="7.2", status="untested", reference="7.4.1")]
