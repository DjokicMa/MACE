"""One path for a feature's status (C3-902): ``versions.feature_rows`` gives, for every row of the three version
tables, the outcome the product gives a selection of that one feature.

For each installed version or build below and each row that is not a ``keyword:`` row: "needs <code> <version>" is
``base.evaluate``'s first refusal, from the row's version check, and its reason is the row's feature and status;
"not in this build" is the build check's refusal, the row's feature and note; "checked" and "untested" are the note
``versions.selection_notes`` gives that selection, with that status; "validated" is no refusal and no such note.
The ``keyword:`` rows are left out: ``offer()`` never reads them (``docs/versions.md:31-32``, "The `keyword:` rows are
information"), so they have no product verdict to equal; their status is ``base.feature_status``' word, which the
version-note tests pin. Every ``keyword:`` id of the three tables has a name in ``versions.KEYWORD_NAMES``.

``base.feature_status`` is the lines ``_version_note`` computed inline, extracted: the version-note tests
(``tests/test_code_versions.py``, ``tests/test_fix3_p456b_vnotes.py``, ``tests/test_version_tables.py``) stay green
unedited.
"""
import pytest

from mace import codes
from mace.codes import base, versions
from mace.core.selection import OfferContext, PartialSelection

#: (code, installed version or None, the build's recorded features or None)
CASES = [
    ("crystal", None, None), ("crystal", "23 v1.0.1", None), ("crystal", "23", None),
    ("crystal", "17 v1.0.2", None), ("crystal", "17", None), ("crystal", "14", None),
    ("qe", None, None), ("qe", "7.2", None), ("qe", "7.3", None), ("qe", "7.3.1", None), ("qe", "7.3.2", None),
    ("qe", "7.4.1", None), ("qe", "7.5", None), ("qe", "7.4.1", frozenset()), ("qe", "7.2", frozenset({"libxc"})),
    ("lammps", None, None), ("lammps", "2Aug2023_update2", None), ("lammps", "29Oct2020", None),
    ("lammps", "2Aug2023_update2", frozenset({"pkg:MOLECULE"})),
    ("lammps", "2Aug2023_update2", frozenset({"pkg:MOLECULE", "pkg:EXTRA-MOLECULE"})),
]


#: the rows whose one-feature selection the product refuses before its version and build checks, by the check that
#: refuses: CRYSTAL's two phonon calculation types are ones the database records, not ones Setup offers, and QE
#: offers no TB09 though its table has a row for it. Their version and build checks are still
#: compared (``evaluate(..., stop_at_first=False)``); a new row of this kind fails here until it is named.
NOT_OFFERED = {("crystal", "calc_type:PHONON_BAND"): "calc_type.supported",
               ("crystal", "calc_type:PHONON_DOS"): "calc_type.supported",
               ("qe", "method:TB09"): "method_name"}


def _ctx(code, installed, feats, **kw):
    return OfferContext(versions={} if installed is None else {code: installed},
                        site_features={} if feats is None else {code: feats}, **kw)


def _selection(code, fid):
    """(selection, extra context fields) for a selection of the one feature ``fid``."""
    axis, _, value = fid.partition(":")
    if axis == "spin_mode":
        return PartialSelection(code=code), {"spin_mode": value}
    if axis == "dimensionality":
        return PartialSelection(code=code, dimensionality=int(value)), {}
    if axis == "ensemble":
        return PartialSelection(code=code, calc_type="MD", ensemble=value), {}
    return PartialSelection(code=code, **{axis: value}), {}


def _version_checks(axis):
    return {"version." + axis, "build." + axis}


@pytest.mark.parametrize("code, installed, feats", CASES)
def test_every_row_has_the_outcome_the_product_gives(code, installed, feats):
    backend = codes.get(code)
    table = backend.capabilities.versions
    rows = versions.feature_rows(code, _ctx(code, installed, feats))
    assert sorted(r["id"] for r in rows) == sorted(table.features)
    compared = 0
    for row in rows:
        fid = row["id"]
        axis = fid.partition(":")[0]
        if axis == "keyword":
            continue
        sel, extra = _selection(code, fid)
        ctx = _ctx(code, installed, feats, **extra)
        everything, _, _ = base.evaluate(sel, ctx, stop_at_first=False)
        other = [c.id for c, _ in everything if c.id not in _version_checks(axis)]
        refusals = [(c, r) for c, r in everything if c.id in _version_checks(axis)]
        if (code, fid) in NOT_OFFERED:
            assert other[:1] == [NOT_OFFERED[code, fid]], (fid, other)
        else:
            assert other == [], (fid, everything)          # the row's own checks give the product's verdict
        status, what = row["status"], row["feature"]
        if status.startswith("needs "):
            assert refusals and refusals[0][0].id == "version." + axis, (fid, status, refusals)
            assert refusals[0][1].reason.startswith("%s %s; " % (what, status)), (fid, refusals[0][1].reason)
            assert refusals[0][1].reason == base.NEEDS_VERSION.format(
                what=what, code=backend.label, min=table.features[fid].min_version, installed=installed)
        elif status == versions.NOT_IN_BUILD:
            assert refusals and refusals[0][0].id == "build." + axis, (fid, status, refusals)
            assert refusals[0][1].reason == "%s %s" % (what, row["note"]), (fid, refusals[0][1].reason)
        else:
            assert status in base.FEATURE_STATUS, (fid, status)
            assert refusals == [], (fid, refusals)
            mine = [n for n in versions.selection_notes(sel, ctx) if n.startswith(what + " on ")]
            if status == "validated":
                assert mine == [], (fid, mine)
            else:
                assert mine == [base.NOTE_UNVALIDATED.format(what=what, code=backend.label, installed=installed,
                                                             status=status, reference=table.reference)], (fid, mine)
        compared += 1
    assert compared == sum(1 for f in table.features if not f.startswith("keyword:"))


def test_every_keyword_row_has_a_name():
    ids = [f for c in ("crystal", "qe", "lammps") for f in codes.get(c).capabilities.versions.features
           if f.startswith("keyword:")]
    assert len(ids) == 3
    assert set(ids) <= set(versions.KEYWORD_NAMES), sorted(set(ids) - set(versions.KEYWORD_NAMES))
    rows = {r["id"]: r for c in ("qe", "lammps") for r in versions.feature_rows(c, OfferContext())}
    assert [rows[f]["feature"] for f in ids] == ["diagonalization = 'ppcg'", "starting_magnetization of 1 or more",
                                                 "thermo_modify colname"]
    assert {rows[f]["group"] for f in ids} == {"Keywords"}


def test_a_keyword_row_reads_its_status_and_the_tables_note():
    ctx = OfferContext(versions={"qe": "7.2"})
    row = next(r for r in versions.feature_rows("qe", ctx) if r["id"] == "keyword:starting_magnetization>=1")
    f = codes.get("qe").capabilities.versions.features[row["id"]]
    assert (row["status"], row["note"]) == ("untested", f.note)      # never "needs": offer() reads no keyword row
    assert row["status"] == base.feature_status(codes.get("qe"), f, base._key(codes.get("qe"), "7.2"))


def test_groups_and_labels_by_axis():
    rows = versions.feature_rows("crystal", OfferContext())
    assert [r["group"] for r in rows] == sorted((r["group"] for r in rows), key=versions.FEATURE_GROUPS.index)
    by = {r["id"]: r for r in rows}
    assert (by["calc_type:OPT"]["group"], by["calc_type:OPT"]["feature"]) == ("Calculation types", "OPT")
    assert (by["method:r2SCAN"]["group"], by["method:r2SCAN"]["feature"]) == ("Methods", "r2SCAN")
    assert (by["spin_mode:2c"]["group"], by["spin_mode:2c"]["feature"]) == ("Keywords", "the 2c spin mode")
    lmp = {r["id"]: r for r in versions.feature_rows("lammps", OfferContext())}
    assert lmp["method:UFF4MOF"]["feature"] == "UFF4MOF"


def test_no_table_gives_no_rows(monkeypatch):
    import dataclasses
    backend = codes.get("qe")
    monkeypatch.setattr(backend, "_capabilities", dataclasses.replace(backend.capabilities, versions=None))
    assert versions.feature_rows("qe", OfferContext()) == []
