"""The Calculation page's plot documents of a phonon run and of a slab's or chain's XFAC run (U-087, U-106;
G2-03, EXT2-18, EXT2-19).

A phonon run's band and DOS documents say ``domain: "phonon"`` and carry the headings "Phonon bands" and "Phonon
DOS"; the page lists only the kinds a run has data for (``plots[].kinds``), so no request answers 404. An XFAC run of
a slab or a polymer answers its stored structure factors as a table with a note, not a powder pattern (which needs a
3D crystal). On the example suite's diamond, hBN and polyacetylene runs.
"""
import pytest

from test_uxr2_i1_util import suite, suite_db, st_of, rows  # noqa: F401


def _calc(db, mid, calc_type, subtype=None):
    got = rows(db, "SELECT calc_id FROM calculations WHERE material_id = ? AND calc_type = ? AND "
                   "IFNULL(calc_subtype, '') = ? ORDER BY calc_id", (mid, calc_type, subtype or ""))
    return got[0]["calc_id"] if got else None


@pytest.mark.parametrize("subtype, kind, heading", [("PHONON_BAND", "band", "Phonon bands"),
                                                    ("PHONON_DOS", "dos", "Phonon DOS")])
def test_a_phonon_run_says_so(suite, subtype, kind, heading):
    root, db = suite
    from mace.gui import db_routes
    cid = _calc(db, "diamond", "FREQ", subtype)
    assert cid, subtype
    st = st_of(root)
    kinds = db_routes.calc_doc(st, db, cid)["plot_kinds"]
    assert kinds["phonon"] == [kind], kinds
    doc = db_routes.plot_doc(st, db, cid, kind)
    assert doc["domain"] == "phonon" and doc["heading"] == heading, (doc.get("domain"), doc.get("heading"))
    band = _calc(db, "diamond", "BAND")
    assert db_routes.plot_doc(st, db, band, "band")["domain"] == "electronic"


@pytest.mark.parametrize("mid", ["hBN", "polyacetylene"])
def test_a_low_dimensional_xfac_run_answers_its_table(suite, mid):
    root, db = suite
    from mace.gui import db_routes
    from mace.codes.crystal.properties.xfac import read_xfac
    from test_uxr2_i1_util import output_of
    cid = _calc(db, mid, "XFAC")
    doc = db_routes.plot_doc(st_of(root), db, cid, "xfac")
    assert doc["powder"] is False
    assert doc["note"] == "A powder pattern needs a 3D crystal; these are the stored structure factors."
    want = [[*r["hkl"], r["F"]] for r in read_xfac(output_of(db, cid))["factors"]]
    assert want and doc["table"] == want
    assert "peaks" not in doc


def test_a_crystal_keeps_its_powder_pattern(suite):
    root, db = suite
    from mace.gui import db_routes
    cid = _calc(db, "diamond", "XFAC")
    doc = db_routes.plot_doc(st_of(root), db, cid, "xfac")
    assert doc["powder"] is True and doc["peaks"], sorted(doc)
