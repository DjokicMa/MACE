"""A calculation type's long name for the Database pages (U-097, G2-28e; round 228 item 21 (a)).

``rows.calc_type_label`` gives the kind's title from ``mace.core.calc_types`` in sentence case with the keyword in
brackets ("Geometry optimization (OPT)"), a phonon run as ``type_label`` names it; ``db_routes`` sends it beside every
``calc_type``. The CLI keeps the keyword. On the example suite with a LAMMPS minimization staged beside diamond.
"""
import pytest

from test_uxr2_i1_util import suite, suite_db, cli, st_of, calc_by_type  # noqa: F401
import test_fix_p3d_rows as P


@pytest.mark.parametrize("calc_type, subtype, want", [
    ("OPT", None, "Geometry optimization (OPT)"), ("SP", None, "Single point energy (SP)"),
    ("BAND", None, "Band structure (BAND)"), ("DOSS", None, "Density of states (DOSS)"),
    ("ELASTIC", None, "Elastic constants (ELASTIC)"), ("QHA", None, "Quasi-harmonic approximation (QHA)"),
    ("CHARGE+POTENTIAL", None, "Charge density and potential (CHARGE+POTENTIAL)"),
    ("XFAC", None, "X-ray structure factors (XFAC)"), ("TAU", None, "Relaxation time (TAU)"),
    ("MD", None, "Molecular dynamics (MD)"), ("FREQ", "PHONON_DOS", "Phonon DOS (FREQ)"),
    ("FREQ", None, "Frequency calculation (FREQ)"), ("NOT_A_KIND", None, "NOT_A_KIND"),
])
def test_the_long_name(calc_type, subtype, want):
    from mace.properties import rows
    assert rows.calc_type_label(calc_type, subtype) == want


def test_the_database_pages_send_it_and_the_cli_keeps_the_keyword(suite):
    root, db = suite
    from mace.gui import db_routes
    lmp = P.stage_lammps(db, after=P.later(P.newest(db, "diamond")))
    st = st_of(root)
    doc = db_routes.calc_doc(st, db, lmp)
    assert (doc["calc"]["calc_type"], doc["calc"]["calc_type_label"]) == ("OPT", "Geometry optimization (OPT)")
    mat = db_routes.material_doc(st, db, "diamond")
    assert all(c["calc_type_label"] for c in mat["calculations"])
    band = next(c for c in mat["calculations"] if c["calc_type"] == "BAND")
    assert band["calc_type_label"] == "Band structure (BAND)"
    opt = calc_by_type(db, "diamond", "OPT")
    cmp = db_routes.compare_doc(st, db, [opt, lmp])
    assert [c["calc_type_label"] for c in cmp["calcs"]] == ["Geometry optimization (OPT)"] * 2
    text = cli(root, "database", "--action", "calculations", "--material-id", "diamond", "--db-path", db).stdout
    assert "Geometry optimization" not in text and f"OPT  {lmp}" in text, text
