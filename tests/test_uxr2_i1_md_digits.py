"""An MD run's averages per atom show their significant digits, not nine decimals (U-135's digits; C3-448).

``units.display_decimals`` gave an energy key ``full_precision`` its unit's decimals (eV: 9), the precision of a
printed total energy; an MD average or drift per atom is neither, so it keeps its own significant digits. One path:
the Properties tab's ``display`` and the thermo footer of ``mace plotting --thermo`` (``thermo.footer_lines``) show
the same text. On the example suite's LAMMPS MD run.
"""
from pathlib import Path
from types import SimpleNamespace

from test_uxr2_i1_util import suite, suite_db, rows  # noqa: F401

KEYS = ("md_mean_potential_energy_ev_per_atom", "md_etotal_drift_ev_per_atom")


def test_one_set_of_digits(suite):
    root, db = suite
    from mace.gui import properties_routes
    from mace.plotting import thermo
    from mace.properties import units
    for k in KEYS:
        assert units.display_decimals(k, "eV/atom") is None, k
    md = rows(db, "SELECT calc_id FROM calculations WHERE code = 'lammps' AND calc_type = 'MD'")[0]["calc_id"]
    top = Path(root).resolve()
    st = SimpleNamespace(root=top, rel=lambda p: Path(p).resolve().relative_to(top).as_posix(),
                         resolve=lambda p: (top / p).resolve())
    shown = {r["name"]: r for r in properties_routes.run_view(st, None, hint=st.rel(db), calc_id=md)["rows"]}
    model = thermo.view_model(db, md)
    foot = " ".join(thermo.footer_lines(model, width=400))
    scal = {s["key"]: s for s in model["scalars"]}
    for k in KEYS:
        if k not in shown:
            continue
        text = shown[k]["display"]
        assert len(text.split(".")[-1].split("e")[0]) < 9, (k, text)
        assert scal[k]["display"] == text and text in foot, (k, text, scal[k]["display"])
    assert any(k in shown for k in KEYS), sorted(shown)
