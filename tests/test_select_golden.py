"""The Key results of the example suite's database and of the mixed one against their golden (FIX-P456d WO-1).

Independent source (V2, rule e of DBV-SPEC §7): ``tests/data/select_golden/key_results_{suite,mixed}.json``, written
from ``rows.key_results`` at ``14ff45264`` before its FREQ families were handed to ``mace.properties.select``; its
thermodynamic cells hold the dispersion run's values (the README lists the two cells that moved, with both numbers
and their lines in the outputs).
"""
import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)

GOLDEN = Path(__file__).resolve().parent / "data" / "select_golden"


def walk(db):
    from mace.properties import rows
    out = []
    with sqlite3.connect(str(db)) as conn:
        for (mid,) in conn.execute("SELECT material_id FROM materials ORDER BY material_id"):
            for r in rows.key_results(conn, mid)["rows"]:
                if r["key"] == "fermi_energy_au":       # the golden holds the stored number, in Hartree
                    r["value"] /= 27.211386245988
                out.append({"material_id": mid, "family": r["family"], "method": r["method"], "primary": r["primary"],
                            "key": r["key"], "value": r["value"], "type_label": r["type_label"]})
    return out


def _same(want, got):
    """One cell: every field equal, a float to 1e-9 relative (a value derived with numpy, such as an effective mass or
    a bulk modulus, differs in its last digits between numpy builds: popt against py312, as golden item 19 rounds)."""
    if set(want) != set(got):
        return False
    for k, w in want.items():
        g = got[k]
        if isinstance(w, float) and isinstance(g, (int, float)) and not isinstance(g, bool):
            if g != pytest.approx(w, rel=1e-9, abs=1e-12):
                return False
        elif w != g:
            return False
    return True


def _check(got, name):
    want = json.loads((GOLDEN / f"key_results_{name}.json").read_text())
    k = lambda r: (r["material_id"], r["family"], str(r["method"]), r["primary"])   # noqa: E731
    by_want, by_got = {k(r): r for r in want}, {k(r): r for r in got}
    assert set(by_got) == set(by_want), sorted(set(by_got) ^ set(by_want), key=str)[:8]
    diff = [(key, by_want[key]["value"], by_got[key]["value"]) for key in by_want if not _same(by_want[key], by_got[key])]
    assert diff == [], diff[:8]
    assert len(want) > 150


def test_the_suites_key_results(suite_db):  # noqa: F811
    _check(walk(suite_db), "suite")


def test_the_mixed_databases_key_results(suite_db, tmp_path):  # noqa: F811
    import test_fix_p3d_rows as P
    root = tmp_path / "mixed"
    shutil.copytree(suite_db.parent, root)
    db = root / "materials.db"
    P.stage_lammps(db, "diamond", after=P.later(P.newest(db, "diamond")))
    _check(walk(db), "mixed")


def test_the_thermodynamic_cells_are_the_dispersion_runs(suite_db):  # noqa: F811
    got = {(r["material_id"], r["family"], r["method"]): r for r in walk(suite_db)}
    for mid, method in (("diamond", "B3LYP-D3BJ"), ("hBN", "HSESOL3C"), ("polyacetylene", "HSESOL3C"),
                        ("EC", "HSESOL3C")):
        for fam in ("zpe", "gibbs"):
            assert got[(mid, fam, method)]["type_label"] == "Phonon DOS (FREQ)", (mid, fam)
    assert got[("diamond", "zpe", "B3LYP-D3BJ")]["value"] == pytest.approx(0.371162275802, abs=1e-12)
