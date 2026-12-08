"""Per atom of a supercell phonon run's thermodynamic values divides by the primitive cell's atoms (FIX-P456d, WO-8's
check confirmed by CRT-FIX-P456-bcde M3, fixed with WO-1).

Independent sources (V2): the suite's phonon-DOS outputs themselves. CRYSTAL prints the thermodynamic functions per
primitive cell ("AU/CELL  EV/CELL" table; the frequencies of a SCELPHONO supercell are those of the primitive cell at
the supercell's k points: CRYSTAL23 manual, SCELPHONO p. 73, section 9.1.1 p. 250), so the atoms per atom divides by
are "NUMBER OF ATOMS PER SUPERCELL" over the determinant of the "EXPANSION MATRIX OF PRIMITIVE CELL" (its nonzero
diagonal: 2x2x2 for diamond, 2x2 for hBN, 2 for polyacetylene), both read here from each output.
"""
import re
import sqlite3
from pathlib import Path

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)

RUNS = {"diamond": "2-dense-3d/diamond/PHONON_DOS/diamond_phonon_dos.out",
        "hBN": "3-slab-2d/hBN/PHONON_DOS/hBN_phonon_dos.out",
        "polyacetylene": "4-polymer-1d/polyacetylene/PHONON_DOS/polyacetylene_phonon_dos.out"}


def primitive_atoms(out: Path):
    text = out.read_text(errors="replace")
    n = int(re.search(r"NUMBER OF ATOMS PER SUPERCELL\s+(\d+)", text).group(1))
    rows = re.search(r"EXPANSION MATRIX OF PRIMITIVE CELL\s*\n\s*E1(.*)\n\s*E2(.*)\n\s*E3(.*)\n", text).groups()
    diag = [float(r.split()[k]) for k, r in enumerate(rows)]
    cells = 1
    for d in diag:
        cells *= int(round(d)) if d else 1
    return n, n // cells


@pytest.mark.parametrize("mid", sorted(RUNS))
def test_per_atom_of_a_supercell_phonon_runs_thermodynamics(suite_db, mid):  # noqa: F811
    from mace.gui import properties_routes as PR
    from test_properties_edges import St
    root = suite_db.parent
    n_super, n_prim = primitive_atoms(root / RUNS[mid])
    assert n_prim < n_super
    with sqlite3.connect(str(suite_db)) as conn:
        cid = conn.execute("SELECT calc_id FROM calculations WHERE material_id = ? AND calc_type = 'FREQ' AND "
                           "calc_subtype = 'PHONON_DOS'", (mid,)).fetchone()[0]
    view = PR.run_view(St(root), None, hint=suite_db.name, calc_id=cid)
    by = {r["name"]: r for r in view["rows"]}
    for name in ("zero_point_energy_ev", "gibbs_free_energy_ev", "electronic_energy_ev"):
        assert by[name]["extensive"] and by[name]["atoms"] == n_prim, (name, by[name].get("atoms"))
    assert by["total_energy_ev"]["atoms"] == n_super            # the supercell's own SCF energy
