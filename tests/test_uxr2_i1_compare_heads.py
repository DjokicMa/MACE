"""Compare's column heads and its energy rows (U-095, G2-25, CD-2; round 228 item 23 row 1 (a)).

Each column's ``head`` names the material, the type, the code by its prose name and the method; ``cell_kind`` says
which cell its rows are of; the reason names the runs as the heads do, never by id. When the runs use different
methods the energy rows leave ``rows`` and one ``energy_note`` says why, also printed once by ``mace database
--action compare --calcs``; runs of one method are compared as before. Three runs of three codes of the example suite.
"""
import json

from test_uxr2_i1_util import suite, suite_db, cli, st_of, calc_by_type, rows  # noqa: F401
import test_fix_p3d_rows as P


def test_heads_cells_and_the_energy_note(suite):
    root, db = suite
    from mace.gui import db_routes
    crystal = calc_by_type(db, "diamond", "SP")
    qe = rows(db, "SELECT calc_id FROM calculations WHERE material_id = 'diamond' AND code = 'qe' AND "
                  "calc_type = 'SP'")[0]["calc_id"]
    lmp = P.stage_lammps(db, after=P.later(P.newest(db, "diamond")))
    ids = [crystal, qe, lmp]
    doc = db_routes.compare_doc(st_of(root), db, ids)
    methods = [c["method"] for c in doc["calcs"]]
    assert doc["calcs"][0]["head"] == "diamond · SP · CRYSTAL / B3LYP-D3BJ", doc["calcs"][0]
    assert doc["calcs"][1]["head"] == f"diamond · SP · Quantum ESPRESSO / {methods[1]}", doc["calcs"][1]
    assert doc["calcs"][2]["head"] == f"diamond · OPT · LAMMPS / {methods[2]}", doc["calcs"][2]
    assert [c["cell_kind"] for c in doc["calcs"]] == ["primitive cell", "cell as run", "cell as run"]
    want = f"Energies are not shown: the runs use different methods ({', '.join(dict.fromkeys(methods))})."
    assert doc["energy_note"] == want and doc["energies_comparable"] is False
    assert not [r["name"] for r in doc["rows"] if r["energy"]], [r["name"] for r in doc["rows"] if r["energy"]]
    assert not any(c in doc["reason"] for c in ids), doc["reason"]
    assert "diamond · SP · CRYSTAL is B3LYP-D3BJ" in doc["reason"], doc["reason"]
    j = json.loads(cli(root, "database", "--action", "compare", "--calcs", ",".join(ids), "--json", "--db-path",
                       db).stdout)
    assert j["energy_note"] == want and [c["head"] for c in j["calcs"]] == [c["head"] for c in doc["calcs"]]
    text = cli(root, "database", "--action", "compare", "--calcs", ",".join(ids), "--db-path", db).stdout
    assert text.count(want) == 1, text


def test_runs_of_one_method_compare_their_energies(suite):
    root, db = suite
    from mace.gui import db_routes
    sp, opt = calc_by_type(db, "diamond", "SP"), calc_by_type(db, "diamond", "OPT")
    doc = db_routes.compare_doc(st_of(root), db, [sp, opt])
    assert doc["energies_comparable"] is True and doc["energy_note"] is None and doc["reason"] is None
    energy = [r for r in doc["rows"] if r["energy"]]
    assert energy and all(v not in (None, "") for r in energy for v in r["values"] if v is not None)
    assert [c["cell_kind"] for c in doc["calcs"]] == ["primitive cell", "primitive cell"]
