"""Compare shows one row per quantity (U-091, U-104; G2-11, G2b-35).

Each column's rows are annotated with its own run's basis (``units.annotate``), so a key stored in two units is one
row under the kept key in every column, a column that stores only the other unit shows its value converted, the input
cell beside the final one is one block when every column's two values are equal, and a magnetization below 1e-6 μB
prints "0". Three runs of three codes of the example suite (diamond: CRYSTAL's SP, Quantum ESPRESSO's SP, a LAMMPS
minimization staged beside them), through Compare's route and ``mace database --action compare --calcs``.
"""
import json

from test_uxr2_i1_util import suite, suite_db, cli, st_of, calc_by_type, rows  # noqa: F401
import test_fix_p3d_rows as P


def _three(db):
    crystal = calc_by_type(db, "diamond", "SP")
    qe = rows(db, "SELECT calc_id FROM calculations WHERE material_id = 'diamond' AND code = 'qe'")[0]["calc_id"]
    lmp = P.stage_lammps(db, after=P.later(P.newest(db, "diamond")))
    return [crystal, qe, lmp]


def test_no_quantity_twice(suite):
    root, db = suite
    from mace.gui import db_routes
    from mace.properties import units
    ids = _three(db)
    for pair in (ids[:2], ids):
        doc = db_routes.compare_doc(st_of(root), db, pair)
        names = [r["name"] for r in doc["rows"]]
        assert len(names) == len(set(names)), names
        for head, group in units.same_quantity_groups().items():
            assert len([n for n in group if n in names]) <= 1, (head, [n for n in group if n in names])
        cli_doc = json.loads(cli(root, "database", "--action", "compare", "--calcs", ",".join(pair), "--json",
                                 "--db-path", db).stdout)
        assert [r["name"] for r in cli_doc["rows"]] == names
        text = cli(root, "database", "--action", "compare", "--calcs", ",".join(pair), "--db-path", db).stdout
        labels = [x.strip().split(" .")[0] for x in text.splitlines() if " .." in x]
        twins = [r["label_plain"] for r in doc["rows"] if any(n in names for n in units.same_quantity_groups().get(
            r["name"], ())[1:])]
        assert not twins, twins                         # each printed row is one key, no unit twin beside it
        assert len(labels) <= len(names), labels
        final = {r["name"]: r["values"] for r in doc["rows"]}
        both = [n for n in final if n.startswith("initial_") and n[len("initial_"):] in final]
        assert not both or any(final[n] != final[n[len("initial_"):]] for n in both), both
        for r in doc["rows"]:
            if r["name"] in ("qe_total_magnetization_mub", "qe_absolute_magnetization_mub"):
                stored = rows(db, "SELECT property_value FROM properties WHERE calc_id = ? AND property_name = ?",
                              (pair[1], r["name"]))[0]["property_value"]
                if abs(stored) < 1e-6:
                    assert r["values"][1] == "0", r



def test_the_input_cell_joins_the_cell_when_every_column_agrees(suite):
    """The audit's own case (G2b-35, `UXR-G2/m01_compare_mixed_values_p2.png`): diamond's CRYSTAL SP, Quantum ESPRESSO
    SP and a LAMMPS minimization, whose input cell equals the final cell in every column, show the cell once, though
    another input row (the density, which the CRYSTAL run stores for its final structure only) differs from its final
    row; an SP beside an OPT that moved the cell keeps both blocks. The route and the CLI print the same rows."""
    root, db = suite
    from mace.gui import db_routes
    crystal = calc_by_type(db, "diamond", "SP")
    qe = rows(db, "SELECT calc_id FROM calculations WHERE material_id = 'diamond' AND code = 'qe' AND "
                  "calc_type = 'SP'")[0]["calc_id"]
    lmp = P.stage_lammps(db, after=P.later(P.newest(db, "diamond")))
    for ids, joined in (([crystal, qe, lmp], True), ([crystal, calc_by_type(db, "diamond", "OPT")], False)):
        doc = db_routes.compare_doc(st_of(root), db, ids)
        by = {r["name"]: r for r in doc["rows"]}
        cell = [n for n, r in by.items() if n.startswith("initial_") and r["group"] == "Lattice"]
        cli_doc = json.loads(cli(root, "database", "--action", "compare", "--calcs", ",".join(ids), "--json",
                                 "--db-path", db).stdout)
        assert [r["name"] for r in cli_doc["rows"]] == list(by)
        text = cli(root, "database", "--action", "compare", "--calcs", ",".join(ids), "--db-path", db).stdout
        if joined:
            assert not cell, [by[n]["label_plain"] for n in cell]
            assert not [x for x in text.splitlines() if "(cell, input)" in x], text
            assert [x for x in text.splitlines() if x.lstrip().startswith("a (cell)")], text
        else:
            assert cell and any(by[n]["values"] != by[n[len("initial_"):]]["values"] for n in cell), cell
