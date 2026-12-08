"""``mace database --action compare --calcs``'s table fits the terminal (U-108, CLI-116).

Columns are headed [1], [2], ...; a legend above the table names each column's whole id, code, type and method;
value columns are 16 wide, so three runs fit 100 columns and two fit 80; a row with no value in any column is left out,
and the energies of runs of different methods are one closing line. Three runs of three codes of the example suite.
"""
from test_uxr2_i1_util import suite, suite_db, cli, calc_by_type, rows  # noqa: F401
import test_fix_p3d_rows as P


def _text(root, db, ids):
    return cli(root, "database", "--action", "compare", "--calcs", ",".join(ids), "--db-path", db).stdout


def test_three_runs_fit_100_columns(suite):
    root, db = suite
    crystal = calc_by_type(db, "diamond", "SP")
    qe = rows(db, "SELECT calc_id FROM calculations WHERE material_id = 'diamond' AND code = 'qe' AND "
                  "calc_type = 'SP'")[0]["calc_id"]
    lmp = P.stage_lammps(db, after=P.later(P.newest(db, "diamond")))
    ids = [crystal, qe, lmp]
    text = _text(root, db, ids)
    lines = text.splitlines()
    assert max(len(x) for x in lines) <= 100, [x for x in lines if len(x) > 100]
    for k, cid in enumerate(ids, 1):
        legend = next(x for x in lines if x.lstrip().startswith(f"[{k}]"))
        assert cid in legend, legend                                      # the id whole
    head = next(x for x in lines if "[1]" in x and "[2]" in x and "[3]" in x)
    assert head.index("[2]") - head.index("[1]") == 16, head
    dashed = [x for x in lines if " .." in x and
              {x[47 + 16 * i:47 + 16 * (i + 1)].strip() or "—" for i in range(3)} == {"—"}]
    assert not dashed, dashed
    assert "Energies are not shown: the runs use different methods" in lines[-1], lines[-3:]


def test_two_runs_fit_80_columns(suite):
    root, db = suite
    ids = [calc_by_type(db, "diamond", "SP"), calc_by_type(db, "diamond", "OPT")]
    lines = _text(root, db, ids).splitlines()
    assert max(len(x) for x in lines) <= 80, [x for x in lines if len(x) > 80]
    for k, cid in enumerate(ids, 1):
        assert cid in next(x for x in lines if x.lstrip().startswith(f"[{k}]"))
