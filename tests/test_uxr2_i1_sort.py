"""One sort rule for property rows (U-086, U-090; G2-02, G2-08).

``display.rows_sorted`` orders the rows where they are made (``rows.read``, ``rows.rows``: each row carries its
``order``): the group by ``display.GROUP_ORDER``, then the group's own row order (Lattice: a, b, c, α, β, γ), then the
name. The Calculation page's Results, the Properties tab, Compare and ``mace database --action properties`` list the
groups and rows of diamond's SP run in that one order, and no group heading comes twice.
"""
from pathlib import Path
from types import SimpleNamespace

from test_uxr2_i1_util import suite, suite_db, cli, st_of, calc_by_type, rows  # noqa: F401

LATTICE = ["primitive_a", "primitive_b", "primitive_c", "primitive_alpha", "primitive_beta", "primitive_gamma"]


def _st(root):
    top = Path(root).resolve()
    return SimpleNamespace(root=top, rel=lambda p: Path(p).resolve().relative_to(top).as_posix(),
                           resolve=lambda p: (top / p).resolve())


def _groups(rows):
    out = []
    for r in rows:
        if not out or out[-1] != r["group"]:
            out.append(r["group"])
    return out


def test_one_order_on_every_route(suite, suite_db):  # noqa: F811
    root, db = suite
    from mace.gui import db_routes, properties_routes
    st = _st(root)
    sp, opt = calc_by_type(db, "diamond", "SP"), calc_by_type(db, "diamond", "OPT")
    doc = properties_routes.run_view(st, None, hint=st.rel(db), calc_id=sp)          # the Calculation page
    shown = doc["rows"]
    assert [r["order"] for r in shown] == list(range(len(shown)))
    groups = _groups(shown)
    assert len(groups) == len(set(groups)), groups                                 # no heading twice
    from mace.properties import display
    assert [display.group_order(g) for g in groups] == sorted(display.group_order(g) for g in groups), groups
    names = [r["name"] for r in shown]
    lattice = [n for n in names if n in LATTICE]
    assert lattice == [n for n in LATTICE if n in names] and len(lattice) == 6, lattice
    # the Properties tab: the output by its path, in the suite's own folder (where the database records it)
    out = rows(suite_db, "SELECT output_file FROM calculations WHERE calc_id = ?", (sp,))[0]["output_file"]
    tab = properties_routes.run_view(_st(suite_db.parent), Path(out), hint="materials.db")
    assert tab["state"] == "db" and [r["name"] for r in tab["rows"]] == names, tab.get("state")
    cmp = db_routes.compare_doc(st_of(root), db, [sp, opt])                           # Compare
    both = [r["name"] for r in cmp["rows"]]
    assert [n for n in both if n in names] == [n for n in names if n in both]
    assert len(_groups(cmp["rows"])) == len(set(_groups(cmp["rows"])))
    text = cli(root, "database", "--action", "properties", "--calc-id", sp, "--db-path", db).stdout
    heads = [x for x in text.splitlines() if x and not x.startswith(" ") and x in set(groups)]
    assert heads == [g for g in groups if any(r["group"] == g and not r.get("merged_into") for r in shown)], text
    labels = [x.strip().split(" .")[0] for x in text.splitlines() if x.startswith("  ") and "(primitive)" in x]
    assert labels[:6] == ["a (primitive)", "b (primitive)", "c (primitive)", "α (primitive)", "β (primitive)",
                          "γ (primitive)"], labels
