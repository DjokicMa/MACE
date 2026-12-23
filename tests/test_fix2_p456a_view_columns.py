"""Every export column that is a stored key of a Key result family holds the Database view's cell on every route
(FIX2-P456a RF456-R1-7; ruling 14a: "exported and filtered values of a material now follow the Database view").

The view is ``mace.properties.rows.key_results`` (the Material page, the Materials view's columns and ``calculations
--summary``) on the example suite's database built through ``mace_cli`` (``test_bld_screen.suite_db``). A column is a
stored key of a family of ``rows.KEY_RESULTS``; its expected cell for a material:

- the family's cell where the view shows one and the cell is the column's quantity: for ``gap`` and ``direct_gap`` (one
  quantity under two keys: the gap along the BAND path, ``band_*_gap_ev``, or of the SCF's k points, ``band_gap`` and
  ``direct_band_gap``; ``mace.utils.property_keys``) every key's column; for any other family only the key the cell is
  of (``energy``: ``total_energy_corrected_ev`` and ``total_energy_ev`` are two quantities, so ``total_energy_ev`` keeps
  the uncorrected energy where the view shows the corrected one);
- else the stored key by the rule (``mace.properties.select``), as before.

At the base the column ``direct_band_gap`` held the SP's stored key (hBN 6.1238) where the view shows the BAND run's
direct gap, and ``fermi_energy_au`` the OPT's Fermi energy of graphene where the view shows the SP's. Independent
source (V2) of hBN's direct gap: the BAND run's own band file ``3-slab-2d/hBN/BAND/hBN_band.BAND.DAT`` (12 electrons,
two spin blocks: the smallest vertical distance between band 6 and band 7 at one k point, in Hartree).

Routes: the CLI export and the GUI export (``mace.gui.db.export``), the CLI filter in both grammars and the GUI's
``filter_ids``, ``compare --materials``, ``correlate``, ``distribution`` and ``aggregate`` through ``mace_cli``. The MCP
tools hold no export and no property expression (``db_search``'s ``property`` is "stored at all"): nothing to check.
"""
import json
import lzma
import sqlite3
import statistics

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)
from test_value_parity_routes import CLI, REPO_ROOT, _listed, cell_value, cli  # noqa: F401

#: the families whose keys are one quantity found two ways (each key's column holds the family's cell)
ONE_QUANTITY = ("gap", "direct_gap")
HARTREE_EV = 27.211386245988          # CODATA 2018


def _columns():
    from mace.properties import rows
    return [(k, f) for k, (f, _one) in rows.view_columns().items()]     # a key in two families: its first


COLUMNS = _columns()


@pytest.fixture(scope="module")
def suite(suite_db):  # noqa: F811
    return suite_db.parent, suite_db


@pytest.fixture(scope="module")
def cells(suite):
    """(expected, old): {column: {material: value}}: the view's cell by the rule above, and the stored key's cell."""
    from mace.properties import rows, select
    _root, db = suite
    with sqlite3.connect(str(db)) as conn:
        ids = [r[0] for r in conn.execute("SELECT material_id FROM materials ORDER BY material_id")]
        view = {mid: {r["family"]: dict(r, value=cell_value(conn, r)) for r in rows.key_results(conn, mid)["rows"]
                      if r["primary"]} for mid in ids}
        stored = select.material_values(conn, [k for k, _f in COLUMNS], ids)
    expected, old = {}, {}
    for col, fam in COLUMNS:
        for mid in ids:
            o = select.values(stored[mid]).get(col)
            o = o["value"] if o else None
            r = view[mid].get(fam)
            e = r["value"] if r is not None and (fam in ONE_QUANTITY or r["key"] == col) else o
            old.setdefault(col, {})[mid] = o
            expected.setdefault(col, {})[mid] = e
    return expected, old


def test_hbn_direct_gap_is_the_band_files():
    """V2: hBN's BAND direct gap from its band file, the number the view shows and the columns must carry."""
    text = lzma.decompress((REPO_ROOT / "examples/suite/3-slab-2d/hBN/BAND/hBN_band.BAND.DAT.xz").read_bytes()).decode()
    best = None
    for line in text.splitlines():
        if line.startswith(("#", "@", "&")) or not line.strip():
            continue
        e = [float(x) for x in line.split()]
        gap = e[1 + 6] - e[1 + 5]                 # band 7 - band 6 (12 electrons: 6 per spin channel)
        best = gap if best is None else min(best, gap)
    assert best * HARTREE_EV == pytest.approx(5.985443730053766, abs=2e-5)


def test_the_view_shows_the_band_runs_direct_gap_for_hbn(cells):
    expected, old = cells
    assert expected["direct_band_gap"]["hBN"] == pytest.approx(5.985443730053766, abs=1e-9)
    assert old["direct_band_gap"]["hBN"] == pytest.approx(6.1238)          # the SP's stored key
    assert any(expected[c] != old[c] for c, _f in COLUMNS)


def _export(root, db, tmp_path):
    out = tmp_path / "x.json"
    cli(root, "database", "--action", "export", "--format", "json", "--output", out, "--db-path", db)
    return {r["material_id"]: r for r in json.loads(out.read_text())["data"]}


@pytest.fixture(scope="module")
def cli_export(suite, tmp_path_factory):
    root, db = suite
    return _export(root, db, tmp_path_factory.mktemp("cli_export"))


@pytest.fixture(scope="module")
def gui_export(suite):
    from mace.gui import db as gui_db
    _root, db = suite
    return {r["material_id"]: r for r in json.loads(gui_db.export(db, "json"))["data"]}


def _differ(got, want):
    return [(mid, w, got.get(mid)) for mid, w in want.items() if got.get(mid) != w]


@pytest.mark.parametrize("col", [c for c, _f in COLUMNS])
def test_cli_export(cells, cli_export, col):
    want = cells[0][col]
    assert _differ({mid: r.get(col) for mid, r in cli_export.items()}, want) == []


@pytest.mark.parametrize("col", [c for c, _f in COLUMNS])
def test_gui_export(cells, gui_export, col):
    want = cells[0][col]
    assert _differ({mid: r.get(col) for mid, r in gui_export.items()}, want) == []


def _thresholds(cells, col):
    """The median of the column's values and, for each material whose view cell and stored key differ, a value
    between the two (or above both where one is missing): a filter ``col < t`` tells the two apart."""
    expected, old = cells
    want = {m: v for m, v in expected[col].items() if isinstance(v, (int, float))}
    if not want:
        return []
    ts = {statistics.median(sorted(set(want.values())))}
    for m, e in want.items():
        o = old[col].get(m)
        if isinstance(o, (int, float)) and o != e:
            ts.add((o + e) / 2)
        elif o is None:
            ts.add(max(want.values()) + 1)
    return sorted(ts)


def _plain(t):
    """``t`` written without an exponent: the advanced grammar reads no ``1.5e-08`` (its number token is
    ``-?\\d+\\.\\d+``; reported, not this row's)."""
    from decimal import Decimal
    return format(Decimal(repr(float(t))), "f")


@pytest.mark.parametrize("col", [c for c, _f in COLUMNS])
def test_gui_filter(suite, cells, col):
    from mace.gui import db as gui_db
    _root, db = suite
    want = {m: v for m, v in cells[0][col].items() if isinstance(v, (int, float))}
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        for t in _thresholds(cells, col):
            assert gui_db.filter_ids(conn, [f"{col} < {_plain(t)}"]) == {m for m, v in want.items() if v < t}, t


@pytest.mark.parametrize("col", [c for c, _f in COLUMNS])
def test_cli_filter_both_grammars(suite, cells, col):
    root, db = suite
    want = {m: v for m, v in cells[0][col].items() if isinstance(v, (int, float))}
    for t in _thresholds(cells, col):
        for expr in (f"{col} < {_plain(t)}", f"{col} < {_plain(t)} AND formula IS NOT NULL"):  # basic and advanced
            text = cli(root, "database", "--action", "query", "--filter", expr, "--db-path", db).stdout
            got, exp = _listed(text, set(cells[0][col])), {m for m, v in want.items() if v < t}
            # the heading counts every match; the rows are the first 20 (mace_cli's listing: then "... and N more")
            assert f"Materials matching ({len(exp)} of " in text, (expr, text[:300])
            assert got <= exp and len(got) == min(len(exp), 20), (expr, sorted(exp - got), text[-2000:])


@pytest.fixture(scope="module")
def compared(suite, cells):
    root, db = suite
    return json.loads(cli(root, "database", "--action", "compare", "--materials", ",".join(sorted(cells[0][COLUMNS[0][0]])),
                          "--properties", ",".join(c for c, _f in COLUMNS), "--output-format", "json",
                          "--db-path", db).stdout)


@pytest.mark.parametrize("col", [c for c, _f in COLUMNS])
def test_compare(cells, compared, col):
    got = {mid: m["properties"].get(col, {}).get("value") for mid, m in compared["materials"].items()}
    assert _differ(got, cells[0][col]) == []


def _numeric(cells, col):
    return {m: float(v) for m, v in cells[0][col].items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


@pytest.fixture(scope="module")
def correlated(suite):
    root, db = suite
    pairs = ";".join(f"{c},atoms_in_unit_cell" for c, _f in COLUMNS)
    return json.loads(cli(root, "database", "--action", "correlate", "--properties", pairs, "--min-samples", "1",
                          "--top-n", "1000", "--output-format", "json", "--db-path", db).stdout)


@pytest.mark.parametrize("col", [c for c, _f in COLUMNS])
def test_correlate(suite, cells, correlated, col):
    from mace.properties import select
    _root, db = suite
    with sqlite3.connect(str(db)) as conn:
        atoms = {m: e["atoms_in_unit_cell"]["value"] for m, e in
                 select.material_values(conn, ["atoms_in_unit_cell"]).items() if "atoms_in_unit_cell" in e}
    want = {m: v for m, v in _numeric(cells, col).items() if isinstance(atoms.get(m), (int, float))}
    got = next((c for c in correlated["correlations"] if c["property_1"] == col), None)
    if len(want) < 2 or len(set(want.values())) < 2 or len({atoms[m] for m in want}) < 2:
        return                                   # no correlation is defined for the column on the suite
    assert got is not None, col
    assert (set(got["materials"]), got["sample_count"]) == (set(want), len(want))
    assert got["x_range"] == pytest.approx([min(want.values()), max(want.values())])


@pytest.fixture(scope="module")
def distributed(suite):
    root, db = suite
    return json.loads(cli(root, "database", "--action", "distribution", "--properties",
                          ",".join(c for c, _f in COLUMNS), "--output-format", "json", "--db-path", db).stdout)


@pytest.mark.parametrize("col", [c for c, _f in COLUMNS])
def test_distribution(cells, distributed, col):
    want = _numeric(cells, col)
    got = distributed["distributions"].get(col)
    if not want:
        assert got is None or not got.get("count"), got
        return
    s = got["statistics"]
    assert (got["count"], s["min"], s["max"]) == (len(want), min(want.values()), max(want.values()))
    assert s["mean"] == pytest.approx(statistics.mean(want.values()))


@pytest.fixture(scope="module")
def aggregated(suite):
    root, db = suite
    return json.loads(cli(root, "database", "--action", "aggregate", "--group-by", "space_group", "--properties",
                          ",".join(c for c, _f in COLUMNS), "--aggregation", "sum", "--output-format", "json",
                          "--db-path", db).stdout)


@pytest.mark.parametrize("col", [c for c, _f in COLUMNS])
def test_aggregate(suite, cells, aggregated, col):
    _root, db = suite
    with sqlite3.connect(str(db)) as conn:
        group = {m: str(sg) for m, sg in conn.execute("SELECT material_id, space_group FROM materials")}
    want = {}
    for m, v in _numeric(cells, col).items():
        want.setdefault(group[m], []).append(v)
    got = {g: d["properties"].get(col) for g, d in aggregated["groups"].items()}
    for g in set(want) | {g for g, v in got.items() if v}:
        vals = want.get(g, [])
        assert got.get(g) is not None and got[g]["count"] == len(vals), (g, got.get(g), vals)
        assert got[g]["value"] == pytest.approx(sum(vals)), (g, got[g], vals)
