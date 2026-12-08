"""``mace database --action orderings`` (MAG-SPEC §7.4, the command line twin of the Material page's card) and the
ordering id in ``--action calculations``, as ``mace_cli`` subprocesses on tests/test_mag_h_rows.py's database (the
example suite's magnetic studies built with the suite's own folder build); MCP's material answer
(``db_material``: ``orderings`` and, with ``select``, ``selected``) over stdio.

The printed rows equal the card's (``rows.orderings``, the one row builder) cell for cell, within 80 and 120 columns;
without ``--material-id`` every material with a table is printed under its heading; no table anywhere: one line on
stderr and exit 0 (the work was done; nothing to show).
"""
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
import test_mag_h_rows as R

MACE_CLI = REPO_ROOT / "mace_cli"


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    tmp = tmp_path_factory.mktemp("magh_cli")
    return R.build(R._copy_studies(tmp / "real"), tmp)


def _cli(tmp_path, *args, columns=120):
    env = {**R._env(tmp_path), "COLUMNS": str(columns)}
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "database", *args], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


@pytest.mark.parametrize("columns", [80, 120])
def test_the_printed_rows_are_the_cards(db, tmp_path, columns):
    from mace.properties import rows
    p = _cli(tmp_path, "--action", "orderings", "--material-id", "NiO", "--db-path", str(db), columns=columns)
    with sqlite3.connect(str(db)) as conn:
        doc = rows.orderings(conn, "NiO")
    assert p.stdout.splitlines() == rows.orderings_lines(doc, columns)
    lines = p.stdout.splitlines()
    assert max(len(x) for x in lines if not x.startswith("Magnetic orderings of")) <= columns
    for g in doc["groups"]:
        head = f"Magnetic orderings of NiO ({g['caption'].replace(' · ', ', ')}):"
        assert head in lines
        block = lines[lines.index(head) + 2:]                   # the group's rows follow its heading and columns
        for r in g["rows"]:
            cells = rows.ordering_cells(r)
            line = next(x for x in block if x.startswith("  " + cells["label"] + " "))
            # the columns that fit, in their order, each the card's text
            shown = [k for _h, k in rows.ORDERING_COLUMNS if cells[k] in line]
            assert shown[:5] == ["label", "set", "de", "e_vs_fm", "state"], (line, cells)
            pos = [line.index(cells[k]) for k in ("label", "set", "de")]
            assert pos == sorted(pos), line


def test_every_material_with_a_table_without_material_id(db, tmp_path):
    p = _cli(tmp_path, "--action", "orderings", "--db-path", str(db))
    heads = [x for x in p.stdout.splitlines() if x.startswith("Magnetic orderings of")]
    assert [h.split()[3] for h in heads] == ["CrI3", "CrI3", "NiO", "NiO"], heads


def test_no_table_anywhere_is_one_line_and_exit_0(db, tmp_path):
    empty = tmp_path / "empty.db"
    import shutil
    shutil.copy2(db, empty)
    with sqlite3.connect(str(empty)) as conn:
        conn.execute("DELETE FROM properties WHERE property_name IN ('magnetic_ordering_id', 'magnetic_state_reached')")
    p = _cli(tmp_path, "--action", "orderings", "--db-path", str(empty))
    assert p.stdout.strip() == ""
    assert p.stderr.strip().splitlines()[-1] == "mace database: no material has two runs with magnetic results to compare"


def test_calculations_name_each_runs_ordering(db, tmp_path):
    p = _cli(tmp_path, "--action", "calculations", "--material-id", "NiO", "--db-path", str(db))
    with sqlite3.connect(str(db)) as conn:
        ids = dict(conn.execute("SELECT calc_id, property_value_text FROM properties WHERE material_id = 'NiO' AND "
                                "property_name = 'magnetic_ordering_id'").fetchall())
    for cid, oid in ids.items():
        line = next(x for x in p.stdout.splitlines() if cid in x)
        assert f"ordering {oid}" in line, line


def _mcp(tmp_path, calls):
    """The MCP server over stdio (``mace mcp --transport builtin``): initialize, then each tools/call; their
    results."""
    msgs = [{"jsonrpc": "2.0", "id": 0, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"}]
    msgs += [{"jsonrpc": "2.0", "id": i + 1, "method": "tools/call", "params": {"name": n, "arguments": a}}
             for i, (n, a) in enumerate(calls)]
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "mcp", "--root", str(tmp_path),
                        "--transport", "builtin"],
                       input="".join(json.dumps(m) + "\n" for m in msgs), cwd=str(tmp_path), env=R._env(tmp_path),
                       capture_output=True, text=True, timeout=600)
    out = {}
    for line in p.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("id"):
            out[m["id"]] = m
    res = [out[i + 1]["result"] for i in range(len(calls))]
    return [r.get("structuredContent") or json.loads(r["content"][0]["text"]) for r in res], p


def test_mcp_material_answer_has_the_orderings_and_selected(db, tmp_path):
    """On the Quantum ESPRESSO studies CrI3 has one table and ``select`` takes its lowest; on the suite's two codes
    (a CRYSTAL and a Quantum ESPRESSO table) it selects nothing: runs of two codes are not compared."""
    from mace.properties import rows
    import shutil
    from test_mag_h_select import QE
    shutil.copy2(R.build(R._copy_studies(tmp_path / "qe", QE), tmp_path), tmp_path / "materials.db")
    (got, sel), p = _mcp(tmp_path, [("db_material", {"material_id": "CrI3"}),
                                    ("db_material", {"material_id": "CrI3", "select": "lowest"})])
    with sqlite3.connect(str(tmp_path / "materials.db")) as conn:
        doc = rows.orderings(conn, "CrI3")
    assert got["orderings"] == json.loads(json.dumps(doc)), p.stderr[-2000:]
    low = doc["groups"][0]["rows"][0]["ordering"]           # read from the database, not assumed
    assert sel["selected"]["orderings"] == [low] and sel["selected"]["rule"] == "lowest"
    assert "selected" not in got
    shutil.copy2(db, tmp_path / "materials.db")
    (mixed,), p = _mcp(tmp_path, [("db_material", {"material_id": "CrI3", "select": "lowest"})])
    assert mixed["selected"]["orderings"] == [] and mixed["selected"]["rule"] == "lowest", p.stderr[-2000:]
