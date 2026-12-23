"""`mace database`'s listings and --units (UXR2-t1, sitting t1b rows 3 and 7), mace_cli as a subprocess on the
example suite's database; every number is read back from the database with sqlite:

- U-253 (row 3): ``properties --units NAME:UNIT`` converts the named rows of the material view and of the
  ``--calc-id`` view through ``mace.properties.units``, the units of the GUI's Properties tab and of
  ``mace analyze --list-properties --units``; a name no row stores, a name with one unit, a unit the name cannot
  take or a pair without its colon ends the command with exit status 2; ``--all-units`` lists the stored names.
- U-263 to U-267 (row 7): ``query`` prints one heading and the columns Material, Formula, Dimensionality,
  Symmetry, Runs, Finished within 80 columns; ``query --material-id`` the Material page's header lines;
  ``properties --material-id`` its rows under each run's header line; ``compare --materials`` without
  ``--properties`` the Key results, and refuses an unknown id, one id alone and a format it does not have
  (``dict`` prints the json text); ``calculations`` puts the material in a column of its own, ``--tree`` needs
  ``--material-id``.
"""
import json
import re
import sqlite3

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)
from test_uxr2_t1_pages import cli, db  # noqa: F401

from mace.constants import BOHR_TO_ANGSTROM as BOHR_A, HARTREE_TO_EV as HARTREE_EV  # noqa: E402


def rows(db, sql, args=()):
    with sqlite3.connect(str(db)) as conn:
        return conn.execute(sql, args).fetchall()


def last(p):
    """The last line on stderr (an environment without ASE warns about it first)."""
    return (p.stderr.strip().splitlines() or [""])[-1]


def blocks(text):
    """{calc_id: [lines]} of the material view: the lines under each run's header line."""
    out, cur = {}, None
    for ln in text.splitlines():
        m = re.match(r"^Calculation: (\S+)", ln)
        if m:
            cur = out.setdefault(m.group(1), [])
            continue
        if cur is not None:
            cur.append(ln)
    return out


# U-253 (row 3) ----------------------------------------------------------------------------------------------------
def test_units_convert_the_material_view(db):
    from mace.properties import rows as prop_rows
    p = cli(db.parent, "--action", "properties", "--material-id", "diamond", "--units", "crystallographic_a:Bohr")
    assert p.returncode == 0, p.stderr[-1500:]
    got = blocks(p.stdout)
    stored = rows(db, "SELECT calc_id, property_value FROM properties WHERE material_id = 'diamond' "
                      "AND property_name = 'crystallographic_a'")
    assert stored
    label = prop_rows.label_plain("crystallographic_a", dimensionality="CRYSTAL")
    for cid, value in stored:
        line = next(ln for ln in got[cid] if ln.startswith(f"  {label} "))
        assert line.endswith(f" {value / BOHR_A:.6g} Bohr"), (cid, line)


def test_units_convert_the_calculation_view(db):
    from mace.properties import units
    cid, au = rows(db, "SELECT calc_id, property_value FROM properties WHERE material_id = 'diamond' "
                       "AND property_name = 'total_energy_au' ORDER BY calc_id")[0]
    p = cli(db.parent, "--action", "properties", "--calc-id", cid, "--units", "total_energy_au:eV")
    assert p.returncode == 0, p.stderr[-1500:]
    want = f"{au * HARTREE_EV:.{units.energy_decimals('eV')}f} eV"
    assert [ln for ln in p.stdout.splitlines() if ln.endswith(want)], (want, p.stdout[-3000:])


@pytest.mark.parametrize("units_arg, said", [
    ("no_such_key:eV", "mace database: no stored property 'no_such_key' (--all-units lists the names)"),
    ("crystallographic_a:furlong", "mace database: unknown unit 'furlong' for crystallographic_a (Å, Bohr, nm or pm)"),
    ("atoms_in_unit_cell:eV", "mace database: atoms_in_unit_cell is shown in its stored unit only"),
    ("crystallographic_a", "mace database: --units takes NAME:UNIT pairs, comma-separated (total_energy_au:eV)")])
def test_a_unit_it_cannot_show_is_refused(db, units_arg, said):
    p = cli(db.parent, "--action", "properties", "--material-id", "diamond", "--units", units_arg)
    assert (p.returncode, last(p)) == (2, said), (p.returncode, p.stderr[-800:], p.stdout[-400:])


def test_all_units_are_the_properties_tab_s(db):
    from mace.properties import units
    p = cli(db.parent, "--action", "properties", "--all-units")
    assert p.returncode == 0, p.stderr[-1500:]
    listed = dict(re.findall(r"^  (\w+): (.+)$", p.stdout, re.M))
    stored = {n for (n,) in rows(db, "SELECT DISTINCT property_name FROM properties")}
    assert listed and set(listed) <= stored, set(listed) - stored
    tab = units.catalog()["dimensions"]
    for name, dim in (("total_energy_au", "energy"), ("crystallographic_a", "length"),
                      ("crystallographic_cell_volume", "volume")):
        want = ", ".join(u["id"] for u in tab[dim]["units"])
        assert listed[name] == want, (name, listed.get(name), want)
    assert "rydberg" not in p.stdout and "Default:" not in p.stdout


def test_all_units_match_the_analyze_listing(db, tmp_path):
    import os
    import subprocess
    import sys
    from test_uxr2_t1_pages import CLI
    e = {k: v for k, v in os.environ.items() if k not in ("MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", HOME=str(tmp_path))
    a = subprocess.run([sys.executable, str(CLI), "--no-banner", "analyze", "--list-properties", "--units"],
                       cwd=str(tmp_path), env=e, capture_output=True, text=True, timeout=600,
                       stdin=subprocess.DEVNULL)
    assert a.returncode == 0, a.stderr[-800:]
    p = cli(db.parent, "--action", "properties", "--all-units")
    listed = dict(re.findall(r"^  (\w+): (.+)$", p.stdout, re.M))
    for name, title in (("total_energy_au", "Energy"), ("crystallographic_a", "Length"),
                        ("crystallographic_cell_volume", "Volume")):
        assert f"| {title} | {listed[name]} |" in a.stdout, (name, listed.get(name))


# U-263 (row 7): query ---------------------------------------------------------------------------------------------
def _table(text):
    lines = text.splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.startswith("Material "))
    assert set(lines[head + 1]) == {"-"}, lines[head + 1]
    starts = [m.start() for m in re.finditer(r"\S+", lines[head])]
    body = [ln for ln in lines[head + 2:] if ln.strip() and not ln.startswith(("...", "[i]"))]
    return lines[head], starts, body


def test_query_lists_the_materials_view_columns(db):
    p = cli(db.parent, "--action", "query")
    assert p.returncode == 0, p.stderr[-1500:]
    n = rows(db, "SELECT COUNT(*) FROM materials")[0][0]
    assert p.stdout.count("Materials (") == 1 and f"Materials ({n})" in p.stdout, p.stdout[:300]
    assert "All Materials in Database" not in p.stdout
    head, starts, body = _table(p.stdout)
    assert head.split() == ["Material", "Formula", "Dimensionality", "Symmetry", "Runs", "Finished"], head
    assert max(len(ln) for ln in p.stdout.splitlines()) <= 80
    runs = dict(rows(db, "SELECT material_id, COUNT(*) FROM calculations WHERE ifnull(code, '') != 'mlip' "
                         "GROUP BY 1"))
    done = dict(rows(db, "SELECT material_id, max(completed_at) FROM calculations WHERE status = 'completed' "
                         "AND ifnull(code, '') != 'mlip' GROUP BY 1"))
    formula = dict(rows(db, "SELECT material_id, formula FROM materials"))
    checked = 0
    for ln in body:
        cells = [ln[a:b].strip() for a, b in zip(starts, starts[1:] + [None])]
        mid = cells[0]
        assert cells[1] == (formula[mid] or "Unknown"), (mid, cells)
        assert cells[4] == str(runs.get(mid, 0)), (mid, cells)
        assert cells[5] == (done[mid][:16].replace("T", " ") if done.get(mid) else "-"), (mid, cells)
        assert re.match(r"^[0-3]D \(", cells[2]) or cells[2] in ("—", ""), (mid, cells)
        checked += 1
    # the first 20 materials, then one line for the rest (mace_cli's listing); the suite holds 21 (its NiO and CrI3
    # magnetic-order examples among them)
    assert checked == min(n, 20), (checked, n)
    if n > 20:
        assert f"... and {n - 20} more material" in p.stdout, p.stdout[-400:]


def test_a_filtered_query_has_one_heading(db):
    p = cli(db.parent, "--action", "query", "--filter", "band_gap > 3")
    assert p.returncode == 0, p.stderr[-1500:]
    n = rows(db, "SELECT COUNT(*) FROM materials")[0][0]
    _head, _starts, body = _table(p.stdout)
    assert f"Materials matching ({len(body)} of {n})" in p.stdout and "All Materials" not in p.stdout, p.stdout[:400]
    assert len(re.findall(r"^-- ", p.stdout, re.M)) == 1, p.stdout[:400]


# U-264: query --material-id ---------------------------------------------------------------------------------------
def test_one_material_reads_the_material_page_s_header(db):
    p = cli(db.parent, "--action", "query", "--material-id", "diamond")
    assert p.returncode == 0, p.stderr[-1500:]
    assert "metadata_json" not in p.stdout and "metadata:" not in p.stdout and "[i] material_id" not in p.stdout
    n = rows(db, "SELECT COUNT(*) FROM calculations WHERE material_id = 'diamond' AND ifnull(code, '') != 'mlip'")
    lines = p.stdout.splitlines()
    for want in ("Formula: C", "Dimensionality: 3D (bulk)", "Symmetry: SG 227 (Fd-3m)"):
        assert want in lines, (want, p.stdout[:800])
    assert any(re.match(rf"^Runs: {n[0][0]}\b", ln) for ln in lines), p.stdout[:800]
    runs = next(ln for ln in lines if ln.startswith("Runs: "))
    assert re.fullmatch(r"Runs: \d+( \((\d+ (finished|failed|running))(, \d+ (finished|failed|running))*\))?",
                        runs), runs
    every = rows(db, "SELECT COUNT(*) FROM calculations WHERE material_id = 'diamond'")[0][0]
    assert f"Calculations ({every}):" in p.stdout


# U-265: properties --material-id ----------------------------------------------------------------------------------
def test_material_rows_are_grouped_by_run(db):
    p = cli(db.parent, "--action", "properties", "--material-id", "diamond")
    assert p.returncode == 0, p.stderr[-1500:]
    got = blocks(p.stdout)
    want = [r[0] for r in rows(db, "SELECT DISTINCT calc_id FROM properties WHERE material_id = 'diamond' "
                                   "AND calc_id IS NOT NULL")]
    assert sorted(got) == sorted(want), (sorted(set(got) ^ set(want)))
    heads = [ln for ln in p.stdout.splitlines() if ln.startswith("Calculation: ")]
    assert len(heads) == len(want), heads
    kinds = dict(rows(db, "SELECT calc_id, calc_type FROM calculations WHERE material_id = 'diamond'"))
    assert all(f"  ·  {kinds[h.split()[1]]}" in h or "(" + kinds[h.split()[1]] + ")" in h for h in heads), heads
    # a key stored by two runs is listed once under each, never twice in one run
    two = rows(db, "SELECT property_name FROM properties WHERE material_id = 'diamond' GROUP BY property_name "
                   "HAVING COUNT(DISTINCT calc_id) > 1 AND property_name = 'band_gap'")
    if two:
        from mace.properties import rows as prop_rows
        label = prop_rows.label_plain("band_gap", dimensionality="CRYSTAL")
        holders = [c for (c,) in rows(db, "SELECT calc_id FROM properties WHERE material_id = 'diamond' "
                                          "AND property_name = 'band_gap'")]
        for cid in holders:
            assert sum(ln.startswith(f"  {label} ") for ln in got[cid]) == 1, (cid, got[cid][:40])


# U-266: compare --materials ---------------------------------------------------------------------------------------
def test_compare_without_properties_shows_the_key_results(db):
    from mace.properties import rows as prop_rows
    p = cli(db.parent, "--action", "compare", "--materials", "diamond,hBN")
    assert p.returncode == 0, p.stderr[-1500:]
    assert "[1] diamond" in p.stdout and "[2] hBN" in p.stdout
    assert max(len(ln) for ln in p.stdout.splitlines()) <= 80, p.stdout[:2000]
    with sqlite3.connect(str(db)) as conn:
        docs = [prop_rows.key_results(conn, m) for m in ("diamond", "hBN")]
    checked = 0
    for doc in docs:
        for r in doc["rows"]:
            if not r["primary"]:
                continue
            stored = rows(db, "SELECT property_value FROM properties WHERE calc_id = ? AND property_name = ?",
                          (r["calc_id"], r["key"]))
            factor = 27.211386245988 if r["key"] == "fermi_energy_au" else 1      # stored in Hartree, shown in eV
            assert stored and r["value"] == pytest.approx(stored[0][0] * factor, rel=1e-12), r
            lines = [ln for ln in p.stdout.splitlines() if ln.startswith(f"  {r['label_plain'][:34]}")]
            assert any(r["display"] in ln.split() for ln in lines), (r["display"], lines)
            checked += 1
    assert checked >= 4, checked


@pytest.mark.parametrize("argv, said", [
    (("--materials", "diamond"), "mace database: compare takes two or more materials (--materials diamond,hBN)"),
    (("--materials", "diamond,nope"), "mace database: no material 'nope'"),
    (("--materials", "diamond,hBN", "--output-format", "xml"),
     "mace database: unknown output format 'xml' (table, json or dict)")])
def test_compare_refuses(db, argv, said):
    p = cli(db.parent, "--action", "compare", *argv)
    assert (p.returncode, last(p)) == (2, said), (p.returncode, p.stderr[-800:], p.stdout[:300])


def test_compare_dict_prints_the_json_text(db):
    p = cli(db.parent, "--action", "compare", "--materials", "diamond,hBN", "--properties", "band_gap",
            "--output-format", "dict")
    assert p.returncode == 0, p.stderr[-1500:]
    doc = json.loads(p.stdout)
    want = {m: v for m, v in rows(db, "SELECT material_id, property_value FROM properties "
                                      "WHERE property_name = 'band_gap' AND material_id IN ('diamond', 'hBN')")}
    assert set(doc["materials"]) == {"diamond", "hBN"} and set(want) <= set(doc["materials"])


# U-267: calculations ----------------------------------------------------------------------------------------------
def test_calculations_put_the_material_in_its_own_column(db):
    p = cli(db.parent, "--action", "calculations")
    assert p.returncode == 0, p.stderr[-1500:]
    n = rows(db, "SELECT COUNT(*) FROM calculations")[0][0]
    lines = p.stdout.splitlines()
    assert lines[0] == f"{n} calculations", lines[0]
    ids = {m for (m,) in rows(db, "SELECT material_id FROM calculations")}
    w = max(len(m) for m in ids)
    listed = [ln for ln in lines[1:] if ln[:w].strip() in ids]
    assert len(listed) == n and all(ln[w:w + 2] == "  " and ln[w + 2] != " " for ln in listed), listed[:5]


def test_a_tree_needs_one_material(db):
    p = cli(db.parent, "--action", "calculations", "--tree")
    assert (p.returncode, last(p)) == (
        2, "mace database: --tree needs --material-id (the lineage of one material's runs)"), p.stdout[:300]
