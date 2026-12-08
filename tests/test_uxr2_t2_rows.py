"""`mace database`'s analysis, validation, export and interactive modules as a user runs them (UXR2-t2): mace_cli
as a subprocess on a copy of the example suite's database (``test_bld_screen.suite_db``); every number a test
checks is read back from the database by sqlite.

- U-255 (row 1): ``validate`` takes a one-element formula with a count (C2) and checks every run's value, naming
  the run.
- U-257 (row 2): the interactive explorer's ``filter``, ``showfilter``, ``query``, ``save``, ``value`` and
  ``compare`` on the help's own example.
- U-258 (row 3): ``workflow``: some steps done and none running is "in progress"; a step counts CRYSTAL's runs
  only; the slowest step from the runs' own times.
- U-259 (row 4): ``missing``: a key is expected only at the dimensionalities that have it; a direct or an
  indirect gap; every calculation type of the runs in Calculation Coverage.
- U-260 (row 5): ``aggregate``: the stored crystal system; the energy buckets in Hartree, said so.
- U-268 (row 6): the LaTeX export's --include-property columns; the export without --output names its file
  first; one install hint.
- U-270 (row 7): ``correlate`` leaves out unit twins and keys of one value and names what it left out;
  ``distribution`` leaves out keys that are 0 everywhere and caps a Values line.
- U-459 (row 8): an export of an empty database names the file read.
"""
import csv
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"
SEQUENCE = ("OPT", "SP", "BAND", "DOSS")       # full_electronic, the report's default


def cli(root, *args, stdin=None, env_extra=None, timeout=600):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    home = Path(root) / "home"
    home.mkdir(exist_ok=True)
    e.update(MACE_SITE_CONFIG=str(Path(root) / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg",
             HOME=str(home), OMP_NUM_THREADS="1")
    e.update(env_extra or {})
    return subprocess.run([sys.executable, str(CLI), "--no-banner", *map(str, args)], cwd=str(root), env=e,
                          capture_output=True, text=True, timeout=timeout, input=stdin,
                          stdin=None if stdin is not None else subprocess.DEVNULL)


def db_cli(db, *args, **kw):
    """``mace database ARGS`` in the database's folder (its materials.db)."""
    return cli(Path(db).parent, "database", *args, **kw)


def rows(db, sql, args=()):
    with sqlite3.connect(str(db)) as conn:
        return conn.execute(sql, args).fetchall()


@pytest.fixture()
def db(suite_db, tmp_path):  # noqa: F811
    """A copy of the suite's database in a folder of its own (the tests write to it)."""
    d = tmp_path / "suite"
    d.mkdir()
    shutil.copyfile(suite_db, d / "materials.db")
    return d / "materials.db"


# U-255 ----------------------------------------------------------------------------------------------------------
def test_a_formula_of_one_element_with_a_count_is_valid(db):
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE materials SET formula = 'C2' WHERE material_id = 'graphene'")
    p = db_cli(db, "--action", "validate")
    assert rows(db, "SELECT formula FROM materials WHERE material_id = 'graphene'") == [("C2",)]
    assert p.returncode == 0 and "Materials with errors: 0" in p.stdout, p.stdout[-2000:] + p.stderr[-2000:]
    assert "doesn't match pattern" not in p.stdout


def test_every_run_s_value_is_checked_and_the_run_named(db):
    # a material with several band_gap rows: the first one read (not the last) is made negative
    mid, n = rows(db, "SELECT material_id, COUNT(*) FROM properties WHERE property_name = 'band_gap' "
                      "GROUP BY material_id HAVING COUNT(*) > 1 ORDER BY 2 DESC, 1 LIMIT 1")[0]
    pid, cid = rows(db, "SELECT property_id, calc_id FROM properties WHERE property_name = 'band_gap' AND "
                        "material_id = ? ORDER BY property_id LIMIT 1", (mid,))[0]
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE properties SET property_value = -5.0 WHERE property_id = ?", (pid,))
    assert rows(db, "SELECT COUNT(DISTINCT material_id) FROM properties WHERE property_name = 'band_gap' "
                    "AND property_value < 0") == [(1,)]
    p = db_cli(db, "--action", "validate")
    assert p.returncode == 1, (p.returncode, p.stdout[-2000:], p.stderr[-2000:])
    assert "Materials with errors: 1" in p.stdout, p.stdout
    assert f"band_gap: Value -5.0 below minimum 0.0 (calculation {cid})" in p.stdout, p.stdout


# U-257 ----------------------------------------------------------------------------------------------------------
def test_the_explorer_runs_the_help_s_own_example(db):
    out = db.parent / "found.json"
    script = ("filter band_gap > 3.0\nshowfilter\nquery\nsave json found.json\nselect diamond\nvalue band_gap\n"
              "compare diamond,hBN band_gap\nexit\n")
    p = db_cli(db, "--action", "interactive", stdin=script)
    text = p.stdout + p.stderr
    assert p.returncode == 0 and "Traceback" not in text and "Interactive mode error" not in text, text[-3000:]
    assert "Current filters:\n  band_gap > 3.0" in p.stdout, p.stdout[-3000:]
    m = re.search(r"Found (\d+) materials matching filters", p.stdout)
    assert m, p.stdout[-3000:]
    found = json.loads(out.read_text())["data"]
    assert len(found) == int(m.group(1)) > 0
    for rec in found:          # each one stores a band gap above 3 eV
        assert rows(db, "SELECT COUNT(*) FROM properties WHERE material_id = ? AND property_name = 'band_gap' "
                        "AND property_value > 3.0", (rec["material_id"],))[0][0] > 0, rec["material_id"]
    # value: the run the value is from, by its stored columns
    m = re.search(r"From: (\S+) run (\S+) \((.+)\), (\w+)", p.stdout)
    assert m, p.stdout[-3000:]
    calc_type, calc_id, out_name, status = m.groups()
    (got,) = rows(db, "SELECT calc_type, output_file, status FROM calculations WHERE calc_id = ?", (calc_id,))
    assert (calc_type, out_name, status) == (got[0], os.path.basename(got[1]), got[2])
    assert rows(db, "SELECT COUNT(*) FROM properties WHERE calc_id = ? AND material_id = 'diamond' AND "
                    "property_name = 'band_gap'", (calc_id,))[0][0] == 1
    # compare: the table of compare --materials --properties
    table = p.stdout[p.stdout.index("Property"):]
    assert re.search(r"^band_gap\s+\|", table, re.M) and "diamond" in table and "hBN" in table, table[:2000]
    assert "{'" not in p.stdout


def test_save_is_listed_and_known(db):
    p = db_cli(db, "--action", "interactive", stdin="help\nsave\nexit\n")
    assert "  save <format> [file]  - Same as export" in p.stdout, p.stdout
    assert "Unknown syntax: save" not in p.stdout + p.stderr


# U-258 ----------------------------------------------------------------------------------------------------------
def _expected_workflow(db):
    """Each material's CRYSTAL steps of full_electronic done, by sqlite: {material: (done, status)}."""
    out = {}
    for (mid,) in rows(db, "SELECT material_id FROM materials"):
        mine = rows(db, "SELECT calc_type, status, code FROM calculations WHERE material_id = ?", (mid,))
        crystal = [r for r in mine if (r[2] or "crystal") == "crystal"]
        done = len({r[0] for r in crystal if r[0] in SEQUENCE and r[1] == "completed"})
        if mine and not crystal:
            out[mid] = (0, "not_tracked")
        else:
            out[mid] = (done, "completed" if done == len(SEQUENCE) else "not_started" if not done else
                        "in_progress")
    return out


def test_workflow_counts_crystal_runs_and_some_steps_done_is_in_progress(db):
    p = db_cli(db, "--action", "workflow", "--output-format", "csv")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    got = {r["material_id"]: (int(r["completed_steps"]), r["status"]) for r in csv.DictReader(p.stdout.splitlines())}
    want = _expected_workflow(db)
    assert got == want
    assert "in_progress" in {s for _, s in want.values()} and "not_tracked" in {s for _, s in want.values()}


def test_workflow_says_crystal_only_and_times_steps_by_their_runs(db):
    p = db_cli(db, "--action", "workflow")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    want = _expected_workflow(db)
    other = sum(1 for _, s in want.values() if s == "not_tracked")
    assert f"Other codes only: {other} (CRYSTAL workflows only)" in p.stdout, p.stdout
    assert f"In progress: {sum(1 for _, s in want.values() if s == 'in_progress')}" in p.stdout
    # the slowest step: each material's latest completed CRYSTAL run of a step, by its stored wall_time_s
    times = {}
    for (mid,) in rows(db, "SELECT material_id FROM materials"):
        for step in SEQUENCE:
            latest = rows(db, "SELECT calc_id, status FROM calculations WHERE material_id = ? AND calc_type = ? AND "
                              "COALESCE(code, 'crystal') = 'crystal' ORDER BY COALESCE(started_at, created_at, '') "
                              "DESC LIMIT 1", (mid, step))
            if latest and latest[0][1] == "completed":
                (w,) = rows(db, "SELECT property_value FROM properties WHERE calc_id = ? AND "
                                "property_name = 'wall_time_s'", (latest[0][0],))
                times.setdefault(step, []).append(float(w[0]) / 3600)
    step, hours = max(((s, sum(v) / len(v)) for s, v in times.items()), key=lambda x: x[1])
    assert f"Slowest step: {step} (avg {hours:.1f} hours)" in p.stdout, p.stdout


def test_no_slowest_step_without_every_run_s_time(db):
    (cid,) = rows(db, "SELECT calc_id FROM calculations WHERE calc_type = 'OPT' AND status = 'completed' AND "
                      "COALESCE(code, 'crystal') = 'crystal' AND material_id = 'diamond' "
                      "ORDER BY COALESCE(started_at, created_at, '') DESC LIMIT 1")[0]
    with sqlite3.connect(str(db)) as conn:
        conn.execute("DELETE FROM properties WHERE calc_id = ? AND property_name = 'wall_time_s'", (cid,))
    p = db_cli(db, "--action", "workflow")
    assert p.returncode == 0 and "Workflow Progress Report" in p.stdout, p.stdout[-2000:] + p.stderr[-2000:]
    assert "Slowest step" not in p.stdout, p.stdout


# U-259 ----------------------------------------------------------------------------------------------------------
LATTICE = ("primitive_a", "primitive_b", "primitive_c", "primitive_alpha", "primitive_beta", "primitive_gamma",
           "primitive_cell_volume", "primitive_cell_area", "primitive_cell_length", "density")


def test_missing_expects_a_key_only_at_a_dimensionality_that_has_it(db):
    p = db_cli(db, "--action", "missing", "--output-format", "json")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    got = json.loads(p.stdout)["missing_by_material"]
    dims = dict(rows(db, "SELECT material_id, dimensionality FROM materials"))
    stored = {}                     # the lattice keys some material of each dimensionality stores
    for mid, name in rows(db, "SELECT DISTINCT material_id, property_name FROM properties"):
        stored.setdefault(dims[mid], set()).add(name)
    wrong = {mid: sorted(k for k in a["missing_properties"] if k in LATTICE and k not in stored.get(dims[mid], ()))
             for mid, a in got.items()}
    assert not any(wrong.values()), wrong
    assert set(got) == set(dims)


def test_a_direct_or_an_indirect_gap_is_not_missing_the_other(db):
    p = db_cli(db, "--action", "missing", "--output-format", "json")
    got = json.loads(p.stdout)["missing_by_material"]
    for mid, a in got.items():
        held = {n for (n,) in rows(db, "SELECT DISTINCT property_name FROM properties WHERE material_id = ? AND "
                                       "property_name IN ('direct_band_gap', 'indirect_band_gap')", (mid,))}
        if held:
            assert not {"direct_band_gap", "indirect_band_gap"} & set(a["missing_properties"]), (mid, held)


def test_calculation_coverage_lists_every_type_of_the_runs(db):
    p = db_cli(db, "--action", "missing")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    block = p.stdout.split("=== Calculation Coverage ===")[1].split("\n\n")[0]
    total = rows(db, "SELECT COUNT(*) FROM materials")[0][0]
    for t, n in rows(db, "SELECT calc_type, COUNT(DISTINCT material_id) FROM calculations WHERE status = "
                         "'completed' GROUP BY calc_type"):
        assert re.search(rf"^{re.escape(t)}\s+\S+% \({n}/{total}\)$", block, re.M), (t, n, block)


def test_the_expected_lists_name_inventory_keys_of_their_type():
    from mace.database.analysis.missing_data import MissingDataAnalyzer as A
    from mace.properties import inventory
    every = inventory.everything()
    for calc_type, lists in A.CALC_TYPE_PROPERTIES.items():
        known = {r["name"] for r in every if inventory._applies(r, calc_type)}
        assert not set(lists["required"] + lists["optional"]) - known, calc_type
    lattice = {r["name"] for r in every if r["category"] in ("lattice", "structural")}
    assert set(A.DIMENSIONAL) <= lattice and set(A.DIMENSIONAL) == set(LATTICE)


# U-260 ----------------------------------------------------------------------------------------------------------
def _groups(text):
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"^(\S.*) \((\d+) materials?\):$", text, re.M)}


def test_aggregate_groups_by_the_stored_crystal_system(db):
    p = db_cli(db, "--action", "aggregate", "--group-by", "crystal_system", "--properties", "band_gap")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    per = {}
    for mid, cid, v in rows(db, "SELECT material_id, calc_id, COALESCE(property_value_text, property_value) "
                                "FROM properties WHERE property_name = 'crystal_system'"):
        per.setdefault(mid, {})[cid] = v
    want = {}
    for (mid,) in rows(db, "SELECT material_id FROM materials"):
        got = set(per.get(mid, {}).values())
        g = next(iter(got)) if got else "Unknown"
        if len(got) > 1:
            # a material whose magnetic orderings ran in cells of their own (the suite's NiO: FM and NM cubic, AFM-2
            # hexagonal, AFM-1 tetragonal) is grouped by the cell the Database view shows (ruling 14a): the run of
            # its lattice rows, for NiO the AFM-1 run (P4/mmm, the space group 123 its materials row stores)
            from mace.properties import rows as prop_rows
            with sqlite3.connect(str(db)) as conn:
                cids = {r["calc_id"] for r in prop_rows.key_results(conn, mid)["rows"]
                        if r["primary"] and r["family"] in ("a", "b", "c", "volume")}
            assert len(cids) == 1, (mid, cids)
            g = per[mid][cids.pop()]
            assert (mid, g) == ("NiO", "tetragonal"), (mid, g, per[mid])
        want[g] = want.get(g, 0) + 1
    assert _groups(p.stdout) == want, p.stdout


def test_the_energy_buckets_are_in_hartree_and_say_so(db):
    p = db_cli(db, "--action", "aggregate", "--group-by", "energy_range", "--properties", "band_gap")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    groups = _groups(p.stdout)
    assert set(groups) <= {"above 0 Ha", "-100 to 0 Ha", "-1000 to -100 Ha", "below -1000 Ha", "No energy data"}
    for (mid,) in rows(db, "SELECT material_id FROM materials"):
        es = [float(v) for (v,) in rows(db, "SELECT property_value FROM properties WHERE material_id = ? AND "
                                            "property_name = 'total_energy_au'", (mid,))]
        if es and max(es) < -1000:
            assert groups.get("below -1000 Ha", 0) > 0
    assert sum(groups.values()) == rows(db, "SELECT COUNT(*) FROM materials")[0][0]


# U-268 ----------------------------------------------------------------------------------------------------------
def test_latex_adds_the_named_properties_after_its_own_columns(db):
    p = db_cli(db, "--action", "export", "--format", "latex", "--include-property", "band_gap",
               "--include-property", "total_energy_ev", "--output", "t.tex")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    from mace.properties.display import describe
    tex = (db.parent / "t.tex").read_text()
    header = tex.split("\\hline\n")[1].split(" \\\\")[0].split(" & ")
    assert header[:3] == ["Material", "Formula", "Space group"], header
    assert "Band gap (eV)" in header and header[-1].startswith(describe("total_energy_ev")["label_plain"].replace("_", r"\_")), header
    assert tex.count("\\\\\n\\hline\n") == rows(db, "SELECT COUNT(*) FROM materials")[0][0]


def test_an_export_without_output_names_its_file_first(db):
    p = db_cli(db, "--action", "export", "--format", "json")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    first = next(line for line in p.stdout.splitlines() if line.startswith("[i]"))
    m = re.fullmatch(r"\[i\] Writing (mace_export_\d{8}_\d{6}\.json)", first)
    assert m, p.stdout
    data = json.loads((db.parent / m.group(1)).read_text())["data"]
    assert len(data) == rows(db, "SELECT COUNT(*) FROM materials")[0][0]


def test_excel_without_openpyxl_gives_one_hint(db, tmp_path):
    blocker = tmp_path / "block"
    (blocker / "openpyxl").mkdir(parents=True)
    (blocker / "openpyxl" / "__init__.py").write_text("raise ImportError('openpyxl blocked for this test')\n")
    p = db_cli(db, "--action", "export", "--format", "excel", "--output", "m.xlsx",
               env_extra={"PYTHONPATH": str(blocker)})
    assert p.returncode == 1, (p.returncode, p.stdout, p.stderr)
    assert (p.stdout + p.stderr).count("pip install") == 1, p.stdout + p.stderr
    assert not (db.parent / "m.xlsx").exists()


# U-270 ----------------------------------------------------------------------------------------------------------
def _numeric_constant_keys(db):
    """Numeric keys with one value on every row, stored on two or more materials (sqlite)."""
    out = []
    for name, n_mat, n_val in rows(db, "SELECT property_name, COUNT(DISTINCT material_id), "
                                       "COUNT(DISTINCT property_value) FROM properties "
                                       "WHERE typeof(property_value) IN ('real', 'integer') GROUP BY 1"):
        if n_mat > 1 and n_val == 1:
            out.append(name)
    return out


def test_correlate_leaves_out_unit_twins_and_keys_of_one_value(db):
    p = db_cli(db, "--action", "correlate")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    table = p.stdout.split("=== Top Correlations ===")[1]
    strong = p.stdout.split("=== Strong Correlations")[-1].split("\n\n")[0]
    for a, b in (("total_energy_au", "total_energy_ev"), ("gcp_energy_au", "gcp_energy_ev")):
        assert not re.search(rf"^{a}\s+{b}\s", table, re.M), table
        assert f"{a} vs {b}: r" not in strong, strong
    assert "=== Left Out ===" in p.stdout, p.stdout[:3000]
    left = p.stdout.split("=== Left Out ===")[1].split("\n\n")[0]
    assert "vs" in left and ": one quantity in two units" in left, left
    constant = _numeric_constant_keys(db)
    assert constant and "One value on every material (their pairs are left out):" in left
    named = " ".join(left.split("left out):")[1].split())
    shown = [k for k in constant if re.search(rf"\b{k}\b", named)]
    assert shown, (constant, named)
    for k in constant:
        assert not re.search(rf"^{k}\s|\s{k}\s", table, re.M), k


def test_correlate_names_a_pair_it_drops(db):
    p = db_cli(db, "--action", "correlate", "--properties", "total_energy_au,total_energy_ev;band_gap,"
               "bader_charge_max")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert "total_energy_au vs total_energy_ev: one quantity in two units" in p.stdout, p.stdout
    (n,) = rows(db, "SELECT COUNT(DISTINCT a.material_id) FROM properties a JOIN properties b ON "
                    "a.material_id = b.material_id WHERE a.property_name = 'band_gap' AND "
                    "b.property_name = 'bader_charge_max'")[0]
    assert n < 5
    assert f"band_gap vs bader_charge_max: too few materials with both ({n}; at least 5 needed)" in p.stdout


def test_distribution_leaves_out_zero_keys_and_caps_a_values_line(db):
    p = db_cli(db, "--action", "distribution")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    numeric = p.stdout.split("=== Numeric Properties ===")[1].split("=== Categorical")[0]
    zero = [n for (n,) in rows(db, "SELECT property_name FROM properties WHERE typeof(property_value) IN "
                                   "('real', 'integer') GROUP BY 1 HAVING MIN(property_value) = 0 AND "
                                   "MAX(property_value) = 0")]
    assert zero
    for k in zero:
        assert not re.search(rf"^{k}\s", numeric, re.M), k
    m = re.search(r"^Note: (\d+) propert(?:y is|ies are) 0 on every material and left out\.$", p.stdout, re.M)
    assert m and int(m.group(1)) >= len(zero), p.stdout[:600]
    cat = p.stdout.split("=== Categorical Properties ===")[1]
    lines = cat.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("  Values: "):
            unique = int(lines[i - 1][30:].split()[1])
            entries = re.findall(r"\(\d+\)(?:, |$)", line)
            assert len(entries) == min(unique, 10), line
            if unique > 10:
                assert line.endswith(f", and {unique - 10} more"), line
            assert len(line) < 600, line


# U-459 ----------------------------------------------------------------------------------------------------------
def test_an_empty_workflow_database_is_named(tmp_path):
    from mace.database.materials import MaterialDatabase
    root = tmp_path / "wf"
    ctx = root / ".mace_context_wf_20261128"
    ctx.mkdir(parents=True)
    MaterialDatabase(str(ctx / "materials.db"), str(ctx / "structures.db"))
    p = cli(root, "database", "--action", "export", "--format", "csv")
    assert p.returncode == 1, (p.returncode, p.stdout, p.stderr)
    assert ("Export failed: .mace_context_wf_20261128/materials.db has no materials yet; "
            "`mace analyze --extract-properties DIR` records a folder of outputs.") in p.stderr, p.stderr
