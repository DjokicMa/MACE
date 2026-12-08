"""The database actions' small defects (FIX-P456d WO-5, WO-6; DBV-SPEC section 12.1, the same at v1.1.6), each through
``mace_cli`` as a subprocess on the example suite's database (``test_bld_screen.suite_db``):

- P-3: ``--action interactive`` on closed input ends (it looped, printing its prompt, until killed);
- P-4: an unknown action, and ``compare`` / ``aggregate`` without their required options, return 2 (they returned 0);
- P-5: the help's ``aggregate --filter`` example prints its groups (it raised ``AttributeError`` and returned 0);
- P-7: every help example of ``--filter``, ``compare --materials``, ``correlate`` and ``aggregate`` lists at least one
  material of the suite's database (``space_group == 227`` matched nothing, the basic form read property rows only;
  ``total_energy``, ``bulk_modulus`` and ``transport_seebeck`` are not stored keys), and a filter that names a key no
  material stores says so;
- WO-6: ``--action validate`` accepts the units and number forms MACE's own extractors write and still reports a
  planted wrong unit, a planted fractional atom count and a planted orphan row once each.

Independent sources (V2): the expected materials are read from the database's own ``materials`` and ``properties``
tables in each test (diamond is the suite's one material in space group 227, its ``materials.space_group`` column), the
units MACE writes from the same tables (``properties.property_unit``: "Å", "degrees", "Å³", "g/cm³"), and the examples
from the help text ``mace_cli`` prints.
"""
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"


def cli(root, *args, timeout=600, stdin=None):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    home = Path(root) / "home"
    home.mkdir(exist_ok=True)
    e.update(MACE_SITE_CONFIG=str(Path(root) / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg",
             HOME=str(home))
    return subprocess.run([sys.executable, str(CLI), "--no-banner", *map(str, args)], cwd=str(root), env=e,
                          capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL if stdin is None else stdin)


def db_cli(db, *args, **kw):
    return cli(Path(db).parent, "database", "--db-path", str(db), *args, **kw)


def materials(db):
    with sqlite3.connect(str(db)) as conn:
        return {r[0]: (r[1], r[2]) for r in conn.execute("SELECT material_id, formula, space_group FROM materials")}


@pytest.fixture()
def db(suite_db, tmp_path):  # noqa: F811
    """A copy of the suite's database (the tests plant rows in it)."""
    d = tmp_path / "suite"
    d.mkdir()
    shutil.copyfile(suite_db, d / "materials.db")
    return d / "materials.db"


# P-3 ------------------------------------------------------------------------------------------------------------
def test_interactive_ends_on_closed_input(db):
    t0 = time.monotonic()
    try:
        p = db_cli(db, "--action", "interactive", timeout=5)
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"")
        out = out.decode(errors="replace") if isinstance(out, bytes) else out
        pytest.fail(f"--action interactive did not end within 5 s on closed input "
                    f"({out.count('mace-db>')} prompts printed)")
    assert time.monotonic() - t0 < 5
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert p.stdout.count("mace-db>") == 1, p.stdout[-2000:]


# P-4 ------------------------------------------------------------------------------------------------------------
def test_unknown_action_and_missing_options_return_2(db):
    p = db_cli(db, "--action", "nosuch")
    assert p.returncode == 2, (p.returncode, p.stdout, p.stderr)
    text = p.stdout + p.stderr
    assert "Unknown action 'nosuch'" in text, text
    for a in ("query", "export", "compare", "aggregate", "validate", "interactive"):
        assert a in text.split("Unknown action", 1)[1], (a, text)
    p = db_cli(db, "--action", "compare")
    assert p.returncode == 2 and "--materials" in p.stdout + p.stderr, (p.returncode, p.stdout, p.stderr)
    p = db_cli(db, "--action", "aggregate")
    assert p.returncode == 2 and "--group-by and --properties are required" in p.stdout + p.stderr, \
        (p.returncode, p.stdout, p.stderr)


# P-7 and P-5: the help's own examples ----------------------------------------------------------------------------
def _help_lines(db):
    """Every line of the help ``mace_cli`` prints for the database command and its actions."""
    root = Path(db).parent
    out = cli(root, "database", "--help").stdout
    for a in ("query", "export", "compare", "correlate", "aggregate"):
        out += cli(root, "database", "--action", a, "--help").stdout
    return re.sub(r" \\\n\s+", " ", out).splitlines()      # an example continued after " \" is one line


def help_examples(db):
    """``(action, argv)`` of each help example of ``--filter`` (query, export and the bare ``--filter "..."`` lines,
    run through ``query``), ``compare --materials``, ``correlate`` and ``aggregate``; each once."""
    seen, out = set(), []
    for line in _help_lines(db):
        s = line.split("#", 1)[0].strip() if "mace database" in line or line.strip().startswith(("--filter", "Basic:", "Advanced:")) else ""
        if not s or '"EXPR"' in s:          # an option's description, not an example
            continue
        if s.startswith("mace database"):
            argv = shlex.split(s)[2:]
        else:
            argv = ["--action", "query"] + shlex.split(s.split(":", 1)[1] if s.startswith(("Basic:", "Advanced:")) else s)
        if "--action" not in argv:
            continue
        action = argv[argv.index("--action") + 1]
        keep = ((action in ("query", "export") and "--filter" in argv)
                or (action == "compare" and "--materials" in argv) or action in ("correlate", "aggregate"))
        if keep and tuple(argv) not in seen:
            seen.add(tuple(argv))
            out.append((action, argv))
    return out


def _floats(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", text)]


def lists_a_material(db, action, argv, tmp_path):
    """What the example lists, as a reason when it lists no material of the database (None when it does)."""
    mats = materials(db)
    if action == "export":
        if "--output" in argv:
            argv = argv[:argv.index("--output")] + argv[argv.index("--output") + 2:]
        out = tmp_path / ("export_%d.txt" % len(list(tmp_path.iterdir())))
        argv = argv + ["--output", str(out)]
    p = db_cli(db, *argv)
    text = p.stdout + p.stderr
    if p.returncode != 0 or "Traceback" in text or "error" in text.lower():
        return f"rc {p.returncode}: {text[-1500:]}"
    if action == "query":
        m = re.search(r"Materials matching \((\d+) of \d+\)", text)
        return None if m and int(m.group(1)) >= 1 else text[-800:]
    if action == "export":
        body = out.read_text(errors="replace") if out.exists() else ""
        return None if any(re.search(rf"\b{re.escape(mid)}\b", body) for mid in mats) else f"no material in {body[:400]!r}"
    if action == "compare":
        named = [m for m in argv[argv.index("--materials") + 1].split(",") if m]
        if not [m for m in named if m in mats and m in p.stdout]:
            return f"none of {named} listed: {text[-800:]}"
        if "--properties" in argv:
            for prop in argv[argv.index("--properties") + 1].split(","):
                row = [ln for ln in p.stdout.splitlines() if ln.split("|")[0].strip() == prop]
                if not row or not _floats("|".join(row[0].split("|")[1:])):
                    return f"no value of {prop}: {row}"
        if "--output-format" in argv and "json" in argv:
            return None
        return None
    if action == "correlate":
        rows = [ln.split() for ln in p.stdout.split("=== Top Correlations ===")[-1].splitlines()[3:] if ln.strip()]
        if not rows:
            return f"no pair analyzed: {text[-800:]}"
        if "--properties" in argv:
            for pair in argv[argv.index("--properties") + 1].split(";"):
                a, b = pair.split(",")
                if not [r for r in rows if {a, b} == set(r[:2])]:
                    return f"pair {a},{b} not analyzed: {text[-800:]}"
        return None
    if action == "aggregate":
        m = re.search(r"Total materials: (\d+)", text)
        if not m or int(m.group(1)) < 1:
            return f"no material: {text[-800:]}"
        for prop in argv[argv.index("--properties") + 1].split(","):
            if not re.search(rf"^\s+{re.escape(prop.strip())}: -?\d", p.stdout, re.M):
                return f"no value of {prop}: {text[-1500:]}"
        return None
    return "unknown action"


def test_every_help_example_lists_a_material(db, tmp_path):
    examples = help_examples(db)
    acts = {a for a, _ in examples}
    assert acts == {"query", "export", "compare", "correlate", "aggregate"} and len(examples) >= 15, examples
    bad = {" ".join(argv): why for a, argv in examples if (why := lists_a_material(db, a, argv, tmp_path))}
    assert bad == {}, "\n".join(f"{k}\n    -> {v[:600]}" for k, v in bad.items())


def test_the_help_aggregate_filter_example_prints_its_groups(db):
    """P-5: ``aggregate --group-by formula_prefix --properties band_gap --filter "space_group == 227"`` (the help's
    example): the materials in space group 227 by the materials table (diamond), grouped by their first element."""
    mats = materials(db)
    sg227 = sorted(m for m, (_f, sg) in mats.items() if sg == 227)
    assert sg227 == ["diamond"], sg227
    line = [ln for ln in _help_lines(db) if "aggregate" in ln and "--filter" in ln]
    assert line, "the help has no aggregate --filter example"
    argv = shlex.split(line[0].split("#", 1)[0].strip())[2:]
    p = db_cli(db, *argv)
    text = p.stdout + p.stderr
    assert p.returncode == 0 and "Traceback" not in text, text[-3000:]
    assert f"Total materials: {len(sg227)}" in p.stdout, p.stdout
    first = {re.match(r"[A-Z][a-z]?", mats[m][0]).group(0) for m in sg227}
    assert re.findall(r"^(\S+) \((\d+) materials?\):", p.stdout, re.M) == [(e, "1") for e in sorted(first)], p.stdout


def test_basic_filter_reads_the_materials_columns(db):
    """``--filter "space_group == 227"`` (basic form) lists the materials whose ``materials.space_group`` is 227, as
    the advanced form (``space_group = 227``) does."""
    want = {m for m, (_f, sg) in materials(db).items() if sg == 227}
    got = {}
    for expr in ("space_group == 227", "space_group = 227"):
        p = db_cli(db, "--action", "query", "--filter", expr)
        got[expr] = {m for m in want if re.search(rf"^{re.escape(m)}\s", p.stdout, re.M)}
        assert re.search(rf"Materials matching \({len(want)} of \d+\)", p.stdout), (expr, p.stdout)
    assert got == {e: want for e in got}


def test_a_filter_on_a_key_no_material_stores_says_so(db):
    with sqlite3.connect(str(db)) as conn:
        assert not conn.execute("SELECT 1 FROM properties WHERE property_name = 'transport_seebeck'").fetchall()
    for argv in (("--action", "query", "--filter", "transport_seebeck > 1"),
                 ("--action", "query", "--filter", "transport_seebeck IS NOT NULL")):
        p = db_cli(db, *argv)
        text = p.stdout + p.stderr
        assert p.returncode == 0, text
        assert "No material stores 'transport_seebeck'" in text, text
    p = db_cli(db, "--action", "query", "--filter", "band_gap > 3.0", "--filter", "space_group == 227")
    assert "No material stores" not in p.stdout + p.stderr, p.stdout + p.stderr


# WO-6 -----------------------------------------------------------------------------------------------------------
def _validate(db, *extra, rc=0):
    p = db_cli(db, "--action", "validate", *extra)
    assert p.returncode == rc and "Traceback" not in p.stderr, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout


def test_validate_accepts_what_mace_writes(db):
    n = len(materials(db))
    with sqlite3.connect(str(db)) as conn:       # the forms MACE's extractors write (independent: the table itself)
        units = {r[0] for r in conn.execute("SELECT DISTINCT property_unit FROM properties")}
        reals = conn.execute("SELECT COUNT(*) FROM properties WHERE property_name IN "
                             "('atoms_in_unit_cell', 'spin_polarized', 'optimization_converged') "
                             "AND typeof(property_value) = 'real'").fetchone()[0]
    assert {"Å", "degrees", "Å³", "g/cm³"} <= units and reals > 0, (units, reals)
    out = _validate(db)
    assert f"Total materials: {n}" in out and f"Valid materials: {n}" in out, out[:3000]


def test_validate_accepts_the_mixed_database(db, tmp_path):
    """The suite's database with the recorded LAMMPS OPT of diamond as a newer run (``test_fix_p3d_rows``)."""
    import test_fix_p3d_rows as P
    P.stage_lammps(db, "diamond", after=P.later(P.newest(db, "diamond")))
    n = len(materials(db))
    out = _validate(db)
    assert f"Total materials: {n}" in out and f"Valid materials: {n}" in out, out[:3000]


def test_validate_still_reports_a_planted_unit_count_and_orphan(db):
    n = len(materials(db))
    with sqlite3.connect(str(db)) as conn:
        # a material with one row of each planted name (validate reads one value per material and name)
        pid, mid = conn.execute("SELECT MIN(property_id), material_id FROM properties WHERE property_name = "
                                "'primitive_a' GROUP BY material_id HAVING COUNT(*) = 1 ORDER BY 2 LIMIT 1").fetchone()
        conn.execute("UPDATE properties SET property_unit = 'bohr' WHERE property_id = ?", (pid,))
        aid, _mid2 = conn.execute("SELECT MIN(property_id), material_id FROM properties WHERE property_name = "
                                  "'atoms_in_unit_cell' AND material_id != ? GROUP BY material_id "
                                  "HAVING COUNT(*) = 1 ORDER BY 2 LIMIT 1", (mid,)).fetchone()
        conn.execute("UPDATE properties SET property_value = 2.5 WHERE property_id = ?", (aid,))
        cols = [r[1] for r in conn.execute("PRAGMA table_info(properties)")]
        row = dict(zip(cols, conn.execute("SELECT * FROM properties WHERE property_id = ?", (pid,)).fetchone()))
        row.pop("property_id")
        row.update(material_id="no_such_material", property_name="band_gap", property_value=1.0, property_unit="eV")
        conn.execute(f"INSERT INTO properties ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                     list(row.values()))
    out = _validate(db, "--check-integrity", rc=1)              # errors found: exit status 1 (S-20a)
    assert f"Valid materials: {n - 2}" in out, out[:3000]
    assert out.count("primitive_a: Expected unit 'angstrom', got 'bohr'") == 1, out[:3000]
    assert out.count("atoms_in_unit_cell: Expected type int, got float") == 1, out[:3000]
    assert "Orphaned properties: 1" in out, out[-2000:]
