"""`mace database` as a user runs it (UXR2-t1, sitting t1a): mace_cli as a subprocess on a copy of the example
suite's database (``test_bld_screen.suite_db``); every stored row a test names is read back by sqlite.

- U-256 (row 5): ``history --operation compare --version N --version2 M`` reaches the action (the top-level
  ``--version`` swallowed it); ``mace database --version`` and ``--version`` beside another action still print the
  version and end with 0; ``mace --version`` is unchanged.
- U-262 (row 6): ``--action A`` with ``--help`` or ``-h`` anywhere after ``database`` prints A's page.
"""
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

from mace import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"


def cli(root, *args, timeout=600):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    home = Path(root) / "home"
    home.mkdir(exist_ok=True)
    e.update(MACE_SITE_CONFIG=str(Path(root) / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg",
             HOME=str(home), OMP_NUM_THREADS="1")
    return subprocess.run([sys.executable, str(CLI), "--no-banner", *map(str, args)], cwd=str(root), env=e,
                          capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)


def db_cli(db, *args, **kw):
    """``mace database ARGS`` in the database's folder (no --db-path: the folder's materials.db is read)."""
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


# U-256 ----------------------------------------------------------------------------------------------------------
def test_history_compare_reaches_the_action(db):
    assert rows(db, "SELECT COUNT(*) FROM properties WHERE material_id = 'diamond' AND property_name = 'band_gap'"
                )[0][0] >= 1
    p = db_cli(db, "--action", "history", "--operation", "snapshot", "--material-id", "diamond")
    assert p.returncode == 0 and "snapshot version 1" in p.stdout, p.stdout + p.stderr
    (snap,), = rows(db, "SELECT properties_snapshot FROM material_versions WHERE material_id = 'diamond' "
                        "AND version_number = 1")
    old = float(json.loads(snap)["band_gap"]["value"])
    new = round(old + 1.25, 6)
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE properties SET property_value = ? WHERE material_id = 'diamond' "
                     "AND property_name = 'band_gap'", (new,))
    p = db_cli(db, "--action", "history", "--operation", "snapshot", "--material-id", "diamond")
    assert p.returncode == 0 and "snapshot version 2" in p.stdout, p.stdout + p.stderr
    assert rows(db, "SELECT version_number FROM material_versions WHERE material_id = 'diamond' ORDER BY 1") == \
        [(1,), (2,)]
    p = db_cli(db, "--action", "history", "--operation", "compare", "--material-id", "diamond",
               "--version", "1", "--version2", "2")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "MACE v" not in p.stdout, p.stdout
    assert "Version Comparison: diamond" in p.stdout, p.stdout
    changed = [ln for ln in p.stdout.splitlines() if ln.strip().startswith("~ band_gap:")]
    assert len(changed) == 1, p.stdout
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", changed[0].split(":", 1)[1])]
    assert nums == pytest.approx([old, new]), changed


@pytest.mark.parametrize("argv", [("--version",), ("--action", "stats", "--version"),
                                  ("--action", "history", "--operation", "compare", "--material-id", "diamond",
                                   "--version", "one")])
def test_database_version_still_prints_the_version(db, argv):
    p = db_cli(db, *argv)
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.strip() == f"MACE v{__version__}", p.stdout


def test_mace_version_is_unchanged(tmp_path):
    p = cli(tmp_path, "--version")
    assert p.returncode == 0 and p.stdout.strip() == f"MACE v{__version__}", p.stdout + p.stderr


# U-262 ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("argv", [("--help", "--action", "query"), ("--action", "query", "-h"),
                                  ("-h", "--action", "export", "--format", "csv"),
                                  ("--action", "history", "--material-id", "diamond", "--help")])
def test_the_action_page_answers_help_anywhere(db, argv):
    action = argv[argv.index("--action") + 1]
    p = db_cli(db, *argv)
    assert p.returncode == 0, p.stdout + p.stderr
    assert f"Usage: mace database --action {action}" in p.stdout, p.stdout[:1500]
    assert "FILTER SYNTAX" not in p.stdout, p.stdout[:1500]


def test_the_general_page_without_an_action(db):
    for argv in (("--help",), ("-h",)):
        p = db_cli(db, *argv)
        assert p.returncode == 0 and "Usage: mace database [--action ACTION] [options]" in p.stdout, p.stdout[:800]


# U-261, U-455 (S-20a): one rule for the whole command -------------------------------------------------------------
# (case of S20-TABLE, argv, the line it prints on stderr); each ends with exit status 2
REFUSED = [
    ("9 unknown material", ("--action", "query", "--material-id", "nope"), "Material 'nope' not found"),
    ("9 unknown export format", ("--action", "export", "--format", "yaml"),
     "mace database: unknown export format 'yaml' (csv, json, excel, latex or html)"),
    ("9 history without an id", ("--action", "history"), "--material-id required for viewing history"),
    ("9 unknown operation", ("--action", "history", "--operation", "bogus", "--material-id", "diamond"),
     "mace database: unknown operation 'bogus' (view, snapshot, compare or recent)"),
    ("9 --logic XOR with a filter", ("--action", "query", "--filter", "band_gap > 1", "--logic", "XOR"),
     "mace database: --logic takes AND or OR"),
    ("9b --logic XOR alone", ("--action", "query", "--logic", "XOR"), "mace database: --logic takes AND or OR"),
    ("12 unknown option", ("--action", "stats", "--bogus-flag"),
     "mace database: unknown option --bogus-flag for --action stats"),
    ("12 --json on stats", ("--action", "stats", "--json"), "mace database: unknown option --json for --action stats"),
    ("13 --top-n", ("--action", "correlate", "--top-n", "abc"), "mace database: --top-n takes a whole number"),
    ("13 --min-samples", ("--action", "correlate", "--min-samples", "abc"),
     "mace database: --min-samples takes a whole number"),
    ("13 --bins", ("--action", "distribution", "--bins", "4.5"), "mace database: --bins takes a whole number"),
    ("13 --limit", ("--action", "history", "--operation", "recent", "--limit", "abc"),
     "mace database: --limit takes a whole number"),
    ("13 --version2", ("--action", "history", "--operation", "compare", "--material-id", "diamond", "--version", "1",
                       "--version2", "abc"), "mace database: --version2 takes a whole number"),
    ("13 a value missing", ("--action", "query", "--filter"), "mace database: --filter takes a value"),
    ("14 unknown action's help", ("--action", "bogus", "--help"), "No specific help available for action: bogus"),
    ("15 aggregate without --group-by", ("--action", "aggregate"), "--group-by and --properties are required"),
    ("18 --db-path that does not exist", ("--action", "stats", "--db-path", "nope.db"),
     "mace database: no database at nope.db"),
    ("19b rollback", ("--action", "history", "--operation", "rollback", "--material-id", "diamond", "--property",
                      "band_gap", "--version", "1", "--reason", "x"),
     "mace database: rollback is not available; history --operation compare shows what changed."),
    ("compare --calcs unknown", ("--action", "compare", "--calcs", "nope_a,nope_b"), "No calculation"),
    ("properties --calc-id unknown", ("--action", "properties", "--calc-id", "nope"), "No calculation 'nope'"),
    ("unknown workflow", ("--action", "workflow", "--workflow", "nosuch"), "mace database: unknown workflow 'nosuch' ("),
    ("unknown detail level", ("--action", "missing", "--detail-level", "nosuch"),
     "mace database: unknown detail level 'nosuch' (summary, detailed or full)"),
    ("unknown grouping", ("--action", "aggregate", "--group-by", "nosuch", "--properties", "band_gap"),
     "mace database: unknown grouping 'nosuch' (space_group, "),
    ("unknown aggregation", ("--action", "aggregate", "--group-by", "space_group", "--properties", "band_gap",
                             "--aggregation", "nosuch"), "mace database: unknown aggregation 'nosuch' (mean, "),
    ("unknown status", ("--action", "calculations", "--status", "nosuch"), "mace database: unknown status 'nosuch' ("),
]


@pytest.mark.parametrize("case,argv,line", REFUSED, ids=[c[0] for c in REFUSED])
def test_each_refusal_ends_with_2(db, case, argv, line):
    before = rows(db, "SELECT property_id, property_value FROM properties ORDER BY 1")
    p = db_cli(db, *argv)
    assert p.returncode == 2, (case, p.returncode, p.stdout[-1500:], p.stderr[-1500:])
    assert line in p.stderr, (case, p.stderr[-1500:])
    assert "Traceback" not in p.stderr and "MACE v" not in p.stdout, p.stdout[-800:] + p.stderr[-1500:]
    assert rows(db, "SELECT property_id, property_value FROM properties ORDER BY 1") == before


def test_rollback_changes_no_stored_row(db):
    p = db_cli(db, "--action", "history", "--operation", "snapshot", "--material-id", "diamond")
    assert p.returncode == 0, p.stdout + p.stderr
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE properties SET property_value = property_value + 1 WHERE material_id = 'diamond' "
                     "AND property_name = 'band_gap'")
    before = rows(db, "SELECT property_id, property_value FROM properties WHERE material_id = 'diamond' ORDER BY 1")
    hist = rows(db, "SELECT COUNT(*) FROM property_history")
    p = db_cli(db, "--action", "history", "--operation", "rollback", "--material-id", "diamond", "--property",
               "band_gap", "--version", "1", "--reason", "x")
    assert p.returncode == 2, p.stdout + p.stderr
    assert p.stderr.strip() == ("mace database: rollback is not available; history --operation compare shows "
                                "what changed."), p.stderr
    assert rows(db, "SELECT property_id, property_value FROM properties WHERE material_id = 'diamond' "
                    "ORDER BY 1") == before
    assert rows(db, "SELECT COUNT(*) FROM property_history") == hist


def test_an_export_that_cannot_be_written_ends_with_1(db, tmp_path):
    blocker = tmp_path / "a_file"
    blocker.write_text("x")
    p = db_cli(db, "--action", "export", "--format", "csv", "--output", str(blocker / "m.csv"))
    assert p.returncode == 1, (p.returncode, p.stdout, p.stderr)
    assert "Export error" in p.stderr and not (blocker / "m.csv").exists()


def test_validate_ends_with_1_when_it_finds_errors(db):
    p = db_cli(db, "--action", "validate")
    assert p.returncode == 0 and "Materials with errors: 0" in p.stdout, p.stdout[-2000:] + p.stderr[-2000:]
    with sqlite3.connect(str(db)) as conn:
        # a material with one primitive_a row (validate reads one value per material and name)
        pid, _mid = conn.execute("SELECT MIN(property_id), material_id FROM properties WHERE property_name = "
                                 "'primitive_a' GROUP BY material_id HAVING COUNT(*) = 1 ORDER BY 2 LIMIT 1").fetchone()
        conn.execute("UPDATE properties SET property_unit = 'bohr' WHERE property_id = ?", (pid,))
    p = db_cli(db, "--action", "validate")
    assert p.returncode == 1, (p.returncode, p.stdout[-2000:], p.stderr[-2000:])
    assert "Materials with errors: 1" in p.stdout and "Expected unit 'angstrom', got 'bohr'" in p.stdout, p.stdout


def _module():
    import importlib.machinery
    import importlib.util
    loader = importlib.machinery.SourceFileLoader("mace_cli_t1_mod", str(CLI))
    spec = importlib.util.spec_from_loader("mace_cli_t1_mod", loader)
    mod = importlib.util.module_from_spec(spec)
    home = os.environ.get("MACE_HOME")
    try:
        loader.exec_module(mod)
    finally:
        if home is None:
            os.environ.pop("MACE_HOME", None)
        else:
            os.environ["MACE_HOME"] = home
    return mod


ACTIONS = ("stats", "query", "properties", "calculations", "export", "compare", "missing", "correlate",
           "distribution", "workflow", "validate", "merge-materials", "history", "interactive", "aggregate")


def test_the_flag_table_holds_every_option_of_every_action_page(tmp_path):
    mod = _module()
    missing = {}
    for action in ACTIONS:
        p = cli(tmp_path, "database", "--action", action, "--help")
        assert p.returncode == 0, (action, p.stderr)
        missing[action] = sorted(f for f in re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", p.stdout)
                                 if f not in mod.DATABASE_GENERAL_FLAGS and f not in mod.DATABASE_ACTION_FLAGS[action])
    assert not {a: f for a, f in missing.items() if f}, missing
    for action, flags in mod.DATABASE_ACTION_FLAGS.items():
        assert all(t in (None, int, str) for t in flags.values()), action
    assert {f for f, t in mod.DATABASE_ACTION_FLAGS["correlate"].items() if t is int} == {"--min-samples", "--top-n"}
    assert {f for f, t in mod.DATABASE_ACTION_FLAGS["history"].items() if t is int} == {"--version", "--version2",
                                                                                         "--limit"}


TABLE_REFUSALS = ("unknown option", "takes a whole number", "takes a value", "--logic takes")


def _example_lines(root):
    out = []
    for argv in [()] + [("--action", action) for action in ACTIONS]:
        # an example that ends in " \" continues on the next line, as a shell reads it
        out += re.sub(r" \\\n\s+", " ", cli(root, "database", *argv, "--help").stdout).splitlines()
    seen = []
    for line in out:
        s = line.split("#", 1)[0].strip()
        if s.startswith("mace database") and s not in seen:
            seen.append(s)
    return seen


def test_no_example_of_the_help_is_refused_by_the_flag_table(db, tmp_path):
    import shlex
    examples = _example_lines(db.parent)
    assert len(examples) >= 40, examples
    bad = {}
    for k, line in enumerate(examples):
        argv = shlex.split(line)[2:]
        if "--output" in argv:                                  # an export writes into the test's folder
            j = argv.index("--output")
            argv[j + 1] = str(tmp_path / f"out_{k}_{Path(argv[j + 1]).name}")
        p = db_cli(db, *argv)
        if any(r in p.stderr for r in TABLE_REFUSALS) or "Traceback" in p.stderr:
            bad[line] = p.stderr[-600:]
    assert not bad, bad


def test_the_product_callers_are_not_refused(db):
    """`python mace/workflow/monitor_workflow.py --action materials` (1.1.6's helper) runs `mace database
    --action query` with the arguments it is given."""
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "MACE_HOME", "PYTHONPATH")}
    for extra in ((), ("--workflow-id", "nosuch")):
        p = subprocess.run([sys.executable, str(REPO_ROOT / "mace" / "workflow" / "monitor_workflow.py"),
                            "--action", "materials", *extra], cwd=str(db.parent), env=e, capture_output=True,
                           text=True, timeout=600, stdin=subprocess.DEVNULL)
        assert p.returncode == 0, (extra, p.stdout[-1500:], p.stderr[-1500:])
        assert re.search(r"^diamond\s", p.stdout, re.M), p.stdout[-1500:]


# U-254 (S-19): validate --fix is refused ------------------------------------------------------------------------
def test_validate_fix_is_refused_and_changes_nothing(db):
    with sqlite3.connect(str(db)) as conn:
        pid, _mid = conn.execute("SELECT MIN(property_id), material_id FROM properties WHERE property_name = "
                                 "'primitive_a' GROUP BY material_id HAVING COUNT(*) = 1 ORDER BY 2 LIMIT 1").fetchone()
        conn.execute("UPDATE properties SET property_unit = 'bohr' WHERE property_id = ?", (pid,))
    before = rows(db, "SELECT * FROM properties ORDER BY property_id")
    for argv in (("--action", "validate", "--fix"), ("--action", "validate", "--fix", "--check-integrity")):
        p = db_cli(db, *argv)
        assert p.returncode == 2, (argv, p.returncode, p.stdout[-1500:], p.stderr[-1500:])
        assert p.stderr.strip() == "mace database: validate does not change the database; --fix is not available.", \
            p.stderr
        assert "Fixes Applied" not in p.stdout and "Validation Report" not in p.stdout, p.stdout
    assert rows(db, "SELECT * FROM properties ORDER BY property_id") == before


def test_no_help_page_offers_fix(tmp_path):
    for argv in (("database", "--help"), ("database", "--action", "validate", "--help")):
        p = cli(tmp_path, *argv)
        assert p.returncode == 0 and "--check-integrity" in p.stdout, (argv, p.stdout)
        assert "--fix" not in p.stdout, (argv, [ln for ln in p.stdout.splitlines() if "--fix" in ln])
    doc = (REPO_ROOT / "docs" / "cli.md").read_text()
    section = doc[doc.index("\n### mace database\n"):doc.index("\n### mace preopt\n")]
    assert "| `--check-integrity` | validate: also check the database itself. |" in section
    assert "--fix" not in section


# U-270, U-268's mace_cli lines (row 11) --------------------------------------------------------------------------
def test_the_export_page_starts_with_the_csv_example(tmp_path):
    p = cli(tmp_path, "database", "--action", "export", "--help")
    first = [ln.strip() for ln in p.stdout.splitlines() if ln.strip().startswith("mace database")][0]
    assert "--format csv" in first, first


def test_correlate_needs_5_samples_by_default(db):
    """S-38: the branch's default --min-samples is 5 (1.1.6: 3), and its page says so."""
    p = db_cli(db, "--action", "correlate", "--help")
    assert re.search(r"--min-samples N\s+Minimum samples required \(default: 5\)", p.stdout), p.stdout
    out = {}
    for extra in ((), ("--min-samples", "5"), ("--min-samples", "3")):
        p = db_cli(db, "--action", "correlate", "--top-n", "200", *extra)
        assert p.returncode == 0, (extra, p.stdout[-1500:], p.stderr[-1500:])
        out[extra] = p.stdout
    assert out[("--min-samples", "3")] != out[("--min-samples", "5")]       # the suite has pairs of 3 or 4 samples
    assert out[()] == out[("--min-samples", "5")]
