"""`mace database`'s pages and lines (UXR2-t1, sitting t1b), mace_cli as a subprocess:

- U-245, U-246 (row 10): the general page and the 15 action pages read "Usage:", "Options:" (where the action
  takes one), "Examples:", no "QUICK EXAMPLES:", and no line is over 79 columns; a long example continues on
  the next line after " \\", as a shell reads it.
- U-271, U-272 (row 9): no marked line is a mark alone (the mark and its text share a line), counts are real
  plurals, and every material id of an example is one the example suite stores.
- U-459 (row 12): a workflow folder's database is named in one first line, which says when ./materials.db is
  there too; the constructor's "Using context database" line is gone.
"""
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"
ACTIONS = ("stats", "query", "properties", "calculations", "export", "compare", "missing", "correlate",
           "distribution", "workflow", "validate", "merge-materials", "history", "interactive", "aggregate")
MARK_ALONE = re.compile(r"^\[(i|OK|WARN|ERROR)\] *$")


def cli(root, *args):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_WORKFLOW_ID",
                      "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE")}
    home = Path(root).parent / (Path(root).name + "_home")
    home.mkdir(exist_ok=True)
    e.update(MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", HOME=str(home), OMP_NUM_THREADS="1",
             COLUMNS="80")
    return subprocess.run([sys.executable, str(CLI), "--no-banner", "database", *map(str, args)], cwd=str(root),
                          env=e, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


def pages(root):
    out = {"general": cli(root, "--help")}
    out.update({a: cli(root, "--action", a, "--help") for a in ACTIONS})
    return out


def examples(text):
    """The example command lines of a page, a line ending in " \\" joined with the next."""
    joined = re.sub(r" \\\n\s+", " ", text)
    return [ln.split("#", 1)[0].strip() for ln in joined.splitlines() if ln.strip().startswith("mace database")]


# U-245, U-246 -----------------------------------------------------------------------------------------------------
def test_every_page_has_the_headings_and_fits_79_columns(tmp_path):
    over, form = {}, {}
    for name, p in pages(tmp_path).items():
        assert p.returncode == 0, (name, p.stderr)
        text = p.stdout
        if [ln for ln in text.splitlines() if len(ln) > 79]:
            over[name] = [f"[{len(ln)}] {ln}" for ln in text.splitlines() if len(ln) > 79]
        missing = [h for h in ("Usage:", "Examples:") if not re.search(rf"^{h}", text, re.M)]
        if "QUICK EXAMPLES" in text or missing or (re.search(r"^  --", text, re.M) and "\nOptions:\n" not in text):
            form[name] = (missing, "QUICK EXAMPLES" in text)
    assert not over, over
    assert not form, form


def test_a_continued_example_is_one_shell_line(tmp_path):
    p = cli(tmp_path, "--action", "aggregate", "--help")
    cont = [ln for ln in p.stdout.splitlines() if ln.endswith(" \\")]
    assert cont, p.stdout
    for ex in examples(p.stdout):
        assert shlex.split(ex)[:4] == ["mace", "database", "--action", "aggregate"], ex


# U-271, U-272 -----------------------------------------------------------------------------------------------------
@pytest.fixture()
def db(suite_db, tmp_path):  # noqa: F811
    d = tmp_path / "suite"
    d.mkdir()
    shutil.copyfile(suite_db, d / "materials.db")
    return d / "materials.db"


def test_every_example_names_a_stored_material(db):
    with sqlite3.connect(str(db)) as conn:
        stored = {r[0] for r in conn.execute("SELECT material_id FROM materials")}
    named = set()
    for name, p in pages(db.parent).items():
        assert "1_dia" not in p.stdout and "2_dia2" not in p.stdout, name
        for ex in examples(p.stdout):
            argv = shlex.split(ex)
            for flag in ("--material-id", "--materials", "--material-ids"):
                if flag in argv:
                    named |= {m for m in argv[argv.index(flag) + 1].split(",") if m}
    assert named and named <= stored, named - stored


@pytest.mark.parametrize("argv", [("--action", "stats"), ("--action", "query", "--material-id", "diamond"),
                                  ("--action", "properties"), ("--action", "properties", "--compact"),
                                  ("--action", "properties", "--material-id", "diamond"),
                                  ("--action", "calculations", "--material-id", "EC")])
def test_no_mark_stands_alone_and_counts_are_plurals(db, argv):
    p = cli(db.parent, *argv)
    assert p.returncode == 0, p.stderr[-1500:]
    lines = (p.stdout + p.stderr).splitlines()
    assert not [ln for ln in lines if MARK_ALONE.match(ln)], [ln for ln in lines if MARK_ALONE.match(ln)][:5]
    assert not re.search(r"\b1 (materials|calculations)\b|\((s)\)", p.stdout), \
        re.findall(r".*(?:\b1 (?:materials|calculations)\b|\(s\)).*", p.stdout)[:5]


# U-252 (row 2) ----------------------------------------------------------------------------------------------------
def test_the_overview_counts_materials_once_per_label(db):
    from mace.properties import rows as prop_rows
    p = cli(db.parent, "--action", "properties")
    assert p.returncode == 0, p.stderr[-1500:]
    assert "Stored properties" in p.stdout and "PROPERTY STATISTICS DATABASE" not in p.stdout, p.stdout[:400]
    want = {}
    with sqlite3.connect(str(db)) as conn:
        for cat, name, mid in conn.execute("SELECT property_category, property_name, material_id FROM properties"):
            want.setdefault((str(cat).upper(), prop_rows.label_plain(name)), set()).add(mid)
        n_materials = conn.execute("SELECT COUNT(*) FROM materials").fetchone()[0]
    section = p.stdout.split("PROPERTY AVAILABILITY BY CATEGORY", 1)[1].split("NUMERIC PROPERTY RANGES", 1)[0]
    got, category = {}, None
    for line in section.splitlines():
        head = re.match(r"^(\S.*):$", line)
        if head:
            category = head.group(1)
            continue
        row = re.match(r"^  (.+?)[ .]+(\d+) materials?$", line)
        if row:
            key = (category, row.group(1))
            assert key not in got, f"{key} listed twice"
            got[key] = int(row.group(2))
    assert len(got) > 50, len(got)
    assert max(got.values()) <= n_materials, max(got.values())
    assert set(got) <= set(want), set(got) - set(want)
    assert got == {k: len(v) for k, v in want.items() if k in got}, \
        {k: (n, len(want.get(k, ()))) for k, n in got.items() if n != len(want.get(k, ()))}


# U-459 ------------------------------------------------------------------------------------------------------------
def _workflow_folder(root, with_local):
    from mace.database.materials import MaterialDatabase
    ctx = root / ".mace_context_wf_20261128"
    ctx.mkdir(parents=True)
    MaterialDatabase(str(ctx / "materials.db"), str(ctx / "structures.db"))
    with sqlite3.connect(str(ctx / "materials.db")) as conn:
        conn.execute("INSERT INTO materials (material_id, formula, created_at, updated_at) "
                     "VALUES ('mat_in_workflow', 'C2', '2026-11-28', '2026-11-28')")
    if with_local:
        MaterialDatabase(str(root / "materials.db"), str(root / "structures.db"))
    return ctx


@pytest.mark.parametrize("with_local", [True, False])
def test_the_workflow_database_is_named_once(tmp_path, with_local):
    root = tmp_path / "wf"
    _workflow_folder(root, with_local)
    p = cli(root, "--action", "query")
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    first = p.stdout.splitlines()[0]
    if with_local:
        assert first == ("Reading .mace_context_wf_20261128/materials.db (this folder also has materials.db: "
                         "--db materials.db reads it)."), p.stdout[:600]
    else:
        assert first == "Reading .mace_context_wf_20261128/materials.db.", p.stdout[:600]
    assert "mat_in_workflow" in p.stdout
    assert "Using context database" not in p.stdout + p.stderr


def _on_a_terminal(root, cols, *args):
    """``mace database ARGS`` on a pseudo-terminal ``cols`` wide: what the user reads, and the exit status."""
    import fcntl
    import pty
    import select
    import struct
    import termios
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "COLUMNS", "MACE_HOME", "PYTHONPATH", "MACE_WORKFLOW_ID",
                      "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE")}
    home = Path(root).parent / (Path(root).name + "_home")
    home.mkdir(exist_ok=True)
    e.update(MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", HOME=str(home), OMP_NUM_THREADS="1",
             TERM="dumb", NO_COLOR="1")
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, cols, 0, 0))
    p = subprocess.Popen([sys.executable, str(CLI), "--no-banner", "database", *map(str, args)], cwd=str(root),
                         env=e, stdin=slave, stdout=slave, stderr=slave, close_fds=True)
    os.close(slave)
    buf = b""
    while select.select([master], [], [], 600)[0]:
        try:
            chunk = os.read(master, 65536)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
    rc = p.wait(timeout=600)
    os.close(master)
    return buf.decode("utf-8", "replace").replace("\r\n", "\n"), rc


def test_the_reading_line_is_wrapped_on_a_terminal(tmp_path):
    root = tmp_path / "wf"
    _workflow_folder(root, True)
    text, rc = _on_a_terminal(root, 80, "--action", "query")
    assert rc == 0, text[-1500:]
    lines = text.split("\n")          # from the Reading line on (without ASE, its warnings come first)
    head = lines[next(i for i, ln in enumerate(lines) if ln.startswith("Reading ")):
                 next(i for i, ln in enumerate(lines) if ln.endswith("reads it).")) + 1]
    assert len(head) > 1 and max(len(ln) for ln in head) <= 80, head
    assert " ".join(ln.strip() for ln in head) == (
        "Reading .mace_context_wf_20261128/materials.db (this folder also has materials.db: --db "
        "materials.db reads it)."), head
