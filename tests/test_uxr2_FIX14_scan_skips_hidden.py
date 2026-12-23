"""Every finder of outputs skips hidden folders and hidden file names below its scan root (round 322: "otherwise hidden
files should remain hidden"), with one option to read them (every default stays adjustable): the database build (``mace
analyze --extract-properties``, its dry run and its registration), ``mace completion --recursive`` (``classify.py``),
the MCP ``outputs_scan`` tool and the queue manager's registration (``mace manager``). One tree holds a finished CRYSTAL
SP, a finished pw.x relax and a finished LAMMPS minimization in a visible folder, in a hidden folder that is not MACE's
and in a workflow's own hidden folder, plus a hidden file name and a link to the hidden folder: the routes agree on the
visible runs by default and on every run with the option; the link is never followed. Each command runs through
``mace_cli`` in a subprocess (the MCP tool through ``mace_cli mcp`` over stdio)."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from queue_budget_helpers import own
from test_codes_lammps_read import assemble
from test_codes_qe_read import stage
from test_mcp_server import Client

MACE_CLI = REPO_ROOT / "mace_cli"
SI_SP = REPO_ROOT / "examples" / "gui" / "outputs" / "Si_sp.out"
WHERE = ("a", ".old", ".mace_context_w/calculation_storage")
RUNS = ("crystal/Si_sp.out", "F04_diamond_relax/F04_diamond_relax.pwo", "lmp/job.log")
VISIBLE = {f"a/{r}" for r in RUNS}
EVERY = {f"{w}/{r}" for w in WHERE for r in RUNS} | {"a/.x.out"}


def _tree(root):
    for w in WHERE:
        d = root / w
        d.mkdir(parents=True, exist_ok=True)
        stage("F04_diamond_relax", d)
        assemble("h3-diamond-opt", d / "lmp")
        (d / "crystal").mkdir()
        shutil.copyfile(SI_SP, d / "crystal" / "Si_sp.out")
    shutil.copyfile(SI_SP, root / "a" / ".x.out")
    os.symlink("../.old", root / "a" / "lnk")
    return root


@pytest.fixture
def tree(tmp_path):
    return _tree(tmp_path / "tree")


def _env(tmp):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(HOME=str(tmp), XDG_CONFIG_HOME=str(Path(tmp) / "xdg"), MACE_SITE_CONFIG="none",
               MACE_FOLDER_SETTINGS="none", NO_COLOR="1", MPLBACKEND="Agg", OMP_NUM_THREADS="1")
    return env


def _mace(tmp, *args, cwd=None):
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd or tmp), env=_env(tmp),
                       capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    return r


def _rel(root, paths):
    r = Path(root).resolve()
    return {(Path(p).resolve().relative_to(r) if Path(p).is_absolute() else Path(p)).as_posix() for p in paths}


def _dry(tmp, root, *extra):
    r = _mace(tmp, "analyze", "--extract-properties", str(root), "--db-path", str(tmp / "dry.db"), "--dry-run",
              "--json", *extra)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])["files"]


@pytest.mark.parametrize("extra, want", [((), VISIBLE), (("--include-hidden",), EVERY)], ids=["default", "hidden"])
def test_the_build_lists_the_visible_runs_and_reads_hidden_ones_only_with_the_option(tree, tmp_path, extra, want):
    files = _dry(tmp_path, tree, *extra)
    assert _rel(tree, [f["file"] for f in files]) == want


@pytest.mark.parametrize("extra, want", [((), VISIBLE), (("--include-hidden",), EVERY)], ids=["default", "hidden"])
def test_classify_lists_the_same_runs(tree, tmp_path, extra, want):
    r = _mace(tmp_path, "completion", "--directory", str(tree), "--recursive", "--detailed", *extra)
    assert r.returncode == 0, r.stderr[-2000:]
    # the CRYSTAL block names a file by its name, by its path below the folder only when two share a name
    crystal = {w for w in want if w.endswith(".out")}
    block = r.stdout.split("Quantum ESPRESSO")[0]
    assert f"Total files scanned: {len(crystal)}" in block, block[-3000:]
    for name in {f"{w}/crystal/Si_sp.out" for w in WHERE} | {"a/.x.out"}:
        if name not in crystal:
            assert name[:-len(".out")] not in block, (name, block[-3000:])
    for w in WHERE:
        shown = f"{w}/F04_diamond_relax/F04_diamond_relax.pwo" in r.stdout
        assert shown == (f"{w}/F04_diamond_relax/F04_diamond_relax.pwo" in want), (w, r.stdout[-3000:])


@pytest.mark.parametrize("args, want", [({}, VISIBLE), ({"include_hidden": True}, EVERY)], ids=["default", "hidden"])
def test_the_mcp_outputs_tool_lists_the_same_runs(tree, tmp_path, args, want):
    c = Client(tree, "--transport", "builtin", env=_env(tmp_path))
    c.initialize()
    try:
        r = c.call("outputs_scan", {"recursive": True, **args})
        assert not r["isError"], r["content"][0]["text"]
        assert {x["path"] for x in r["structuredContent"]["runs"]} == want
    finally:
        assert c.close() == 0


def test_a_scan_rooted_in_a_hidden_folder_lists_its_runs(tree, tmp_path):
    files = _dry(tmp_path, tree / ".old")
    assert _rel(tree / ".old", [f["file"] for f in files]) == set(RUNS)


def _registered(db):
    with sqlite3.connect(db) as c:
        return {r[0] for r in c.execute("SELECT output_file FROM calculations") if r[0]}


@pytest.mark.parametrize("extra", [(), ("--include-hidden",)], ids=["default", "hidden"])
def test_the_dry_run_classifies_what_the_registration_then_registers(tree, tmp_path, extra):
    files = _dry(tmp_path, tree, "--register", *extra)
    # every .out the dry run lists, whatever its class (it calls the example's Si_sp.out "not a CRYSTAL output",
    # which the build registers all the same)
    listed = {f["file"] for f in files if f["file"].endswith(".out")}
    db = tmp_path / "m.db"
    r = _mace(tmp_path, "analyze", "--extract-properties", str(tree), "--db-path", str(db), "--register", *extra)
    assert r.returncode == 0, r.stderr[-2000:]
    reg = {f for f in _registered(db) if f.endswith(".out")}
    assert _rel(tree, reg) <= _rel(tree, listed), (_rel(tree, reg), _rel(tree, listed))
    hidden_crystal = {f"{w}/crystal/Si_sp.out" for w in WHERE[1:]} | {"a/.x.out"}
    assert bool(_rel(tree, reg) & hidden_crystal) == bool(extra), _rel(tree, reg)
    assert bool(_rel(tree, listed) & hidden_crystal) == bool(extra), _rel(tree, listed)


def test_the_queue_manager_registers_hidden_runs_only_with_the_option(tree, tmp_path):
    """``mace manager`` registers the completed runs below its folder: one in a hidden folder that is not MACE's only
    with --include-hidden; a manager whose folder is inside a hidden folder registers its own; rows stay."""
    def run(cwd, db, *extra):
        r = _mace(tmp_path, "manager", "--d12-dir", str(cwd), "--callback-mode", "completion", *extra, cwd=cwd)
        return r
    for d in (tree, tree / ".old"):           # the manager registers the runs of a workflow's folder: three
        for n in ("workflow_scripts", "workflow_configs", "workflow_outputs"):    # workflow folders mark one
            (d / n).mkdir()
    db = tree / "materials.db"
    run(tree, db)                             # (a workflow's files without a database: the user's word comes first)
    assert not _registered(db)
    own(_env(tmp_path), tree)
    run(tree, db)
    assert db.is_file()
    first = _rel(tree, _registered(db))
    assert "a/crystal/Si_sp.out" in first and not first & {".old/crystal/Si_sp.out", "a/.x.out"}, first
    run(tree, db, "--include-hidden")
    second = _rel(tree, _registered(db))
    assert first <= second and ".old/crystal/Si_sp.out" in second, second
    old = tree / ".old"
    run(old, old / "materials.db")
    assert "crystal/Si_sp.out" in _rel(old, _registered(old / "materials.db"))
