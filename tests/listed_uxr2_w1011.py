"""Listed-change adapters of the pair of waves 10 and 11: which database a real mace_cli process reads, and the
formula a deck is registered with when ase is missing."""
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from helpers import REPO_ROOT

_HOOK = ("import os, sys\n"
         "def _opened(event, args):\n"
         "    if event == 'sqlite3.connect' and os.environ.get('SQLITE_OPEN_LOG'):\n"
         "        name = str(args[0])\n"
         "        if name.startswith('file:'):\n"
         "            name = name[5:].split('?')[0]\n"
         "        with open(os.environ['SQLITE_OPEN_LOG'], 'a') as f:\n"
         "            f.write(os.path.realpath(name) + '\\n')\n"
         "sys.addaudithook(_opened)\n")


def _database(path, ids):
    from mace.database.materials import MaterialDatabase
    path.parent.mkdir(parents=True, exist_ok=True)
    MaterialDatabase(str(path))
    c = sqlite3.connect(str(path))
    for i in ids:
        c.execute("INSERT INTO materials (material_id, formula, created_at, updated_at) "
                  "VALUES (?, 'C2', '2026-01-01', '2026-01-01')", (i,))
    c.commit()
    c.close()


def named_database(text, flag):
    """Which database `mace <text> ... <flag> X` opens: "named" (X), "folder" (the folder's own materials.db) or
    "workflow" (the database of the folder's one workflow). text "database": `mace database --action stats` in a
    folder with its own materials.db; text "analyze": `mace analyze --extract-properties outs` in a folder with one
    workflow."""
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp).resolve()
        x = t / "data" / "mine.db"
        _database(x, ["mat_x"])
        (t / "hook").mkdir()
        (t / "hook" / "sitecustomize.py").write_text(_HOOK)
        work = t / "work"
        if text == "database":
            _database(work / "materials.db", ["mat_1", "mat_2"])
            argv = ["database", "--action", "stats", flag, str(x)]
            other = {str((work / "materials.db").resolve()): "folder"}
        else:
            from mace.workflow.context import WorkflowContext
            (work / "outs").mkdir(parents=True)
            ctx = WorkflowContext("wf_1", base_dir=work)
            ctx.initialize()
            argv = ["analyze", "--extract-properties", "outs", flag, str(x)]
            other = {str(Path(ctx.db_path).resolve()): "workflow"}
        log = t / "opened.log"
        env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME",
                                                                "PYTHONPATH")}
        env.update(PYTHONPATH=str(t / "hook"), SQLITE_OPEN_LOG=str(log), OMP_NUM_THREADS="1",
                   HOME=str(t), XDG_CONFIG_HOME=str(t / ".config"), XDG_CACHE_HOME=str(t / ".cache"))
        subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *argv], cwd=str(work), env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
        opened = set(log.read_text().split()) if log.exists() else set()
        read = sorted(({str(x): "named"} | other)[o] for o in opened if o in {str(x)} | set(other))
        return read


def formula_without_ase(text):
    """The formula a deck (a path under examples/suite) is registered with when ase cannot be imported
    (`registration_info`: the queue, `mace run --track`, `mace submit --track`, a workflow's launch)."""
    from test_deck_formula_routes import READ, _json, _python
    path = str(REPO_ROOT / "examples" / "suite" / text)
    return _json(_python(READ, False, [str(REPO_ROOT)], stdin='["%s"]' % path))[path]["registration"]


def fresh_formula_without_ase(text):
    """The formula the fresh-database tool stores for a deck (a path under examples/suite) when ase cannot be
    imported."""
    from test_deck_formula_routes import FRESH, _json, _python
    path = str(REPO_ROOT / "examples" / "suite" / text)
    with tempfile.TemporaryDirectory() as tmp:
        return _json(_python(FRESH, False, [str(REPO_ROOT), tmp], stdin='["%s"]' % path))[path]["stored"]
