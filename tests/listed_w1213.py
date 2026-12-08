"""Listed-change adapters of waves 12 and 13: the class a CRYSTAL output's crash takes in the shared table, and the
input files `mace database --action query --material-id` names for a material."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from helpers import REPO_ROOT


def crash_class(text):
    """{"bucket", "error_type"} of a CRYSTAL output's text as ``crystal_errors.classify`` (the table the completion
    step, the job monitor and the recovery all read) finds it; None when no class matches."""
    from mace.codes.crystal.recovery import crystal_errors
    match = crystal_errors.classify(text)
    if match is None:
        return None
    return {"bucket": match.bucket, "error_type": match.error_type}


def query_input_lines(text):
    """The ``Input:`` lines of ``mace database --action query --material-id NiO`` for a material NiO recorded from
    ``NiO.d12`` whose deck was also copied to ``text`` (a path relative to the database's folder; "" for none) and
    joined to it by the names join, as a folder build records it."""
    from test_names_join_function import nio
    from mace.database.materials import MaterialDatabase
    from mace.database.names_join import material_for
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        db = MaterialDatabase(str(tmp / "materials.db"))
        first = nio(tmp / "NiO.d12")
        db.create_material("NiO", "NiO", source_file=str(first))
        db.create_calculation("NiO", "OPT", input_file=str(first))
        if text:
            copy = tmp / text
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(first, copy)
            join = material_for(db, "NiO", copy)
            with db._get_connection() as conn:
                conn.execute("UPDATE materials SET metadata_json = ? WHERE material_id = 'NiO'",
                             (json.dumps(join.metadata),))
        del db
        env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "PYTHONPATH")}
        env.update(MPLBACKEND="Agg", PYTHONNOUSERSITE="1")
        q = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "database", "--action",
                            "query", "--material-id", "NiO", "--db", "materials.db"], cwd=str(tmp), env=env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
        if q.returncode != 0:
            raise ValueError(q.stdout[-2000:] + q.stderr[-2000:])
        return [line for line in q.stdout.splitlines() if line.startswith("Input:")]


def hidden_read(text):
    """What a read of the file at ``text`` (a path relative to the folder MACE GUI serves) answers by the read rule
    every read route takes: the secret sentence (``roots.credential_component``), then the hidden one for a hidden
    component that is not one of MACE's own entries (``roots.hidden_read``); None when the file opens."""
    from mace.gui import roots
    parts = Path(text).parts
    found = roots.credential_component(parts)
    if found:
        return roots.secret_refusal(found)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, *parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x\n", encoding="utf-8")
        found = roots.hidden_read(Path(tmp), parts)
    return roots.hidden_refusal(found) if found else None


def scanned_outputs(text, include_hidden=False):
    """The ``.out`` files the one walk of every finder of outputs (``outputs.walk_visible``: the database build,
    ``mace completion --recursive``, the queue manager and the MCP ``outputs_scan`` tool) finds in a tree holding one
    file at each relative path of ``text`` (one per line), as paths relative to the tree."""
    from mace.codes.outputs import walk_visible
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for rel in text.splitlines():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x\n", encoding="utf-8")
        return [p.relative_to(root).as_posix() for p in walk_visible(root, "*.out", include_hidden=include_hidden)]
