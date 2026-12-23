"""A workflow with hybrid isolation in a folder that already has a materials.db."""
import sqlite3
from pathlib import Path

from mace.database.materials import MaterialDatabase
from mace.workflow.context import WorkflowContext


def test_hybrid_isolation_starts_beside_an_existing_database(tmp_path):
    """The shared schema is copied without SQLite's own tables (sqlite_sequence), which no statement may create."""
    MaterialDatabase(str(tmp_path / "materials.db"))
    ctx = WorkflowContext("workflow_1", base_dir=tmp_path, isolation_mode="hybrid")
    ctx.initialize()
    assert Path(ctx.db_path).parent.name.startswith(".mace_context_")
    with sqlite3.connect(ctx.db_path) as c:
        assert {"materials", "calculations"} <= {n for n, in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
