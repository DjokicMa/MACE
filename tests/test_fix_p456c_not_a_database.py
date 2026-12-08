"""A database path that is not a materials database is refused in one sentence (FIX-P456c: F456-96, SXS D3).

``mace database --action stats --db-path g.db`` on a text file raised ``sqlite3.DatabaseError: file is not a
database`` from ``MaterialDatabase._open_connection`` (a traceback, in 1.1.6 too). Now every action refuses it with
"g.db is not a MACE materials database", rc 2: the sentence the GUI's routes already give for such a file
(``db_routes._db``) and, now, MCP's database tools: one sentence on every route (``materials.NOT_A_DATABASE``).
The real CLI as a subprocess, the GUI's route function, MCP's real tool call."""
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT, mace_env

TEXT = "g.db is not a MACE materials database"


@pytest.mark.parametrize("action", [["stats"], ["calculations"], ["properties", "--calc-id", "x"], ["export"]])
def test_the_cli_refuses_it(tmp_path, action):
    g = tmp_path / "g.db"
    g.write_text("these are notes, not a database\n")
    env = mace_env(tmp_path, USER="tester")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "database", "--action", *action,
                        "--db-path", str(g)], cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=300,
                       stdin=subprocess.DEVNULL)
    text = r.stdout + r.stderr
    assert r.returncode == 2 and TEXT in text and "Traceback" not in text, text[-3000:]
    assert g.read_text() == "these are notes, not a database\n"


def test_the_gui_route_and_mcp_say_the_same(tmp_path):
    from mace.gui import db_routes

    class _St:
        def resolve(self, rel):
            return (tmp_path / rel).resolve()

    (tmp_path / "g.db").write_text("these are notes, not a database\n")
    with pytest.raises(ValueError) as gui:
        db_routes._db(_St(), {"path": ["g.db"]})
    assert str(gui.value) == TEXT
    sys.path.insert(0, str(Path(__file__).parent))
    from test_mcp_server import TRANSPORT, Client
    c = Client(tmp_path, "--transport", TRANSPORT)
    c.initialize()
    try:
        r = c.call("db_summary", {"db": "g.db"})
    finally:
        assert c.close() == 0
    assert r["isError"] and r["content"][0]["text"] == TEXT, r
