"""Machine-learned pre-screen rows of a materials.db: the one test of "a pre-screen row" (BUILDER §7 option R).

A Builder screen (``mace.builder.screen.on_finish``, the only writer) saves each survivor as a ``calculations`` row
whose ``code`` is :data:`SCREEN_CODE`. Every reader that means a calculation run (a CRYSTAL or DFT run of the
material) leaves those rows out through this module; the readers that list every run (the Database explorer's
Calculations view, a material's page) keep them and show their code.

- :func:`is_screen` and :func:`runs` read rows (a mapping or an ``sqlite3.Row``) through ``code_of``, for the rows a
  ``MaterialDatabase`` method already returned;
- :func:`runs_sql` is the same test as SQL text, for a reader that counts, groups or limits (a filter applied after
  ``LIMIT`` would let a pre-screen take a place); a database without the 1.1.7 ``code`` column holds none.

Stdlib and ``mace.core`` only; it takes a connection and never opens one.
"""
from typing import Any, Iterable, List

from mace.core.run import code_of

__all__ = ["SCREEN_CODE", "is_screen", "runs", "runs_sql", "screen_count"]

#: ``calculations.code`` of a machine-learned pre-screen row
SCREEN_CODE = "mlip"


def is_screen(row: Any) -> bool:
    """Whether ``row`` is a machine-learned pre-screen (its code is :data:`SCREEN_CODE`)."""
    return code_of(row) == SCREEN_CODE


def runs(rows: Iterable[Any]) -> List[Any]:
    """``rows`` without the pre-screen rows, in their order."""
    return [r for r in rows if not is_screen(r)]


def _has_code(conn) -> bool:
    return any(r[1] == "code" for r in conn.execute("PRAGMA table_info(calculations)").fetchall())


def runs_sql(conn, alias: str = "") -> str:
    """The SQL condition that keeps the calculation runs and leaves out the pre-screen rows of the ``calculations``
    table (``alias``: its prefix in the query, such as ``"c."``); ``"1"`` when the database has no ``code`` column
    (written before 1.1.7, and opened read-only so it stays unmigrated: it holds no pre-screen)."""
    if not _has_code(conn):
        return "1"
    return f"({alias}code IS NULL OR {alias}code != '{SCREEN_CODE}')"


def screen_count(conn) -> int:
    """The number of pre-screen rows (the line a total that leaves them out shows; 0 without the code column)."""
    if not _has_code(conn):
        return 0
    return conn.execute(f"SELECT COUNT(*) FROM calculations WHERE code = '{SCREEN_CODE}'").fetchone()[0]
