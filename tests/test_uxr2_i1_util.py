"""UXR2-i1's shared helpers: the example suite's folder (``test_fix_p3d_rows.suite``), mace_cli on it, the GUI
routes' folder state, and the text a run's output prints."""
import re
import sqlite3
from pathlib import Path

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)
import test_fix_p3d_rows as P
import test_screen_rows as T

cli, st_of, calc_by_type = P.cli, P._st, P.calc_by_type


@pytest.fixture
def suite(suite_db, tmp_path):  # noqa: F811
    """A copy of the example suite's folder: (folder, its materials.db)."""
    root = tmp_path / "s"
    T.copy_folder(suite_db.parent, root)
    return root, root / "materials.db"


def rows(db, sql, args=()):
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


def output_of(db, calc_id) -> Path:
    """A calculation's recorded output, as a path in the database's folder."""
    got = rows(db, "SELECT output_file FROM calculations WHERE calc_id = ?", (calc_id,))[0]["output_file"]
    p = Path(got)
    return p if p.is_absolute() else Path(db).parent / p


def output_text(path) -> str:
    """An output's text, an ``.xz`` one unpacked (the suite ships most outputs packed)."""
    import lzma
    p = Path(path)
    if not p.is_file() and Path(str(p) + ".xz").is_file():
        p = Path(str(p) + ".xz")
    if p.suffix == ".xz":
        with lzma.open(p, "rt", errors="replace") as f:
            return f.read()
    return p.read_text(errors="replace")


def printed_gap(path) -> float:
    """The last band gap a CRYSTAL output prints ("DIRECT ENERGY BAND GAP:   0.9224 eV")."""
    gaps = re.findall(r"BAND GAP:\s*([\d.]+)\s*eV", output_text(path))
    return float(gaps[-1])


def drop_runs(db, material_id, types):
    """Remove a material's runs of ``types`` and their stored rows (a material that has no such run)."""
    with sqlite3.connect(str(db)) as conn:
        ids = [r[0] for r in conn.execute(
            f"SELECT calc_id FROM calculations WHERE material_id = ? AND calc_type IN ({','.join('?' * len(types))})",
            (material_id, *types))]
        for table in ("properties", "property_blobs", "property_arrays", "files"):
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone():
                conn.executemany(f"DELETE FROM {table} WHERE calc_id = ?", [(i,) for i in ids])
        conn.executemany("DELETE FROM calculations WHERE calc_id = ?", [(i,) for i in ids])
    return ids
