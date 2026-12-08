"""`mace database --action export` without --output says "Writing <file>" only when it writes that file: an export
of an empty database, or one whose --filter matches no material, is refused (exit 1, the reason unchanged) with no
"Writing" line before the refusal and no file; a successful export still names its file first."""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MACE_CLI = ROOT / "mace_cli"


def _db(folder: Path, *materials):
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(folder / "materials.db"))
    for mid, formula in materials:
        db.create_material(mid, formula)


def _export(folder: Path, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_SITE_CONFIG=str(folder / "site.toml"), MACE_FOLDER_SETTINGS="none", NO_COLOR="1",
               TMPDIR=str(folder))
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "database", "--action", "export", *args],
                          cwd=str(folder), env=env, capture_output=True, text=True, timeout=600,
                          stdin=subprocess.DEVNULL)


def _refused(p, reason):
    said = p.stdout + p.stderr
    assert p.returncode == 1, said[-2000:]
    assert f"Export failed: {reason}" in said, said[-2000:]
    assert "Writing" not in said, said[-2000:]


def test_an_empty_database_is_refused_without_a_writing_line(tmp_path):
    _db(tmp_path)
    _refused(_export(tmp_path), "materials.db has no materials yet")
    assert not list(tmp_path.glob("mace_export_*"))


def test_a_filter_that_matches_nothing_is_refused_without_a_writing_line(tmp_path):
    _db(tmp_path, ("hBN", "BN"))
    _refused(_export(tmp_path, "--filter", "formula = XYZ"), "no material matches the filters (1 in the database)")
    assert not list(tmp_path.glob("mace_export_*"))


def test_an_export_that_writes_names_its_file_first(tmp_path):
    _db(tmp_path, ("hBN", "BN"))
    p = _export(tmp_path)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    first = next(line for line in p.stdout.splitlines() if line.startswith("[i]"))
    m = re.fullmatch(r"\[i\] Writing (mace_export_\d{8}_\d{6}\.csv)", first)
    assert m, p.stdout
    assert (tmp_path / m.group(1)).is_file()
