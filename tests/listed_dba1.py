"""Adapter for tests/data/listed_changes/DBA-arrays.json, DBA-doss-gate.json and DBA-qha-298k.json.

`stored_arrays(text)`: ``text`` names a run folder of examples/suite (e.g. "2-dense-3d/diamond/BAND"); its
files are unpacked into a throwaway folder and built with the real route, ``mace_cli analyze
--extract-properties <folder> --db-path <folder>/materials.db``; returns [name, class, precision] of each
property_arrays row (sorted). tests/test_db_arrays.py checks the values bit for bit.

`doss_type(text)`: the calculation type _extract_dos_properties gives an output whose text is ``text``.

`qha_298k(text)`: the QHA keys at 298.15 K _extract_mechanical_properties gives a QHA output's text.
"""
import lzma
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SUITE = REPO_ROOT / "examples" / "suite"


def stored_arrays(text):
    src = SUITE / text.strip()
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        for f in sorted(src.iterdir()):
            if f.suffix == ".xz":
                (run / f.stem).write_bytes(lzma.decompress(f.read_bytes()))
            elif f.is_file():
                (run / f.name).write_bytes(f.read_bytes())
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
        env.update(MACE_SITE_CONFIG=str(Path(tmp) / "site.toml"), MACE_FOLDER_SETTINGS="none", NO_COLOR="1",
                   MPLBACKEND="Agg")
        db = Path(tmp) / "materials.db"
        r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                            str(run), "--db-path", str(db)], cwd=tmp, env=env, capture_output=True, text=True,
                           timeout=600, stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            raise ValueError(f"mace analyze failed: {r.stdout[-1000:]} {r.stderr[-1000:]}")
        with sqlite3.connect(db) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'property_arrays'").fetchone():
                return []
            return [list(row) for row in conn.execute(
                "SELECT property_name, bound, precision FROM property_arrays ORDER BY property_name")]


def doss_type(text):
    from mace.utils.property_extractor import CrystalPropertyExtractor
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run.out"
        out.write_text(text)
        x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
        return x._extract_dos_properties(text, out).get("calculation_type")


def qha_298k(text):
    from mace.utils.property_extractor import CrystalPropertyExtractor
    props = CrystalPropertyExtractor(db_path=None, enable_tracking=False)._extract_mechanical_properties(text)
    return {k: v for k, v in sorted(props.items()) if k.startswith("qha_") and "_298k" in k}
