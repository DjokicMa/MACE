"""Helpers of the tests/test_uxr2_aa_*.py files (no test of its own): the example suite's outputs unpacked into a test's
folder, a folder build through mace_cli, and the rows it stored read back from materials.db."""
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
CORPUS = REPO_ROOT / "test"
#: an old modification time: a copied output is never "changed in the last 60 minutes: it may still be running"
OLD = 946684800


def unpack(src, dst):
    """Every file of the suite folder ``src`` in ``dst``, each ``.xz`` unpacked; ``dst``."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(src).iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            shutil.copyfile(p, dst / p.name)
    return dst


def age(folder):
    """Give every file under ``folder`` an old modification time."""
    for b, _, fs in os.walk(folder):
        for f in fs:
            os.utime(os.path.join(b, f), (OLD, OLD))


def env(root):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    home = Path(root) / "home"
    home.mkdir(exist_ok=True)
    e.update(HOME=str(home), MACE_SITE_CONFIG=str(Path(root) / "site.toml"), MACE_FOLDER_SETTINGS="none",
             MPLBACKEND="Agg", OMP_NUM_THREADS="1")
    return e


def run(root, *args, check=True):
    """``mace <args>`` in ``root``; the finished process."""
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", *map(str, args)], cwd=str(root), env=env(root),
                       capture_output=True, text=True, timeout=1200, stdin=subprocess.DEVNULL)
    if check:
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def build(root, folder, db, *extra):
    """A folder build of ``folder`` into ``db``; the finished process."""
    return run(root, "analyze", "--extract-properties", folder, "--db-path", db, *extra)


def rows(db, out_name):
    """{property_name: value} of the calculation whose output file ends in ``out_name`` (a text value as text, a
    JSON value parsed)."""
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        got = conn.execute(
            "SELECT p.property_name, p.property_value, p.property_value_text, p.property_unit FROM properties p "
            "JOIN calculations c ON c.calc_id = p.calc_id WHERE c.output_file LIKE ?", ("%" + out_name,)).fetchall()
    out = {}
    for name, value, text, unit in got:
        if value is not None:
            out[name] = value
        elif text and (unit == "JSON" or text[:1] in "[{"):
            try:
                out[name] = json.loads(text)
            except ValueError:
                out[name] = text
        else:
            out[name] = text
    return out


def suite_rows(tmp_path, *parts, extra=()):
    """The rows a folder build stores for the suite folder ``parts`` (e.g. "2-dense-3d", "diamond", "SP"), with
    the build's process: (rows of its one output, process)."""
    src = SUITE.joinpath(*parts)
    d = unpack(src, tmp_path / "runs" / Path(*parts))
    age(tmp_path / "runs")
    p = build(tmp_path, tmp_path / "runs", tmp_path / "m.db", *extra)
    outs = sorted(x.name for x in d.glob("*.out"))
    assert len(outs) == 1, outs
    return rows(tmp_path / "m.db", "/" + outs[0]), p


def suite_text(*parts):
    """The text of the one output of the suite folder ``parts`` (kept as .out.xz or as .out)."""
    (p,) = [x for x in SUITE.joinpath(*parts).iterdir() if x.name.endswith((".out.xz", ".out"))]
    raw = p.read_bytes()
    return (lzma.decompress(raw) if p.name.endswith(".xz") else raw).decode()
