"""Adapter for tests/data/listed_changes/FR-ROWS.json (FIX-P456c, WO-4: the folder build records failed runs).

`build_row(text)`: ``text`` names one recorded run that did not complete ("qe": F03's input with F13a's output,
"lammps": the HPCC run opt-SOD-boxrelax-maxiter10, "crystal": tests/data/charged_runs/box_not_neutral_serial.out);
its files are copied into a throwaway folder and built with the real route, ``mace_cli analyze --extract-properties
<folder> --db-path <folder>/materials.db --register``; returns [the run's class in the build's dry run, the rows
of its calculations as [status, error_type], the number of property rows]. 1.1.6 skipped such a run: no rows.
"""
import gzip
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "tests" / "data"
UPF = '<UPF version="2.0.1">\n<PP_HEADER element="C" pseudo_type="NC" z_valence="4.0"/>\n</UPF>\n'


def _stage(name, run):
    if name == "qe":
        (run / "pseudo").mkdir()
        (run / "pseudo" / "C_std.upf").write_text(UPF)
        shutil.copyfile(DATA / "qe" / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwi", run / "job.pwi")
        shutil.copyfile(DATA / "qe" / "F13a_scf_maxstep" / "F13a_scf_maxstep.pwo", run / "job.pwo")
    elif name == "lammps":
        for f in (DATA / "lammps" / "hpcc" / "opt-SOD-boxrelax-maxiter10").iterdir():
            if f.suffix == ".gz":
                (run / f.stem).write_bytes(gzip.decompress(f.read_bytes()))
            elif f.name not in ("README.md", "stored.json"):
                shutil.copyfile(f, run / f.name)
    elif name == "crystal":
        shutil.copyfile(DATA / "charged_runs" / "box_not_neutral_serial.out", run / "box.out")
    else:
        raise ValueError(f"no run {name!r}")


def build_row(text):
    import json
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _stage(text.strip(), run)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
        env.update(HOME=tmp, XDG_CONFIG_HOME=str(Path(tmp) / "xdg"), MACE_SITE_CONFIG="none",
                   MACE_FOLDER_SETTINGS="none", NO_COLOR="1", MPLBACKEND="Agg", OMP_NUM_THREADS="1")
        base = [sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                str(run), "--register"]
        dry = subprocess.run(base + ["--db-path", str(Path(tmp) / "dry.db"), "--dry-run", "--json"], cwd=tmp, env=env,
                             capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
        classes = sorted({f["class"] for f in json.loads(dry.stdout)["files"]})
        db = run / "materials.db"
        subprocess.run(base + ["--db-path", str(db)], cwd=tmp, env=env, capture_output=True, text=True, timeout=600,
                       stdin=subprocess.DEVNULL, check=True)
        with sqlite3.connect(db) as c:
            rows = sorted([list(r) for r in c.execute("SELECT status, error_type FROM calculations")])
            n = c.execute("SELECT COUNT(*) FROM properties").fetchone()[0]
    return [classes, rows, n]
