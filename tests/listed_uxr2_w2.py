"""Adapter for the listed pins of UXR2-w1, UXR2-v, UXR2-ab, UXR2-y and UXR2-j.

extract(text, out, keys=(), digits=None, fits=False, material=False, register=False): text is a comma-separated
list of example-suite folders (relative to examples/suite); each is unpacked with its relative path kept and the
whole tree goes through `mace analyze --extract-properties` (mace_cli, a subprocess). Returns {"props": the stored
value of each of ``keys`` for the calculation whose output is ``out`` (rounded to ``digits``), "fits": the key names
of its stored Birch-Murnaghan fit (``fits``), "material": [dimensionality, space_group] of its material
(``material``)}.

run(text, copy=(), write=None, stdin=None, enters=0, look=(), order=None, glob=None): text is a `mace` command line
(split as a shell would), run through mace_cli in an empty folder; ``copy`` lists [repo file, name in the folder]
pairs (an ``.xz`` source is unpacked) with an optional third item, the number of lines kept; ``write`` maps names to
texts; stdin is ``stdin`` plus ``enters`` empty lines (None and no enters: no input at all). Returns {"exit", "seen":
whether each of ``look`` is in stdout or stderr, "first": which of the two texts of ``order`` comes first (None when
neither is printed), "files": the sorted names matching ``glob`` under the folder}.

track_db_closed(text): `mace run --track -n 1 --timeout 2m dia.d12` with a stub CRYSTAL that fails and a materials.db
that is not a database (tests/test_uxr2_v_track_not_recorded.py's RunBox); returns {"exit", "ran" (stub runs),
"refused" (the 1.1.6 refusal printed)}.

source(text, markers): text is a repo-relative file; returns whether each marker is in it.

open_existing(text): MaterialDatabase.open_existing on ``text`` in an empty folder; returns {"refused": whether it
raised FileNotFoundError, "created": whether a file of that name exists afterwards}.
"""
import json
import lzma
import shlex
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"


def _env(tmp):
    from helpers import mace_env
    return mace_env(Path(tmp) / "env", MACE_FOLDER_SETTINGS="none", MACE_SITE_CONFIG=str(Path(tmp) / "site.toml"))


def _unpack(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            (dst / p.name).write_bytes(p.read_bytes())


def _round(value, digits):
    if digits is not None and isinstance(value, float):
        return round(value, digits)
    return value


def extract(text, out, keys=(), digits=None, fits=False, material=False, register=False):
    import pytest
    pytest.importorskip("ase", reason="the extraction reads the cell with ASE")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for rel in text.split(","):
            _unpack(SUITE / rel, tmp / "s" / rel)
        db = tmp / "m.db"
        args = ["analyze", "--extract-properties", str(tmp / "s"), "--db-path", str(db)]
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args, *(["--register"] if register else [])],
                           cwd=str(tmp), env=_env(tmp), capture_output=True, text=True, timeout=900,
                           stdin=subprocess.DEVNULL)
        if p.returncode != 0:
            raise ValueError(f"exit {p.returncode}: {(p.stdout + p.stderr)[-1500:]}")
        with sqlite3.connect(str(db)) as conn:
            row = conn.execute("SELECT calc_id, material_id FROM calculations WHERE output_file LIKE ?",
                               ("%/" + out,)).fetchone()
            if row is None:
                raise LookupError(f"no calculation of {out}")
            cid, mid = row
            stored = {n: (v if v is not None else t) for n, v, t in conn.execute(
                "SELECT property_name, property_value, property_value_text FROM properties WHERE calc_id = ?",
                (cid,))}
            result = {"props": {k: _round(stored.get(k), digits) for k in keys}}
            if fits:
                bm = json.loads(stored["eos_fits"])["birch_murnaghan"]
                result["fits"] = sorted(bm)
            if material:
                result["material"] = list(conn.execute(
                    "SELECT dimensionality, space_group FROM materials WHERE material_id = ?", (mid,)).fetchone())
    return result


def run(text, copy=(), write=None, stdin=None, enters=0, look=(), order=None, glob=None):
    import pytest
    pytest.importorskip("ase", reason="the CRYSTAL converters read structures with ASE")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        for item in copy:
            src, dst = REPO_ROOT / item[0], work / item[1]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.name.endswith(".xz") and not dst.name.endswith(".xz"):
                data = lzma.decompress(src.read_bytes())
            else:
                data = src.read_bytes()
            if len(item) > 2:
                data = b"".join(data.splitlines(keepends=True)[:item[2]])
            dst.write_bytes(data)
        for name, body in (write or {}).items():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            (work / name).write_text(body, encoding="utf-8")
        given = None if stdin is None and not enters else (stdin or "") + "\n" * enters
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *shlex.split(text)], cwd=str(work),
                           env=_env(tmp), capture_output=True, text=True, timeout=900,
                           stdin=subprocess.DEVNULL if given is None else None, input=given)
        said = p.stdout + p.stderr
        result = {"exit": p.returncode, "seen": [s in said for s in look]}
        if order:
            at = [said.find(s) for s in order]
            seen = [(i, s) for i, s in zip(at, order) if i >= 0]
            result["first"] = min(seen)[1] if seen else None
        if glob:
            result["files"] = sorted(q.name for q in work.glob(glob))
    return result


def track_db_closed(text):
    from test_uxr2_v_track_not_recorded import RunBox
    with tempfile.TemporaryDirectory() as tmp:
        box = RunBox(Path(tmp))
        (box.work / "materials.db").write_text("not a database\n")
        box.deck()
        rc, out, err = box.run(*shlex.split(text))
        return {"exit": rc, "ran": len(box.binary_runs()), "refused": "--track: cannot open materials.db" in err}


def source(text, markers):
    body = (REPO_ROOT / text).read_text(encoding="utf-8")
    return [m in body for m in markers]


def open_existing(text):
    from mace.database.materials import MaterialDatabase
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / text
        refused = False
        try:
            MaterialDatabase.open_existing(path)
        except FileNotFoundError:
            refused = True
        return {"refused": refused, "created": path.exists()}
