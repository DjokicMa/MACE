"""Adapter for the listed pins of UXR2-v (the held S-30 commits), UXR2-u1, UXR2-u2, UXR2-aa and UXR2-DIM1.

The example-suite extraction and the converter runs are tests/listed_uxr2_w2.py's ``extract`` and ``run``; this file
adds what they do not reach.

stored_has(text, out, key, markers): the suite folders ``text`` (comma-separated) through
`mace analyze --extract-properties`, as ``extract`` does; whether each of ``markers`` is in the stored text of
``key`` (a property or a property blob) for the calculation whose output is ``out``.

track_failed(text): ``text`` is an example-suite stem (``1-porous/SOD/SP/SOD_sp``); its deck runs under
`mace run --track -n 1` with a stub CRYSTAL that prints the first SCF cycle of the stem's output and fails
(tests/test_uxr2_v_track_not_recorded.py's RunBox). Returns the material row [formula, dimensionality].

manager_status(text): `mace manager --status` against tests/fake_slurm.py holding 6 of the user's jobs a plain
`squeue -u` lists and 337 more only `squeue -a` lists (tests/test_uxr2_u1_count_all.py's fake), in a folder whose
materials.db is made first (S-21, UXR2-s: --status reads an existing database only). Returns [the "Running Jobs"
count, the "Pending Jobs" count] it prints.

engine_line(text, sequence, done): a materials.db with material ``text`` whose finished calculation types are
``done``, all under one workflow whose plan lists ``sequence``; returns the lines of `mace engine --action workflow`
that start with ``text + ":"``.

engine_unknown(text): `mace engine --action status --material-id <text>` in a folder whose materials.db holds one
other material; returns [exit status, whether a Python traceback was printed].

recover_unknown(text): `mace recover --calc-id <text> --dry-run` in a folder whose materials.db holds one finished
calculation; returns [exit status, whether "No failed calculations to recover." was printed].
"""
import json
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from listed_uxr2_w2 import MACE_CLI, SUITE, _env, _unpack


def stored_has(text, out, key, markers):
    import pytest
    pytest.importorskip("ase", reason="the extraction reads the cell with ASE")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for rel in text.split(","):
            _unpack(SUITE / rel, tmp / "s" / rel)
        db = tmp / "m.db"
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "--extract-properties",
                            str(tmp / "s"), "--db-path", str(db)], cwd=str(tmp), env=_env(tmp), capture_output=True,
                           text=True, timeout=900, stdin=subprocess.DEVNULL)
        if p.returncode != 0:
            raise ValueError(f"exit {p.returncode}: {(p.stdout + p.stderr)[-1500:]}")
        with sqlite3.connect(str(db)) as conn:
            cid = conn.execute("SELECT calc_id FROM calculations WHERE output_file LIKE ?", ("%/" + out,)).fetchone()
            if cid is None:
                raise LookupError(f"no calculation of {out}")
            got = [t for (t,) in conn.execute(
                "SELECT property_value_text FROM property_blobs WHERE calc_id = ? AND property_name = ? UNION ALL "
                "SELECT property_value_text FROM properties WHERE calc_id = ? AND property_name = ?",
                (cid[0], key, cid[0], key))]
    if not got:
        raise LookupError(f"{key} is not stored for {out}")
    return [m in got[0] for m in markers]


def track_failed(text):
    import pytest
    pytest.importorskip("ase", reason="the deck is expanded by its group with ASE")
    from test_uxr2_v_registration_crystal import _failed_output
    from test_uxr2_v_track_not_recorded import RunBox
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        box = RunBox(tmp)
        deck = SUITE / f"{text}.d12"
        failed = _failed_output(text, tmp / "failed.out")
        shutil.copyfile(deck, box.work / deck.name)
        box.run("--track", "-n", "1", "--timeout", "2m", deck.name, STUB_OUT=str(failed))
        with sqlite3.connect(f"file:{box.work / 'materials.db'}?mode=ro", uri=True) as conn:
            return list(conn.execute("SELECT formula, dimensionality FROM materials").fetchone())


def manager_status(text):
    import re
    from queue_budget_helpers import _mace
    from test_uxr2_u1_count_all import _fake
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fake, env = _fake(tmp)
        from mace.database.materials import MaterialDatabase
        MaterialDatabase(str(tmp / "materials.db"))
        p = _mace(tmp, env, *shlex.split(text))
        said = p.stdout + p.stderr
        return [int(m.group(1)) if m else None
                for m in (re.search(r"Running Jobs: (\d+)", said), re.search(r"Pending Jobs: (\d+)", said))]


def _material_db(folder, materials, wid=None):
    from mace.database.materials import MaterialDatabase
    folder.mkdir(parents=True, exist_ok=True)
    db = MaterialDatabase(str(folder / "materials.db"), str(folder / "structures.db"))
    for material, calcs in materials.items():
        db.create_material(material, "C")
        for calc_type, status in calcs:
            cid = db.create_calculation(material_id=material, calc_type=calc_type,
                                        input_file=str(folder / f"{material}_{calc_type}.d12"),
                                        work_dir=str(folder), settings={"workflow_id": wid} if wid else None)
            db.update_calculation_status(cid, status)


def _mace_in(tmp, cwd, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=_env(tmp),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


def engine_line(text, sequence, done):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        w = tmp / "w"
        wid = "workflow_20260101_000000_abcd"
        _material_db(w, {text: [(t, "completed") for t in done]}, wid)
        (w / "workflow_configs").mkdir()
        (w / "workflow_configs" / "workflow_plan_20260101_000000_abcd.json").write_text(
            json.dumps({"workflow_sequence": sequence}))
        p = _mace_in(tmp, w, "engine", "--action", "workflow")
        return [ln.strip() for ln in p.stdout.splitlines() if ln.strip().startswith(text + ":")]


def engine_unknown(text):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        w = tmp / "w"
        _material_db(w, {"dia": [("OPT", "completed")]})
        p = _mace_in(tmp, w, "engine", "--action", "status", "--material-id", text)
        return [p.returncode, "Traceback" in p.stderr]


def recover_unknown(text):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        w = tmp / "w"
        _material_db(w, {"dia": [("OPT", "completed")]})
        p = _mace_in(tmp, w, "recover", "--calc-id", text, "--dry-run")
        return [p.returncode, "No failed calculations to recover." in p.stdout + p.stderr]
