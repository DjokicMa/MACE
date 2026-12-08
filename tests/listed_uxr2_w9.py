"""Adapter for the listed pins of UXR2 wave 9 (NAMES-c2a's build names, own job log and own row).

own_job_log(text): ``text`` is a comma-separated pair of example-suite outputs (paths under examples/suite without
``.out.xz``); the first is written as ``NiO.out`` and the second as ``NiO2.out``, with the job log ``NiO2-123.o``
beside them, and the folder goes through `mace analyze --extract-properties <folder> --register` (mace_cli, a
subprocess). Returns {"exit", "jobs": {output file name: its stored job id} for every stored calculation, "unique":
whether a UNIQUE constraint error was printed}.

build_names(text): ``text`` is a comma-separated triple of example-suite outputs; each is written as ``NiO_sp.out``
in its own folder ``A/``, ``B/``, ``C/`` of one tree, and the tree goes through `mace analyze --extract-properties
<tree> --register`. Returns {"exit", "ids": {folder: the material id of its calculation}}.

own_row(text): ``text`` is the order in which two SP decks of one material, ``NiO_sp_<x>.d12`` (the example suite's
diamond SP deck), are recorded as submitted in one folder, each row with the output it expects; only
``NiO_sp_PBE.out`` is written, and the folder goes through `mace analyze --extract-properties <tree> --register`.
Returns {"exit", "rows": {input deck: [its output file name, its status]}}.
"""
import lzma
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


def own_job_log(text):
    import pytest
    pytest.importorskip("ase", reason="the extraction reads the cell with ASE")
    first, second = text.split(",")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tree = tmp / "proj"
        tree.mkdir()
        (tree / "NiO.out").write_bytes(lzma.decompress((SUITE / f"{first}.out.xz").read_bytes()))
        (tree / "NiO2.out").write_bytes(lzma.decompress((SUITE / f"{second}.out.xz").read_bytes()))
        (tree / "NiO2-123.o").write_text("the job log of NiO2\n")
        db = tmp / "materials.db"
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "--extract-properties",
                            str(tree), "--register", "--db-path", str(db)],
                           cwd=str(tmp), env=_env(tmp), capture_output=True, text=True, timeout=900,
                           stdin=subprocess.DEVNULL)
        jobs = {}
        if db.exists():
            with sqlite3.connect(str(db)) as conn:
                for out, job in conn.execute("SELECT output_file, slurm_job_id FROM calculations"):
                    if out:
                        jobs[Path(out).name] = job
    return {"exit": p.returncode, "jobs": dict(sorted(jobs.items())),
            "unique": "UNIQUE constraint" in (p.stdout + p.stderr)}


def _register(tmp, tree, db):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "--extract-properties",
                           str(tree), "--register", "--db-path", str(db)],
                          cwd=str(tmp), env=_env(tmp), capture_output=True, text=True, timeout=900,
                          stdin=subprocess.DEVNULL)


def build_names(text):
    import pytest
    pytest.importorskip("ase", reason="the extraction reads the cell with ASE")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tree = tmp / "proj"
        for folder, src in zip("ABC", text.split(",")):
            (tree / folder).mkdir(parents=True)
            (tree / folder / "NiO_sp.out").write_bytes(lzma.decompress((SUITE / f"{src}.out.xz").read_bytes()))
        db = tmp / "materials.db"
        p = _register(tmp, tree, db)
        ids = {}
        if db.exists():
            with sqlite3.connect(str(db)) as conn:
                for out, mid in conn.execute("SELECT output_file, material_id FROM calculations"):
                    if out:
                        ids[Path(out).parent.name] = mid
    return {"exit": p.returncode, "ids": dict(sorted(ids.items()))}


def own_row(text):
    import pytest
    pytest.importorskip("ase", reason="the extraction reads the cell with ASE")
    from mace.database.materials import MaterialDatabase
    deck = SUITE / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.d12"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run = tmp / "proj" / "run"
        run.mkdir(parents=True)
        order = text.split(",")
        for x in order:
            (run / f"NiO_sp_{x}.d12").write_bytes(deck.read_bytes())
        db = tmp / "materials.db"
        m = MaterialDatabase(str(db))
        m.create_material(material_id="NiO", formula="C", source_file=str(run / f"NiO_sp_{order[0]}.d12"))
        for x in order:
            cid = m.create_calculation(material_id="NiO", calc_type="SP", input_file=str(run / f"NiO_sp_{x}.d12"),
                                       work_dir=str(run))
            m.update_calculation_status(cid, "submitted", output_file=str(run / f"NiO_sp_{x}.out"))
        (run / "NiO_sp_PBE.out").write_bytes(lzma.decompress((SUITE / "2-dense-3d/diamond/SP/diamond_sp.out.xz").read_bytes()))
        p = _register(tmp, tmp / "proj", db)
        rows = {}
        with sqlite3.connect(str(db)) as conn:
            for out, status, inp in conn.execute("SELECT output_file, status, input_file FROM calculations"):
                if inp:
                    rows[Path(inp).name] = [Path(out).name if out else None, status]
    return {"exit": p.returncode, "rows": dict(sorted(rows.items()))}
