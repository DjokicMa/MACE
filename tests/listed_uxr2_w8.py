"""Adapter for the listed pins of UXR2 wave 8 (TRK1's S-40b with S-40c; t2's S-37, t1's and t2's S-38; NAMES-b2's
S-55, S-70 and S-54's planner and quick start; Part 2: S-40b's lock folder and C2N-116's names record).

submit(text): ``mace submit`` of one SP deck (``dia.d12``) with the logging fake SLURM in an empty folder
(``text`` "plain" or "no-track"), or of a phonopy displacement set (``text`` "phonopy": two decks beside
``phonopy_disp.yaml``, ``mace_phonopy.json``). Returns {"exit", "jobs": the number of sbatch calls, "db": whether
./materials.db exists, "rows": [status, job id, run_mode] of each calculation row, "said": how often the phonopy
line was printed}.

export(text): ``mace database --action export --format <text>`` (csv or json) on the example suite's database built
through mace_cli as tests/test_bld_screen.py builds it (``examples copy suite``, ``analyze --extract-properties``).
Returns {"exit", "first": the first three columns (csv) or keys (json), "metadata": whether a ``metadata`` column or
key is there, "last": the last column or key}.

correlate(text): ``text`` "default": the ``min_samples`` default of ``calculate_property_correlations`` and of
``PropertyCorrelation.calculate_correlations``; ``text`` "explorer": the interactive explorer's ``correlate`` of a
key held by 3 or 4 materials beside ``total_energy_au`` on that database. Returns {"defaults"} or {"exit",
"needed": the number in "at least N needed", or None when the pair was computed}.

decks(text, kind): two CRYSTAL decks of one material name with the fake SLURM (tests/test_names_workflow_d12.py's
folder): ``kind`` "one-type" (NiO_PBE.d12 and NiO_HSE06.d12, both OPT) or "opt-sp" (NiO_opt.d12 and its SP
NiO_sp.d12); ``text`` "spec" (a workflow file: ``mace workflow --spec`` check, ``--write-plan --json``, the
launch) or "progress" (``mace submit --progress opt_sp .``). Returns {"exit": each status, "runs": the first step's
material folders, "jobs": the number of sbatch calls, "steps": whether "are two steps of the material" was said}.

structures(text): ``mace workflow --quick-start`` (``text`` "quick-start") or the piped ``--interactive`` planner
(``text`` "planner") over NiO_bulk.cif and NiO_slab.cif (tests/test_names_workflow_steps.py's folder). Returns
{"exit", "runs": the first step's material folders, "jobs"}.

locks(text): the ``.queue_locks/`` folder after a plain ``mace submit`` (``text`` "submit") or ``mace run`` (``text``
"run") of one SP deck. Returns {"exit", "locks", "db"}.

convert_record(text): ``mace convert --cif_dir in`` of hBN.cif with Enter to every question, into ``--output_dir out``
(``text`` "output-dir") or beside the CIF (``text`` "beside"). Returns {"exit", "decks", "record": the
.mace_names files there}.
"""
import atexit
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MACE_CLI = REPO_ROOT / "mace_cli"
_SUITE = {}


def _said(p):
    return " ".join((p.stdout + " " + p.stderr).split())


def submit(text):
    from fake_slurm import FakeSlurm
    from test_array_default_path_golden import SP_D12, _env, _mace
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "w"
        root.mkdir()
        fake = FakeSlurm(Path(tmp) / "fs")
        env = _env(root, fake)
        if text == "phonopy":
            s = root / "set"
            s.mkdir()
            for name in ("disp-001", "disp-002"):
                (s / f"{name}.d12").write_text(SP_D12)
            (s / "phonopy_disp.yaml").write_text("phonopy:\n")
            (s / "mace_phonopy.json").write_text("{}\n")
            p = _mace(root, env, "submit", "set")
        else:
            (root / "dia.d12").write_text(SP_D12)
            p = _mace(root, env, "submit", "dia.d12", *(["--no-track"] if text == "no-track" else []))
        db = root / "materials.db"
        rows = []
        if db.exists():
            with sqlite3.connect(db) as c:
                for st, job, settings in c.execute("SELECT status, slurm_job_id, settings_json FROM calculations "
                                                   "ORDER BY created_at"):
                    rows.append([st, job, json.loads(settings or "{}").get("run_mode")])
        said = (p.stdout + p.stderr).count("Not recorded: a phonopy displacement set")
        return {"exit": p.returncode, "jobs": len(fake.calls("sbatch")), "db": db.exists(), "rows": rows,
                "said": said}


def _cli(cwd, *args, stdin=None):
    from helpers import mace_env
    env = mace_env(Path(cwd) / ".env", MACE_FOLDER_SETTINGS="none")
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env,
                          input=stdin, capture_output=True, text=True, timeout=3600)


def _suite_db():
    """The example suite's materials.db, built once per process (removed at exit)."""
    if "db" not in _SUITE:
        import pytest
        pytest.importorskip("ase", reason="the suite's database is built from its CIF and output files with ASE")
        root = Path(tempfile.mkdtemp(prefix="listed-w8-suite-"))
        atexit.register(shutil.rmtree, root, True)
        for args in (("examples", "copy", "suite"),
                     ("analyze", "--extract-properties", "suite", "--db-path", "suite/materials.db", "--register",
                      "--skip-unchanged")):
            p = _cli(root, *args)
            if p.returncode != 0:
                raise RuntimeError(f"{args[0]}: exit {p.returncode}: {(p.stdout + p.stderr)[-600:]}")
        _SUITE["db"] = root / "suite" / "materials.db"
    return _SUITE["db"]


def _copy_db():
    d = Path(tempfile.mkdtemp(prefix="listed-w8-db-"))
    shutil.copyfile(_suite_db(), d / "materials.db")
    return d


def export(text):
    import csv
    d = _copy_db()
    try:
        out = "m." + text
        p = _cli(d, "database", "--action", "export", "--format", text, "--output", out)
        if p.returncode != 0:
            return {"exit": p.returncode, "first": [], "metadata": None, "last": None}
        if text == "csv":
            with open(d / out, newline="") as fh:
                cols = next(csv.reader(fh))
        else:
            cols = list(json.loads((d / out).read_text())["data"][0])
        return {"exit": 0, "first": cols[:3], "metadata": "metadata" in cols, "last": cols[-1]}
    finally:
        shutil.rmtree(d, True)


def correlate(text):
    if text == "default":
        import inspect
        from mace.database.analysis import correlation
        return {"defaults": [inspect.signature(f).parameters["min_samples"].default
                             for f in (correlation.calculate_property_correlations,
                                       correlation.PropertyCorrelation.calculate_correlations)]}
    import re
    d = _copy_db()
    try:
        with sqlite3.connect(d / "materials.db") as c:
            (key, _n), = c.execute(
                "SELECT property_name, COUNT(DISTINCT material_id) n FROM properties WHERE property_name IN "
                "(SELECT property_name FROM properties WHERE typeof(property_value) = 'real' GROUP BY 1 "
                "HAVING COUNT(DISTINCT property_value) > 1) GROUP BY 1 HAVING n BETWEEN 3 AND 4 "
                "ORDER BY 1 LIMIT 1").fetchall()
        p = _cli(d, "database", "--action", "interactive", stdin=f"correlate {key} total_energy_au\nexit\n")
        m = re.search(r"at least (\d+) needed", p.stdout)
        return {"exit": p.returncode, "needed": int(m.group(1)) if m else None}
    finally:
        shutil.rmtree(d, True)


def decks(text, kind):
    import test_names_workflow_d12 as D
    if kind == "opt-sp":
        import pytest
        pytest.importorskip("ase", reason="two decks are compared by the structures ASE reads")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        two = D.TWO if kind == "one-type" else {"NiO_opt.d12": D.OPT, "NiO_sp.d12": D._sp()}
        fake, env, root = D._folder(tmp, two)
        codes, runs, said = [], [], ""
        if text == "spec":
            D._spec(root, sorted(two))
            p = D._mace(root, env, "workflow", "--spec", "spec.json")
            codes.append(p.returncode)
            said += D._said(p)
            if p.returncode == 0:
                q = D._mace(root, env, "workflow", "--spec", "spec.json", "--write-plan", "--json")
                codes.append(q.returncode)
                if q.returncode == 0:
                    w = json.loads(q.stdout)
                    r = D._mace(root, env, *w["launch"][1:])
                    codes.append(r.returncode)
                    said += D._said(r)
                    out = root / "workflow_outputs" / w["workflow_id"] / "step_001_OPT"
                    runs = sorted(x.name for x in out.iterdir() if x.is_dir()) if out.is_dir() else []
        else:
            p = D._mace(root, env, "submit", "--progress", "opt_sp", ".")
            codes.append(p.returncode)
            said += D._said(p)
            wid = D._wid(p)
            out = root / "workflow_outputs" / str(wid) / "step_001_OPT"
            runs = sorted(x.name for x in out.iterdir() if x.is_dir()) if wid and out.is_dir() else []
        return {"exit": codes, "runs": runs, "jobs": len(fake.calls("sbatch")),
                "steps": "are two steps of the material" in said}


def structures(text):
    import pytest
    pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
    import test_names_workflow_steps as S
    from test_names_workflow_cif import _mace, _root
    with tempfile.TemporaryDirectory() as tmp:
        fake, env, root = _root(Path(tmp))
        if text == "planner":
            S._two(root)
            p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--interactive"],
                               cwd=str(root), env=env, input="\n".join(S.PLANNER) + "\n", capture_output=True,
                               text=True, timeout=900)
        else:
            S._two(root / "cifs")
            p = _mace(root, env, "workflow", "--quick-start", "--cif-dir", "./cifs", "--workflow", "basic_opt")
        out = root / "workflow_outputs"
        runs = []
        if out.is_dir():
            wids = [x for x in out.iterdir() if x.is_dir()]
            if len(wids) == 1 and (wids[0] / "step_001_OPT").is_dir():
                runs = sorted(x.name for x in (wids[0] / "step_001_OPT").iterdir() if x.is_dir())
        return {"exit": p.returncode, "runs": runs, "jobs": len(fake.calls("sbatch"))}


def locks(text):
    """``.queue_locks/`` after a plain ``mace submit dia.d12`` (``text`` "submit": the logging fake SLURM, as submit())
    or a plain ``mace run`` of it (``text`` "run": v's stub CRYSTAL, tests/test_uxr2_v_track_not_recorded.py). Returns
    {"exit", "locks": whether the deck's folder holds .queue_locks/, "db": whether ./materials.db exists}."""
    if text == "run":
        from test_uxr2_v_track_not_recorded import RunBox
        with tempfile.TemporaryDirectory() as tmp:
            box = RunBox(Path(tmp))
            box.deck()
            rc, _out, _err = box.run("-n", "1", "--timeout", "2m", "dia.d12")
            return {"exit": rc, "locks": (box.work / ".queue_locks").is_dir(),
                    "db": (box.work / "materials.db").exists()}
    from fake_slurm import FakeSlurm
    from test_array_default_path_golden import SP_D12, _env, _mace
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "w"
        root.mkdir()
        env = _env(root, FakeSlurm(Path(tmp) / "fs"))
        (root / "dia.d12").write_text(SP_D12)
        p = _mace(root, env, "submit", "dia.d12")
        return {"exit": p.returncode, "locks": (root / ".queue_locks").is_dir(),
                "db": (root / "materials.db").exists()}


def convert_record(text):
    """``mace convert --cif_dir in`` of the example suite's hBN.cif with Enter to every question, into ``--output_dir
    out`` (``text`` "output-dir") or beside the CIF (``text`` "beside"). Returns {"exit", "decks": the decks written
    there, "record": the names of the .mace_names files in that folder}."""
    import pytest
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "in").mkdir()
        shutil.copyfile(REPO_ROOT / "examples/suite/3-slab-2d/hBN/structure/hBN.cif", work / "in" / "hBN.cif")
        p = _cli(work, "convert", "--cif_dir", "in", *(["--output_dir", "out"] if text == "output-dir" else []),
                 stdin="\n" * 400)
        folder = work / ("out" if text == "output-dir" else "in")
        return {"exit": p.returncode, "decks": len(list(folder.glob("*.d12"))),
                "record": sorted(q.name for q in folder.iterdir() if q.name.startswith(".mace_names"))}
