"""Run a workflow file as a user runs it and end its jobs as a job ends: the helper of the tests of several magnetic
orderings in one workflow (MAG-SPEC §12.5).

``Workflow`` writes a spec's plan and executes it with ``mace_cli`` (``workflow --spec ... --write-plan``, then
``workflow --execute``) with the logging fake SLURM (tests/fake_slurm.py) first on PATH. ``complete`` ends one row's
job: a real output (and any other file the run leaves, such as a stand-in wavefunction) is put where the job writes
it, the fake's queue forgets the job and its accounting says COMPLETED, and the job script's last line runs: the
queue manager's completion step (``mace/queue/manager.py --callback-mode completion``) in the job's folder, with the
variables the job script exports (``MACE_WORKFLOW_ID``, ``MACE_CONTEXT_DIR``) and on the workflow's own context
database. So the output scan, the lock, both calls of the step generator, the stamp and the post-completion action
all run. No row's status is ever set here.

The replayed outputs are the example suite's real NiO runs (``examples/suite``: Quantum ESPRESSO at PBE, CRYSTAL at
the suite's method), which classify as complete.
"""
import json
import lzma
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from helpers import MACE_CLI

SUITE = REPO_ROOT / "examples" / "suite"
QE_NIO = SUITE / "qe" / "2-dense-3d" / "NiO" / "MAGNETIC"
CRYSTAL_NIO = SUITE / "2-dense-3d" / "NiO" / "MAGNETIC"
#: the engine checks only that a wavefunction exists beside a CRYSTAL output
STANDIN_F9 = b"MACE test stand-in wavefunction\n"
EXPORT_RE = re.compile(r'^export (MACE_WORKFLOW_ID|MACE_CONTEXT_DIR|MACE_ISOLATION_MODE|MACE_DB_PATH)="([^"]*)"', re.M)
TIMEOUT = 1200


def _read(path: Path) -> bytes:
    """A suite file's bytes, the ``.xz`` copy when the plain one is not committed."""
    path = Path(path)
    if path.is_file():
        return path.read_bytes()
    return lzma.decompress(path.with_name(path.name + ".xz").read_bytes())


def qe_sp(ordering: str):
    """The suite's Quantum ESPRESSO NiO single point of one ordering at PBE: (input text, output bytes, XML bytes)."""
    stem = QE_NIO / "NiO" / ordering / f"NiO_dft_qe_sp_PBE_pdnc04_{ordering}"
    return (stem.with_suffix(".pwi").read_text(), _read(stem.with_suffix(".pwo")), _read(stem.with_suffix(".xml")))


def crystal_sp(ordering: str):
    """The suite's CRYSTAL NiO single point of one ordering at the suite's method: (deck text, output bytes)."""
    stem = CRYSTAL_NIO / "NiO" / ordering / "NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP"
    return stem.with_suffix(".d12").read_text(), _read(stem.with_suffix(".out"))


def env_for(tmp: Path, fake: FakeSlurm) -> dict:
    env = dict(fake.env, HOME=str(tmp / "home"), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none",
               USER="tester", XDG_CONFIG_HOME=str(tmp / "xdg"), XDG_CACHE_HOME=str(tmp / "cache"),
               XDG_DATA_HOME=str(tmp / "data"), MACE_NO_BANNER="1", PYTHONUNBUFFERED="1")
    for k in list(env):
        if k.startswith("MACE_SLURM_") or k in ("PYTHONPATH", "MACE_HOME", "MACE_DEV_FAKE_CODES", "MACE_WORKFLOW_ID",
                                                "MACE_CONTEXT_DIR", "MACE_DB_PATH", "MACE_ISOLATION_MODE",
                                                "COLORTERM", "TERM", "NO_COLOR"):
            env.pop(k)
    (tmp / "home").mkdir(parents=True, exist_ok=True)
    return env


class Workflow:
    """One temporary folder with its fake SLURM: write the plan of a spec, execute it, read its rows, end its jobs."""

    def __init__(self, tmp: Path):
        tmp = Path(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        self.tmp = tmp
        self.fake = FakeSlurm(tmp / "fs")
        self.env = env_for(tmp, self.fake)
        self.root = tmp / "wf"
        self.root.mkdir()
        self.texts = []

    def mace(self, *args, stdin=None, check=True):
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]],
                           cwd=str(self.root), env=self.env, capture_output=True, text=True, timeout=TIMEOUT,
                           **({"input": stdin} if stdin is not None else {"stdin": subprocess.DEVNULL}))
        self.texts.append(p.stdout + p.stderr)
        if check:
            assert p.returncode == 0, (p.stdout[-4000:] + p.stderr[-4000:])
        return p

    def file(self, rel, data):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            p.write_bytes(data)
        else:
            p.write_text(data, encoding="utf-8")
        return p

    def plan(self, spec):
        (self.root / "spec.json").write_text(json.dumps(spec))
        doc = json.loads(self.mace("workflow", "--spec", "spec.json", "--write-plan", "--json").stdout)
        self.wid, self.plan_file = doc["workflow_id"], doc["plan_file"]
        return doc

    def execute(self, *extra):
        return self.mace("workflow", "--execute", self.plan_file, *extra)

    @property
    def outputs(self) -> Path:
        return self.root / "workflow_outputs" / self.wid

    @property
    def db(self) -> Path:
        return self.root / f".mace_context_{self.wid}" / "materials.db"

    def sql(self, query, args=()):
        con = sqlite3.connect(str(self.db))
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(query, args)]
        finally:
            con.close()

    def rows(self):
        out = self.sql("SELECT * FROM calculations ORDER BY created_at, rowid")
        for r in out:
            r["settings"] = json.loads(r.get("settings_json") or "{}")
        return out

    def row(self, calc_id):
        return next(r for r in self.rows() if r["calc_id"] == calc_id)

    def materials(self):
        return sorted(r["material_id"] for r in self.sql("SELECT material_id FROM materials"))

    def sbatch(self):
        return len(self.fake.calls("sbatch"))

    def status(self, *extra):
        return self.mace("workflow", "--status", self.wid, *extra)


def output_path(row) -> Path:
    """Where the job of ``row`` writes its output: the row's ``output_file``, else the name the code's backend gives
    its input's output."""
    if row.get("output_file"):
        return Path(row["output_file"])
    from mace import codes
    from mace.core.run import DEFAULT_CODE
    return codes.get(row.get("code") or DEFAULT_CODE).output_for(Path(row["input_file"]))


def _fresh(path: Path, data: bytes):
    path.write_bytes(data)
    t = time.time() + 2                           # after the row's submission (the stale-end guard)
    os.utime(path, (t, t))


def _job_script(inp: Path) -> Path:
    own = inp.with_suffix(".sh")
    if own.is_file():
        return own
    scripts = sorted(inp.parent.glob("*.sh"))
    assert len(scripts) == 1, f"no job script for {inp}: {scripts}"
    return scripts[0]


#: run the completion step with every ``import`` statement of a ``mace.magnetic`` module recorded with the file that
#: executed it (cached imports included); at exit one line names those executed by the workflow engine
_TRACED = r'''
import atexit, builtins, runpy, sys
seen = []
_import = builtins.__import__
def _watch(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and (name == "mace.magnetic" or name.startswith("mace.magnetic.")):
        seen.append((name, sys._getframe(1).f_code.co_filename.replace("\\", "/")))
    return _import(name, globals, locals, fromlist, level)
builtins.__import__ = _watch
def _report():
    by_engine = sorted({n for n, f in seen if f.endswith("mace/workflow/engine.py")})
    print("MAGNETIC IMPORTED BY THE ENGINE: " + (",".join(by_engine) or "none"))
atexit.register(_report)
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
'''
ENGINE_IMPORTS = re.compile(r"^MAGNETIC IMPORTED BY THE ENGINE: (.*)$", re.M)


def engine_imports(text: str) -> str:
    """What a traced completion step (``complete(..., traced=True)``) says the engine imported of ``mace.magnetic``
    ("none", or the module names)."""
    found = ENGINE_IMPORTS.findall(text)
    assert found, text[-3000:]
    return found[-1]


def complete(workflow: Workflow, calc_id: str, output: bytes, *, files=(), traced=False):
    """The job of the row ``calc_id`` has ended: ``output`` is its output (at ``output_path``), each ``(suffix,
    bytes)`` of ``files`` is written beside its input (``(".f9", STANDIN_F9)``, ``(".xml", ...)``), the fake queue
    forgets the job and its accounting says COMPLETED, then the job script's completion step runs in the job's folder
    with the script's exports. ``traced``: the step's every ``import`` of a ``mace.magnetic`` module is recorded
    (``engine_imports``). Returns the step's text."""
    row = workflow.row(calc_id)
    inp = Path(row["input_file"])
    _fresh(output_path(row), output)
    for suffix, data in files:
        _fresh(inp.with_suffix(suffix), data)
    exports = dict(EXPORT_RE.findall(_job_script(inp).read_text(errors="replace")))
    job = str(row["slurm_job_id"])
    env = dict(workflow.env, **exports)
    env.update(SLURM_JOB_ID=job, MACE_HOME=str(REPO_ROOT), PYTHONPATH=str(REPO_ROOT))
    end = (datetime.now() - timedelta(minutes=5)).replace(microsecond=0).isoformat()
    workflow.fake.remove_record(job)
    sacct = dict(workflow.fake.load().get("sacct") or {})
    sacct[job] = [[job, "COMPLETED", end]]
    workflow.fake.update(sacct=sacct)
    ctx = exports.get("MACE_CONTEXT_DIR")
    db = Path(ctx) / "materials.db" if ctx else Path(exports.get("MACE_DB_PATH") or workflow.db)
    lead = [sys.executable, "-c", _TRACED] if traced else [sys.executable]
    p = subprocess.run([*lead, str(REPO_ROOT / "mace" / "queue" / "manager.py"), "--max-jobs", "950",
                        "--reserve", "50", "--max-submit", "10", "--callback-mode", "completion",
                        "--max-recovery-attempts", "3", "--db-path", str(db)],
                       env=env, cwd=str(inp.parent), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       timeout=TIMEOUT)
    text = p.stdout + p.stderr
    workflow.texts.append(text)
    assert p.returncode == 0, text[-6000:]
    return text
