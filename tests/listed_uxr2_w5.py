"""Adapter for the listed pins of UXR2 wave 5 (UXR2-ad's S-51, UXR2-R267's untracked completion step).

slice_header(text, cube): text is a cube of the example suite (relative to examples/suite, ``.xz`` unpacked) copied
into an empty folder as ``cube``; ``mace slice <cube> --axis c -o m.csv`` runs through mace_cli (a subprocess).
Returns {"exit", "header": the CSV's second line}.

run(text, needs=(), **kw): listed_uxr2_w2.run after pytest.importorskip of each module of ``needs`` (a figure that
only plotly can draw is skipped where plotly is not installed).

untracked_step(text): ``mace submit <deck> --no-track`` on the fake SLURM of tests/queue_budget_helpers.py
(text is the deck's name; the deck is OPT_D12), then the job script's completion section run as the job runs it at
its end (the job's folder as DIR, its id as SLURM_JOB_ID, MACE_HOME this tree, the script's own exports). Returns
{"exit": the step's status, "materials_db": whether a materials.db is in the job's folder afterwards, "recorded":
whether the step printed "status recorded" or "Database Stats", "untracked": whether it printed the one line that
says the job was submitted without tracking}.
"""
import lzma
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
UNTRACKED = "This job was submitted without tracking: nothing was recorded and no follow-up jobs were submitted."
MARK = "# First check if MACE_HOME is set"


def slice_header(text, cube):
    from helpers import mace_env
    src = SUITE / text
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data = src.read_bytes()
        (tmp / cube).write_bytes(lzma.decompress(data) if src.name.endswith(".xz") else data)
        r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "slice", cube, "--axis", "c", "-o", "m.csv"],
                           cwd=str(tmp), env=mace_env(tmp / "env", MACE_SITE_CONFIG="none", USER="tester"),
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
        lines = (tmp / "m.csv").read_text().splitlines() if (tmp / "m.csv").is_file() else []
        return {"exit": r.returncode, "header": lines[1] if len(lines) > 1 else None}


def untracked_step(text):
    from queue_budget_helpers import OPT_D12, _mace, setup
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fake, env = setup(tmp)
        work = tmp / "work"
        work.mkdir()
        (work / text).write_text(OPT_D12)
        p = _mace(tmp, env, "submit", text, "--no-track", cwd=work)
        if p.returncode != 0 or len(fake.records()) != 1:
            return {"exit": None, "submit": p.returncode}
        job = fake.records()[0]["id"]
        (work / (Path(text).stem + ".out")).write_text("dummy\n")
        script = (work / (Path(text).stem + ".sh")).read_text()
        run_env = dict(env, MACE_HOME=str(REPO_ROOT), PYTHONPATH=str(REPO_ROOT), DIR=str(work), JOB=Path(text).stem,
                       SLURM_JOB_ID=job, SLURM_SUBMIT_DIR=str(work), MACE_LOCAL_QUEUE_OWN_COMPLETION=str(tmp / "own"))
        run_env.update(re.findall(r'^export (MACE_DB_PATH|MACE_WORKFLOW_ID|MACE_CONTEXT_DIR)="([^"]*)"', script, re.M))
        r = subprocess.run(["bash", "-c", script[script.index(MARK):]], cwd=str(work), env=run_env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
        out = r.stdout + r.stderr
        return {"exit": r.returncode, "materials_db": (work / "materials.db").exists(),
                "recorded": "status recorded" in out or "Database Stats" in out, "untracked": UNTRACKED in out}


def run(text, needs=(), **kw):
    import pytest
    for name in needs:
        pytest.importorskip(name)
    from listed_uxr2_w2 import run as run_w2
    return run_w2(text, **kw)
