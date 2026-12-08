"""The lines `mace engine`, `mace recover` and `mace workflow --cancel` list are wrapped for a terminal (ui.wrap);
a pipe gets them whole. Real `mace_cli` subprocesses under script(1)."""
import re
import shlex
import shutil
import subprocess
import sys

import pytest

from fake_slurm import FakeSlurm
from test_recover_resubmits import MACE_CLI, _env, _seed
from test_uxr2_u2_engine import _db, _engine


def _pty(env, cwd, cols, *args, answer=""):
    if shutil.which("script") is None:
        pytest.skip("no script(1) for a terminal")
    cmd = "stty cols %d rows 40; %s %s --no-banner %s" % (
        cols, shlex.quote(sys.executable), shlex.quote(str(MACE_CLI)), " ".join(map(shlex.quote, args)))
    r = subprocess.run(["script", "-q", "-e", "-c", cmd, "/dev/null"], cwd=str(cwd), env=dict(env, TERM="dumb"),
                       input=answer, capture_output=True, text=True, timeout=600)
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", r.stdout.replace("\r\n", "\n"))
    # the terminal merges both streams: an interpreter without ASE says so first (not this test's line)
    return r.returncode, "".join(x for x in text.splitlines(True) if not x.startswith("Warning: ASE not available"))


def test_the_engine_summary_is_wrapped_for_the_terminal(tmp_path):
    w = tmp_path / "w"
    _db(w, {"polyacetylene_chain": [("OPT", "completed", None), ("SP", "completed", None),
                                    ("BAND", "failed", None)]})
    line = "polyacetylene_chain: 2 calculation types finished (no workflow plan)"
    piped = _engine(tmp_path, w, "--action", "workflow")
    assert line in piped.stdout.splitlines(), piped.stdout        # a pipe: whole
    env = _env(tmp_path, FakeSlurm(tmp_path / "fs"))
    rc, text = _pty(env, w, 40, "engine", "--action", "workflow")
    assert rc == 0 and "polyacetylene_chain:" in text, text
    assert all(len(x) <= 40 for x in text.splitlines()), [x for x in text.splitlines() if len(x) > 40]


def test_recovers_lines_per_run_are_wrapped_for_the_terminal(tmp_path):
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, fake)
    w = tmp_path / "w"
    cid = _seed(w, "oom_opt")
    rc, text = _pty(env, w, 60, "recover", "--yes")
    assert rc == 0 and "Resubmitted 1 of 1 calculation(s)." in text, text
    start = text.index(f"[1/1] {cid}")
    mine = text[start:].splitlines()
    head = [x for x in mine if not x.startswith("    ")]            # recover's own lines, not the run's log
    assert all(len(x) <= 60 for x in head), [x for x in head if len(x) > 60]
    assert mine[1].startswith("  ") and "(at most 200GB)" in text[start:], mine[:3]
