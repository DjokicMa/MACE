"""`mace submit DIR` with a RELATIVE directory (or sub/deck.d12).

crystal.py changes into the deck's directory before generating the job script,
but then looked for the script at <relative dir>/<job>.sh from INSIDE that
directory - a path that does not exist - and reported "Failed to generate/find
script" for every deck, submitting nothing. Found on HPCC with
`mace submit phonopy_<stem>_222 --walltime 1:00:00`, the command the phonopy
set generator printed (now `mace opt2d12 --calc-type PHONOPY`). Absolute paths
and the current directory were unaffected.
"""
import os
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"

DECK = "t\nCRYSTAL\n0 0 0\n225\n4.2\n1\n12 0 0 0\nBASISSET\nPOB-TZVP-REV2\nEND\n"


@pytest.fixture
def env(tmp_path):
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    log = tmp_path / "sbatch.log"
    (bindir / "sbatch").write_text(
        f"#!/bin/bash\necho \"$PWD $*\" >> {log}\necho 'Submitted batch job 999002'\n")
    for name in ("squeue", "sacct", "scancel"):
        (bindir / name).write_text("#!/bin/bash\nexit 0\n")
    # SLURM's third tool, by which MACE knows SLURM is here (scheduler/slurm.py TOOLS): it answers as a controller
    # that cannot be reached (common §5.3 b: without it `auto` takes MACE's local queue)
    (bindir / "scontrol").write_text("#!/bin/bash\necho 'scontrol: error: Unable to contact slurm controller' >&2\n"
                                     "exit 1\n")
    for f in bindir.iterdir():
        f.chmod(0o755)
    e = dict(os.environ)
    e["PATH"] = f"{bindir}:{e['PATH']}"
    e["MACE_NO_BANNER"] = "1"
    return e


@pytest.mark.parametrize("target", ["sub", "sub/", "sub/mat.d12"])
def test_relative_target_is_submitted(tmp_path, env, target):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "mat.d12").write_text(DECK)
    proc = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "submit", target],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    out = proc.stdout + proc.stderr
    assert "Failed to generate/find script" not in out, out
    assert "999002" in out, out
    assert (sub / "mat.sh").is_file()
    assert (tmp_path / "sbatch.log").read_text().split() == [str(sub), "mat.sh"]


# The D3 path had the same bug (HPCC QA 2026-10-03: `mace submit BAND`,
# `mace submit B/x_band.d3`, with and without --walltime, all printed
# "Failed to generate/find script" and submitted nothing).
D3 = "BAND\nMgO\n1 20 3 1 8 1 0\n0 0 0 1 1 1\nEND\n"


@pytest.mark.parametrize("target", [["B"], ["B/"], ["B/x_band.d3"],
                                    ["--walltime", "0:30:00", "B"],
                                    ["--walltime", "0:30:00", "B/x_band.d3"]])
def test_relative_d3_target_is_submitted(tmp_path, env, target):
    sub = tmp_path / "B"
    sub.mkdir()
    (sub / "x_band.d3").write_text(D3)
    (sub / "x_band.f9").write_text("wavefunction")         # a properties job needs its .f9
    proc = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "submit", *target],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    out = proc.stdout + proc.stderr
    assert "Failed to generate/find script" not in out, out
    assert "999002" in out, out
    assert (sub / "x_band.sh").is_file()
    assert (tmp_path / "sbatch.log").read_text().split() == [str(sub), "x_band.sh"]
