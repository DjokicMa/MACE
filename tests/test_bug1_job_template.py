"""The CRYSTAL job template: a FREQ run's restart files, the SciPy-bundle module and the completion step's
import pre-check.

CRYSTAL23 manual p. 214 (8.1.4, a frequency calculation's output files): "FREQINFO.DAT Formatted. Contains
information on the Hessian. Updated at each point, it is necessary to restart a frequency calculation.
HESSFREQ.DAT Formatted. Contains the Hessian in Cartesian coordinates to be read by HESSFREQ in geometry
optimization input block." p. 219 (8.2, restart a calculation): the same deck with RESTART in the FREQCALC
block, and "The following files, written by the previous job, must be present: FREQINFO.DAT ...".

The job scripts are generated the way MACE generates them (``bash <template> <job>``) and run with bash, with
``mpirun`` and ``python`` replaced by stubs (the harness of tests/test_scratch_guard.py), all under tmp_path.
The module names are the ones the MSU HPCC module session (dev-amd20, dev-amd24, dev-intel18, 2026-11-12)
loaded beside CRYSTAL/23-intel-2023a with Pcrystal's libraries unchanged and numpy and scipy importable
under PYTHONNOUSERSITE=1.
"""
import os
import re
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from mace.submission import site
from mace.workflow.common import constants

TEMPLATES = {"crystal": REPO_ROOT / "mace" / "submission" / "submitcrystal23.sh",
             "prop": REPO_ROOT / "mace" / "submission" / "submit_prop.sh"}
PRELUDE = REPO_ROOT / "mace" / "submission" / "prelude.sh"
PYTHON_MODULES = ["Python/3.11.3-GCCcore-12.3.0", "Python-bundle-PyPI/2023.06-GCCcore-12.3.0",
                  "SciPy-bundle/2023.07-gfbf-2023a"]

# test/FREQ/EMS_..._optimized_temp.d12 (the corpus's FREQCALC RESTART deck): RESTART on the line after FREQCALC
FREQ_RESTART_DECK = ("diamond\nCRYSTAL\n0 0 0\n227\n3.567\n1\n6 0.125 0.125 0.125\nFREQCALC\nRESTART\nINTENS\n"
                     "END\nEND\n6 0\nEND\nDFT\nPBE\nEND\nSHRINK\n4 4\nEND\n")
FREQ_DECK = FREQ_RESTART_DECK.replace("FREQCALC\nRESTART\n", "FREQCALC\n")

MPIRUN_STUB = """#!/bin/bash
# Stand-in for mpirun: record what CRYSTAL would read; STUB_FREQ writes a FREQ run's restart files.
{ echo "FREQINFO=$(cat FREQINFO.DAT 2>/dev/null || echo missing)"
  echo "HESSFREQ=$(cat HESSFREQ.DAT 2>/dev/null || echo missing)"; } > "$DIR/$JOB.stub"
echo "stub crystal run" > fort.9
if [ -n "$STUB_FREQ" ]; then echo "freqinfo of this run" > FREQINFO.DAT; echo "hessian of this run" > HESSFREQ.DAT; fi
"""

# `python -c "import numpy"` succeeds only with STUB_NUMPY=1; any other call is recorded
PYTHON_STUB = """#!/bin/bash
if [ "$1" = "-c" ]; then [ "$STUB_NUMPY" = "1" ]; exit $?; fi
echo "$*" >> "$STUB_CALLS"
exit 0
"""


def _exe(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def generate(folder, job, template=TEMPLATES["crystal"], env=None):
    subprocess.run(["bash", str(template), job], cwd=folder, check=True, capture_output=True, text=True,
                   env=env)
    return folder / f"{job}.sh"


def run_job(tmp_path, script, **extra):
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    _exe(stubs / "mpirun", MPIRUN_STUB)
    _exe(stubs / "python", PYTHON_STUB)
    env = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(tmp_path), "SLURM_SUBMIT_DIR": str(script.parent),
           "SLURM_NTASKS": "1", "EBROOTCRYSTAL": str(tmp_path), "SCRATCH": str(tmp_path / "scr"),
           "USER": "mace_no_such_user_zz", "STUB_CALLS": str(tmp_path / "python.calls"),
           "LOADEDMODULES": ":".join(["CRYSTAL/23-intel-2023a"] + PYTHON_MODULES)}
    (tmp_path / "scr").mkdir(exist_ok=True)
    env.update(extra)
    return subprocess.run(["bash", str(script)], cwd=script.parent, env=env, capture_output=True, text=True,
                          timeout=120)


def scratch_dir(tmp_path, job):
    return tmp_path / "scr" / "crys23" / job


@pytest.fixture
def submit(tmp_path):
    d = tmp_path / "submit"
    d.mkdir()
    return d


def _age(path, seconds):
    t = time.time() - seconds
    os.utime(path, (t, t))


# (5) a FREQ run's FREQINFO.DAT and HESSFREQ.DAT go beside the output; files older than the run do not
def test_a_freq_run_keeps_freqinfo_and_hessfreq(tmp_path, submit):
    (submit / "f.d12").write_text(FREQ_DECK)
    script = generate(submit, "f")
    r = run_job(tmp_path, script, STUB_FREQ="1", STUB_NUMPY="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (submit / "f.FREQINFO.DAT").read_text() == "freqinfo of this run\n"
    assert (submit / "f.HESSFREQ.DAT").read_text() == "hessian of this run\n"
    # a second run that writes neither: the scratch copies are older than its start, nothing is copied
    for name in ("f.FREQINFO.DAT", "f.HESSFREQ.DAT"):
        (submit / name).unlink()
    scr = scratch_dir(tmp_path, "f")
    for name in ("FREQINFO.DAT", "HESSFREQ.DAT"):
        _age(scr / name, 3600)
    r = run_job(tmp_path, script, STUB_NUMPY="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (submit / "f.FREQINFO.DAT").exists() and not (submit / "f.HESSFREQ.DAT").exists()


# (6) a FREQCALC RESTART deck gets FREQINFO.DAT staged; a newer scratch copy wins; HESSFREQ.DAT is not staged
def test_a_freqcalc_restart_deck_gets_freqinfo_staged(tmp_path, submit):
    (submit / "r.d12").write_text(FREQ_RESTART_DECK)
    (submit / "r.FREQINFO.DAT").write_text("freqinfo of the killed run\n")
    (submit / "r.HESSFREQ.DAT").write_text("hessian of the killed run\n")
    script = generate(submit, "r")
    r = run_job(tmp_path, script, STUB_NUMPY="1")
    assert r.returncode == 0, r.stdout + r.stderr
    stub = dict(l.split("=", 1) for l in (submit / "r.stub").read_text().splitlines())
    assert stub == {"FREQINFO": "freqinfo of the killed run", "HESSFREQ": "missing"}
    assert "RESTART: staged r.FREQINFO.DAT as FREQINFO.DAT" in r.stdout
    # scratch holds a newer FREQINFO.DAT (a killed run of this job that copied nothing back): it is kept
    scr = scratch_dir(tmp_path, "r")
    (scr / "FREQINFO.DAT").write_text("freqinfo in scratch\n")
    _age(submit / "r.FREQINFO.DAT", 3600)
    r = run_job(tmp_path, script, STUB_NUMPY="1")
    assert r.returncode == 0, r.stdout + r.stderr
    stub = dict(l.split("=", 1) for l in (submit / "r.stub").read_text().splitlines())
    assert stub["FREQINFO"] == "freqinfo in scratch"
    # a deck without RESTART stages nothing
    (submit / "n.d12").write_text(FREQ_DECK)
    (submit / "n.FREQINFO.DAT").write_text("old\n")
    r = run_job(tmp_path, generate(submit, "n"), STUB_NUMPY="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert dict(l.split("=", 1) for l in (submit / "n.stub").read_text().splitlines())["FREQINFO"] == "missing"


# (7) one module list everywhere
def test_the_python_modules_are_the_same_three_everywhere():
    want = [f"module load {m}" for m in PYTHON_MODULES]
    for name in ("crystal", "prop"):
        lines = TEMPLATES[name].read_text().split("\n")
        i = lines.index(want[0])
        assert lines[i:i + 3] == want, name
    assert site.prelude_blocks(PRELUDE.read_text())["CALLBACK_MODULES"][-3:] == want
    assert site.DEFAULTS["python"] == PYTHON_MODULES
    assert list(site.PYTHON_LINES) == want
    mods = constants.MODULE_DEFAULTS
    assert [mods["Python"], mods["Python_bundle"], mods["SciPy_bundle"]] == PYTHON_MODULES
    from fake_modules import BUILTIN_PYTHON
    assert list(BUILTIN_PYTHON) == PYTHON_MODULES


# (8) a user's own [modules] python list still replaces all of them
@pytest.mark.parametrize("kind", ["scf", "prop"])
def test_a_user_python_list_replaces_the_three_lines(tmp_path, kind):
    p = tmp_path / "site.toml"
    p.write_text('[modules]\npython = ["Python/3.11"]\n')
    conf = site.load({"MACE_SITE_CONFIG": str(p), "HOME": str(tmp_path), "PATH": "/usr/bin:/bin"})
    text = TEMPLATES["crystal" if kind == "scf" else "prop"].read_text()
    out, changes, notes = site.customize_generator_text(text, kind, conf, None)
    loads = [l for l in out.split("\n") if l.startswith("module load Python") or l.startswith("module load SciPy")]
    assert loads == ["module load Python/3.11"], loads
    assert notes == []


# (9) the completion step's pre-check
def _no_callback_status(tmp_path, job):
    """The exit status of the same job script when no queue manager is found (no install pin, no MACE_HOME)."""
    gen = tmp_path / "gen"
    gen.mkdir(exist_ok=True)
    shutil.copy(TEMPLATES["crystal"], gen / "submitcrystal23.sh")
    folder = tmp_path / "nocb"
    folder.mkdir(exist_ok=True)
    (folder / f"{job}.d12").write_text(FREQ_DECK)
    script = generate(folder, job, gen / "submitcrystal23.sh", env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert "MACE_SUBMIT_HOME=" not in script.read_text()
    r = run_job(tmp_path, script, STUB_NUMPY="1", STUB_CALLS=str(tmp_path / "nocb.calls"))
    assert "mace: this run is not recorded" in r.stdout, r.stdout
    return r.returncode


def test_the_pre_check_skips_the_completion_step_without_numpy(tmp_path, submit):
    (submit / "c.d12").write_text(FREQ_DECK)
    script = generate(submit, "c")
    assert "MACE_SUBMIT_HOME=" in script.read_text()                # the queue manager of this checkout
    calls = tmp_path / "python.calls"
    r = run_job(tmp_path, script, STUB_NUMPY="0")
    out = r.stdout
    assert ("mace: the completion step cannot import numpy with the Python modules this job loaded (site key "
            "[modules] python; loaded: CRYSTAL/23-intel-2023a:" + ":".join(PYTHON_MODULES) + "), so it is skipped. "
            "The files of the run are in place: the next completion step in this database records the run, or "
            f"run mace manager --callback-mode completion in {submit}") in out, out
    assert not calls.exists(), calls.read_text()                     # the queue manager never ran
    assert "Found queue manager" not in out and "this run is not recorded" not in out
    assert r.returncode == _no_callback_status(tmp_path, "c")
    # numpy imports: the queue manager runs as before
    r = run_job(tmp_path, script, STUB_NUMPY="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Found queue manager at:" in r.stdout and "cannot import numpy" not in r.stdout
    assert re.search(r"queue/manager\.py --max-jobs 950 --reserve 50 --max-submit 10 --callback-mode completion",
                     calls.read_text())


def test_the_templates_stay_valid_bash(tmp_path, submit):
    for t in (TEMPLATES["crystal"], TEMPLATES["prop"], PRELUDE):
        r = subprocess.run(["bash", "-n", str(t)], capture_output=True, text=True)
        assert r.returncode == 0, (t, r.stderr)
    (submit / "v.d12").write_text(FREQ_DECK)
    for name in ("crystal", "prop"):
        script = generate(submit, f"v{name}", TEMPLATES[name])
        r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert r.returncode == 0, (name, r.stderr)


# ------------------------------------------------------------------ listed-change pin adapters
def listed_template_lines(text, prefix):
    """The lines of the template ``text`` (a file under mace/submission/) that start with ``prefix``."""
    return [l for l in (REPO_ROOT / "mace" / "submission" / text).read_text().split("\n") if l.startswith(prefix)]


def listed_freq_run(text):
    """BUG-1-freq-restart-files: a rendered submitcrystal23.sh job (stubs) of the deck ``text`` with
    <job>.FREQINFO.DAT and <job>.HESSFREQ.DAT next to it, whose run writes both: what the run read and what
    went back beside the output."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        submit = d / "submit"
        submit.mkdir()
        (submit / "j.d12").write_text(text)
        (submit / "j.FREQINFO.DAT").write_text("parent freqinfo\n")
        (submit / "j.HESSFREQ.DAT").write_text("parent hessian\n")
        script = generate(submit, "j")
        for name in ("j.FREQINFO.DAT", "j.HESSFREQ.DAT"):
            _age(submit / name, 3600)
        run_job(d, script, STUB_FREQ="1", STUB_NUMPY="1")
        stub = dict(l.split("=", 1) for l in (submit / "j.stub").read_text().splitlines())
        return {"read": stub, "beside_output": {n: (submit / n).read_text().strip()
                                                 for n in ("j.FREQINFO.DAT", "j.HESSFREQ.DAT")}}


def listed_precheck(text):
    """BUG-1-scipy-bundle: a rendered submitcrystal23.sh job whose Python imports numpy (``text`` "numpy")
    or not ("no numpy"): whether the completion step ran and whether the pre-check message was printed."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        submit = d / "submit"
        submit.mkdir()
        (submit / "j.d12").write_text(FREQ_DECK)
        r = run_job(d, generate(submit, "j"), STUB_NUMPY="1" if text == "numpy" else "0")
        return {"completion_step_ran": (d / "python.calls").is_file(),
                "message": "mace: the completion step cannot import numpy" in r.stdout, "rc": r.returncode}
