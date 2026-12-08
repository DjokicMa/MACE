"""F456-67 (question 10; Marcus, round 207, verbatim: "Actually lets keep the default for crystal and QE to run in
scratch but give option to run it locally***"; round 206: "should warn running it all locally may quickly fill
their drive or something").

CRYSTAL decks (.d12, .d3) and QE inputs keep the scratch folder by default on every route; `--no-scratch` (the
flag and the GUI box LAMMPS has) runs them in the input's folder. Their generators are not changed: the flag
writes local_run.NO_SCRATCH_GUARD (two lines) after the scratch guard's $TMPDIR candidate of the written job
script, so the guard's one directory is <input folder>/<the code's scratch subfolder> and the run directory
<folder>/crys23/<job> (CRYSTAL's work files have fixed names), <folder>/crys23/prop/<job>, <folder>/qe/<job>/run-*.
A script written without the flag is byte for byte the one 1.1.6 wrote (the goldens and
tests/test_p5b_site_owners.py's TEMPLATE_SHA256 pin that; here: the default and in-place scripts of one folder
differ by exactly those two lines). A run in place prints one warning (mace run, mace submit), the GUI shows it
beside the ticked box, MCP's job_submit takes no_scratch.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_array_default_path_golden import MACE_CLI, SP_D12, _env
from test_local_run_qe import _exe, _module_in_login_shell, box  # noqa: F401  (box: the stub fixture)
from test_no_scratch import _inputs
from test_submitqe_template import FIXTURE_SITE

from mace.submission import job_script_age as age
from mace.submission import local_run

ANCHOR = local_run.SCRATCH_ANCHORS[0]
WARNING = "--no-scratch: the run's files go into the input's folder and can fill that drive quickly"
SCRIPT = {"d12": "x.sh", "d3": "x.sh", "pwi": "job.sh"}
SUFFIX = {"d12": "crys23", "d3": "crys23/prop", "pwi": "qe"}
no_module = pytest.mark.skipif(_module_in_login_shell(),
                               reason="a login shell here has `module`: the job script would load the real code")


def _submit_twice(root, kind):
    """`mace submit --nosubmit` of one input of ``kind`` in one folder, first without the flag, then with
    --no-scratch --overwrite-sh: (default script, in-place script, the second run)."""
    fake = FakeSlurm(root)
    env = _env(root, fake)
    env["MACE_SITE_CONFIG"] = str(root / "site.toml")
    (root / "site.toml").write_text(FIXTURE_SITE)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ.get("MACE_QE_PSEUDO_ROOT", "")
    work = root / "w"
    work.mkdir()
    target = _inputs(kind, work)

    def submit(*args):
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "submit", "--nosubmit", *args, target],
                           cwd=str(work), env=env, input="y\n", capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        return p

    first = submit()
    default = (work / SCRIPT[kind]).read_text()
    second = submit("--no-scratch", "--overwrite-sh")
    return work, default, (work / SCRIPT[kind]).read_text(), first, second, fake


@pytest.mark.parametrize("kind", ["d12", "d3", "pwi"])
def test_submit_no_scratch_adds_only_the_two_lines(tmp_path, kind):
    """The default script is unchanged by the option's existence; --no-scratch adds NO_SCRATCH_GUARD after the
    $TMPDIR candidate and nothing else (the marker line is written again, so the script still counts as one
    MACE wrote); one warning, only with the flag; nothing is submitted."""
    work, default, here, first, second, fake = _submit_twice(tmp_path, kind)
    d, h = default.split("\n"), here.split("\n")
    assert local_run.NO_SCRATCH_LINE not in d and d.count(ANCHOR) == 1
    i = d.index(ANCHOR)
    assert h[:i + 1] == d[:i + 1]
    assert h[i + 1:i + 3] == list(local_run.NO_SCRATCH_GUARD)
    # the last line is the cksum marker of the lines above it
    assert h[i + 3:-2] == d[i + 1:-2] and h[-2].startswith(age.MARKER_PREFIX) and h[-1] == d[-1] == ""
    assert age.generated_unmodified(work / SCRIPT[kind])
    assert local_run.carries_scratch(here, local_run.NO_SCRATCH)
    out1, out2 = first.stdout + first.stderr, second.stdout + second.stderr
    assert WARNING not in out1 and out2.count(WARNING) == 1, out2
    assert fake.calls("sbatch") == []


@pytest.mark.parametrize("kind", ["d12", "pwi"])
def test_no_scratch_with_scratch_dir_is_refused(tmp_path, kind):
    fake = FakeSlurm(tmp_path)
    env = _env(tmp_path, fake)
    env["MACE_SITE_CONFIG"] = "none"
    env["MACE_QE_PSEUDO_ROOT"] = os.environ.get("MACE_QE_PSEUDO_ROOT", "")
    work = tmp_path / "w"
    work.mkdir()
    target = _inputs(kind, work)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "submit", "--nosubmit", "--no-scratch",
                        "--scratch", ".mace_scratch", target], cwd=str(work), env=env, input="y\n",
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 2, p.stdout + p.stderr
    assert f"Error: {local_run.NO_SCRATCH_WITH_DIR}" in p.stdout + p.stderr
    assert sorted(work.glob("*.sh")) == [] and fake.calls("sbatch") == []


# -- the run itself: the job scripts under bash with stub executables --------------------------------------------

PCRYSTAL = """#!/bin/bash
echo "Pcrystal in $PWD" >> "$STUB_LOG"
[ -s INPUT ] || { echo "stub Pcrystal: no INPUT"; exit 1; }
echo "stub fort.9" > fort.9
echo " EEEEEEEEEE TERMINATION  DATE 20 11 2026"
"""


@no_module
def test_mace_run_crystal_in_place(box):  # noqa: F811
    """mace run --no-scratch of a .d12: CRYSTAL runs in <folder>/crys23/x (the run's files stay there), the
    output and x.f9 beside the deck as always, nothing under $SCRATCH; one warning."""
    ebroot = box.root / "cry"
    (ebroot / "bin").mkdir(parents=True)
    _exe(ebroot / "bin" / "Pcrystal", PCRYSTAL)
    _exe(ebroot / "bin" / "Pproperties", "#!/bin/bash\nexit 0\n")
    (box.work / "x.d12").write_text(SP_D12)
    r = box.run("x.d12", "--timeout", "10m", "-n", "1", "--no-scratch", EBROOTCRYSTAL=str(ebroot))
    assert r.returncode == 0, r.text
    run = box.work / "crys23" / "x"
    assert f"Pcrystal in {run}" in box.stub_log()
    assert (run / "INPUT").is_file() and (run / "fort.9").is_file()
    assert "EEEEEEEEEE TERMINATION" in (box.work / "x.out").read_text()
    assert (box.work / "x.f9").read_text() == "stub fort.9\n"
    assert (box.work / ".x.scratch").read_text().strip() == str(run)
    assert not (box.scratch / "crys23").exists()          # $SCRATCH holds only mace run's claim files
    assert r.text.count(WARNING) == 1, r.text


@no_module
def test_mace_run_qe_in_place(box):  # noqa: F811
    """mace run --no-scratch of a .pwi: pw.x runs in <folder>/qe/job/run-*, removed after the run as under
    scratch; the output and XML beside the input; nothing under $SCRATCH; one warning."""
    box.handwritten()
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2", "--no-scratch")
    assert r.returncode == 0, r.text
    assert f"in {box.work}/qe/job/run-local-" in box.stub_log()
    assert "JOB DONE." in (box.work / "job.pwo").read_text()
    assert (box.work / "job.xml").is_file()
    assert (box.work / ".job.scratch").read_text().strip().startswith(f"{box.work}/qe/job/run-local-")
    assert not (box.work / "qe" / "job").exists() and not (box.scratch / "qe").exists()
    assert r.text.count(WARNING) == 1, r.text


@no_module
@pytest.mark.parametrize("kind", ["d12", "pwi"])
def test_mace_run_dry_run_names_the_folder(box, kind):  # noqa: F811
    """The plan names where the run goes; the default plan is unchanged (no warning)."""
    ebroot = box.root / "cry"
    (ebroot / "bin").mkdir(parents=True)
    for name in ("Pcrystal", "Pproperties"):
        _exe(ebroot / "bin" / name, "#!/bin/bash\nexit 0\n")
    name = "x.d12" if kind == "d12" else box.handwritten().name
    if kind == "d12":
        (box.work / name).write_text(SP_D12)
    job = name.rsplit(".", 1)[0]
    r = box.run(name, "--dry-run", "--no-scratch", EBROOTCRYSTAL=str(ebroot))
    assert r.returncode == 0, r.text
    assert f"scratch {box.work}/{SUFFIX[kind]}/{job} (the input's folder: --no-scratch)" in r.text
    assert r.text.count(WARNING) == 1
    r = box.run(name, "--dry-run", EBROOTCRYSTAL=str(ebroot))
    assert r.returncode == 0 and WARNING not in r.text, r.text


# -- GUI and MCP parity -----------------------------------------------------------------------------------------

def _selections(root):
    from mace.gui import submit as sub
    d = root / "p" / "decks"
    d.mkdir(parents=True)
    (d / "a.d12").write_text(SP_D12)
    qe = root / "p" / "qe"
    qe.mkdir()
    _inputs("pwi", qe)
    return sub.selection(root, [d]), sub.Selection(qe, ["job.pwi"], [qe / "job.pwi"], False)


def test_the_gui_takes_the_box_for_crystal_and_qe(tmp_path):
    """The dialog's box is the CLI's --no-scratch for CRYSTAL decks and QE inputs on both routes (not grayed);
    with a Scratch directory or on a tracked route it is refused in the CLI's words; the warning is the CLI's."""
    from mace.gui import submit as sub
    crystal, qe = _selections(tmp_path)
    assert sub.no_scratch_why(crystal) == "" and sub.no_scratch_why(qe) == ""
    (c,) = sub.build_commands(tmp_path, "slurm", crystal, {"no_scratch": True})
    assert "--no-scratch" in c.argv and "--scratch" not in c.argv
    (c,) = sub.build_commands(tmp_path, "local", qe, {"cores": 2, "no_scratch": True}, dry_run=True)
    assert c.argv == ["run", "-n", "2", "--no-scratch", "--dry-run", "job.pwi"]
    (c,) = sub.build_commands(tmp_path, "slurm", crystal, {})
    assert "--no-scratch" not in c.argv
    with pytest.raises(sub.SubmitError) as e:
        sub.build_commands(tmp_path, "slurm", crystal, {"no_scratch": True, "scratch": ".mace_scratch"})
    assert str(e.value) == local_run.NO_SCRATCH_WITH_DIR
    with pytest.raises(sub.SubmitError) as e:
        sub.build_commands(tmp_path, "slurm", qe, {"no_scratch": True, "managed": True})
    assert str(e.value) == local_run.NO_SCRATCH_TRACKED_REFUSAL
    assert sub._no_scratch_warning() == "The run's files go into the input's folder and can fill that drive quickly."


def test_the_dialog_shows_the_warning_in_the_cli_s_words():
    from mace.gui import submit as sub
    js = (REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy" / "submit_dialog.js").read_text()
    assert 'data-part="no-scratch-warning"' in js and "no_scratch_warning" in js
    assert f'"{sub._no_scratch_warning()}"' in js
    assert "CRYSTAL always runs in a scratch folder" not in js and "LAMMPS inputs only" not in js


def test_mcp_job_submit_passes_no_scratch(tmp_path):
    """MCP job_submit's no_scratch is the dialog's box: --no-scratch in the commands, the warning in the
    preview, refused with scratch."""
    from mace.mcp_server.tools import jobs
    d = tmp_path / "decks"
    d.mkdir()
    (d / "a.d12").write_text(SP_D12)

    class Ctx:
        root = tmp_path
        confirmed = False
        preview = None

        def path(self, x):
            return Path(x)

        def inside(self, p):
            return True

        def show(self, p):
            return str(p)

        def require_confirm(self, action, preview):
            Ctx.preview = preview
            raise RuntimeError("confirm")

    with pytest.raises(RuntimeError, match="confirm"):
        jobs.job_submit(Ctx(), {"paths": [str(d / "a.d12")], "no_scratch": True})
    assert Ctx.preview["commands"] == ["mace submit a.d12 --no-scratch"]
    assert Ctx.preview["no_scratch_warning"] == local_run.NO_SCRATCH_WARNING == WARNING
    with pytest.raises(ValueError, match="not both"):
        jobs.job_submit(Ctx(), {"paths": [str(d / "a.d12")], "no_scratch": True, "scratch": ".mace_scratch"})
