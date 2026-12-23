"""The end of a job script runs a MACE install's completion step, never a file of the job's folder: a whole job of
`mace submit --track` run under a login bash, with a stand-in for the CRYSTAL program (fake SLURM)."""
import lzma
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from queue_budget_helpers import _mace, rows, setup

DIA = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT"
FOREIGN = ("numpy.py", "mace/queue/manager.py", "enhanced_queue_manager.py", "crystal_queue_manager.py")


def job(tmp_path, change=lambda text: text):
    """Submit a tracked diamond optimization, put files of MACE's names in its folder, run its job script as the
    node would, and return (env, the job's folder, the finished process, which of those files ran)."""
    fake, env = setup(tmp_path)
    folder = tmp_path / "proj"
    folder.mkdir()
    shutil.copy(DIA / "diamond_opt.d12", folder / "dia.d12")
    p = _mace(folder, env, "submit", "--track", "dia.d12")
    assert p.returncode == 0, p.stdout + p.stderr
    row, = rows(folder / "materials.db").values()
    fake.remove_record(row["slurm_job_id"])
    ran = tmp_path / "ran"
    for name in FOREIGN:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(f"open({str(ran)!r}, 'a').write({name!r} + ' ')\n")
    (tmp_path / "out").write_bytes(lzma.decompress((DIA / "diamond_opt.out.xz").read_bytes()))
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name, body in (("mpirun", f"cat '{tmp_path / 'out'}'; echo wavefunction > fort.9"),
                       ("python", f'exec \'{sys.executable}\' "$@"')):
        (stubs / name).write_text(f"#!/bin/bash\n{body}\n")
        (stubs / name).chmod(0o755)
    script = folder / "dia.sh"
    script.write_text(change(script.read_text()))
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    # (a MACE on this machine's own PATH is not the test's)
    path = ":".join([str(stubs)] + [d for d in env["PATH"].split(":") if not (Path(d) / "mace_cli").exists()])
    (home / ".bash_profile").write_text(f"module() {{ :; }}\nexport PATH='{path}'\nexport PYTHONPATH=:/no/such//dir::\n")
    (tmp_path / "scr").mkdir()
    r = subprocess.run(["bash", "--login", str(script)], cwd=str(folder), capture_output=True, text=True, timeout=300,
                       env=dict({k: v for k, v in env.items() if k not in ("MACE_HOME", "PYTHONPATH")}, HOME=str(home),
                                SLURM_SUBMIT_DIR=str(folder), SLURM_NTASKS="1", EBROOTCRYSTAL=str(tmp_path),
                                SLURM_JOB_ID=str(row["slurm_job_id"]), SCRATCH=str(tmp_path / "scr"),
                                USER="mace_no_such_user_zz"))
    return env, folder, r, ran.read_text() if ran.exists() else ""


def test_a_whole_job_records_its_run_and_runs_no_file_of_its_folder(tmp_path):
    env, folder, r, ran = job(tmp_path)
    row, = rows(folder / "materials.db").values()
    assert row["status"] == "completed", r.stdout + r.stderr
    assert not ran and r.returncode == 0
    assert f"Found queue manager at: {REPO_ROOT.resolve()}/mace/queue/manager.py" in r.stdout


def test_without_an_install_the_log_names_the_command_that_records_the_run(tmp_path):
    env, folder, r, ran = job(tmp_path, lambda text: text.replace(f"MACE_SUBMIT_HOME='{REPO_ROOT.resolve()}'",
                                                                 f"MACE_SUBMIT_HOME='{tmp_path / 'gone'}'"))
    assert not ran, "a file of the job's folder ran"
    said = [ln for ln in r.stdout.splitlines() if ln.startswith("mace: this run is not recorded")]
    assert len(said) == 1 and f"run mace manager --callback-mode completion in {folder}" in said[0], r.stdout + r.stderr
    row, = rows(folder / "materials.db").values()
    assert row["status"] != "completed"
    for name in FOREIGN:
        (folder / name).unlink()
    shutil.rmtree(folder / "mace")
    p = _mace(folder, env, "manager", "--callback-mode", "completion")
    row, = rows(folder / "materials.db").values()
    assert row["status"] == "completed", p.stdout + p.stderr


@pytest.mark.parametrize("name", ["prelude.sh", "submitcrystal23.sh", "submit_prop.sh"])
def test_the_templates_look_for_no_program_in_the_jobs_folder(name):
    text = (REPO_ROOT / "mace" / "submission" / name).read_text()
    assert "$DIR/mace" not in text and "$DIR/.." not in text and "$DIR/enhanced" not in text
    check = 'python -c "import numpy"'
    assert text.count(check) == text.count(f"(cd / && {check})") == 1


@pytest.mark.parametrize("given, kept", [("", ""), (":", ""), (":/a", ":/a"), ("/a:", ":/a"), (":::/a:::/b/c::", ":/a:/b/c"),
                                         ("/a:/b", ":/a:/b")])
def test_empty_pythonpath_entries_are_dropped(tmp_path, monkeypatch, given, kept):
    """By the pin of every job script and by the job that starts held work later."""
    from mace.queue import budget
    monkeypatch.setenv("MACE_QUEUE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    gen = REPO_ROOT / "mace" / "submission" / "submitcrystal23.sh"
    subprocess.run(["bash", str(gen), "dia"], cwd=str(tmp_path), check=True, capture_output=True)
    text = (tmp_path / "dia.sh").read_text()
    pin = text[text.index("MACE_SUBMIT_HOME="):text.index("# SCRATCH GUARD")]
    later = "".join(ln for ln in budget.sentinel_script(budget._resolve(dict(os.environ))).read_text().splitlines(True) if not ln.startswith("exec "))
    for part in (pin, later):
        p = subprocess.run(["bash", "-c", part + '\necho "PP=$PYTHONPATH"'], env={"PATH": "/usr/bin:/bin", "PYTHONPATH": given},
                           capture_output=True, text=True)
        assert p.stdout.splitlines()[-1] == f"PP={REPO_ROOT.resolve()}{kept}", (p.stdout, p.stderr)


@pytest.mark.parametrize("name", ["prelude.sh", "submitcrystal23.sh", "submit_prop.sh"])
def test_an_unset_pythonpath_does_not_stop_a_template_with_set_u(tmp_path, name):
    lines = (REPO_ROOT / "mace" / "submission" / name).read_text().splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith("# An empty entry of PYTHONPATH"))
    p = subprocess.run(["bash", "-c", "\n".join(["set -eu", *lines[i:i + 3], 'echo "PP=$PYTHONPATH"'])],
                       env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert (p.returncode, p.stdout, p.stderr) == (0, "PP=\n", "")
