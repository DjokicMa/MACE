"""`mace run` of a LAMMPS job with more than one GPU (REV-W18 finding 25): under `mace run` the job script exposes
the one device of ``[lammps] gpu_device`` (submitlammps.sh's GPU DEVICE block: ``CUDA_VISIBLE_DEVICES``), so a job
asking KOKKOS for N >= 2 GPUs (``-k on g N``) is refused by ``runtime.local_generation_env`` before anything
runs; ``mace submit`` (SLURM assigns the devices) keeps it. Through ``mace_cli`` with the stub box of
tests/test_local_run_lammps.py, and on the runtime function itself."""
import shutil

import pytest

from conftest import REPO_ROOT
from test_local_run_lammps import GOLDEN, lbox  # noqa: F401  (lbox is a fixture)
from test_local_run_qe import _module_in_login_shell, box  # noqa: F401  (box is a fixture)

from mace import codes
from mace.submission import site

REFUSAL = "mace run uses the one GPU of [lammps] gpu_device; set gpus = 1 or submit the job"


def _input(where):
    where.mkdir(parents=True, exist_ok=True)
    for name in ("job.lmp", "job.data", "job.mace.json"):
        shutil.copyfile(GOLDEN / name, where / name)
    return where / "job.lmp"


def _site(tmp_path, text):
    p = tmp_path / "site.toml"
    p.write_text(text)
    return site.load({"MACE_HOME": str(REPO_ROOT), "HOME": str(tmp_path), "PATH": "/usr/bin:/bin",
                      "MACE_SITE_CONFIG": str(p)})


@pytest.mark.parametrize("gpus", [2, 4])
def test_local_generation_env_refuses_more_than_one_gpu(tmp_path, gpus):
    from mace.codes.lammps import runtime
    inp = _input(tmp_path / "work")
    conf = _site(tmp_path, f"[resources.lammps.SP]\ngpus = {gpus}\n")
    with pytest.raises(ValueError) as exc:
        runtime.local_generation_env(inp, site=conf, ntasks=1, timeout_s=600)
    assert str(exc.value) == REFUSAL
    # mace submit: SLURM gives the job its GPUs, so the job size stands
    size = site.code_job_size(conf, codes.get("lammps"), "scf", "SP")
    env = runtime.submit_generation_env(inp, site=conf, resources=size)
    assert env["MACE_LAMMPS_GPUS"] == str(gpus)


@pytest.mark.parametrize("gpus", [0, 1])
def test_local_generation_env_keeps_zero_or_one_gpu(tmp_path, gpus):
    from mace.codes.lammps import runtime
    inp = _input(tmp_path / "work")
    conf = _site(tmp_path, f"[lammps]\ngpu_device = 1\n[resources.lammps.SP]\ngpus = {gpus}\n")
    env = runtime.local_generation_env(inp, site=conf, ntasks=1, timeout_s=600)
    assert (env["MACE_LAMMPS_GPUS"], env["MACE_LAMMPS_GPU_DEVICE"]) == (str(gpus), "1")


@pytest.mark.skipif(_module_in_login_shell(),
                    reason="a login shell here has `module`: the job script would load the real LAMMPS")
def test_mace_run_of_a_two_gpu_job_runs_nothing(lbox):  # noqa: F811
    lbox.mace_written()
    conf = lbox.root / "site.toml"
    conf.write_text("[resources.lammps.SP]\ngpus = 2\n")
    r = lbox.run("job.lmp", "--timeout", "10m", "-n", "2", MACE_SITE_CONFIG=str(conf))
    assert r.returncode == 2, r.text                       # FIX-W20: refused before the plan, nothing is written
    assert f"mace run: job.lmp: {REFUSAL}" in r.text and "FAILED" not in r.text
    assert "Traceback" not in r.text
    assert "lmp" not in lbox.stub_log() and "mpirun" not in lbox.stub_log()
