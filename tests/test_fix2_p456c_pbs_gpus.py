"""FIX2-P456c row 11, N6: a LAMMPS GPU job on Torque with ``[lammps] gpu_type`` set.

Primary source, the Torque Resource Manager documentation, "Requesting Resources" (Adaptive Computing, Torque
5.0.1, docs.adaptivecomputing.com/torque/5-0-1/Content/topics/torque/2-jobs/requestingRes.htm): the nodes resource
is "{<node_count> | <hostname>} [:ppn=<ppn>][:gpus=<gpu>] [:<property>[:<property>]...] [+ ...]", where
"gpus=# - Specify the number of GPUs per node requested for this job" and a property is "A string assigned by the
system administrator specifying a node's features". So ``gpus=`` takes a count only. At the base the generator
reused SLURM's ``--gpus=[type:]number`` value (``submitlammps.sh``), so a set GPU type gave
``nodes=1:ppn=8:gpus=v100:2``, which is not Torque's grammar. Now the count goes in ``gpus=`` and the type is
asked as a node property after it (``nodes=1:ppn=8:gpus=2:v100``); without a type the line is as before.
The script is the generated header run by bash, as ``tests/test_scheduler_pbs.py`` runs it.
"""
import subprocess

from test_scheduler_pbs import _render


def _head(tmp_path, env):
    text, _, _ = _render("lammps", "torque", "")
    lines = text.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith("echo '#!/bin/bash --login' > $1.sh"))
    stop = next(i for i, l in enumerate(lines) if l.startswith("echo 'export JOB='$1"))
    head = tmp_path / "head.sh"
    head.write_text("\n".join(lines[start:stop]) + "\n")
    r = subprocess.run(["bash", str(head), "job"], cwd=tmp_path, env={"PATH": "/usr/bin:/bin", **env},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return [l for l in (tmp_path / "job.sh").read_text().splitlines() if l.startswith("#PBS -l nodes=")]


def test_a_gpu_type_is_a_node_property_after_the_count(tmp_path):
    assert _head(tmp_path, {"MACE_GPUS": "2", "MACE_LAMMPS_GPU_TYPE": "v100"}) == ["#PBS -l nodes=1:ppn=8:gpus=2:v100"]


def test_without_a_type_the_request_is_as_before(tmp_path):
    assert _head(tmp_path, {"MACE_GPUS": "2"}) == ["#PBS -l nodes=1:ppn=8:gpus=2"]
