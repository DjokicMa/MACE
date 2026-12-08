"""Optional container test clusters (SLURM and OpenPBS) with a stub CRYSTAL (tests/docker/).

What runs everywhere, with no container and no scheduler:
* the stub CRYSTAL (``tests/docker/stub_crystal.py``): for the deck a job script stages as ``INPUT`` it replays a
  CRYSTAL23 output of the repository's example suite on stdout (which the job script sends to ``<deck>.out``),
  writes ``fort.9``/``fort.34`` only where that run wrote them, logs the SLURM variables it sees, and refuses a deck
  it has no output for (exit 2);
* the live cases' skip logic (``tests/docker/clusters.py``: CI, the opt-in, the tool and its probes);
* the container files' structure: the compose files parse, every file the images copy exists in the build context
  (the repository root), the entrypoints pass ``bash -n``, the SLURM configuration renders with no field left.

The live cases (marker ``docker``) each start a cluster, work on its head node as the job user and remove it:
* a job: ``mace submit`` of a diamond SP deck, followed through MACE's own scheduler reads to COMPLETED; the
  output must classify as a finished SP and the completion callback must have run;
* a tracked SP and a tracked OPT job: ``mace submit --track`` -> the job -> its completion callback -> the
  ``materials.db`` row (completed, of its type, under the job id the scheduler knows);
* a two-step workflow: a spec (OPT, SP) -> ``mace workflow --spec ... --write-plan`` -> the launch command the
  plan names; the OPT job's callback writes and submits the SP from the OPT's output; both rows end completed;
* the account line (OpenPBS only): one submit per [scheduler] pbs_account_directive and one with nothing set, each
  job's attributes read back from the server (``qstat -f -F json -x``).
Where they run:
* Docker: SLURM and OpenPBS (``tests/docker/<cluster>/docker-compose.yml``); opt-in ``MACE_DOCKER_TESTS=1``;
* Singularity: SLURM in user space (``tests/docker/slurm/slurm.def``); opt-in ``MACE_SINGULARITY_TESTS=1`` with
  ``MACE_SLURM_SIF`` naming the built image.
Both skip when ``CI`` is set. No live case can reach another scheduler: the harness's guard requires the test
cluster's own scheduler commands on the head node before the first submit, and stand-ins for every scheduler
command are first on this machine's ``PATH`` during a case (a call of one fails the case); both are tested here
without a runtime.

V2 sources: the replayed outputs are CRYSTAL23 runs kept in the repository (examples/suite/2-dense-3d/diamond/SP
and OPT); the sha256 of each decompressed output below was taken with ``xz -dc <file> | sha256sum`` on HPCC
(2026-11-14), not by this code; the classification oracle is mace.codes.crystal.classify; the job states come from
the real schedulers (live cases only); the seven SLURM names are the scheduler compatibility block's (the CODES
contract, K3), checked against ``mace.submission.scheduler.compat.MAPPED``.
"""
import contextlib
import importlib.util
import json
import lzma
import os
import pwd
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

import pytest

from conftest import REPO_ROOT

DOCKER = REPO_ROOT / "tests" / "docker"
STUB = DOCKER / "stub_crystal.py"
CLUSTERS_PY = DOCKER / "clusters.py"
DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
SP_DECK, SP_OUT = DIAMOND / "SP" / "diamond_sp.d12", DIAMOND / "SP" / "diamond_sp.out.xz"
OPT_DECK, OPT_OUT = DIAMOND / "OPT" / "diamond_opt.d12", DIAMOND / "OPT" / "diamond_opt.out.xz"
# xz -dc <file> | sha256sum (HPCC, 2026-11-14)
SP_SHA256 = "21b971dd1dc1aa27781b89ac7f6d65c03ea8b5b02355f8bacb75575919f41a70"
OPT_SHA256 = "e3da436c613d48f56ae16d06f31fc8131e7eba0351bfe7c1944fdfbe9cb4dd5d"
# the compatibility block's names, in its order (CODES K3)
SLURM_NAMES = ("SLURM_SUBMIT_DIR", "SLURM_JOB_ID", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_ARRAY_TASK_ID",
               "SLURM_JOB_NAME", "SLURM_ARRAY_JOB_ID")
# every file of tests/docker/ (nothing of SLURM or OpenPBS is committed: the images fetch them at build time)
FILES = ("README.md", "clusters.py", "stub_crystal.py", "stub_install.sh",
         "slurm/Dockerfile", "slurm/docker-compose.yml", "slurm/slurm.conf", "slurm/entrypoint.sh", "slurm/slurm.def",
         "slurm/build_sif.sh", "openpbs/Dockerfile", "openpbs/docker-compose.yml", "openpbs/entrypoint.sh",
         "openpbs/ds_wait.sh")
COMPOSE = {"slurm": DOCKER / "slurm" / "docker-compose.yml", "openpbs": DOCKER / "openpbs" / "docker-compose.yml"}
DOCKERFILES = (DOCKER / "slurm" / "Dockerfile", DOCKER / "openpbs" / "Dockerfile")
ENTRYPOINTS = (DOCKER / "slurm" / "entrypoint.sh", DOCKER / "openpbs" / "entrypoint.sh", DOCKER / "stub_install.sh",
               DOCKER / "slurm" / "build_sif.sh", DOCKER / "openpbs" / "ds_wait.sh")
SLURM_DEF = DOCKER / "slurm" / "slurm.def"
LIVE_TIMEOUT_S = 120          # submit to COMPLETED
READY_TIMEOUT_S = 300         # the cluster's node idle/free after the containers start


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clusters():
    return _load("mace_test_clusters", CLUSTERS_PY)


def _env(tmp_path, **extra):
    """A child's environment with no scheduler variable of this machine in it."""
    env = {"PATH": os.environ.get("PATH", os.defpath), "HOME": str(tmp_path), "LANG": "C.UTF-8"}
    env.update(extra)
    return env


def _block_script(values, program="Pcrystal", deck=None):
    """The scheduler compatibility block with literal values, then the stub as the job script runs Pcrystal."""
    from mace.submission.scheduler import compat
    lines = compat.block({k: shlex.quote(v) for k, v in values.items()})
    argv = [sys.executable, str(STUB), "--program", program] + ([str(deck)] if deck else [])
    return "\n".join(lines + ["exec " + shlex.join(argv)]) + "\n"


def _job_values(tmp_path, name):
    return {"SLURM_SUBMIT_DIR": str(tmp_path), "SLURM_JOB_ID": "4242", "SLURM_NTASKS": "32",
            "SLURM_CPUS_PER_TASK": "1", "SLURM_ARRAY_TASK_ID": "3", "SLURM_JOB_NAME": name,
            "SLURM_ARRAY_JOB_ID": "4239"}


def _run_like_a_job(tmp_path, deck, name, program="Pcrystal", values=None):
    """Stage ``deck`` as INPUT in a scratch folder and run the stub there with stdout to <submit dir>/<name>.out,
    as submitcrystal23.sh runs Pcrystal (``mpirun ... Pcrystal >& "$DIR/${JOB}.out"`` in ``$scratch/$JOB``)."""
    submit = tmp_path / "submit"
    work = tmp_path / "scratch" / name
    submit.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if deck is not None:
        shutil.copyfile(deck, work / "INPUT")
    values = _job_values(submit, name) if values is None else values
    out = submit / f"{name}.out"
    with open(out, "wb") as fh:
        p = subprocess.run(["bash", "-c", _block_script(values, program)], cwd=str(work), env=_env(tmp_path),
                           stdout=fh, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, timeout=120)
    return p, out, work, submit


def _sha(data):
    return sha256(data).hexdigest()


# ------------------------------------------------------------------ the stub CRYSTAL (no container)
def test_stub_replays_the_sp_output_byte_for_byte(tmp_path):
    p, out, work, submit = _run_like_a_job(tmp_path, SP_DECK, "diamond_sp")
    assert p.returncode == 0, p.stderr
    data = out.read_bytes()
    assert data == lzma.decompress(SP_OUT.read_bytes())
    assert _sha(data) == SP_SHA256
    # the SP run converged its SCF (it wrote a wave function) and wrote no geometry file
    assert (work / "fort.9").is_file() and (work / "fort.9").stat().st_size > 0
    assert not (work / "fort.34").exists()
    # the stub's log (in the submit directory, never in the .out) names every variable of the block with its value
    log = (submit / "stub_crystal.log").read_text()
    for name, value in _job_values(submit, "diamond_sp").items():
        assert f"{name}={value}\n" in log, (name, log)
    assert "calc=SP" in log and "diamond_sp.out.xz" in log


def test_stub_replays_the_opt_output_and_its_geometry_file(tmp_path):
    p, out, work, _ = _run_like_a_job(tmp_path, OPT_DECK, "diamond_opt")
    assert p.returncode == 0, p.stderr
    data = out.read_bytes()
    assert data == lzma.decompress(OPT_OUT.read_bytes())
    assert _sha(data) == OPT_SHA256
    # "INFORMATION **** fort.34 **** GEOMETRY OUTPUT FILE" (diamond_opt.out line 986): that run wrote fort.34
    assert (work / "fort.9").is_file() and (work / "fort.34").is_file()


def test_stub_takes_the_deck_as_an_argument_and_logs_unset_names(tmp_path):
    """A deck path argument instead of INPUT; a name the block did not export is logged as unset (a PBS job that is
    not an array task gets five of the seven)."""
    values = {"SLURM_SUBMIT_DIR": str(tmp_path), "SLURM_JOB_ID": "17", "SLURM_NTASKS": "4",
              "SLURM_CPUS_PER_TASK": "1", "SLURM_JOB_NAME": "diamond_sp"}
    with open(tmp_path / "x.out", "wb") as fh:
        p = subprocess.run(["bash", "-c", _block_script(values, deck=SP_DECK)], cwd=str(tmp_path),
                           env=_env(tmp_path), stdout=fh, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                           timeout=120)
    assert p.returncode == 0, p.stderr
    assert _sha((tmp_path / "x.out").read_bytes()) == SP_SHA256
    log = (tmp_path / "stub_crystal.log").read_text()
    assert "SLURM_ARRAY_TASK_ID (unset)\n" in log and "SLURM_ARRAY_JOB_ID (unset)\n" in log
    assert "SLURM_JOB_ID=17\n" in log


def _deck_variant(tmp_path, name, edit):
    text = SP_DECK.read_text()
    path = tmp_path / f"{name}.d12"
    path.write_text(edit(text))
    return path


UNKNOWN = {
    # a frequency run: the stub has no FREQ output to replay
    "freq": lambda t: t.replace("\nEND\n", "\nFREQCALC\nEND\nEND\n", 1),
    # a slab: the replayed runs are 3D crystals
    "slab": lambda t: t.replace("\nCRYSTAL\n", "\nSLAB\n", 1),
    # no geometry keyword at all
    "not_a_deck": lambda t: "hello\nworld\n",
    "empty": lambda t: "",
}


@pytest.mark.parametrize("kind", sorted(UNKNOWN))
def test_stub_refuses_a_deck_it_has_no_output_for(tmp_path, kind):
    deck = _deck_variant(tmp_path, kind, UNKNOWN[kind])
    p, out, work, _ = _run_like_a_job(tmp_path, deck, kind)
    assert p.returncode == 2
    assert out.read_bytes() == b""
    assert p.stderr.decode().startswith("stub_crystal: ")
    assert not (work / "fort.9").exists()


def test_stub_refuses_a_missing_input_and_pproperties(tmp_path):
    p, out, _, _ = _run_like_a_job(tmp_path, None, "nothing")
    assert p.returncode == 2 and out.read_bytes() == b""
    assert "INPUT" in p.stderr.decode()
    p, out, _, _ = _run_like_a_job(tmp_path / "prop", SP_DECK, "diamond_band", program="Pproperties")
    assert p.returncode == 2 and out.read_bytes() == b""
    assert "Pproperties" in p.stderr.decode()


@pytest.mark.parametrize("deck,name,bucket", [(SP_DECK, "diamond_sp", "completesp"),
                                              (OPT_DECK, "diamond_opt", "complete")])
def test_stub_output_classifies_as_a_finished_run(tmp_path, deck, name, bucket):
    from mace.codes.crystal import classify
    p, out, _, _ = _run_like_a_job(tmp_path, deck, name)
    assert p.returncode == 0, p.stderr
    assert classify.categorize_output_file(out) == (bucket, name)


def test_stub_names_are_the_compatibility_blocks():
    from mace.submission.scheduler import compat
    assert tuple(compat.MAPPED) == SLURM_NAMES
    assert tuple(_load("mace_stub_crystal", STUB).MAPPED) == SLURM_NAMES


# ------------------------------------------------------------------ the skip logic
def _fake_tool(tmp_path, name, script):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    tool = bin_dir / name
    tool.write_text("#!/bin/sh\n" + script)
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return bin_dir


def test_skip_without_the_opt_in(tmp_path):
    c = _clusters()
    env = _env(tmp_path)
    assert c.live_skip_reason("docker", env) == "opt-in: set MACE_DOCKER_TESTS=1 to start the Docker test clusters"
    assert c.live_skip_reason("singularity", env) == (
        "opt-in: set MACE_SINGULARITY_TESTS=1 (and MACE_SLURM_SIF) to start the Singularity SLURM test cluster")


def test_skip_in_ci_even_when_opted_in(tmp_path):
    c = _clusters()
    bin_dir = _fake_tool(tmp_path, "docker", "exit 0\n")
    env = _env(tmp_path, PATH=str(bin_dir), CI="true", MACE_DOCKER_TESTS="1", MACE_SINGULARITY_TESTS="1")
    for runtime in ("docker", "singularity"):
        assert c.live_skip_reason(runtime, env) == "CI is set: the container test clusters never run in CI"


def test_skip_without_the_tool(tmp_path):
    c = _clusters()
    empty = tmp_path / "empty"
    empty.mkdir()
    env = _env(tmp_path, PATH=str(empty), MACE_DOCKER_TESTS="1", MACE_SINGULARITY_TESTS="1")
    assert c.live_skip_reason("docker", env) == "docker not found on PATH"
    assert c.live_skip_reason("singularity", env) == "singularity (or apptainer) not found on PATH"


@pytest.mark.parametrize("info,compose,reason", [
    (1, 0, "docker info failed: Cannot connect to the Docker daemon"),
    (0, 1, "docker compose version failed: docker: 'compose' is not a docker command."),
    (0, 0, None)])
def test_skip_when_a_docker_probe_fails(tmp_path, info, compose, reason):
    c = _clusters()
    bin_dir = _fake_tool(tmp_path, "docker", f"""case "$1" in
  info) [ {info} = 0 ] || {{ echo "Cannot connect to the Docker daemon" >&2; exit 1; }} ;;
  compose) [ {compose} = 0 ] || {{ echo "docker: 'compose' is not a docker command." >&2; exit 1; }} ;;
esac
exit 0
""")
    env = _env(tmp_path, PATH=str(bin_dir), MACE_DOCKER_TESTS="1")
    assert c.live_skip_reason("docker", env) == reason


def test_skip_without_a_built_singularity_image(tmp_path):
    c = _clusters()
    bin_dir = _fake_tool(tmp_path, "apptainer", "echo 'apptainer version 1.3.0'\n")
    env = _env(tmp_path, PATH=str(bin_dir), MACE_SINGULARITY_TESTS="1")
    reason = ("MACE_SLURM_SIF does not name a built image: build one from tests/docker/slurm/slurm.def "
              "(tests/docker/README.md, Run)")
    assert c.live_skip_reason("singularity", env) == reason
    env["MACE_SLURM_SIF"] = str(tmp_path / "missing.sif")
    assert c.live_skip_reason("singularity", env) == reason
    (tmp_path / "slurm.sif").write_bytes(b"x")
    env["MACE_SLURM_SIF"] = str(tmp_path / "slurm.sif")
    assert c.live_skip_reason("singularity", env) is None


# ------------------------------------------------------------------ the container files
def test_docker_folder_holds_exactly_its_files():
    found = sorted(p.relative_to(DOCKER).as_posix() for p in DOCKER.rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    assert found == sorted(FILES)
    for rel in FILES:
        data = (DOCKER / rel).read_bytes()
        assert b"\r" not in data, rel
        assert data.endswith(b"\n"), rel


@pytest.mark.parametrize("cluster", sorted(COMPOSE))
def test_compose_file_parses_with_a_head_and_a_compute_service(cluster):
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load(COMPOSE[cluster].read_text())
    services = doc["services"]
    assert sorted(services) == ["compute", "head"]
    for name, svc in services.items():
        build = svc["build"]
        # the build context is the repository root: the Dockerfile copies requirements.txt from it
        assert (COMPOSE[cluster].parent / build["context"]).resolve() == REPO_ROOT.resolve()
        assert (REPO_ROOT / build["dockerfile"]).resolve() == (DOCKER / cluster / "Dockerfile").resolve()
        assert svc["hostname"] == name and svc["command"] == [name]
        mounts = svc["volumes"]
        assert "shared:/shared" in mounts
        # the MACE install, read-only, at /opt/mace
        repo = [m for m in mounts if m.endswith(":/opt/mace:ro")]
        assert len(repo) == 1 and (COMPOSE[cluster].parent / repo[0].split(":")[0]).resolve() == REPO_ROOT.resolve()
        assert "image" not in svc        # `down --rmi local` removes only untagged images
    assert "shared" in doc["volumes"]
    # the README names each service of each cluster
    readme = (DOCKER / "README.md").read_text()
    for name in services:
        assert f"`{name}`" in readme


def _copies(dockerfile):
    """The sources of every COPY/ADD line (the build context's relative paths)."""
    out = []
    for line in dockerfile.read_text().splitlines():
        words = line.split()
        if words and words[0] in ("COPY", "ADD"):
            words = [w for w in words[1:] if not w.startswith("--")]
            out += words[:-1]
    return out


@pytest.mark.parametrize("dockerfile", DOCKERFILES, ids=lambda p: p.parent.name)
def test_dockerfile_copies_exist_in_the_build_context(dockerfile):
    text = dockerfile.read_text()
    # OpenPBS 23.06.06 builds against the system Python and does not compile with 24.04's Python 3.12
    base = {"slurm": "24.04", "openpbs": "22.04"}[dockerfile.parent.name]
    assert re.findall(r"^FROM (\S+)$", text, re.M) == [f"ubuntu:{base}"]
    sources = _copies(dockerfile)
    assert "requirements.txt" in sources and "tests/docker/stub_install.sh" in sources
    for src in sources:
        assert (REPO_ROOT / src).is_file(), src
    # the requirements are installed at build time, into a virtual environment
    assert "pip install --no-cache-dir -r /opt/mace-build/requirements.txt" in text


def test_singularity_definition_files_exist_from_the_repository_root():
    text = SLURM_DEF.read_text()
    assert re.search(r"^Bootstrap: docker$", text, re.M) and re.search(r"^From: ubuntu:24\.04$", text, re.M)
    block = re.search(r"^%files\n(.*?)^%", text, re.M | re.S).group(1)
    sources = [line.split()[0] for line in block.splitlines() if line.strip()]
    assert "requirements.txt" in sources
    for src in sources:
        assert (REPO_ROOT / src).is_file(), src
    assert "MACE_CLUSTER_MODE=userspace" in text
    assert re.search(r"^%startscript\n\s+exec /usr/local/bin/mace-cluster-entrypoint \"\$@\"$", text, re.M)


def test_openpbs_is_fetched_at_a_pinned_version_and_checksum():
    text = (DOCKER / "openpbs" / "Dockerfile").read_text()
    assert re.search(r"^ARG OPENPBS_VERSION=23\.06\.06$", text, re.M)
    # sha256 of github.com/openpbs/openpbs/archive/refs/tags/v23.06.06.tar.gz (downloaded 2026-11-14)
    assert re.search(r"^ARG OPENPBS_SHA256=689df6caa101422237118d81f9cfb0e6cad432209c77a6b3b8021cf984a91a90$",
                     text, re.M)
    assert 'sha256sum -c -' in text


# OpenPBS 23.06.06's src/lib/Libdb/pgsql/pbs_db_utility, the line that makes the datastore (verbatim)
CREATEDB_LINE = "\terr=`su ${user} -c \"/bin/sh -c '${PGSQL_LIBSTR} ${bin_dir}/createdb -p ${port} pbs_datastore'\" 2>&1`\n"


def test_openpbs_waits_for_its_data_service_before_createdb(tmp_path):
    # the head's first start made the datastore while PostgreSQL was still starting ("the database system is starting
    # up"): the image puts ds_wait.sh before that createdb with the Dockerfile's own perl step, run here on the line
    perl = shutil.which("perl")
    if not perl:
        pytest.skip("perl not found on PATH")
    text = (DOCKER / "openpbs" / "Dockerfile").read_text()
    m = re.search(r"^RUN perl -0777 -i -pe '([^\n]+)' \\\n\s+/opt/mace-build/ds_wait\.sh /opt/pbs/libexec/pbs_db_utility "
                  r"\\\n \&\& grep -q pg_isready /opt/pbs/libexec/pbs_db_utility$", text, re.M)
    assert m, "the Dockerfile applies ds_wait.sh to pbs_db_utility"
    assert "COPY tests/docker/openpbs/ds_wait.sh /opt/mace-build/ds_wait.sh" in text
    target = tmp_path / "pbs_db_utility"
    target.write_text("#!/bin/sh\n\tsleep 2\n" + CREATEDB_LINE + "\n\tif [ $? -ne 0 ]; then\n\t\texit 1\n\tfi\n")
    p = subprocess.run([perl, "-0777", "-i", "-pe", m.group(1), str(DOCKER / "openpbs" / "ds_wait.sh"), str(target)],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    out = target.read_text()
    wait = (DOCKER / "openpbs" / "ds_wait.sh").read_text()
    assert out.index(wait) + len(wait) == out.index(CREATEDB_LINE)
    assert "pg_isready -q -p ${port}" in wait and "-ge 120 ]" in wait and "within 120 s" in wait
    assert subprocess.run(["sh", "-n", str(target)], timeout=60).returncode == 0
    target.write_text("#!/bin/sh\n")                      # another OpenPBS: the step stops the build
    p = subprocess.run([perl, "-0777", "-i", "-pe", m.group(1), str(DOCKER / "openpbs" / "ds_wait.sh"), str(target)],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode != 0 and "the createdb line was not found" in p.stderr
    entry = (DOCKER / "openpbs" / "entrypoint.sh").read_text()
    assert "sleep 3" not in entry and "try $try" not in entry          # one start, no blind retries


@pytest.mark.parametrize("script", ENTRYPOINTS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_entrypoint_shell_syntax(script):
    bash = shutil.which("bash")
    assert bash
    p = subprocess.run([bash, "-n", str(script)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr


@pytest.mark.parametrize("mode", ["userspace", "docker"])
def test_slurm_configuration_renders_completely(tmp_path, mode):
    out = tmp_path / "etc"
    env = _env(tmp_path, MACE_CLUSTER_MODE=mode, MACE_CLUSTER_STATE=str(tmp_path / "state"),
               MACE_CLUSTER_TEMPLATE=str(DOCKER / "slurm" / "slurm.conf"), MACE_CLUSTER_PORT="23817")
    p = subprocess.run(["bash", str(DOCKER / "slurm" / "entrypoint.sh"), "render", str(out)], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    conf = (out / "slurm.conf").read_text()
    dbd = (out / "slurmdbd.conf").read_text()
    assert "@" not in conf.replace("%n", "") and "@" not in dbd
    me = pwd.getpwuid(os.getuid()).pw_name
    assert f"SlurmUser={me}\n" in conf and f"SlurmdUser={me}\n" in conf and f"SlurmUser={me}\n" in dbd
    assert "ProctrackType=proctrack/linuxproc\n" in conf and "TaskPlugin=task/none\n" in conf
    assert "AccountingStorageType=accounting_storage/slurmdbd\n" in conf
    assert stat.S_IMODE((out / "slurmdbd.conf").stat().st_mode) == 0o600
    if mode == "userspace":
        assert "SlurmctldHost=head(127.0.0.1)\n" in conf and "NodeAddr=127.0.0.1 " in conf
        assert "SlurmctldPort=23817\n" in conf and "SlurmdPort=23818\n" in conf
        # munge's default socket (/run/munge, bound by the harness): SLURM 23.11's clients ignore AuthInfo=socket=
        # on their connections to slurmdbd
        assert "AuthInfo" not in conf and "AuthInfo" not in dbd
    else:
        assert "SlurmctldHost=head(head)\n" in conf and "NodeAddr=compute " in conf
        assert "SlurmctldPort=6817\n" in conf and "AuthInfo" not in conf
    # slurmd 23.11 loads a cgroup plugin even with proctrack/linuxproc: an instance has no cgroup filesystem, and a
    # container on a cgroup v2 host has no system D-Bus for the plugin slurmd would pick by itself
    assert (out / "cgroup.conf").read_text() == "CgroupPlugin=cgroup/v1\n"


def test_readme_names_the_licenses_and_what_each_image_fetches():
    text = (DOCKER / "README.md").read_text()
    for needle in ("GPL-2.0-or-later", "AGPL-3.0", "ubuntu:24.04", "slurm-wlm", "OpenPBS 23.06.06",
                   "MACE_DOCKER_TESTS=1", "MACE_SINGULARITY_TESTS=1", "MACE_SLURM_SIF", "## Run",
                   "docker compose down -v --rmi local", "singularity build --fakeroot"):
        assert needle in text, needle


def test_pytest_registers_the_docker_marker():
    lines = (REPO_ROOT / "pytest.ini").read_text().splitlines()
    assert [l for l in lines if l.strip().startswith("docker:")] == [
        "    docker: starts a container test cluster (opt-in: MACE_DOCKER_TESTS=1 for Docker, "
        "MACE_SINGULARITY_TESTS=1 for Singularity; skipped in CI)"]


# ------------------------------------------------------------------ the guard and the skip logic (no runtime)
LIVE_IDS = sorted(
    [f"test_live_docker_{case}[{cluster}-{backend}]"
     for case in ("cluster_runs_a_mace_job", "tracked_sp_job_is_stored", "tracked_opt_job_is_stored",
                  "two_step_workflow_progresses") for cluster, backend in (("slurm", "slurm"), ("openpbs", "pbs"))]
    + ["test_live_docker_openpbs_account_lines"]
    + ["test_live_singularity_slurm_runs_a_mace_job"]
    + [f"test_live_singularity_slurm_case[{case}]" for case in ("opt", "sp", "workflow")])
DOCKER_SKIP = "opt-in: set MACE_DOCKER_TESTS=1 to start the Docker test clusters"
SINGULARITY_SKIP = ("opt-in: set MACE_SINGULARITY_TESTS=1 (and MACE_SLURM_SIF) to start the Singularity SLURM test "
                    "cluster")
GOOD = {"slurm": "sbatch=/usr/bin/sbatch\nsqueue=/usr/bin/squeue\nscancel=/usr/bin/scancel\n"
                 "SLURM_CONF=/shared/state/etc/slurm.conf\n",
        "openpbs": "qsub=/opt/pbs/bin/qsub\nqstat=/opt/pbs/bin/qstat\nqdel=/opt/pbs/bin/qdel\nSLURM_CONF=\n"}


def _pytest_child(tmp_path, *args, **env_changes):
    """This file in a child pytest whose environment has no opt-in of the live cases (then ``env_changes``)."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("CI", "MACE_DOCKER_TESTS", "MACE_SINGULARITY_TESTS", "MACE_SLURM_SIF", "PYTEST_CURRENT_TEST")}
    env.update(env_changes)
    return subprocess.run([sys.executable, "-m", "pytest", "-m", "docker", str(Path(__file__).resolve()), "-q",
                           "-p", "no:cacheprovider", f"--basetemp={tmp_path / 'child'}", *args],
                          cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=600,
                          stdin=subprocess.DEVNULL)


def _skips(stdout):
    """{reason: count} of a child's short summary (-rs lists each skipping line of the file)."""
    counts = {}
    for m in re.finditer(r"^SKIPPED \[(\d+)\] \S+: (.*)$", stdout, re.M):
        counts[m.group(2)] = counts.get(m.group(2), 0) + int(m.group(1))
    return counts


def test_the_marker_collects_every_live_case(tmp_path):
    p = _pytest_child(tmp_path, "--collect-only")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    ids = sorted(line.split("::", 1)[1] for line in p.stdout.splitlines() if "::" in line)
    assert ids == LIVE_IDS


def test_every_live_case_skips_without_its_opt_in(tmp_path):
    p = _pytest_child(tmp_path, "-rs")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert _skips(p.stdout) == {DOCKER_SKIP: 9, SINGULARITY_SKIP: 4}


def test_every_live_case_skips_in_ci_and_without_a_built_image(tmp_path):
    p = _pytest_child(tmp_path, "-rs", CI="true", MACE_DOCKER_TESTS="1", MACE_SINGULARITY_TESTS="1")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert _skips(p.stdout) == {"CI is set: the container test clusters never run in CI": 13}
    bin_dir = _fake_tool(tmp_path, "singularity", "exit 0\n")
    p = _pytest_child(tmp_path, "-rs", MACE_SINGULARITY_TESTS="1", MACE_SLURM_SIF=str(tmp_path / "missing.sif"),
                      PATH=f"{bin_dir}{os.pathsep}{os.environ.get('PATH', os.defpath)}")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert _skips(p.stdout) == {
        DOCKER_SKIP: 9,
        "MACE_SLURM_SIF does not name a built image: build one from tests/docker/slurm/slurm.def "
        "(tests/docker/README.md, Run)": 4}


def _canned(monkeypatch, name, guard_output, conf_on_host=None):
    """A cluster with no runtime behind it: the head node answers the guard's question with ``guard_output``."""
    c = _clusters()
    monkeypatch.delenv("MACE_CLUSTER_TRANSCRIPTS", raising=False)      # the transcript stays in tmp_path

    class Canned(c.Cluster):
        def __init__(self):
            super().__init__()
            self.calls = []

        def up(self):
            self.calls.append("up")

        def sh(self, service, script, input=None, timeout=300, check=True, show=True):
            self.calls.append(script)
            out = guard_output if "command -v" in script else ""
            self.transcript.append(f"$ {script}\n{out}")
            return subprocess.CompletedProcess([], 0, out.encode(), b"")

        def _conf_on_host(self):
            return conf_on_host

        def down(self):
            self.calls.append("down")

        def leftovers(self):
            return []

    cluster = Canned()
    cluster.name, cluster.harness = name, c
    return cluster


@pytest.mark.parametrize("name,backend_name", [("slurm", "slurm"), ("openpbs", "pbs")])
def test_guard_lets_a_case_run_on_the_test_clusters_own_commands(tmp_path, monkeypatch, name, backend_name):
    cluster = _canned(monkeypatch, name, GOOD[name])
    with _cluster_up(cluster, backend_name, tmp_path, monkeypatch):
        cluster.sh("head", "the case's first command")
    assert cluster.calls[0] == "up" and cluster.calls[-1] == "down"
    assert "the case's first command" in cluster.calls
    assert "# guard: the scheduler commands are the test cluster's: " in "".join(cluster.transcript)
    assert (tmp_path / "shims" / "sbatch").is_file() and not (tmp_path / "forbidden.log").exists()


@pytest.mark.parametrize("name,backend_name,guard_output,refusal", [
    # a scheduler command from somewhere else on the head node's PATH (a site's own SLURM, say)
    ("slurm", "slurm", GOOD["slurm"].replace("sbatch=/usr/bin/sbatch", "sbatch=/opt/site/slurm/bin/sbatch"),
     "refused: not the slurm test cluster's scheduler commands: sbatch is /opt/site/slurm/bin/sbatch "
     "(the image's is /usr/bin/sbatch)"),
    ("slurm", "slurm", GOOD["slurm"].replace("scancel=/usr/bin/scancel", "scancel="),
     "refused: not the slurm test cluster's scheduler commands: scancel is not found "
     "(the image's is /usr/bin/scancel)"),
    ("slurm", "slurm", GOOD["slurm"].replace("SLURM_CONF=/shared/state/etc/slurm.conf", "SLURM_CONF="),
     "refused: SLURM_CONF on the head node is not set, not the test cluster's /shared/state/etc/slurm.conf"),
    ("slurm", "slurm", GOOD["slurm"].replace("SLURM_CONF=/shared/state/etc/slurm.conf",
                                             "SLURM_CONF=/etc/slurm/slurm.conf"),
     "refused: SLURM_CONF on the head node is /etc/slurm/slurm.conf, not the test cluster's "
     "/shared/state/etc/slurm.conf"),
    # SLURM's qsub and qstat wrappers in /usr/bin, as a SLURM cluster's nodes may have
    ("openpbs", "pbs", "qsub=/usr/bin/qsub\nqstat=/usr/bin/qstat\nqdel=\nSLURM_CONF=\n",
     "refused: not the openpbs test cluster's scheduler commands: qsub is /usr/bin/qsub (the image's is "
     "/opt/pbs/bin/qsub); qstat is /usr/bin/qstat (the image's is /opt/pbs/bin/qstat); qdel is not found "
     "(the image's is /opt/pbs/bin/qdel)"),
], ids=["sbatch-elsewhere", "scancel-missing", "slurm-conf-unset", "slurm-conf-elsewhere", "pbs-wrappers"])
def test_guard_refuses_before_any_submit(tmp_path, monkeypatch, name, backend_name, guard_output, refusal):
    cluster = _canned(monkeypatch, name, guard_output)
    entered = []
    with pytest.raises(cluster.harness.ClusterError) as err:
        with _cluster_up(cluster, backend_name, tmp_path, monkeypatch):
            entered.append(True)
    assert str(err.value) == refusal
    # the case's body never ran; the cluster was still removed and the transcript says why
    assert not entered and cluster.calls[-1] == "down"
    assert not [call for call in cluster.calls if "mace_cli" in call]
    assert f"# {refusal}\n" in "".join(cluster.transcript)
    assert list(tmp_path.glob("canned-*.log"))


def test_guard_needs_the_singularity_clusters_configuration_in_its_run_folder(tmp_path, monkeypatch):
    conf = tmp_path / "run" / "shared" / "state" / "etc" / "slurm.conf"
    cluster = _canned(monkeypatch, "slurm", GOOD["slurm"], conf_on_host=conf)
    with pytest.raises(cluster.harness.ClusterError) as err:
        with _cluster_up(cluster, "slurm", tmp_path, monkeypatch):
            raise AssertionError("the case's body ran")
    assert str(err.value) == f"refused: the test cluster's configuration {conf} is not in its run folder"
    conf.parent.mkdir(parents=True)
    conf.write_text("ClusterName=mace-test\n")
    with _cluster_up(_canned(monkeypatch, "slurm", GOOD["slurm"], conf_on_host=conf), "slurm", tmp_path, monkeypatch):
        pass


def test_host_shims_log_and_fail_every_scheduler_command(tmp_path):
    c = _clusters()
    assert c.HOST_TOOLS == ("sbatch", "squeue", "sacct", "scancel", "scontrol", "qsub", "qstat", "qdel")
    log = tmp_path / "forbidden.log"
    shims = c.write_shims(tmp_path / "shims", log)
    assert c.forbidden_calls(log) == []
    env = _env(tmp_path, PATH=f"{shims}{os.pathsep}{os.environ.get('PATH', os.defpath)}")
    for tool in c.HOST_TOOLS:
        p = subprocess.run([tool, "--probe", "a b"], env=env, capture_output=True, text=True, timeout=60)
        assert p.returncode == c.SHIM_EXIT == 97, tool
    assert c.forbidden_calls(log) == [f"{tool} --probe a b" for tool in c.HOST_TOOLS]


def test_a_scheduler_command_on_this_machine_fails_the_live_case(tmp_path, monkeypatch):
    cluster = _canned(monkeypatch, "slurm", GOOD["slurm"])
    with pytest.raises(AssertionError, match=r"a scheduler command ran outside the test cluster: "
                                             r"\['sbatch diamond_sp\.sh'\]"):
        with _cluster_up(cluster, "slurm", tmp_path, monkeypatch):
            # PATH is the case's: the stand-in is found first
            assert subprocess.run(["sbatch", "diamond_sp.sh"], capture_output=True, timeout=60).returncode == 97
    assert cluster.calls[-1] == "down"


# ------------------------------------------------------------------ the live cases (opt-in)
STATE_READ = """import subprocess, sys
from mace.submission import scheduler
r = subprocess.run(scheduler.get(sys.argv[1]).state_argv(sys.argv[2]), capture_output=True, text=True)
words = r.stdout.split()
print(words[0] if words else "(none) " + r.stderr.strip().replace("\\n", " "))
"""
# pbsnodes -v: the node by its vnode name (a bare name is a host name there, and the node's host is the compute
# container's own name: "Node: compute,  Error: Unknown node")
READY = {"slurm": "sinfo -h -N -o '%N %t' | grep -q '^compute idle'",
         "pbs": "pbsnodes -v compute | grep -q 'state = free'"}
FINAL_STATES = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL")
ROW_FINAL = ("completed", "failed", "cancelled")  # british-ok: stored database value
# the columns the live cases read (names from mace/database/materials.py's calculations table), per database
ROWS_READ = """import json, sqlite3, sys
from pathlib import Path
COLUMNS = "calc_id, material_id, calc_type, status, slurm_job_id, output_file, settings_json"
rows = []
for db in sorted(Path(sys.argv[1]).rglob("materials.db")):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='calculations'").fetchone():
            continue
        materials = [r[0] for r in con.execute("SELECT material_id FROM materials ORDER BY material_id")]
        for r in con.execute(f"SELECT {COLUMNS} FROM calculations ORDER BY created_at"):
            rows.append({**dict(r), "db": str(db), "materials": materials})
    finally:
        con.close()
print(json.dumps(rows))
"""


def _job_id(backend, stdout):
    """The id `mace submit` printed, read by MACE's own readers: the backend's parser of the scheduler's line
    (SLURM's "Submitted batch job <id>"), else the reader of MACE's own "Submitted successfully (job <id>)" (the
    MCP job tool's, which reads `mace submit`'s output); `mace submit` prints its own line, not sbatch's."""
    from mace.mcp_server.tools.jobs import _job_ids
    jid = backend.parse_job_id(stdout)
    if not jid:
        ids = _job_ids(stdout)
        assert len(ids) == 1, stdout
        jid = ids[0]
    assert jid and backend.valid_job_id(jid), stdout
    return jid


def _live(cluster, backend_name, tmp_path, monkeypatch):
    from mace.codes.crystal import classify
    from mace.submission import scheduler
    backend = scheduler.get(backend_name)
    cluster.label = "job"
    with _cluster_up(cluster, backend_name, tmp_path, monkeypatch):
        cluster.sh("head", "mkdir -p /shared/job && cat > /shared/job/diamond_sp.d12", input=SP_DECK.read_bytes())
        sub = cluster.sh("head", "cd /shared/job && python /opt/mace/mace_cli submit diamond_sp.d12 "
                                 "--walltime 0:10:00 --yes", timeout=300)
        jid = _job_id(backend, sub.stdout.decode(errors="replace"))
        assert _final_state(cluster, backend_name, jid) == "COMPLETED"
        out = tmp_path / "diamond_sp.out"
        out.write_bytes(cluster.sh("head", "cat /shared/job/diamond_sp.out", show=False).stdout)
        assert classify.categorize_output_file(out) == ("completesp", "diamond_sp")
        logs = cluster.sh("head", "cat /shared/job/diamond_sp-*.o").stdout.decode(errors="replace")
        assert "=== Queue Manager Callback (completion)" in logs and "=== Callback Complete ===" in logs
        stub_log = cluster.sh("head", "cat /shared/job/stub_crystal.log").stdout.decode()
        for name in SLURM_NAMES:
            assert re.search(rf"^{name}(=| \(unset\))", stub_log, re.M), name
        if backend_name == "pbs":
            # the compatibility block of a PBS job that is not an array task exports five of the seven (K3)
            for name in ("SLURM_SUBMIT_DIR", "SLURM_JOB_ID", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_JOB_NAME"):
                assert re.search(rf"^{name}=\S", stub_log, re.M), name
            assert re.search(rf"^SLURM_JOB_ID={re.escape(jid.split('.')[0])}$", stub_log, re.M)


@contextlib.contextmanager
def _cluster_up(cluster, backend_name, tmp_path, monkeypatch):
    """Start ``cluster`` for one live case and remove it afterwards, whatever the case did.

    Before the case's first command: stand-ins for every scheduler command go first on this machine's PATH (a call
    of one is logged and fails), the compute node must be ready, and the harness's guard must find the test
    cluster's own scheduler commands on the head node. After the case: no scheduler command ran on this machine,
    and nothing of the cluster is left."""
    c = cluster.harness
    forbidden = tmp_path / "forbidden.log"
    shims = c.write_shims(tmp_path / "shims", forbidden)
    monkeypatch.setenv("PATH", f"{shims}{os.pathsep}{os.environ.get('PATH', os.defpath)}")
    t0 = time.monotonic()
    left = None
    try:
        cluster.up()
        cluster.note(f"up in {time.monotonic() - t0:.0f} s")
        cluster.wait("the compute node", READY_TIMEOUT_S, "head", READY[backend_name])
        cluster.guard()
        yield cluster
        calls = c.forbidden_calls(forbidden)
        cluster.note(f"scheduler commands run on this machine during the case: {calls or 'none'}")
        assert not calls, f"a scheduler command ran outside the test cluster: {calls}"
    finally:
        cluster.collect_logs()
        cluster.down()
        left = cluster.leftovers()
        cluster.note(f"left after down: {left or 'nothing'}")
        cluster.write_transcript(os.environ.get("MACE_CLUSTER_TRANSCRIPTS") or tmp_path)
    assert not left, f"the cluster was not removed completely: {left}"


def _final_state(cluster, backend_name, jid, timeout=LIVE_TIMEOUT_S):
    """The job's state by MACE's own scheduler read on the head node, once it is a final one (else the last)."""
    t1, state = time.monotonic(), ""
    while time.monotonic() - t1 < timeout:
        state = cluster.sh("head", f"cd /opt/mace && python - {backend_name} {shlex.quote(jid)}",
                           input=STATE_READ.encode()).stdout.decode().strip()
        if state in FINAL_STATES:
            break
        time.sleep(3)
    cluster.note(f"job {jid}: {state} {time.monotonic() - t1:.0f} s after the first read")
    return state


def _rows(cluster, folder):
    """The calculation rows of every materials.db below ``folder`` on the head node (the columns ROWS_READ names)."""
    r = cluster.sh("head", f"python - {shlex.quote(folder)}", input=ROWS_READ.encode())
    return json.loads(r.stdout.decode())


def _rows_when(cluster, folder, done, timeout, what):
    """The rows once ``done(rows)`` (bounded); the test fails with the rows it last read otherwise."""
    t1 = time.monotonic()
    while True:
        rows = _rows(cluster, folder)
        if done(rows):
            cluster.note(f"{what} after {time.monotonic() - t1:.0f} s")
            return rows
        assert time.monotonic() - t1 < timeout, f"{what}: not within {timeout} s: {rows}"
        time.sleep(3)


def _fetch(cluster, path, tmp_path):
    """A file of the head node, copied here under its own name."""
    local = tmp_path / Path(path).name
    local.write_bytes(cluster.sh("head", f"cat {shlex.quote(path)}", show=False).stdout)
    return local


def _finished(rows, n):
    return len(rows) >= n and all(r["status"] in ROW_FINAL for r in rows)


def _check_row(cluster, backend_name, row, calc_type, bucket, tmp_path):
    """One stored calculation: completed, of ``calc_type``, under a job id the scheduler knows as COMPLETED, its
    output a finished run of that type, and its job's own output holding the completion callback for this row."""
    from mace.codes.crystal import classify
    from mace.submission import scheduler
    backend = scheduler.get(backend_name)
    assert (row["calc_type"], row["status"]) == (calc_type, "completed"), row
    assert row["material_id"] == "diamond" and row["materials"] == ["diamond"], row
    jid = row["slurm_job_id"]
    assert jid and backend.valid_job_id(jid), row
    assert _final_state(cluster, backend_name, jid) == "COMPLETED"
    out = _fetch(cluster, row["output_file"], tmp_path)
    assert classify.categorize_output_file(out) == (bucket, out.stem)
    folder = str(Path(row["output_file"]).parent)
    logs = cluster.sh("head", f"cd {shlex.quote(folder)} && cat {shlex.quote(out.stem)}-*.o").stdout.decode(
        errors="replace")
    callback = logs[logs.index("=== Queue Manager Callback (completion)"):]
    assert row["calc_id"] in callback, callback[-2000:]       # the callback handled this row
    assert "=== Callback Complete ===" in callback
    stub_log = cluster.sh("head", f"cat {shlex.quote(folder)}/stub_crystal.log").stdout.decode()
    assert f"replayed calc={calc_type} " in stub_log, stub_log
    return jid, callback


def _live_tracked(cluster, backend_name, tmp_path, monkeypatch, kind):
    """`mace submit <deck> --track` on the head node: the job, its completion callback, the materials.db row."""
    deck, calc_type, bucket = {"sp": (SP_DECK, "SP", "completesp"), "opt": (OPT_DECK, "OPT", "complete")}[kind]
    folder = f"/shared/job/{kind}"
    cluster.label = kind
    with _cluster_up(cluster, backend_name, tmp_path, monkeypatch):
        cluster.sh("head", f"mkdir -p {folder} && cat > {folder}/{deck.name}", input=deck.read_bytes())
        sub = cluster.sh("head", f"cd {folder} && python /opt/mace/mace_cli submit {deck.name} --track "
                                 "--walltime 0:10:00 --yes", timeout=300)
        text = sub.stdout.decode(errors="replace")
        assert "Submitted 1/1 tracked calculation(s)" in text, text[-2000:]
        rows = _rows_when(cluster, folder, lambda rows: _finished(rows, 1), LIVE_TIMEOUT_S, "the row is final")
        assert len(rows) == 1, rows
        jid, _ = _check_row(cluster, backend_name, rows[0], calc_type, bucket, tmp_path)
        # the id MACE told the user is the one it stored
        assert re.search(rf"Job ID\(s\): {re.escape(jid)}\s*$", text, re.M), text[-2000:]
        assert rows[0]["db"] == f"{folder}/materials.db"
        # for the transcript: the row as `mace database` shows it
        cluster.sh("head", f"cd {folder} && python /opt/mace/mace_cli database --action calculations "
                           "--material-id diamond --db-path materials.db", check=False, timeout=120)


def _live_workflow(cluster, backend_name, tmp_path, monkeypatch):
    """A two-step plan (OPT, then SP) from a spec: the OPT job's completion callback writes and submits the SP from
    the OPT's output; both rows end completed, the SP's naming the OPT as its parent."""
    folder = "/shared/job/wf"
    spec = {"version": 1, "inputs": {"type": "d12", "files": [f"in/{OPT_DECK.name}"]}, "sequence": ["OPT", "SP"]}
    cluster.label = "workflow"
    with _cluster_up(cluster, backend_name, tmp_path, monkeypatch):
        cluster.sh("head", f"mkdir -p {folder}/in && cat > {folder}/in/{OPT_DECK.name}", input=OPT_DECK.read_bytes())
        cluster.sh("head", f"cat > {folder}/spec.json", input=json.dumps(spec).encode())
        plan = cluster.sh("head", f"cd {folder} && python /opt/mace/mace_cli workflow --spec spec.json "
                                  "--write-plan --json", timeout=300)
        doc = json.loads(plan.stdout.decode())
        assert doc["ok"] and doc["sequence"] == ["OPT", "SP"], doc
        launch = doc["launch"]
        assert launch[:3] == ["mace", "submit", "--progress-plan"] and launch[4] == f"{folder}/in/{OPT_DECK.name}"
        # the launch command the plan names, as the user would run it
        sub = cluster.sh("head", f"cd {folder} && python /opt/mace/mace_cli {shlex.join(launch[1:])}",
                         input=b"y\n" * 20, timeout=300)
        assert "Submitted 1/1 tracked calculation(s)" in sub.stdout.decode(errors="replace")
        rows = _rows_when(cluster, folder, lambda rows: _finished(rows, 2), 2 * LIVE_TIMEOUT_S,
                          "the OPT and SP rows are final")
        assert [r["calc_type"] for r in rows] == ["OPT", "SP"], rows
        opt, sp = rows
        opt_jid, opt_callback = _check_row(cluster, backend_name, opt, "OPT", "complete", tmp_path)
        sp_jid, _ = _check_row(cluster, backend_name, sp, "SP", "completesp", tmp_path)
        assert opt_jid != sp_jid
        # the SP was made and submitted by the OPT job's own completion callback, on the compute node
        assert sp["calc_id"] in opt_callback, opt_callback[-3000:]
        assert json.loads(sp["settings_json"] or "{}").get("parent_calc_id") == opt["calc_id"], sp
        assert opt["db"] == sp["db"]
        # the SP deck is the one MACE wrote from the OPT's output: a 3D CRYSTAL deck with no optimization block
        sp_deck = cluster.sh("head", f"cat {shlex.quote(str(Path(sp['output_file']).with_suffix('.d12')))}"
                             ).stdout.decode()
        assert sp_deck.splitlines()[1].strip() == "CRYSTAL" and "OPTGEOM" not in sp_deck.split()
        # for the transcript: the workflow and its rows as the user sees them
        cluster.sh("head", f"cd {folder}/in && python /opt/mace/mace_cli workflow --status {doc['workflow_id']}",
                   check=False, timeout=120)
        cluster.sh("head", f"cd {folder}/in && python /opt/mace/mace_cli database --action calculations "
                           f"--material-id diamond --tree --db-path {shlex.quote(opt['db'])}", check=False,
                   timeout=120)


def _live_pbs_account(cluster, tmp_path, monkeypatch):
    """The account line on the live OpenPBS server, one ``mace submit`` per setting, each read back with
    ``qstat -f -F json -x``: (a) nothing set: no account line, no Account_Name, the project is the server's
    default (qsub(1B) -P: 'Default value: "_pbs_project_default"'); (b) ``account``: Account_Name (qsub(1B) -A:
    "Sets job's Account_Name attribute"); (c) ``project``: project (-P: "Sets job's project attribute"); (d)
    ``group_list`` with the job user's own group (qsub(1B): "Job submitter's primary group is automatically added
    to this list"): accepted, the attribute the server prints for it recorded in the transcript."""
    from mace.submission import scheduler
    backend = scheduler.get("pbs")
    cluster.label = "account"
    with _cluster_up(cluster, "pbs", tmp_path, monkeypatch):
        group = cluster.sh("head", "id -gn").stdout.decode().strip()
        assert re.fullmatch(r"[A-Za-z0-9._-]{1,64}", group), group
        cases = {"none": "", "account": '[slurm]\naccount = "grp_example"\n',
                 "project": '[slurm]\naccount = "grp_example"\n[scheduler]\npbs_account_directive = "project"\n',
                 "group_list": f'[slurm]\naccount = "{group}"\n[scheduler]\npbs_account_directive = "group_list"\n'}
        want = {"none": [], "account": ["#PBS -A grp_example"], "project": ["#PBS -P grp_example"],
                "group_list": [f"#PBS -W group_list={group}"]}
        jobs = {}
        for name, toml in cases.items():
            folder = f"/shared/job/account-{name}"
            cluster.sh("head", f"mkdir -p {folder} && cat > {folder}/site.toml", input=toml.encode())
            cluster.sh("head", f"cat > {folder}/{SP_DECK.name}", input=SP_DECK.read_bytes())
            sub = cluster.sh("head", f"cd {folder} && MACE_SITE_CONFIG={folder}/site.toml python /opt/mace/mace_cli "
                                     f"submit {SP_DECK.name} --walltime 0:10:00 --yes", timeout=300)
            text = sub.stdout.decode(errors="replace")
            assert (text.count("MACE: no account line in PBS job scripts") == 1) == (name == "none"), text[-2000:]
            jid = _job_id(backend, text)
            script = cluster.sh("head", f"cat {folder}/{SP_DECK.stem}.sh").stdout.decode()
            assert [l for l in script.splitlines() if l.startswith(("#PBS -A", "#PBS -P", "#PBS -W"))] == want[name]
            q = cluster.sh("head", f"qstat -f -F json -x {shlex.quote(jid)}").stdout.decode()
            found = list(json.loads(q)["Jobs"].values())
            assert len(found) == 1, q
            jobs[name] = found[0]
        assert "Account_Name" not in jobs["none"] and jobs["none"].get("project") == "_pbs_project_default"
        assert jobs["account"]["Account_Name"] == "grp_example"
        assert jobs["project"]["project"] == "grp_example" and "Account_Name" not in jobs["project"]
        named = sorted(k for k, v in jobs["group_list"].items() if v == group and k.lower() == "group_list")
        cluster.note(f"group_list: the server prints {named} = {group}")
        assert len(named) == 1, jobs["group_list"]


CASES = {"sp": lambda *a: _live_tracked(*a, "sp"), "opt": lambda *a: _live_tracked(*a, "opt"),
         "workflow": _live_workflow}
DOCKER_CLUSTERS = [("slurm", "slurm"), ("openpbs", "pbs")]


def _compose(cluster_name):
    c = _clusters()
    reason = c.live_skip_reason("docker")
    if reason:
        pytest.skip(reason)
    cluster = c.Compose(cluster_name, c.runtime_exe("docker", os.environ))
    cluster.harness = c
    return cluster


@pytest.mark.docker
@pytest.mark.parametrize("cluster_name,backend_name", DOCKER_CLUSTERS)
def test_live_docker_cluster_runs_a_mace_job(tmp_path, monkeypatch, cluster_name, backend_name):
    _live(_compose(cluster_name), backend_name, tmp_path, monkeypatch)


@pytest.mark.docker
@pytest.mark.parametrize("cluster_name,backend_name", DOCKER_CLUSTERS)
def test_live_docker_tracked_sp_job_is_stored(tmp_path, monkeypatch, cluster_name, backend_name):
    CASES["sp"](_compose(cluster_name), backend_name, tmp_path, monkeypatch)


@pytest.mark.docker
@pytest.mark.parametrize("cluster_name,backend_name", DOCKER_CLUSTERS)
def test_live_docker_tracked_opt_job_is_stored(tmp_path, monkeypatch, cluster_name, backend_name):
    CASES["opt"](_compose(cluster_name), backend_name, tmp_path, monkeypatch)


@pytest.mark.docker
@pytest.mark.parametrize("cluster_name,backend_name", DOCKER_CLUSTERS)
def test_live_docker_two_step_workflow_progresses(tmp_path, monkeypatch, cluster_name, backend_name):
    CASES["workflow"](_compose(cluster_name), backend_name, tmp_path, monkeypatch)


@pytest.mark.docker
def test_live_docker_openpbs_account_lines(tmp_path, monkeypatch):
    _live_pbs_account(_compose("openpbs"), tmp_path, monkeypatch)


def _instances(tmp_path):
    c = _clusters()
    reason = c.live_skip_reason("singularity")
    if reason:
        pytest.skip(reason)
    cluster = c.Instances(os.environ["MACE_SLURM_SIF"], tmp_path / "run", c.runtime_exe("singularity", os.environ))
    cluster.harness = c
    return cluster


@pytest.mark.docker
def test_live_singularity_slurm_runs_a_mace_job(tmp_path, monkeypatch):
    cluster = _instances(tmp_path)
    try:
        _live(cluster, "slurm", tmp_path, monkeypatch)
    finally:
        # the cluster's state (MariaDB, spool, logs, the job folder) is deleted as soon as the run ends
        shutil.rmtree(cluster.run, ignore_errors=True)


@pytest.mark.docker
@pytest.mark.parametrize("case", sorted(CASES))
def test_live_singularity_slurm_case(tmp_path, monkeypatch, case):
    """The Docker cases' bodies on the Singularity SLURM cluster (where Docker is not available)."""
    cluster = _instances(tmp_path)
    try:
        CASES[case](cluster, "slurm", tmp_path, monkeypatch)
    finally:
        shutil.rmtree(cluster.run, ignore_errors=True)
        assert not cluster.run.exists()
