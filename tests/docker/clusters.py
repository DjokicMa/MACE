"""The container test clusters' harness (tests/test_docker_clusters.py): when the live cases may run, and how they
start a cluster, run commands on its nodes and remove it. Stdlib only.

Two runtimes:
* ``docker``: ``docker compose`` with ``tests/docker/<cluster>/docker-compose.yml`` (SLURM and OpenPBS): one head
  and one compute container and a shared volume, removed with ``docker compose down -v --rmi local``;
* ``singularity`` (or ``apptainer``): two instances, ``head`` and ``compute``, of the image built from
  ``tests/docker/slurm/slurm.def`` (SLURM only), every daemon running as the user (user space, no cgroups), their
  state in one run folder on the host that the caller deletes.

A live case never reaches a scheduler that is not its test cluster's: ``Cluster.guard`` refuses to go on unless the
scheduler commands found on the head node are the image's own (and, for Singularity, ``SLURM_CONF`` is the file the
cluster rendered in its run folder), and ``write_shims`` makes stand-ins for every scheduler command that a case
puts first on the host's ``PATH``: each call is logged and fails, and the case requires the log to stay empty.
"""
from __future__ import annotations

import getpass
import os
import shlex
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import List, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OPT_IN = {"docker": "MACE_DOCKER_TESTS", "singularity": "MACE_SINGULARITY_TESTS"}
WHAT = {"docker": "the Docker test clusters", "singularity": "the Singularity SLURM test cluster"}
TOOLS = {"docker": ("docker",), "singularity": ("singularity", "apptainer")}
SERVICES = ("head", "compute")
PROBE_TIMEOUT_S = 60
BUILD_TIMEOUT_S = 3600        # the first build compiles OpenPBS
STOP_TIMEOUT_S = 30           # a stopped Singularity instance leaves the instance list
SIF_HINT = "build one from tests/docker/slurm/slurm.def (tests/docker/README.md, Run)"


# the scheduler commands a live case uses, where each image installs them (Ubuntu's slurm-wlm; OpenPBS's prefix)
IMAGE_TOOLS = {"slurm": {"sbatch": "/usr/bin/sbatch", "squeue": "/usr/bin/squeue", "scancel": "/usr/bin/scancel"},
               "openpbs": {"qsub": "/opt/pbs/bin/qsub", "qstat": "/opt/pbs/bin/qstat", "qdel": "/opt/pbs/bin/qdel"}}
SLURM_CONF = "/shared/state/etc/slurm.conf"       # where the SLURM cluster renders its configuration
# every scheduler command MACE may call: none of them may run on the host during a live case
HOST_TOOLS = ("sbatch", "squeue", "sacct", "scancel", "scontrol", "qsub", "qstat", "qdel")
SHIM_EXIT = 97


class ClusterError(RuntimeError):
    pass


def guard_refusal(cluster: str, found: Mapping[str, str], slurm_conf: Optional[str] = None,
                  conf_on_host: Optional[Path] = None) -> Optional[str]:
    """Why a live case must not submit on this cluster; None when it may.

    ``found``: for each scheduler command, what ``command -v`` printed on the head node ("" when not found).
    Each must be the image's own path. ``slurm_conf`` (SLURM): the head node's ``SLURM_CONF``, which must be the
    file the test cluster rendered; ``conf_on_host`` (Singularity): that file as the host sees it, in the run
    folder, which must exist."""
    want = IMAGE_TOOLS[cluster]
    wrong = [f"{tool} is {found.get(tool) or 'not found'} (the image's is {path})"
             for tool, path in want.items() if found.get(tool) != path]
    if wrong:
        return f"refused: not the {cluster} test cluster's scheduler commands: " + "; ".join(wrong)
    if cluster == "slurm":
        if slurm_conf != SLURM_CONF:
            return (f"refused: SLURM_CONF on the head node is {slurm_conf or 'not set'}, not the test cluster's "
                    f"{SLURM_CONF}")
        if conf_on_host is not None and not Path(conf_on_host).is_file():
            return f"refused: the test cluster's configuration {conf_on_host} is not in its run folder"
    return None


def write_shims(folder, log, tools: Sequence[str] = HOST_TOOLS) -> Path:
    """Stand-ins for the scheduler commands ``tools`` (default: every one, ``HOST_TOOLS``) in ``folder``, for the
    front of the host's PATH during a live case: each appends its name and arguments to ``log`` and exits
    ``SHIM_EXIT``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for tool in tools:
        shim = folder / tool
        shim.write_text(f"#!/bin/sh\necho \"{tool} $*\" >> {shlex.quote(str(log))}\nexit {SHIM_EXIT}\n")
        shim.chmod(0o755)
    return folder


def forbidden_calls(log) -> List[str]:
    """The scheduler calls the shims logged (none is the only good answer)."""
    log = Path(log)
    return log.read_text().splitlines() if log.is_file() else []


def runtime_exe(runtime: str, env: Mapping[str, str]) -> Optional[str]:
    """The runtime's command on ``env``'s PATH (None: not found)."""
    path = env.get("PATH", os.defpath)
    for name in TOOLS[runtime]:
        exe = shutil.which(name, path=path)
        if exe:
            return exe
    return None


def _probe(argv: Sequence[str], env: Mapping[str, str]) -> Optional[str]:
    """None when ``argv`` succeeds, else its last line of output (or the error)."""
    try:
        r = subprocess.run(list(argv), env=dict(env), capture_output=True, text=True, timeout=PROBE_TIMEOUT_S,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        return str(exc) or type(exc).__name__
    if r.returncode == 0:
        return None
    lines = [l.strip() for l in (r.stderr or r.stdout or "").splitlines() if l.strip()]
    return lines[-1] if lines else f"exit code {r.returncode}"


def live_skip_reason(runtime: str, env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Why the live cases of ``runtime`` ("docker" or "singularity") cannot run here; None when they can.

    In order: ``CI`` set (never in CI), the opt-in variable, the tool on PATH, then its probes (Docker: ``docker
    info`` and ``docker compose version``; Singularity: ``--version`` and ``MACE_SLURM_SIF`` naming a built image)."""
    if runtime not in OPT_IN:
        raise ValueError(f"no container runtime {runtime!r}; the runtimes are {', '.join(OPT_IN)}")
    env = dict(os.environ if env is None else env)
    if env.get("CI"):
        return "CI is set: the container test clusters never run in CI"
    var = OPT_IN[runtime]
    if env.get(var) != "1":
        extra = " (and MACE_SLURM_SIF)" if runtime == "singularity" else ""
        return f"opt-in: set {var}=1{extra} to start {WHAT[runtime]}"
    exe = runtime_exe(runtime, env)
    if exe is None:
        return "docker not found on PATH" if runtime == "docker" else "singularity (or apptainer) not found on PATH"
    if runtime == "docker":
        for args, what in ((("info",), "docker info"), (("compose", "version"), "docker compose version")):
            why = _probe([exe, *args], env)
            if why:
                return f"{what} failed: {why}"
        return None
    why = _probe([exe, "--version"], env)
    if why:
        return f"{Path(exe).name} --version failed: {why}"
    sif = env.get("MACE_SLURM_SIF", "")
    if not sif or not Path(sif).is_file():
        return f"MACE_SLURM_SIF does not name a built image: {SIF_HINT}"
    return None


def _text(data) -> str:
    if isinstance(data, bytes):
        data = data.decode(errors="replace")
    return data or ""


class Cluster:
    """A test cluster: ``up``, ``sh(service, script)`` (a bash login shell on that node, as the job user),
    ``wait``, ``down``; every command and its output go to a transcript."""
    name = "cluster"
    label = ""              # the case, in the transcript's file name

    def __init__(self):
        self.transcript: List[str] = []

    def note(self, text: str) -> None:
        self.transcript.append(f"# {text}\n")

    def _run(self, argv: Sequence[str], input: Optional[bytes] = None, timeout: float = 600,
             check: bool = True, show: bool = True) -> subprocess.CompletedProcess:
        """Run ``argv``; the command, its exit code, time and output go to the transcript (``show=False``: the
        output's size only, for a file copied whole)."""
        t0 = time.monotonic()
        try:
            r = subprocess.run(list(argv), input=input, capture_output=True, timeout=timeout,
                               **({} if input is not None else {"stdin": subprocess.DEVNULL}))
        except subprocess.TimeoutExpired as exc:
            self.transcript.append(f"$ {shlex.join(argv)}\n# timed out after {timeout:.0f} s\n")
            raise ClusterError(f"{shlex.join(argv)} timed out after {timeout:.0f} s") from exc
        output = f"{_text(r.stdout)}{_text(r.stderr)}" if show else f"# ({len(r.stdout)} bytes, not shown)\n"
        self.transcript.append(f"$ {shlex.join(argv)}\n# rc={r.returncode} {time.monotonic() - t0:.1f} s\n{output}")
        if check and r.returncode != 0:
            tail = " | ".join((_text(r.stderr) or _text(r.stdout)).strip().splitlines()[-5:])
            raise ClusterError(f"{shlex.join(argv)} failed ({r.returncode}): {tail}")
        return r

    def sh(self, service: str, script: str, input: Optional[bytes] = None, timeout: float = 300,
           check: bool = True, show: bool = True) -> subprocess.CompletedProcess:
        raise NotImplementedError

    def wait(self, what: str, seconds: float, service: str, script: str) -> None:
        """Run ``script`` on ``service`` every 3 s until it succeeds; ClusterError after ``seconds``."""
        t0 = time.monotonic()
        while True:
            if self.sh(service, script, check=False, timeout=60).returncode == 0:
                self.note(f"{what} ready after {time.monotonic() - t0:.0f} s")
                return
            if time.monotonic() - t0 > seconds:
                raise ClusterError(f"{what} not ready after {seconds:.0f} s")
            time.sleep(3)

    def _conf_on_host(self) -> Optional[Path]:
        return None

    def guard(self) -> None:
        """Refuse (ClusterError) unless the scheduler commands on the head node are the test cluster's own."""
        tools = " ".join(IMAGE_TOOLS[self.name])
        out = _text(self.sh("head", f'for t in {tools}; do echo "$t=$(command -v $t)"; done; '
                                    'echo "SLURM_CONF=${SLURM_CONF:-}"', check=False, timeout=60).stdout)
        found = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        why = guard_refusal(self.name, found, found.get("SLURM_CONF"), self._conf_on_host())
        if why:
            self.note(why)
            raise ClusterError(why)
        self.note("guard: the scheduler commands are the test cluster's: "
                  + ", ".join(found[tool] for tool in IMAGE_TOOLS[self.name]))

    def leftovers(self) -> List[str]:
        """What ``down`` left of this cluster (containers, volumes, networks, images; instances): [] when clean."""
        raise NotImplementedError

    def collect_logs(self) -> None:
        """The daemons' logs into the transcript (on failure they say why)."""
        self.sh("head", LOG_TAIL[self.name], check=False, timeout=60)

    def write_transcript(self, folder) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        label = f"-{self.label}" if self.label else ""
        path = folder / f"{type(self).__name__.lower()}-{self.name}{label}-{time.strftime('%Y%m%d-%H%M%S')}.log"
        path.write_text("".join(self.transcript))
        return path


LOG_TAIL = {"slurm": "tail -n 40 /shared/state/log/*.log 2>/dev/null; true",
            "openpbs": "tail -n 40 /var/spool/pbs/server_logs/* /var/spool/pbs/sched_logs/* 2>/dev/null; true"}
# a login shell does not set USER and LOGNAME under `docker compose exec -u`; PBS reads USER
SHELL_PREFIX = 'export USER="$(id -un)" LOGNAME="$(id -un)"; '


class Compose(Cluster):
    """``docker compose`` of tests/docker/<cluster>/docker-compose.yml under its own project name."""

    def __init__(self, cluster: str, exe: Optional[str] = None, project: Optional[str] = None):
        super().__init__()
        self.name = cluster
        self.exe = exe or "docker"
        self.file = HERE / cluster / "docker-compose.yml"
        self.project = project or f"mace-test-{cluster}-{os.getpid()}"

    def _dc(self, *args: str, **kw) -> subprocess.CompletedProcess:
        return self._run([self.exe, "compose", "-f", str(self.file), "-p", self.project, *args], **kw)

    def up(self) -> None:
        self._dc("up", "-d", "--build", timeout=BUILD_TIMEOUT_S)

    def sh(self, service, script, input=None, timeout=300, check=True, show=True):
        return self._dc("exec", "-T", "-u", "mace", service, "bash", "-lc", SHELL_PREFIX + script, input=input,
                        timeout=timeout, check=check, show=show)

    def collect_logs(self) -> None:
        super().collect_logs()
        self._dc("logs", "--no-color", "--tail", "100", timeout=120, check=False)

    def down(self) -> None:
        # the containers, the shared volume and the images this project built; never a prune
        self._dc("down", "-v", "--rmi", "local", "--remove-orphans", timeout=600, check=False)

    def leftovers(self) -> List[str]:
        by_project = ["--filter", f"label=com.docker.compose.project={self.project}"]
        listings = (("container", ["ps", "-a", *by_project, "--format", "{{.Names}}"]),
                    ("volume", ["volume", "ls", *by_project, "--format", "{{.Name}}"]),
                    ("network", ["network", "ls", *by_project, "--format", "{{.Name}}"]),
                    *((("image", ["images", "--format", "{{.Repository}}", f"{self.project}-{service}"])
                       for service in SERVICES)))
        left = []
        for kind, args in listings:
            r = self._run([self.exe, *args], timeout=120, check=False)
            if r.returncode != 0:
                left.append(f"{kind} listing failed ({r.returncode})")
            left += [f"{kind} {name}" for name in _text(r.stdout).split()]
        return left


class Instances(Cluster):
    """Two Singularity instances of one image: ``head`` and ``compute`` (their hostnames), sharing the host's
    network; ``run``/shared is /shared in both, ``run``/home the user's home in both, ``run``/munge their
    /run/munge (the head's munged socket at munge's default path)."""
    name = "slurm"

    def __init__(self, sif, run, exe: Optional[str] = None):
        super().__init__()
        self.sif = str(sif)
        self.run = Path(run)
        self.exe = exe or "singularity"
        self.names = {s: f"mace-test-{s}-{os.getpid()}" for s in SERVICES}

    def up(self) -> None:
        for sub in ("shared", "home", "munge"):
            (self.run / sub).mkdir(parents=True, exist_ok=True)
        # --containall drops the host's environment: the port choice is passed on explicitly
        port = os.environ.get("MACE_CLUSTER_PORT")
        env = ["--env", f"MACE_CLUSTER_PORT={port}"] if port else []
        for service in SERVICES:
            self._run([self.exe, "instance", "start", "--containall", "--hostname", service, *env,
                       "--home", str(self.run / "home"), "--bind", f"{self.run / 'shared'}:/shared",
                       "--bind", f"{self.run / 'munge'}:/run/munge", "--bind", f"{REPO}:/opt/mace:ro",
                       self.sif, self.names[service], service], timeout=300)

    def sh(self, service, script, input=None, timeout=300, check=True, show=True):
        return self._run([self.exe, "exec", "--cleanenv", f"instance://{self.names[service]}", "bash", "-lc",
                          SHELL_PREFIX + script], input=input, timeout=timeout, check=check, show=show)

    def _conf_on_host(self) -> Optional[Path]:
        return self.run / "shared" / "state" / "etc" / "slurm.conf"

    def leftovers(self) -> List[str]:
        # `instance stop` kills an instance after its 10 s timeout (the entrypoint's `sleep infinity` ignores
        # SIGTERM) and may return while the instance is still listed: the listing is read again for a while
        t0 = time.monotonic()
        while True:
            r = self._run([self.exe, "instance", "list"], timeout=120, check=False)
            words = _text(r.stdout).split()
            left = ([f"instance listing failed ({r.returncode})"] if r.returncode != 0 else []) + \
                [f"instance {name}" for name in self.names.values() if name in words]
            if not left or time.monotonic() - t0 > STOP_TIMEOUT_S:
                return left
            time.sleep(2)

    def _start_logs(self) -> List[Path]:
        """Where the runtime keeps each instance's start output (the entrypoint's stdout and stderr): the user's
        ~/.singularity (or ~/.apptainer)/instances/logs/<host>/<user>/<instance>.out and .err."""
        base = (Path.home() / f".{Path(self.exe).name}" / "instances" / "logs" / socket.gethostname()
                / getpass.getuser())
        return [base / f"{self.names[s]}.{ext}" for s in SERVICES for ext in ("out", "err")]

    def collect_logs(self) -> None:
        super().collect_logs()
        for path in self._start_logs():
            if path.is_file():
                lines = path.read_text(errors="replace").splitlines()[-60:]
                self.transcript.append(f"# {path.name} (last {len(lines)} lines)\n"
                                       + "".join(f"{l}\n" for l in lines))

    def down(self) -> None:
        for service in reversed(SERVICES):
            self._run([self.exe, "instance", "stop", self.names[service]], timeout=120, check=False)
        # the start logs are in the user's home: removed by their exact names
        for path in self._start_logs():
            if path.is_file():
                path.unlink()
