"""A fake PBS for subprocess tests: qsub, qstat, qdel, qrls and pbsnodes,
driven by one JSON state file and logging every call (the tests/fake_slurm.py
pattern).

Tests run the real ``mace_cli`` (and MACE's own queue reads) as subprocesses
with these tools first on PATH and a system PATH without any job scheduler's
tools (a cluster node may have SLURM's qsub and qstat wrappers in /usr/bin), so
nothing reaches a real queue and every PBS command MACE runs is recorded: argv,
working directory and, for qsub, the submitted script.

What the fake prints is the form of the variant's documentation
(tests/data/pbs/README.md): OpenPBS ``qstat -f -F json`` (qstat(1B)), Torque
``qstat -f -1`` (``Job Id:`` then ``attribute = value`` lines, Torque 6.1
qstat), ``qsub`` the job identifier (``<sequence number>.<server name>``, an
array ``<sequence number>[].<server name>``), ``qstat --version`` the line
each prints. ``qsub -h`` holds a job (job_state H, Hold_Types u) until
``qrls``; ``-J`` (OpenPBS) or ``-t`` (Torque) makes an array whose subjobs
``qstat -t`` lists. ``qdel`` ends a job (OpenPBS F, Torque C, exit status 271).

State keys (all optional): ``variant`` ("openpbs"), ``server`` ("srv"),
``next_id`` (1234), ``owner`` ("tester@host"), ``jobs`` ({seq: job}),
``qstat_text`` (printed by ``qstat -f`` instead of the jobs), ``version``
(qstat --version's line), ``fail`` ({tool: stderr text}: exit 1 with it), ``require_account`` (true: qsub
refuses a script without a ``#PBS -A`` directive with ALCF's text, "qsub: Account_Name is required to be set.",
exit 1).
"""
import fcntl
import json
import os
import re
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

TOOLS = ("qsub", "qstat", "qdel", "qrls", "pbsnodes")
HERE = Path(__file__).resolve().parent
# every job scheduler's tools: none of them is on a fake-PBS case's system PATH
SCHEDULER_TOOLS = ("sbatch", "squeue", "scontrol", "scancel", "sacct", "sinfo", "srun", "salloc", "sacctmgr",
                   "sshare", "sstat", "qsub", "qstat", "qdel", "qrls", "qhold", "qalter", "pbsnodes", "bsub",
                   "bjobs")
VERSION = {"openpbs": "pbs_version = 20.0.1", "torque": "Version: 6.1.2"}


def system_bin(root):
    """/usr/bin and /bin as symlinks under ``root``, without any job scheduler's tools."""
    d = Path(root) / "sysbin"
    if d.is_dir():
        return d
    d.mkdir(parents=True)
    for src in ("/usr/bin", "/bin"):
        try:
            names = sorted(os.listdir(src))
        except OSError:
            continue
        for n in names:
            if n in SCHEDULER_TOOLS or os.path.lexists(d / n):
                continue
            try:
                os.symlink(os.path.join(src, n), d / n)
            except OSError:
                pass
    return d


def clean_path(root, *front):
    """``front``, this Python's folder and the system folders, without any job scheduler's tools."""
    py = os.path.dirname(sys.executable)
    found = [t for t in SCHEDULER_TOOLS if shutil.which(t, path=py)]
    assert not found, f"{py} holds {found}: the fake-PBS cases need an interpreter folder without them"
    return os.pathsep.join([*map(str, front), py, str(system_bin(root))])


@contextmanager
def _locked(path):
    lock = Path(str(path) + ".lock")
    with open(lock, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


class FakePbs:
    """Install the fake tools under ``root/fakebin``; ``env`` runs MACE with them first on PATH."""

    def __init__(self, root, variant="openpbs", state=None, base_env=None):
        self.root = Path(root)
        self.bindir = self.root / "fakebin"
        self.bindir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.root / "fake_pbs_state.json"
        self.log_file = self.root / "fake_pbs_log.jsonl"
        st = {"variant": variant, "server": "srv", "next_id": 1234, "owner": "tester@host", "jobs": {}}
        st.update(state or {})
        self.save(st)
        self.log_file.write_text("")
        for tool in TOOLS:
            path = self.bindir / tool
            path.write_text("#!/bin/bash\n"
                            f'exec "{sys.executable}" "{HERE / "fake_pbs.py"}" {tool} "$@"\n')
            path.chmod(0o755)
        env = dict(os.environ if base_env is None else base_env)
        env["PATH"] = clean_path(self.root, self.bindir)
        env["FAKE_PBS_STATE"] = str(self.state_file)
        env["FAKE_PBS_LOG"] = str(self.log_file)
        env["MACE_NO_BANNER"] = "1"
        for var in ("MACE_WORKFLOW_ID", "MACE_PLANLESS_PROGRESSION", "MACE_CONTEXT_DIR", "MACE_DB_PATH",
                    "MACE_ISOLATION_MODE"):
            env.pop(var, None)
        for var in list(env):
            if var.startswith(("SLURM_", "PBS_", "MACE_ARRAY_")):
                env.pop(var)
        self.env = env

    def load(self):
        return json.loads(self.state_file.read_text() or "{}")

    def save(self, state):
        self.state_file.write_text(json.dumps(state, indent=1))

    def update(self, **kw):
        with _locked(self.state_file):
            st = self.load()
            st.update(kw)
            self.save(st)

    def calls(self, tool=None):
        out = []
        for line in self.log_file.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                if tool is None or entry["tool"] == tool:
                    out.append(entry)
        return out

    def jobs(self):
        return self.load().get("jobs", {})

    def set_job(self, seq, **attrs):
        with _locked(self.state_file):
            st = self.load()
            st.setdefault("jobs", {}).setdefault(str(seq), {}).update(attrs)
            self.save(st)

    def resolves_first(self):
        """The fake qsub and qstat are what MACE's children find on PATH."""
        return all(shutil.which(t, path=self.env["PATH"]) == str(self.bindir / t) for t in ("qsub", "qstat"))


# ---------------------------------------------------------------------- the tools
def _log(entry):
    with open(os.environ["FAKE_PBS_LOG"], "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def _stamp(t=None):
    return time.strftime("%a %b %d %H:%M:%S %Y", time.localtime(t or time.time()))


def _directives(text):
    out = []
    for i, line in enumerate(text.splitlines()):
        s = line.strip()
        if i == 0 and s.startswith("#!"):
            continue
        if not s:
            continue
        if s.startswith("#PBS"):
            out.append(s[4:].strip())
            continue
        if s.startswith("#"):
            continue
        break
    return out


def _qsub(st, args):
    hold = "-h" in args
    script = Path(next(a for a in reversed(args) if not a.startswith("-")))
    text = script.read_text()
    opts = {}
    for d in _directives(text):
        m = re.match(r"^-(\w)\s+(.*)$", d)
        if m:
            opts.setdefault(m.group(1), []).append(m.group(2).strip())
    if st.get("require_account") and "A" not in opts:
        sys.stderr.write("qsub: Account_Name is required to be set.\n")
        return 1
    seq = st["next_id"]
    st["next_id"] = seq + 1
    srv = st.get("server", "srv")
    array = opts.get("J" if st["variant"] == "openpbs" else "t")
    job = {"Job_Name": (opts.get("N") or [script.name])[0], "Job_Owner": st.get("owner", "tester@host"),
           "job_state": "H" if hold else "Q", "Hold_Types": "u" if hold else "n", "queue": (opts.get("q") or
                                                                                          ["workq"])[0],
           "Resource_List": {"walltime": next((x.split("=", 1)[1] for x in opts.get("l", [])
                                               if x.startswith("walltime=")), "")},
           "Variable_List": {"PBS_O_WORKDIR": os.getcwd()}, "ctime": _stamp(), "mtime": _stamp(),
           "script": text, "args": args}
    if array:
        spec = array[0].split("%", 1)[0]
        a, _, b = spec.partition("-")
        job["array"] = True
        job["indices"] = list(range(int(a), int(b or a) + 1))
    st.setdefault("jobs", {})[str(seq)] = job
    print(f"{seq}[].{srv}" if array else f"{seq}.{srv}")
    return 0


def _expand(st):
    """(full id, job attributes) of every job, an array's subjobs after it (qstat -t). OpenPBS in the live
    recordings' forms (tests/data/pbs/openpbs_qstat_*f.json, P5-J): ``array`` is "True", ``array_index`` a number,
    a queued subjob has no array_id/array_index and repeats the array's comment, an ended subjob is X while its
    array is active, and the array is F with its subjobs once every one has ended."""
    srv = st.get("server", "srv")
    live = st["variant"] == "openpbs"
    for seq, job in sorted(st.get("jobs", {}).items(), key=lambda kv: int(kv[0])):
        attrs = {k: v for k, v in job.items() if k not in ("script", "args", "indices", "subjobs")}
        if job.get("array"):
            subs = []
            for idx in job.get("indices", []):
                sub = dict(attrs, **(job.get("subjobs", {}).get(str(idx)) or {}))
                sub.pop("array", None)
                sub["Job_Name"] = attrs["Job_Name"]
                sub["array_id"] = f"{seq}[].{srv}"
                sub["array_index"] = idx if live else str(idx)
                own = job.get("subjobs", {}).get(str(idx)) or {}
                if job.get("job_state") in ("H", "B") and "job_state" not in own:
                    sub["job_state"] = "Q"            # a held array's subjobs wait under its hold; a begun one's too
                if live and sub.get("job_state") == "Q":
                    del sub["array_id"], sub["array_index"]
                subs.append((idx, sub))
            if live:
                attrs["array"] = "True"
                ended = [s.get("job_state") in ("F", "X") for _, s in subs]
                for _, s in subs:
                    if s.get("job_state") in ("F", "X"):
                        s["job_state"] = "F" if all(ended) else "X"
                if subs and all(ended):
                    attrs["job_state"] = "F"
            yield f"{seq}[].{srv}", attrs
            for idx, sub in subs:
                yield f"{seq}[{idx}].{srv}", sub
        else:
            yield f"{seq}.{srv}", attrs


def _text(jid, attrs, variant):
    lines = [f"Job Id: {jid}"]
    for k, v in attrs.items():
        if isinstance(v, dict):
            if k == "Variable_List":
                lines.append(f"    {k} = " + ",".join(f"{a}={b}" for a, b in v.items()))
            else:
                lines += [f"    {k}.{a} = {b}" for a, b in v.items()]
        elif k == "Exit_status" and variant == "torque":
            lines.append(f"    exit_status = {v}")
        else:
            lines.append(f"    {k} = {v}")
    return "\n".join(lines) + "\n"


def _qstat(st, args):
    if args == ["--version"]:
        print(st.get("version") or VERSION[st["variant"]])
        return 0
    if st.get("qstat_text") is not None:
        sys.stdout.write(st["qstat_text"])
        return 0
    ids = [a for a in args if not a.startswith("-") and a not in ("json",)]
    finished = "-x" in args or st["variant"] == "torque"
    picked = []
    unknown = []
    for want in ids:
        seq = re.match(r"^(\d+)", want).group(1) if re.match(r"^(\d+)", want) else want
        hits = [(j, a) for j, a in _expand(st)
                if j.split(".")[0] == want.split(".")[0] or (want.endswith("[]") and j.startswith(seq + "["))]
        if not hits:
            unknown.append(want)
        picked += hits
    if not ids:
        picked = list(_expand(st))
    done = ("F", "X", "C")
    picked = [(j, a) for j, a in picked if finished or a.get("job_state") not in done]
    if st["variant"] == "openpbs" and "json" in args:
        out = {"timestamp": int(time.time()), "pbs_version": "20.0.1", "pbs_server": st.get("server", "srv")}
        if picked:
            out["Jobs"] = {j: a for j, a in picked}
        print(json.dumps(out, indent=4))
    else:
        sys.stdout.write("\n".join(_text(j, a, st["variant"]) for j, a in picked))
    for u in unknown:
        sys.stderr.write(f"qstat: Unknown Job Id {u}\n")
    return 1 if unknown else 0


def _seq_of(text):
    m = re.match(r"^(\d+)(?:\[(\d*)\])?", text)
    return (m.group(1), m.group(2)) if m else (None, None)


def _qdel(st, args):
    rc = 0
    for a in args:
        seq, idx = _seq_of(a)
        job = st.get("jobs", {}).get(seq or "")
        if job is None:
            sys.stderr.write(f"qdel: Unknown Job Id {a}\n")
            rc = 1
            continue
        end = {"job_state": "F" if st["variant"] == "openpbs" else "C", "Exit_status": 271, "mtime": _stamp()}
        target = job.setdefault("subjobs", {}).setdefault(idx, {}) if idx else job
        if st["variant"] == "openpbs" and (target.get("job_state") or ("Q" if idx else job.get("job_state"))) \
                not in ("R", "B", "E"):
            end.pop("Exit_status")           # deleted before it ran: no exit status (the live recording's 4.head)
        target.update(end)
    return rc


def _qrls(st, args):
    rc = 0
    for a in args:
        seq, idx = _seq_of(a)
        job = st.get("jobs", {}).get(seq or "")
        if job is None or (job.get("array") and idx is None):
            sys.stderr.write(f"qrls: Unknown Job Id {a}\n")
            rc = 1
            continue
        if job.get("job_state") == "H":
            job.update(job_state="Q", Hold_Types="n")
    return rc


def main(tool, args):
    with _locked(os.environ["FAKE_PBS_STATE"]):
        path = Path(os.environ["FAKE_PBS_STATE"])
        st = json.loads(path.read_text() or "{}")
        entry = {"tool": tool, "argv": [tool, *args], "cwd": os.getcwd()}
        if tool == "qsub":
            script = next((a for a in reversed(args) if not a.startswith("-")), None)
            if script and Path(script).is_file():
                entry["script"] = Path(script).read_text()
        _log(entry)
        if tool in (st.get("fail") or {}):
            sys.stderr.write(st["fail"][tool] + "\n")
            return 1
        rc = {"qsub": _qsub, "qstat": _qstat, "qdel": _qdel, "qrls": _qrls}.get(tool, lambda s, a: 0)(st, args)
        path.write_text(json.dumps(st, indent=1))
        return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
