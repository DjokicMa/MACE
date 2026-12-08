"""Adapters for the P5-I listed-change pin (tests/data/listed_changes/P5-I-auto-local-queue.json).

Each pin case calls ``adapter(text, *args, **kwargs)`` (tests/test_listed_changes.py, in-process, so the suite
default of tests/conftest.py applies to os.environ; the env built here is the case's own):

    auto_submit     text = this machine's host name (MACE_HOSTNAME); a machine with no SLURM tools and no
                    other scheduler's on PATH, the local queue's folder in a temporary folder of its own and no
                    slurm.conf: {backend: the backend `[scheduler] backend = "auto"` takes, submit: the first
                    line `submit` prints for a job script that exits at once (the local queue only; the job
                    and its runner are waited for, at most 30 s)}
    site_check_slurm
                    the same machine: the status of `mace site check`'s SLURM item
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def _machine(tmp, host):
    tmp = Path(tmp)
    for d in ("bin", "home", "w"):
        (tmp / d).mkdir()
    (tmp / "site.toml").write_text("[scheduler.none]\ncores = 1\n")
    (tmp / "manager_stub.py").write_text("")             # the completion step: nothing to do here
    (tmp / "w" / "job.sh").write_text("#!/bin/sh\n#SBATCH -J job\n#SBATCH -o job-%j.o\nexit 0\n")
    return {"PATH": str(tmp / "bin"), "HOME": str(tmp / "home"), "USER": "tester", "MACE_HOSTNAME": host,
            "MACE_SITE_CONFIG": str(tmp / "site.toml"), "MACE_SITE_GROUP_CONFIG": "none",
            "MACE_LOCAL_QUEUE_DIR": str(tmp / "q"), "MACE_SLURM_CONF_PATHS": str(tmp / "no-slurm.conf"),
            "MACE_LOCAL_QUEUE_MANAGER": str(tmp / "manager_stub.py"), "XDG_CACHE_HOME": str(tmp / "cache")}


def _wait(qdir, timeout=30.0):
    end = time.monotonic() + timeout
    q = {}
    while time.monotonic() < end:
        p = Path(qdir) / "queue.json"
        q = json.loads(p.read_text()) if p.is_file() else {}
        if not q.get("runner") and not any(e["state"] in ("PENDING", "RUNNING") for e in q.get("jobs", [])):
            return q
        time.sleep(0.2)
    raise AssertionError(f"the local queue did not finish within {timeout} s: {q}")


def auto_submit(text):
    from mace.submission import scheduler, site
    with tempfile.TemporaryDirectory(prefix="listed_p5_i_") as tmp:
        env = _machine(tmp, text.strip())
        backend = scheduler.for_site(site.load(env), env)
        if backend.name != "none":
            return {"backend": backend.name, "submit": None}
        out = backend.submit(["sbatch", "job.sh"], str(Path(tmp) / "w"), env=env)
        _wait(env["MACE_LOCAL_QUEUE_DIR"])
        return {"backend": backend.name, "submit": (out.stdout or out.message).splitlines()[0]}


def site_check_slurm(text):
    from mace.submission import site_check
    with tempfile.TemporaryDirectory(prefix="listed_p5_i_") as tmp:
        env = _machine(tmp, text.strip())
        # sbatch=False keeps the job script's folder by design (site_check.py, `keep`): in tmp, never the system temp
        old, tempfile.tempdir = tempfile.tempdir, tmp
        try:
            items = site_check.run(env=env, sbatch=False)["items"]
        finally:
            tempfile.tempdir = old
        return next(i["status"] for i in items if i["item"] == "SLURM")


if __name__ == "__main__":                       # a manual look: python tests/listed_p5_i.py ws1.example.org
    print(auto_submit(sys.argv[1]), site_check_slurm(sys.argv[1]))
