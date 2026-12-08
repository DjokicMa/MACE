"""The ``none`` backend (decision 52): no job manager, MACE's own local queue
(``mace.submission.scheduler.local``) under a core limit, ``[scheduler.none]
cores``.

``available(env)`` is false on a login or gateway node, where ``auto`` keeps
SLURM's messages and an explicit ``none`` is refused (``LOGIN_REASON``): a
``local_run.gateway_reason`` host, another job scheduler's tools on ``PATH``
(qsub, qstat, bsub; sinfo when sbatch, squeue and scontrol are not all there,
since beside them it is SLURM's own), a host whose short name starts with
``login``, or a SLURM configuration without loaded tools (``SLURM_CONF`` set, or
``/etc/slurm/slurm.conf``; ``MACE_SLURM_CONF_PATHS``, ``os.pathsep``-separated,
replaces the probed paths, a test override like ``MACE_HOSTNAME``). It is false
first when the queue folder cannot be written (``REASON``); it creates nothing.

The members: directives always come from the SLURM form (K2), so the two
directive members are the ``slurm`` backend's; submit queues the script
(an sbatch command line: ``--hold``, ``--array``, ``--job-name``); the queue
reads, cancel and release are ``local.py``'s commands, whose output only this
backend's parsers read. ``accounting_argv(user, [], fields)`` lists every entry
still in the queue file (ended ones stay seven days); the rows always carry
every ``reader.SQUEUE_FIELDS`` / ``SACCT_FIELDS`` key, whatever format or
fields the caller passed. Every MACE import is function-local (stdlib only at
module level).
"""
from __future__ import annotations

import os
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mace.submission.scheduler.base import Scheduler

# one plain sentence each (CODES R-1: lint_reason; no "[...]", which Rich reads as markup)
# REASON's {folder}: the queue folder (local.queue_dir), as the environment gives it
REASON = "MACE's local queue cannot write its folder on this machine ({folder}): use mace run to run here"
LOGIN_REASON = ("This is a login node ({reason}): MACE's local queue does not run jobs here; submit from a node "
                "with SLURM, or use your own machine")
# another job scheduler's tools: this machine is a cluster node (Q-I1 (c))
OTHER_TOOLS = ("qsub", "qstat", "bsub", "sinfo")
SLURM_CONF_PATHS = ("/etc/slurm/slurm.conf",)


def login_reason(env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Why this machine counts as a login or gateway node (Q-I1 (c)), or None."""
    env = os.environ if env is None else env
    from mace.submission import site
    from mace.submission.local_run import gateway_reason
    short, full = site.host_names(env)
    why = gateway_reason(env, full)
    if why:
        return why
    path = env.get("PATH", os.defpath)
    from mace.submission.scheduler.slurm import TOOLS
    slurm_here = all(shutil.which(t, path=path) for t in TOOLS)
    for tool in OTHER_TOOLS:
        # sinfo beside sbatch, squeue and scontrol is SLURM's own: an explicit none may run there
        if tool == "sinfo" and slurm_here:
            continue
        if shutil.which(tool, path=path):
            return f"{tool} is on PATH"
    if short.startswith("login"):
        return f"the host is {full}"
    if env.get("SLURM_CONF"):
        return "SLURM_CONF is set"
    probe = env.get("MACE_SLURM_CONF_PATHS")
    for p in (probe.split(os.pathsep) if probe is not None else SLURM_CONF_PATHS):
        if p and os.path.exists(p):
            return f"{p} exists"
    return None


def _local():
    from mace.submission.scheduler import local
    return local


class NoneScheduler(Scheduler):
    name = "none"
    label = "no scheduler (this machine)"
    directive = ""
    preview = "local"

    def available(self, env: Optional[Dict[str, str]] = None) -> Tuple[bool, str]:
        env = os.environ if env is None else env
        # the folder first: the test suite's default (a folder below os.devnull) gives REASON on every machine
        if not _local().usable(env):
            return False, REASON.format(folder=_local().queue_dir(env))
        why = login_reason(env)
        if why:
            return False, LOGIN_REASON.format(reason=why)
        return True, ""

    # ------------------------------------------------------------------ directives (the SLURM form, K2)
    def rewrite_directives(self, *a, **kw):
        from mace.submission import scheduler
        return scheduler.get("slurm").rewrite_directives(*a, **kw)

    def rewrite_job_size(self, *a, **kw):
        from mace.submission import scheduler
        return scheduler.get("slurm").rewrite_job_size(*a, **kw)

    # ------------------------------------------------------------------ submit
    def submit(self, argv: Sequence[str], cwd: str, quiet: bool = True, env: Optional[Dict[str, str]] = None,
               **kw):
        """Queue the script of ``argv`` (a mace.queue.budget.Outcome; never held)."""
        from mace.queue.budget import Outcome
        rc, out, err = _local().submit(argv, cwd, env)
        if rc != 0:
            return Outcome("failed", message=err.strip(), stdout=out, stderr=err, returncode=rc)
        from mace.queue.slurm_ids import note_submission
        note_submission()
        return Outcome("submitted", job_id=self.parse_job_id(out), stdout=out, stderr=err)

    def submit_array(self, *args, untracked: bool = False, **kw):
        """job_array.submit_prepared (tracked) or submit_untracked_arrays, as for slurm: the
        backend switch is inside job_array.py."""
        from mace.submission import job_array
        if untracked:
            return job_array.submit_untracked_arrays(*args, **kw)
        return job_array.submit_prepared(*args, **kw)

    def parse_job_id(self, stdout: str) -> Optional[str]:
        from mace.queue.budget import SUBMITTED_RE
        m = SUBMITTED_RE.search(stdout or "")
        return m.group(1) if m else None

    # ------------------------------------------------------------------ queue reads
    def own_jobs_argv(self, user: str, fmt: str) -> List[str]:
        return _local().argv("list")

    def accounting_argv(self, user: str, ids: Sequence[str], fields: Sequence[str]) -> List[str]:
        return _local().argv("acct", *ids)

    def parse_own_jobs(self, text: str) -> List[Dict[str, Any]]:
        return _local().parse_rows(text)

    def parse_accounting(self, text: str) -> Dict[str, Dict[str, Any]]:
        return _local().parse_acct(text)

    # ------------------------------------------------------------------ actions
    def state_argv(self, job_id: str) -> List[str]:
        return _local().argv("state", job_id)

    def cancel_argv(self, ids: Sequence[str]) -> List[str]:
        return _local().argv("cancel", *ids)

    def release_argv(self, ids: Sequence[str]) -> List[str]:
        return _local().argv("release", *ids)
