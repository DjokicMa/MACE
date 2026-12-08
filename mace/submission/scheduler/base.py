"""The scheduler protocol (decision 51; contracts/CODES.md §14).

A backend names what MACE asks a job scheduler: the job script's directives,
submit, array submit, the user's own jobs, accounting, a job's state, cancel
and release, and the job id a submit prints. Its members build argv lists and
parse text; every caller keeps its own runner (the queue budget for submit,
the Cluster view's cached reader, the GUI's runner), so timing, caching and
environment stay the caller's. Stdlib only at module level.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

# the members every backend has, in this order (the registry checks a new backend against it)
MEMBERS = ("name", "label", "directive", "available", "rewrite_directives", "rewrite_job_size", "submit",
           "submit_array", "own_jobs_argv", "accounting_argv", "state_argv", "cancel_argv", "release_argv",
           "parse_job_id", "parse_own_jobs", "parse_accounting")


class SchedulerUnavailable(RuntimeError):
    """The site's [scheduler] backend cannot act on this machine; the message says why."""


class Scheduler:
    """The protocol: a backend overrides every member it supports."""
    name: str = ""
    label: str = ""
    directive: str = ""
    #: how a preview (GUI Submit's, the workflow builder's) keeps this backend from running the jobs it shows:
    #: "shim" (SLURM's recording shim), "recorded" (recording launchers for ``preview_launchers``; reads pass
    #: through), "local" (MACE's local queue: a queue folder the preview cannot write); "" (the default): no
    #: preview, the person is sent to ``mace submit --nosubmit``
    preview: str = ""
    #: the state-changing commands a "recorded" preview puts recording launchers in front of
    preview_launchers: Tuple[str, ...] = ()

    def available(self, env: Optional[Dict[str, str]] = None) -> Tuple[bool, str]:
        """(usable here, the reason when not)."""
        raise NotImplementedError("available")

    def spec_resource_refusal(self, step: str, key: str) -> Optional[str]:
        """Why a workflow spec step's ``resources.<key>`` has no form in this backend's job scripts (the spec is
        refused when it is read), or None: every key is written."""
        return None

    def rewrite_directives(self, lines: List[str], *, kind: str, site: Any, node_features_on: bool,
                           changes: List[str], notes: List[str]) -> None:
        """A generator's account, partition and qos/constraint/extra directive lines, in place."""
        raise NotImplementedError("rewrite_directives")

    def rewrite_job_size(self, lines: List[str], *, rset: Dict[str, Any], lit: Dict[str, str],
                         owned: Sequence[str], changes: List[str]) -> None:
        """A generator's job-size and memory directive lines, in place."""
        raise NotImplementedError("rewrite_job_size")

    def render_header(self, lines: List[str], *, kind: str, site: Any, changes: List[str],
                      notes: List[str]) -> None:
        """The finished SLURM-form header of a generator as this backend's, in place (site.customize_generator_text's
        last step; it raises only SiteConfigError). A backend whose jobs read the SLURM form: nothing."""
        return None

    def submit(self, argv: Sequence[str], cwd: str, **kw):
        """Submit one job script (a mace.queue.budget.Outcome)."""
        raise NotImplementedError("submit")

    def submit_array(self, *args, **kw):
        """Submit job arrays (mace.submission.job_array)."""
        raise NotImplementedError("submit_array")

    def own_jobs_argv(self, user: str, fmt: str) -> List[str]:
        raise NotImplementedError("own_jobs_argv")

    def accounting_argv(self, user: str, ids: Sequence[str], fields: Sequence[str]) -> List[str]:
        raise NotImplementedError("accounting_argv")

    def state_argv(self, job_id: str) -> List[str]:
        raise NotImplementedError("state_argv")

    def cancel_argv(self, ids: Sequence[str]) -> List[str]:
        raise NotImplementedError("cancel_argv")

    def release_argv(self, ids: Sequence[str]) -> List[str]:
        raise NotImplementedError("release_argv")

    def parse_job_id(self, stdout: str) -> Optional[str]:
        raise NotImplementedError("parse_job_id")

    def valid_job_id(self, text: str) -> bool:
        """Whether ``text`` is a job id as this backend prints it (SLURM's: mace.queue.slurm_ids.valid_job_id)."""
        from mace.queue.slurm_ids import valid_job_id
        return valid_job_id(text)

    def parse_own_jobs(self, text: str) -> List[Dict[str, Any]]:
        raise NotImplementedError("parse_own_jobs")

    def parse_accounting(self, text: str) -> Dict[str, Dict[str, Any]]:
        raise NotImplementedError("parse_accounting")
