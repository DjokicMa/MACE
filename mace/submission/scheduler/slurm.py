"""The ``slurm`` backend: the SLURM code MACE had before the interface,
moved here unchanged (decision 51: every rendered SLURM script and command
byte-identical; contracts/CODES.md §14 K1).

The directive members are ``site.customize_generator_text``'s #SBATCH
blocks; submit is the queue budget's ``budget.sbatch`` (the one submit owner,
P5-C) and the job id its ``SUBMITTED_RE``; the queue reads and the GUI's
actions return the argv lists ``cluster/reader.py`` and ``gui/jobs.py``
built, run by their own runners; the parsers are ``reader``'s. Every MACE
import is function-local (stdlib only at module level).
"""
from __future__ import annotations

import os
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mace.submission.scheduler.base import Scheduler

# the tools `mace site check` looks for (site_check.py, item "SLURM")
TOOLS = ("sbatch", "squeue", "scontrol")


class SlurmScheduler(Scheduler):
    name = "slurm"
    label = "SLURM"
    directive = "#SBATCH"
    preview = "shim"

    def available(self, env: Optional[Dict[str, str]] = None) -> Tuple[bool, str]:
        env = os.environ if env is None else env
        missing = [t for t in TOOLS if not shutil.which(t, path=env.get("PATH", os.defpath))]
        if missing:
            return False, f"SLURM's {', '.join(missing)} not found on PATH"
        return True, ""

    # ------------------------------------------------------------------ directives
    def rewrite_directives(self, lines: List[str], *, kind: str, site: Any, node_features_on: bool,
                           changes: List[str], notes: List[str]) -> None:
        """The account, partition and [slurm] qos/constraint/extra (and, when
        ``node_features_on``, [crystal] node_features) #SBATCH lines of a
        generator, in place (site.customize_generator_text's first block)."""
        from mace.submission.site import ACCOUNT_MARKER
        if any(l.startswith("echo '#PBS ") for l in lines):
            return                       # rendered for PBS already (scheduler/pbs.py): its directives are written
        # account: the templates carry the marker (a comment); an account goes right after it, unless the
        # generator already names one (MACE's -i copy wrote the answer there); no account: nothing to write, the
        # marker reaches no job script (brief section 8.5)
        marker = next((i for i, l in enumerate(lines) if l.rstrip() == ACCOUNT_MARKER), None)
        has_line = any(l.startswith("echo '#SBATCH -A ") for l in lines)
        if site.account and marker is not None and not has_line:
            lines.insert(marker + 1, f"echo '#SBATCH -A {site.account}' >> $1.sh")
            changes.append(f"account {site.account}")
        elif site.account and not has_line:
            notes.append("the #SBATCH -A line was not found; left as written")
        # partition: after the account line, else after the marker, else after --ntasks (no account line and
        # no marker: an editor's copy); a generator without either keeps its lines
        if site.partition:
            p_line = f"echo '#SBATCH -p {site.partition}' >> $1.sh"
            a_idx = next((i for i, l in enumerate(lines) if l.startswith("echo '#SBATCH -A ")), None)
            m_idx = next((i for i, l in enumerate(lines) if l.rstrip() == ACCOUNT_MARKER), None)
            n_idx = next((i for i, l in enumerate(lines) if l.startswith("echo '#SBATCH --ntasks=")), None)
            at = next((i + 1 for i in (a_idx, m_idx, n_idx) if i is not None), None)
            if any(l.rstrip() == p_line for l in lines):
                pass
            elif at is not None:
                lines.insert(at, p_line)
                changes.append(f"partition {site.partition}")
            else:
                notes.append("no #SBATCH -A line to put the partition after; left as written")
        # [slurm] qos, constraint, extra: right after -p (or -A, or the marker); [crystal] node_features
        # is these CRYSTAL jobs' --constraint (load() refuses it with [slurm] constraint)
        wanted = ([f"echo '#SBATCH --qos={site.qos}' >> $1.sh"] if site.qos else []) \
            + ([f"echo '#SBATCH --constraint={site.constraint}' >> $1.sh"] if site.constraint else []) \
            + ([f"echo '#SBATCH --constraint={site.node_features}' >> $1.sh"]
               if site.node_features and node_features_on else []) \
            + [f"echo '#SBATCH {item}' >> $1.sh" for item in site.extra]
        missing = [w for w in wanted if not any(l.rstrip() == w for l in lines)]
        if missing:
            anchor = None
            for i, l in enumerate(lines):
                if l.startswith("echo '#SBATCH -p ") or l.startswith("echo '#SBATCH -A ") or l.rstrip() in wanted \
                        or l.rstrip() == ACCOUNT_MARKER:
                    anchor = i + 1
            if anchor is None:           # no -A line (an editor dropped it): where it would be, after --ntasks
                anchor = next((i + 1 for i, l in enumerate(lines) if l.startswith("echo '#SBATCH --ntasks=")), None)
            if anchor is None:
                notes.append("no #SBATCH -A line to put qos/constraint/extra after; left as written")
            else:
                for w in missing:
                    lines.insert(anchor, w)
                    anchor += 1
                changes.append("directives " + " ".join(w.split("'")[1][len("#SBATCH "):] for w in missing))

    def rewrite_job_size(self, lines: List[str], *, rset: Dict[str, Any], lit: Dict[str, str],
                         owned: Sequence[str], changes: List[str]) -> None:
        """The CRYSTAL job-size and memory #SBATCH lines (``lit``: the template's
        default lines; empty for another code), in place."""
        done = []
        for key, fmt in (("cpus_per_task", "echo '#SBATCH --cpus-per-task={}' >> $1.sh"),
                         ("ntasks", "echo '#SBATCH --ntasks={}' >> $1.sh"), ("nodes", "echo '#SBATCH -N {}' >> $1.sh")):
            if key in rset and key not in owned and key in lit:
                for i, l in enumerate(lines):
                    if l.rstrip() == lit[key] and fmt.format(rset[key]) != lit[key]:
                        lines[i] = fmt.format(rset[key])
                        done.append(fmt.format(rset[key]).split("'")[1][len("#SBATCH "):])
        if "mem_form" in rset and "memory" not in owned and "memory" in lit:
            flag = "--mem" if rset["mem_form"] == "mem" else "--mem-per-cpu"
            new_line = f"echo '#SBATCH {flag}={rset['mem']}' >> $1.sh"
            for i, l in enumerate(lines):
                if l.rstrip() == lit["memory"] and new_line != lit["memory"]:
                    lines[i] = new_line
                    done.append(f"{flag}={rset['mem']}")
        if done:
            changes.append("resources " + " ".join(done))

    # ------------------------------------------------------------------ submit
    def submit(self, argv: Sequence[str], cwd: str, quiet: bool = True, **kw):
        """sbatch through the queue budget (mace.queue.budget.sbatch); a job
        that does not fit is listed for the reserve question."""
        from mace.queue import budget
        out = budget.sbatch(argv, cwd, quiet=quiet, **kw)
        if out.held:
            budget.note_unsubmitted(argv[-1], cwd, argv)
        return out

    def submit_array(self, *args, untracked: bool = False, **kw):
        """job_array.submit_prepared (tracked) or submit_untracked_arrays."""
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
        return ["squeue", "-h", "-r", "-u", user, "-o", fmt]

    def accounting_argv(self, user: str, ids: Sequence[str], fields: Sequence[str]) -> List[str]:
        return ["sacct", "-u", user, "-j", ",".join(ids), "-P", "-n", "-o", ",".join(fields)]

    def parse_own_jobs(self, text: str) -> List[Dict[str, Any]]:
        from mace.cluster import reader
        return reader.parse_squeue(text)

    def parse_accounting(self, text: str) -> Dict[str, Dict[str, Any]]:
        from mace.cluster import reader
        return reader.parse_sacct(text)

    # ------------------------------------------------------------------ actions (the GUI's Jobs panel)
    def state_argv(self, job_id: str) -> List[str]:
        return ["sacct", "-n", "-P", "-X", "-j", job_id, "-o", "State"]

    def cancel_argv(self, ids: Sequence[str]) -> List[str]:
        return ["scancel", *ids]

    def release_argv(self, ids: Sequence[str]) -> List[str]:
        return ["scontrol", "release", *ids]
