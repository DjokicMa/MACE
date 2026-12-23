"""Job tools: submit any code's inputs through the configured scheduler, show
and cancel your jobs, workflows, and the cluster's state.

``job_submit`` and ``job_cancel`` do nothing without ``"confirm": true``;
without it they answer with exactly what they would do. They go through the
same code as the GUI: ``mace.gui.submit.selection`` picks the CLI targets
(CRYSTAL decks, or another code's inputs by ``mace submit``'s own rule), the
real ``mace submit`` submits (in the login environment, no cancel half way)
through the site's scheduler (``mace.submission.scheduler.for_site``: SLURM,
or MACE's local queue), ``mace.gui.jobs.cancel`` checks every id (yours,
queued, not a whole array, not the GUI's own job) before ``scancel``. The
finished results a submission would write again (each input's output, by its
code's ``output_for``, and the files a follow-up reads, ``restart_artifacts``)
are named in the preview and kept in File History before the run.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

CLUSTER_VIEWS = ["overview", "nodes", "quota", "limits", "reservations"]


def register(reg) -> None:
    backend = _site_backend()
    reg.tool("job_submit", _submit_description(backend),
        {"properties": {"paths": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 500,
                                  "description": "Paths of the inputs of one code, or of one folder of them"},
                        "record": {"type": "boolean", "default": True,
                                   "description": "record each job in materials.db (false: --no-track)"},
                        "track": {"type": "boolean", "default": False,
                                  "description": "the queue manager writes the job scripts and resubmits failed jobs"},
                        "progress": {"type": "string",
                                     "description": "workflow template for the next steps (implies track)"},
                        "walltime": {"type": "string", "description": "e.g. 2:00:00 or 7-00:00:00"},
                        "array": {"type": "boolean", "default": False,
                                  "description": "submit decks with equal resources as one SLURM job array"},
                        "max_running": {"type": "integer", "minimum": 1, "maximum": 10000,
                                        "description": "with array: the largest number of tasks running at once"},
                        "overwrite_sh": {"type": "boolean", "default": False,
                                         "description": "write the job scripts again from the template"},
                        "exclude_nodes": {"type": "string", "description": 'e.g. "node-042,node-050"'},
                        "use_reserve": {"type": "boolean", "default": False,
                                        "description": "untracked: submit beyond the queue budget from the reserve"},
                        "scratch": {"type": "string",
                                    "description": "Path of a scratch folder the jobs try first (`mace submit --scratch`)"},
                        "no_scratch": {"type": "boolean", "default": False,
                                       "description": "run in the input's folder, not a scratch folder (`mace "
                                                      "submit --no-scratch`); the run's files can fill that drive "
                                                      "quickly"}},
         "required": ["paths"]},
        title="Submit inputs", group="jobs", writes=True, confirm="always", open_world=True,
        previews=True)(job_submit)

    reg.tool("job_status", _status_description(backend),
        {"properties": {"job_id": {"type": "string", "description": "N or N_T for one job's detail"}}},
        title="Job status", group="jobs", open_world=True)(job_status)

    reg.tool("job_cancel", _cancel_description(backend),
        {"properties": {"job_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 200,
                                    "description": "ids of your queued or running jobs (N, or N_T for an array task)"}},
         "required": ["job_ids"]},
        title="Cancel jobs", group="jobs", writes=True, confirm="always", open_world=True,
        previews=True)(job_cancel)

    reg.tool("workflow_status", (
        "List the MACE workflows of the served folder, as mace workflow --list does, or with workflow_id one workflow's "
        "steps per material (planned, queued, running, completed, failed and more). It reads the workflow records only "
        "and changes nothing."),
        {"properties": {"workflow_id": {"type": "string",
                                        "description": "one workflow's id (default: list every workflow)"}}},
        title="Workflow status", group="jobs")(workflow_status)

    reg.tool("cluster_info", (
        "Show the SLURM cluster as mace cluster does: overview (partitions, your use and limits), nodes (free cores, "
        "memory, GPUs), quota (storage and file counts), limits (account, QOS, fairshare) or reservations. It needs "
        "SLURM on this machine and changes nothing."),
        {"properties": {"view": {"type": "string", "enum": CLUSTER_VIEWS, "default": "overview",
                                 "description": "what to show of the cluster"},
                        "partition": {"type": "string", "description": "nodes: only this partition"}}},
        title="Cluster", group="jobs", open_world=True)(cluster_info)


# ---------------------------------------------------------------- the site's scheduler in the texts
def _site_backend():
    """The site's scheduler backend here (``scheduler.for_site`` in the environment a submit gets), or None when
    the one it names cannot act here (the texts then stay SLURM's, as before)."""
    try:
        from mace.gui import submit as gsub
        from mace.submission import scheduler
        return scheduler.for_site(env=gsub.submit_env())
    except Exception:  # boundary: a tool description never fails the server; SLURM's words, as before
        return None


def _is_slurm(backend) -> bool:
    return backend is None or backend.name == "slurm"


def _cancel_command(backend) -> str:
    """The cancel command as a user types it (scancel under SLURM, PBS's qdel), or MACE's local queue, whose own
    command is internal (``scheduler.local.user_command``)."""
    if _is_slurm(backend):
        return "scancel"
    if backend.name == "none":
        return "MACE's local queue"
    from mace.submission.scheduler.local import user_command
    return user_command(backend.cancel_argv([])) or backend.label


#: job_submit's and job_cancel's safety sentence, in every scheduler's text
SAFETY = "Nothing is done without confirm: true; ask the user first."


def _queue_words(backend) -> str:
    """Where the jobs go, as the texts name it: SLURM, the site's scheduler by its label, or MACE's local queue."""
    if _is_slurm(backend):
        return "SLURM"
    return "MACE's local queue" if backend.name == "none" else backend.label


def _submit_description(backend) -> str:
    account = ", and the account line it would use" if backend is not None and backend.name == "pbs" else ""
    return ("Submit the inputs of one code (CRYSTAL .d12 or .d3 decks, Quantum ESPRESSO .pwi, LAMMPS .lmp; files of "
            f"one folder, or one folder) with mace submit to {_queue_words(backend)}. {SAFETY} Without it the tool "
            "reports the inputs, the commands and the finished results a run would overwrite (they go to File History "
            f"first){account}. Run deck_preflight on CRYSTAL decks first; record (default true) records each job in "
            "materials.db, track also resubmits failed jobs, progress plans the next steps (and implies track).")


def _status_description(backend) -> str:
    if _is_slurm(backend):
        return ("List your SLURM jobs as squeue shows them (id, name, state, elapsed, limit, nodes, cpus, reason, "
                "folder), or with job_id one job in detail (state, progress, ETA, walltime risk). It changes nothing.")
    where = "jobs in MACE's local queue" if backend.name == "none" else f"{backend.label} jobs"
    return (f"List your {where} as the GUI Jobs panel shows them (id, name, state, elapsed, limit, nodes, cpus, "
            "reason, folder), or with job_id one job's row" + (", a job that ended too, from the queue's record."
                                                                if backend.name == "none" else ".")
            + " It changes nothing.")


def _cancel_description(backend) -> str:
    how = "" if backend is not None and backend.name == "none" else f" ({_cancel_command(backend)})"
    which = "jobs in MACE's local queue" if backend is not None and backend.name == "none" else (
        f"{_queue_words(backend)} jobs")
    return (f"Cancel your queued or running {which} by id{how}. {SAFETY} Without it the tool names the jobs it "
            "would cancel and every other id with its reason: an id must be yours and queued or running, and a job "
            "array is canceled task by task, never whole.")


# ---------------------------------------------------------------- submit
def _results(sel) -> List[Path]:
    """The finished results a run of the selection writes again, where they exist: each input's output (its code's
    ``output_for``: CRYSTAL's .out, QE's .pwo, LAMMPS's .log) and, for another code, the files a follow-up reads
    (``restart_artifacts``: QE's .xml, LAMMPS's final frame and trajectory)."""
    from mace import codes
    from mace.core.run import RunHandle
    backend = codes.get(sel.code or codes.code_or_default(None))
    out: List[Path] = []
    for d in sel.decks:
        files = [Path(backend.output_for(d))]
        if sel.code:
            try:
                run = RunHandle(material_id=d.stem, code=backend.name, work_dir=str(d.parent), job_name=d.stem)
                files += [Path(a.path) for a in backend.restart_artifacts(run)]
            except Exception:  # boundary: a code's artifact list is not trusted to be total
                pass
        for f in files:
            if f.is_file() and f not in out:
                out.append(f)
    return out


def _scheduler(env):
    """(the site's scheduler backend, "") when it can submit here, else (it or None, the reason in its words)."""
    from mace.submission import scheduler
    try:
        backend = scheduler.for_site(env=env)
    except scheduler.SchedulerUnavailable as exc:
        return None, str(exc)
    ok, why = backend.available(env)
    return backend, ("" if ok else why)


def _where(backend) -> str:
    if backend is None:
        return "with mace submit"
    if backend.name == "none":
        return "to MACE's local queue"
    return f"to {backend.label}"


def _input_suffixes() -> List[str]:
    """The input suffixes ``job_submit`` takes: CRYSTAL's decks, then each other code's inputs (its capability
    record), in the registry's order."""
    from mace import codes
    from mace.gui.submit import DECK_SUFFIXES
    out = list(DECK_SUFFIXES)
    for name in codes.names():
        try:
            suffixes = codes.get(name).capabilities.input_suffixes.values()
        except Exception:  # boundary: a code that is not available here takes no input
            continue
        for s in suffixes:
            if s not in out:
                out.append(s)
    return out


def _one_code(paths: List[Path]) -> None:
    """ValueError for a file no code takes as its input, and for the inputs of two codes in one call (the codes
    of the files compared with each other: a deck by its suffix, any other file by the code that claims it)."""
    from mace import codes
    from mace.gui.submit import DECK_SUFFIXES
    found = set()
    for f in paths:
        if not f.is_file():
            continue
        backend = codes.get(codes.code_or_default(None)) if f.suffix in DECK_SUFFIXES else codes.for_input(f)
        if backend is None:
            raise ValueError(f"{f.name} is not an input ({', '.join(_input_suffixes())})")
        found.add(backend.name)
    if len(found) > 1:
        raise ValueError("Submit the inputs of one code per call")


def job_submit(ctx, args):
    from mace.gui import submit as gsub
    paths = [ctx.path(x) for x in args["paths"]]
    _one_code(paths)
    try:
        sel = gsub.selection(ctx.root if ctx.inside(paths[0]) else paths[0].parent, paths)
    except Exception as exc:
        raise ValueError(str(exc))
    if sel.mixed:
        raise ValueError("this folder has .d12 and .d3 decks: pass the decks to submit as files")
    flags: List[str] = []
    if args.get("track"):
        flags.append("--track")
    elif args.get("record") is False and not args.get("progress"):
        flags.append("--no-track")
    if args.get("progress"):
        flags += ["--progress", str(args["progress"])]
    if args.get("walltime"):
        if not gsub.WALLTIME_RE.match(str(args["walltime"]).strip()):          # the Submit dialog's check
            raise ValueError("walltime: a SLURM time such as 30, 2:00:00, 1-00 or 1-00:00:00")
        flags += ["--walltime", str(args["walltime"])]
    if args.get("array"):
        if not sel.folder:
            raise ValueError("job arrays are submitted from a folder: pass the folder")
        flags.append("--array")
        if args.get("max_running"):
            flags += ["--max-running", str(int(args["max_running"]))]
    elif args.get("max_running"):
        raise ValueError("max_running goes with array")
    if args.get("overwrite_sh"):
        flags.append("--overwrite-sh")
    if args.get("exclude_nodes"):
        flags += ["--exclude-nodes", str(args["exclude_nodes"])]
    if args.get("use_reserve"):
        flags.append("--yes")
    try:                                   # the dialog's rules: not with scratch or track, nor for an input that
        scratch = gsub._scratch({"scratch": args.get("scratch")}, sel.cwd)        # cannot take it
        no_scratch = gsub._no_scratch({"no_scratch": args.get("no_scratch")}, sel, scratch,
                                      tracked=bool(args.get("track") or args.get("progress")))
    except gsub.SubmitError as exc:
        raise ValueError(str(exc))
    if no_scratch:
        flags.append("--no-scratch")
    elif scratch:
        flags += ["--scratch", scratch]
    commands = [["submit", t, *flags] for t in sel.targets]
    outs = _results(sel)
    scripts = [d.with_suffix(".sh") for d in sel.decks if d.with_suffix(".sh").exists()]
    env = gsub.submit_env()
    backend, why = _scheduler(env)
    preview = {"folder": ctx.show(sel.cwd), "decks": [ctx.show(d) for d in sel.decks],
               "code": sel.code or "crystal",
               "commands": ["mace " + " ".join(c) for c in commands],
               "existing_outputs_overwritten": [ctx.show(o) for o in outs],
               "existing_job_scripts": [ctx.show(s) for s in scripts] if not args.get("overwrite_sh") else [],
               "scheduler": backend.name if backend is not None else None, "scheduler_available": not why,
               "slurm_available": not why and getattr(backend, "name", "") == "slurm"}
    if why:
        preview["scheduler_note"] = why
    if scripts and not args.get("overwrite_sh") and not args.get("progress"):
        from mace.queue import trust
        from mace.submission.job_script_age import lost_nothing_written_again
        # as mace submit treats them without a terminal
        found = trust.unwritten_scripts([s for s in scripts if not lost_nothing_written_again(s)], sel.cwd)
        refused = {**found["ask"], **found["refused"]}
        if refused:
            folder, those = next(iter(refused.items()))
            preview["job_scripts_refused"] = trust.scripts_refusal(folder, those).replace("--overwrite-sh", "overwrite_sh")
        elif found["named"]:
            preview["job_scripts_note"] = trust.named_line(found["named"]).replace("--overwrite-sh", "overwrite_sh")
    if no_scratch:
        from mace.submission import local_run
        preview["no_scratch_warning"] = local_run.NO_SCRATCH_WARNING
    if getattr(backend, "name", "") == "pbs":
        from mace.submission import site
        preview["account"] = site.account_summary(env)
    n = len(sel.decks)
    noun = "input" if sel.code else "deck"
    action = f"submit {n} {noun}{'s' if n != 1 else ''} {_where(None if why else backend)}"
    if outs:
        action += f" (overwriting {len(outs)} existing output{'s' if len(outs) != 1 else ''})"
    if not ctx.confirmed:
        ctx.require_confirm(action, preview)
    if ctx.config.read_only:
        raise ValueError("the server runs with --read-only")
    if why:
        raise ValueError(why)
    if preview.get("job_scripts_refused"):          # before the history and the command: nothing is left behind
        raise ValueError(preview["job_scripts_refused"])
    from mace.gui import clirun, history
    if outs:
        if history.root() is None:
            history.configure(ctx.root)
        history.snapshot(outs, "Submit (mace mcp) overwrote this result", route="mcp", kind="output")
    results = []
    for argv in commands:
        r = clirun.run(gsub.mace_argv(*argv), sel.cwd, ctx=None, timeout=1800, env=env, cancelable=False)
        results.append({"command": "mace " + " ".join(argv), "exit_code": r.returncode,
                        "job_ids": _job_ids(r.log), "log": r.log[-6000:]})
    ok = all(x["exit_code"] == 0 for x in results)
    return {"submitted": ok, "results": results, **preview,
            "next": "job_status (and output_summary once a run writes its output)"}


def _job_ids(log: str) -> List[str]:
    """The job ids ``mace submit`` printed: the scheduler's "Submitted batch job N", or its own
    "Submitted successfully (job N)"."""
    import re
    found = re.findall(r"Submitted batch job (\d+)", log or "") + \
        re.findall(r"Submitted successfully \(job (\d+)\)", log or "")
    return sorted(set(found), key=int)


# ---------------------------------------------------------------- status / cancel
def job_status(ctx, args):
    backend = _site_backend()
    if not _is_slurm(backend):
        return _status_other(ctx, args, backend)
    if args.get("job_id"):
        r = ctx.run_cli(["cluster", "job", str(args["job_id"]), "--json"], timeout=120)
        if r["code"] == 3:
            return {"slurm": False, "note": (r["stderr"] or r["stdout"]).strip()}
        if r["code"] == 4:
            raise ValueError((r["stderr"] or r["stdout"]).strip() or f"job {args['job_id']} not found or not yours")
        if r["code"] != 0:
            raise ValueError((r["stderr"] or r["stdout"]).strip()[-3000:])
        return json.loads(r["stdout"])
    from mace.gui import jobs as gjobs, submit as gsub
    import subprocess
    env = gsub.submit_env()
    squeue = gsub.which("squeue", env)
    if not squeue:
        return {"slurm": False, "jobs": [], "note": "no SLURM on this machine (squeue not found)"}
    try:
        r = subprocess.run([squeue, "-h", "-r", "-u", gjobs.user(), "-o", gjobs.SQUEUE_FORMAT], env=env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"squeue failed: {exc}")
    if r.returncode != 0:
        raise ValueError(f"squeue failed: {r.stderr.strip()[:500]}")
    rows = gjobs.parse_squeue(r.stdout)
    for row in rows:
        if row.get("workdir"):
            row["workdir"] = ctx.show(row["workdir"]) if ctx.inside(Path(row["workdir"])) else row["workdir"]
    states: Dict[str, int] = {}
    for row in rows:
        states[row.get("state", "")] = states.get(row.get("state", ""), 0) + 1
    return {"slurm": True, "user": gjobs.user(), "count": len(rows), "states": states, "jobs": rows}


def _status_other(ctx, args, backend):
    """``job_status`` on a scheduler other than SLURM: the GUI Jobs panel's rows (``mace.gui.jobs.OwnJobs``, read
    now); one job from those rows, or, in MACE's local queue, from its record of the job (an ended one too)."""
    from mace.gui import jobs as gjobs
    own = gjobs.OwnJobs()
    rows, _ = own.get(fresh="force")
    if not own.ok:
        raise ValueError(f"{backend.label}: the job list could not be read ({own.error or 'no answer'})")
    rows = [dict(r) for r in rows]
    for row in rows:
        if row.get("workdir"):
            row["workdir"] = ctx.show(row["workdir"]) if ctx.inside(Path(row["workdir"])) else row["workdir"]
    if args.get("job_id"):
        jid = str(args["job_id"]).strip()
        hit = [r for r in rows if r.get("id") == jid]
        if not hit and backend.name == "none":
            from mace.gui.submit import submit_env
            from mace.submission.scheduler import local
            hit = [gjobs._from_shared(r) for r in local.list_rows(submit_env(), everything=True, ids=[jid])
                   if str(r.get("id")) == jid]
            for row in hit:
                if row.get("workdir") and ctx.inside(Path(row["workdir"])):
                    row["workdir"] = ctx.show(row["workdir"])
        if not hit:
            raise ValueError(f"job {jid} not found or not yours")
        return {"slurm": False, "scheduler": backend.name, "job": hit[0]}
    states: Dict[str, int] = {}
    for row in rows:
        states[row.get("state", "")] = states.get(row.get("state", ""), 0) + 1
    return {"slurm": False, "scheduler": backend.name, "user": gjobs.user(), "count": len(rows), "states": states,
            "jobs": rows}


def job_cancel(ctx, args):
    ids = [str(x).strip() for x in args["job_ids"]]
    from mace.gui import jobs as gjobs
    if not ctx.confirmed:
        # the preview names only the jobs Cancel may act on (the owner check alone: nothing is canceled), and every
        # other id with its reason in the owner check's own words
        allowed, refused = gjobs.owned(ctx.root, ids)
        what = (f"job{'s' if len(allowed) != 1 else ''} {', '.join(allowed)}" if allowed else "no job")
        ctx.require_confirm(f"cancel {what} ({_cancel_command(_site_backend())})",
                            {"job_ids": allowed, "refused": refused,
                             "checks": "each id must be yours and queued or running; arrays by task only"})
    if ctx.config.read_only:
        raise ValueError("the server runs with --read-only")
    return gjobs.cancel(ctx.root, ids)


# ---------------------------------------------------------------- workflows / cluster
def workflow_status(ctx, args):
    wid = args.get("workflow_id")
    argv = ["workflow", "--status", str(wid), "--json"] if wid else ["workflow", "--list", "--json"]
    r = ctx.run_cli(argv, cwd=ctx.root, timeout=180)
    try:
        data = json.loads(r["stdout"])
    except json.JSONDecodeError:
        raise ValueError((r["stderr"] or r["stdout"]).strip()[-3000:] or "mace workflow gave no JSON")
    if r["code"] != 0 and isinstance(data, dict):
        # a refusal (an unknown id) answers as an error, its sentence first (S-34); the document comes with it
        from ..context import ToolError
        if not data.get("error"):
            data["exit_code"] = r["code"]
        last = (r["stderr"] or "").strip().splitlines()
        said = data.get("error") or (last[-1] if last else f"mace workflow ended with status {r['code']}")
        raise ToolError(str(said), data)
    return data


def cluster_info(ctx, args):
    view = args.get("view") or "overview"
    argv = ["cluster", view, "--json"]
    if args.get("partition"):
        if view != "nodes":
            raise ValueError("partition goes with view nodes")
        argv += ["--partition", str(args["partition"])]
    r = ctx.run_cli(argv, timeout=180)
    if r["code"] == 3:
        return {"slurm": False, "note": (r["stderr"] or r["stdout"]).strip()}
    try:
        return json.loads(r["stdout"])
    except json.JSONDecodeError:
        raise ValueError((r["stderr"] or r["stdout"]).strip()[-3000:] or f"mace cluster {view} gave no JSON")
