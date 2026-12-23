"""Submit from the GUI (PLAN_submit T1-T4): the CLI's own ``mace submit`` /
``mace run``, previewed exactly, then run once on a click.

* **The GUI never submits on its own.** The run route needs a fresh, unused
  preview id whose inputs have not changed since (HMAC over the argv, the
  stdin, the folder, its generation, the decks and job scripts, the state of
  each deck's .out/.f9, the queued rows, the site settings and the CRYSTAL
  module they resolve to). Conflicts (a finished .out or a .f9 the job would
  replace, a deck already queued, an account that is not the user's) each
  need their own tick.
* **Preview == submit.** The preview runs the same argv in a staged copy of
  the folder with ``slurm_preview_shim`` first on PATH: read-only SLURM
  queries reach the real cluster, every state change is recorded instead.
  What the preview shows as written is the copy's before/after listing, never
  fixed text. After the real run the job scripts are compared with the
  preview's (normalized); a difference is reported.
* **GUI route == manual CLI route.** The real run is the argv a user types
  (``cd <folder> && mace submit ...``), in that folder, with the environment
  ``mace gui`` was started with (no nice, no thread caps, no GUI variables),
  so ``sbatch --export=ALL`` gives the job what a shell gives it.
* A submit cannot be stopped halfway (no cancel, no time limit); a local
  ``mace run`` stops with one SIGTERM and its own grace period.

Optional pieces of other areas are used when present (they land at the
merge): ``history`` (File History before any write), ``dbsafety`` (the
database backup), ``dbwriters`` (one GUI writer per database) and
``livefile`` (an .out still being written counts as "ongoing").
"""
from __future__ import annotations

import contextlib
import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import shlex
import shutil
import socket
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mace.queue import trust

from . import clirun
from . import slurm_preview_shim as shim
from .childenv import login_env

PREVIEW_TTL_S = 900.0
AUTO_PREVIEW_MAX = 20                  # above this many decks the preview is explicit (Update Preview)
STAGE_CAP = 2 << 30
PREVIEW_TIMEOUT_S = 300.0
# sbatch --time's forms: M, M:S, H:M:S, D-H, D-H:M, D-H:M:S (a typo such as
# 0:10:000:10:00 is refused here, before mace submit records the decks)
WALLTIME_RE = re.compile(r"^(?=.{1,20}$)(?:\d+-\d+(?::\d{1,2}){0,2}|\d+(?::\d{1,2}){0,2})$")
TIMEOUT_RE = re.compile(r"^[0-9hms:]{1,12}$")
EXCLUDE_NODES_RE = re.compile(r"^[A-Za-z0-9,\-\[\]]{1,512}$")
EXCLUDE_TYPE_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
DECK_SUFFIXES = (".d12", ".d3")
SLURM_TOOLS = ("sbatch", "squeue", "scancel", "sacct", "scontrol", "sinfo", "sacctmgr")
# held: recorded and waiting for a queue slot (mace/queue/budget.py), submitted by MACE later
QUEUED_STATES = ("submitted", "pending", "running", "queued", "held")
NO_PREVIEW_TEMPLATES = ("custom", "interactive")
JOB_ID_RE = re.compile(r"Submitted batch job (\d+)")
IDS_LINE_RE = re.compile(r"(?:Job ID\(s\)|Submitted \d+ job\(s\)):\s*(.+)")
TASK_ID_RE = re.compile(r"\b(\d+(?:_\d+)?)\b")


class SubmitError(ValueError):
    """A request the dialog must correct (HTTP 400)."""


class SubmitConflict(Exception):
    """The preview no longer holds, or a tick is missing (HTTP 409)."""

    def __init__(self, message: str, **details):
        super().__init__(message)
        self.details = details


# ------------------------------------------------------------------ environment
def submit_env(base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The environment a shell user who typed ``mace gui`` had: the login
    environment minus the GUI's own variables (MACE_GUI_*), minus fake-SLURM
    test variables unless the test hooks are on, and, inside a SLURM
    allocation (``mace gui connect --slurm``), without the allocation's
    SLURM_* variables (SLURM_CONF stays). Nothing is added."""
    env = dict(login_env() if base is None else base)
    hooks = env.get("MACE_GUI_TEST_HOOKS") == "1" or os.environ.get("MACE_GUI_TEST_HOOKS") == "1"
    for k in list(env):
        if k.startswith("MACE_GUI_"):
            env.pop(k)
        elif k.startswith("FAKE_SLURM_") and not hooks:
            env.pop(k)
    from mace.queue.slurm_ids import outside_allocation_env
    return outside_allocation_env(env)


def local_env(base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Run on This Node's environment: the login environment minus the GUI's
    own variables, with the allocation's SLURM_* kept (``mace run`` refuses
    to run inside a SLURM job, by its own words)."""
    env = dict(login_env() if base is None else base)
    hooks = env.get("MACE_GUI_TEST_HOOKS") == "1" or os.environ.get("MACE_GUI_TEST_HOOKS") == "1"
    return {k: v for k, v in env.items()
            if not k.startswith("MACE_GUI_") and (hooks or not k.startswith("FAKE_SLURM_"))}


def which(tool: str, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    env = submit_env() if env is None else env
    return shutil.which(tool, path=env.get("PATH", os.defpath))


def mace_argv(*args: str) -> List[str]:
    """``mace_cli args`` as the CLI child; no --no-banner (it would export
    MACE_NO_BANNER into the job, which a shell submit does not)."""
    return [sys.executable, str(clirun.MACE_CLI), *args]


# ------------------------------------------------------------------ selection
@dataclass
class Selection:
    cwd: Path                          # the real folder the CLI runs in
    targets: List[str]                 # one CLI target per command, relative to cwd
    decks: List[Path]                  # every deck the commands may submit
    folder: bool                       # the target is a folder (job arrays need one)
    mixed: bool = False                # a folder with .d12 and .d3 decks
    code: Optional[str] = None         # another code's inputs (claimed by content): the CLI's own rules apply


def _rel(root: Path, p: Path) -> str:
    r = p.relative_to(root).as_posix()
    return "" if r == "." else r


def path_ok(p: Path) -> bool:
    """The job scripts use $DIR/$JOB unquoted: only plain names can run."""
    from mace.submission.local_run import PATH_OK
    return bool(PATH_OK.match(str(p)))


def selection(root: Path, paths: Sequence[Path]) -> Selection:
    """The CLI's target(s) for these files/folders (resolved, inside the root)."""
    if not paths:
        raise SubmitError("Select a deck (.d12 or .d3) or a folder of decks")
    dirs = [p for p in paths if p.is_dir()]
    files = [p for p in paths if p.is_file()]
    from .code_setup import claimed_input
    claimed = {}
    for f in files:
        if f.suffix not in DECK_SUFFIXES:
            # another code's input, by content (mace run / mace submit <file> take it; their refusals are the CLI's)
            b = claimed_input(f)
            if b is None:
                raise SubmitError(f"{f.name} is not a deck (.d12 or .d3)")
            claimed[f] = b
    if dirs and (len(dirs) > 1 or files):
        raise SubmitError("Submit one folder at a time, or decks of one folder")
    if claimed and len(files) > 1:
        raise SubmitError(f"Submit one {next(iter(claimed.values())).label} input at a time, or a folder of them")
    if claimed:
        f = files[0]
        sel = Selection(f.parent, [f.name], [f], False, code=claimed[f].name)
        if not path_ok(f):
            raise SubmitError(f"File names with spaces or shell characters cannot be submitted; rename {f.name} "
                              f"(or its folder)")
        return sel
    if dirs:
        d = dirs[0]
        decks = sorted(x for x in d.iterdir() if x.is_file() and x.suffix in DECK_SUFFIXES)
        # another code's inputs by mace submit <folder>'s rule (the code's input suffix, then its content): never a
        # job log or a backup copy of an input
        from mace.codes.inputs import code_input_files
        inputs = [] if decks else [(x, claimed_input(x)) for x in code_input_files(d)]
        inputs = [(x, b) for x, b in inputs if b is not None]
        if not decks and inputs:
            # a folder of another code's inputs: mace submit <folder> submits them (the CLI's mixed-folder note)
            cwd = d.parent if d != root else root
            sel = Selection(cwd, [d.name if d != root else "."], [x for x, _ in inputs], True, code=inputs[0][1].name)
            for x, _ in inputs:
                if not path_ok(x):
                    raise SubmitError(f"File names with spaces or shell characters cannot be submitted; rename "
                                      f"{x.name} (or its folder)")
            return sel
        if not decks:
            raise SubmitError(f"No D12 or D3 files found in {_rel(root, d) or '.'}")
        cwd = d.parent if d != root else root
        target = d.name if d != root else "."
        # a Batch Setup folder (batch_<calc>_<date>/decks) is submitted from the
        # folder that holds the batch, as commands.sh and the manual route do,
        # so tracked rows join the parents' materials.db there
        if d.name == "decks" and d.parent != root and (d.parent.name.startswith("batch_")
                                                       or (d.parent / "batch.json").is_file()):
            cwd, target = d.parent.parent, f"{d.parent.name}/decks"
        kinds = {x.suffix for x in decks}
        sel = Selection(cwd, [target], decks, True, mixed=len(kinds) > 1)
    else:
        parents = {f.parent for f in files}
        if len(parents) > 1:
            raise SubmitError("Select decks of one folder (mace submit takes one folder or one file at a time)")
        cwd = files[0].parent
        files = sorted(files)
        sel = Selection(cwd, [f.name for f in files], files, False)
    for d in sel.decks:
        if not path_ok(d):
            raise SubmitError(f"File names with spaces or shell characters cannot be submitted; rename {d.name} "
                              f"(or its folder)")
    return sel


def deck_calc_type(p: Path) -> str:
    from mace.submission.local_run import deck_calc_type as dct
    return dct(p, "prop" if p.suffix == ".d3" else "scf")


def templates_for(calc_types: Sequence[str]) -> List[Dict[str, Any]]:
    """The --progress templates the dialog offers: never custom/interactive
    (they need stdin); a template is usable when every selected deck's
    calculation type has a step in it."""
    from mace.workflow.common.constants import WORKFLOW_TEMPLATES
    from mace.workflow.manual_progress import position_in_sequence
    out = []
    for name in sorted(WORKFLOW_TEMPLATES):
        if name in NO_PREVIEW_TEMPLATES:
            continue
        seq = list(WORKFLOW_TEMPLATES[name])
        missing = sorted({c for c in calc_types if position_in_sequence(c, seq) is None})
        out.append({"name": name, "sequence": seq, "ok": not missing,
                    "why": f"does not contain {', '.join(missing)}" if missing else ""})
    return out


# ------------------------------------------------------------------ argv
@dataclass
class Command:
    argv: List[str]                    # after mace_cli
    stdin: Optional[str]
    cwd: Path
    display: str                       # what a user types


def _opt_int(v, lo, hi, name) -> Optional[int]:
    if v in (None, ""):
        return None
    try:
        n = int(v)
    except (TypeError, ValueError):
        raise SubmitError(f"{name} is a whole number from {lo} to {hi}")
    if not lo <= n <= hi:
        raise SubmitError(f"{name} is a whole number from {lo} to {hi}")
    return n


def _scratch(options: Dict[str, Any], cwd: Path) -> Optional[str]:
    """The Scratch directory field as `--scratch` takes it (empty: None, the job script's default list):
    local_run.scratch_choice, so a relative path is made absolute against the decks' folder here and the
    preview's staged copy writes the same path the real run does; its refusals in the CLI's words."""
    value = str(options.get("scratch") or "").strip()
    if not value:
        return None
    from mace.submission import local_run
    try:
        return local_run.scratch_choice(value, cwd)
    except local_run.Refusal as e:
        raise SubmitError(str(e))


def no_scratch_why(sel: Selection) -> str:
    """Why the dialog's "No scratch folder" choice (`--no-scratch`) does not apply to this selection, in the
    CLI's words ("" when it does): the first input whose code's job template (its prelude expanded) has neither
    the in-place branch nor the scratch guard that local_run.NO_SCRATCH_GUARD follows. CRYSTAL decks take it
    (Marcus, round 207)."""
    from mace import codes
    from mace.submission import local_run, site
    for p in sel.decks:
        if p.suffix in DECK_SUFFIXES:
            continue
        backend = codes.for_input(p)
        if backend is None:
            return f"{p.name} is not an input of a registered code"
        try:
            template = Path(backend.job_template("scf"))
            text = site.expand_prelude(template.read_text(errors="ignore"), generator=template)
        except (NotImplementedError, OSError, ValueError):
            text = ""
        if not local_run.has_scratch_anchors(text, local_run.NO_SCRATCH):
            return local_run.no_scratch_refusal(codes.entry(backend.name).label)
    return ""


def _no_scratch_warning() -> str:
    """The warning beside the dialog's "No scratch folder" box: mace run's and mace submit's (Marcus, round 206)
    without the flag's name."""
    from mace.submission import local_run
    text = local_run.NO_SCRATCH_WARNING.split(": ", 1)[1]
    return text[:1].upper() + text[1:] + "."


def _no_scratch(options: Dict[str, Any], sel: Selection, scratch: Optional[str], tracked: bool = False) -> bool:
    """True when the dialog asks for `--no-scratch`; refused as the CLI refuses it (with a Scratch directory,
    on a SLURM route the queue manager runs (``tracked``: --track or --progress), for a selection whose code
    always runs in a scratch folder)."""
    if not options.get("no_scratch"):
        return False
    from mace.submission import local_run
    if scratch:
        raise SubmitError(local_run.NO_SCRATCH_WITH_DIR)
    if tracked:
        raise SubmitError(local_run.NO_SCRATCH_TRACKED_REFUSAL)
    why = no_scratch_why(sel)
    if why:
        raise SubmitError(why)
    return True


def exclude_groups() -> Dict[str, str]:
    """{kind: switch} of the named exclusions `mace submit` takes (node_exclusion.SUBMIT_GROUPS)."""
    from mace.utils import node_exclusion
    return {k: sw for k, (sw, _label) in node_exclusion.SUBMIT_GROUPS.items()}


def managed(options: Dict[str, Any]) -> bool:
    """Whether a Submit goes through the queue manager (the dialog's "Let the queue manager resubmit failed jobs",
    ``mace submit --track``). ``record`` (default true) is Record in materials.db: cleared, ``--no-track``."""
    return bool((options or {}).get("managed"))


def build_commands(root: Path, where: str, sel: Selection, options: Dict[str, Any],
                   mixed_choice: Optional[str] = None, dry_run: bool = False) -> List[Command]:
    """The whitelisted argv (and stdin) for this selection; never --nosubmit."""
    options = dict(options or {})
    cwd_rel = _rel(root, sel.cwd) or "."
    show_cd = f"cd {shlex.quote(cwd_rel)} && " if cwd_rel != "." else ""
    if where == "local":
        from mace.submission import local_run
        cores = _opt_int(options.get("cores"), 1, local_run.MAX_CORES, "Cores") or local_run.DEFAULT_CORES
        args = ["run", "-n", str(cores)]
        t = str(options.get("timeout") or "").strip()
        if t:
            if not TIMEOUT_RE.match(t):
                raise SubmitError("Timeout: 90s, 30m, 1h or H:MM:SS")
            args += ["--timeout", t]
        if options.get("record") is False:          # mace run records the run by default
            args.append("--no-track")
        scratch = _scratch(options, sel.cwd)
        if _no_scratch(options, sel, scratch):
            args.append("--no-scratch")
        elif scratch:
            args += ["--scratch", scratch]
        if dry_run:
            args.append("--dry-run")
        # a folder of another code's inputs: mace run takes its files, never the folder ("no decks to run")
        names = ([_rel(sel.cwd, x) for x in sel.decks] if sel.code and sel.folder
                 else [d.name for d in sel.decks] if not sel.folder else [sel.targets[0]])
        args += names
        shown = [a for a in args if a != "--dry-run"]
        return [Command(args, None, sel.cwd, show_cd + "mace " + " ".join(shlex.quote(a) for a in shown))]
    if where != "slurm":
        raise SubmitError("where is slurm or local")
    flags: List[str] = []
    array = bool(options.get("array"))
    if array and sel.code:
        flags.append("--array")             # another code's input: the CLI refuses it with its own text
    elif array:
        if not sel.folder:
            raise SubmitError("Job arrays submit a whole folder. Use Batch Setup to collect these decks in their own folder.")
        flags.append("--array")
        mr = _opt_int(options.get("max_running"), 1, 10000, "Max running at once")
        if mr:
            flags += ["--max-running", str(mr)]
    elif options.get("max_running") not in (None, ""):
        raise SubmitError("Max running at once applies to job arrays")
    progress = str(options.get("progress") or "").strip()
    if progress and sel.code:
        flags += ["--progress", progress]   # the CLI's own refusal for another code's input
    elif progress:
        ok = {t["name"]: t for t in templates_for([deck_calc_type(d) for d in sel.decks])}
        if progress not in ok:
            raise SubmitError(f"{progress} is not a workflow template the GUI can start")
        if not ok[progress]["ok"]:
            raise SubmitError(f"{progress} {ok[progress]['why']}")
        flags += ["--progress", progress]
    elif managed(options):                  # the queue manager writes the job scripts and resubmits
        flags.append("--track")
    elif options.get("record") is False:    # mace submit records the jobs by default
        flags.append("--no-track")
    w = str(options.get("walltime") or "").strip()
    if w:
        if not WALLTIME_RE.match(w):
            raise SubmitError("Walltime: a SLURM time such as 30, 2:00:00, 1-00 or 1-00:00:00")
        flags += ["--walltime", w]
    ex = options.get("exclude") or {}
    kind = (ex.get("kind") if isinstance(ex, dict) else None) or "none"
    value = str((ex.get("value") if isinstance(ex, dict) else "") or "").strip()
    if kind == "nodes":
        if not EXCLUDE_NODES_RE.match(value):
            raise SubmitError("Exclude these nodes: node names, commas and [ranges] only")
        flags += ["--exclude-nodes", value]
    elif kind == "type":
        if not EXCLUDE_TYPE_RE.match(value):
            raise SubmitError("Exclude a node type: letters, digits, _ and - only")
        flags += ["--exclude-type", value]
    elif kind in exclude_groups():              # a named group: the CLI's switch (it says where it does not apply)
        flags.append(exclude_groups()[kind])
    elif kind != "none":
        raise SubmitError("Exclude is none, nodes, type or one of the named groups")
    scratch = _scratch(options, sel.cwd)
    if _no_scratch(options, sel, scratch, tracked=bool(progress or managed(options))):
        flags.append("--no-scratch")
    elif scratch:
        if progress or managed(options):
            from mace.submission.local_run import SCRATCH_TRACKED_REFUSAL
            raise SubmitError(SCRATCH_TRACKED_REFUSAL)
        flags += ["--scratch", scratch]
    if options.get("overwrite_sh") and not progress:      # --progress writes no script beside a deck
        flags.append("--overwrite-sh")
    stdin = None
    if sel.mixed:
        if str(mixed_choice) not in ("1", "2", "3"):
            raise SubmitError("This folder has D12 and D3 decks: choose which to submit")
        stdin = f"{mixed_choice}\n"
    cmds = []
    for target in sel.targets:
        args = ["submit", *flags, target]
        text = "mace " + " ".join(shlex.quote(a) for a in args)
        if stdin:
            text = f"echo {mixed_choice} | {text}"
        cmds.append(Command(args, stdin, sel.cwd, show_cd + text))
    return cmds


def submitted_decks(sel: Selection, mixed_choice: Optional[str]) -> List[Path]:
    if sel.mixed:
        c = str(mixed_choice)
        return [d for d in sel.decks if (c == "3" or (c == "1" and d.suffix == ".d12") or (c == "2" and d.suffix == ".d3"))]
    return list(sel.decks)


# ------------------------------------------------------------------ staging
STATE_DIRS = (".mace_arrays", "workflow_configs", "workflow_scripts")
MARKER_DIRS = ("workflow_outputs", "workflow_inputs", "workflow_temp")
DB_NAMES = ("materials.db", "structures.db")


def _copy_db(src: Path, dst: Path) -> None:
    """A consistent copy of a database another process may be writing:
    the SQLite backup API from a read-only connection (dbsafety's when present)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        from .dbsafety_loader import dbsafety as _dbsafety
        dbsafety = _dbsafety()
        if hasattr(dbsafety, "snapshot_backup"):
            made = dbsafety.snapshot_backup(src, dst.parent, stem=".preview_copy")
            os.replace(made, dst)
            return
    except ImportError:
        pass
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30)
    d = sqlite3.connect(str(dst))
    try:
        s.backup(d)
        try:
            d.execute("PRAGMA journal_mode=DELETE")
        except sqlite3.Error:
            pass
    finally:
        d.close()
        s.close()


def _inside(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def stage_plan(sel: Selection, root: Path, progress: bool = False) -> Tuple[List[Tuple[Path, str]], int]:
    """[(real path, how)], bytes: what the mirror copies (how: file, stub
    (a one-byte stand-in for a wavefunction, empty when the real one is
    empty), outhead (the start of the CRYSTAL output a deck is sized from,
    when [resources] auto is on), db, tree, marker). ``progress`` (--progress):
    a deck's own output too, whole (a finished one is not run again: its next
    step is made from it), and stand-ins for the files its step folder gets."""
    items: List[Tuple[Path, str]] = []
    seen = set()

    def add(p: Path, how: str):
        if p not in seen and (p.exists() or how == "marker"):
            seen.add(p)
            items.append((p, how))
    folders = {sel.cwd} | {d.parent for d in sel.decks}
    for d in sel.decks:
        add(d, "file")
        if sel.code:
            # another code's input: the files of its run beside it, whole (its run record, checksums, data file);
            # its outputs and trajectories (finished_results) one-byte stand-ins, as CRYSTAL's .f9 (FC4 #4)
            import glob
            outs = set(p for p, _ in _code_results(d, sel.code))
            for x in sorted(d.parent.glob(glob.escape(d.stem) + ".*")):
                if x.is_file() and not x.is_symlink():
                    add(x, "stub" if x in outs else "file")
        add(d.with_suffix(".sh"), "file")
        add(d.parent / (d.stem + ".handoff") / "handoff.json", "file")     # its parent record (mace submit reads it)
        add(d.with_suffix(".f9"), "stub")
        if progress:
            add(d.with_suffix(".out"), "file")
            add(d.with_suffix(".f20"), "stub")
            add(d.with_suffix(".ext"), "stub")
        # an EXTERNAL deck's fort.34 source: the CLI warns when it is missing
        if d.suffix.lower() == ".d12":
            from mace.submission.external_geometry import deck_keyword, fort34_source
            if deck_keyword(d):
                src = fort34_source(d)
                if src is not None and _inside(src, root):
                    add(src, "stub")
    if _auto_on():
        from mace.submission.resources_suggest import find_size_out
        for d in sel.decks:
            out = find_size_out(d)
            if out is not None:
                add(out, "outhead")
    for f in folders:
        for name in STATE_DIRS:
            add(f / name, "tree")
        for name in MARKER_DIRS:
            if (f / name).is_dir():
                add(f / name, "marker")
        for name in DB_NAMES:
            add(f / name, "db")
        add(f / "crystal_job_status.json", "file")
        try:
            for ctx in sorted(f.glob(".mace_context_*")):
                if ctx.is_dir():
                    add(ctx, "tree")
        except OSError:
            pass
    size = 0
    for p, how in items:
        try:
            if how in ("file", "db"):
                size += p.stat().st_size
            elif how == "outhead":
                size += min(p.stat().st_size, OUT_HEAD_BYTES)
            elif how == "tree":
                size += sum(x.stat().st_size for x in p.rglob("*") if x.is_file() and not x.is_symlink())
        except OSError:
            pass
    return items, size


OUT_HEAD_BYTES = 4 << 20


def _auto_on() -> bool:
    """[resources] auto is on for some calculation type (submit_env's site)."""
    from mace.submission import site
    try:
        s = site.load(submit_env())
    except Exception:
        return False
    return any(s.auto_raw.values())


def _out_head(p: Path) -> bytes:
    """The start of a CRYSTAL output, to its first SCF cycle: all the sizing
    reads (resources_suggest.read_out_size)."""
    out = []
    size = 0
    with open(p, "rb") as fh:
        for line in fh:
            if line.startswith(b" CYC ") or size > OUT_HEAD_BYTES:
                break
            out.append(line)
            size += len(line)
    return b"".join(out)


def stage(sel: Selection, root: Path, mirror_root: Path, budget_free: Optional[int] = None,
          progress: bool = False) -> int:
    items, size = stage_plan(sel, root, progress)
    free = budget_free if budget_free is not None else shutil.disk_usage(mirror_root.parent).free
    cap = min(STAGE_CAP, free // 2)
    if size > cap:
        raise SubmitError(f"The preview would copy {size / 1e9:.1f} GB; free space in the GUI scratch is "
                          f"{free / 1e9:.1f} GB")
    for p, how in items:
        dst = mirror_root / _rel(root, p)
        if how == "file":
            if p.is_symlink():              # never followed (it may lead out of the folder)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
        elif how == "stub":
            dst.parent.mkdir(parents=True, exist_ok=True)
            # keep empty vs non-empty: the CLI refuses a .d3 whose .f9 is empty
            try:
                filled = p.stat().st_size > 0
            except OSError:
                filled = False
            dst.write_bytes(b"\0" if filled else b"")
        elif how == "outhead":
            if p.is_symlink():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(_out_head(p))
        elif how == "marker":
            dst.mkdir(parents=True, exist_ok=True)
        elif how == "db":
            _copy_db(p, dst)
        elif how == "tree":
            def ignore(d, names):
                return [n for n in names if n.endswith((".db", ".db-wal", ".db-shm", ".db-journal"))
                        or os.path.islink(os.path.join(d, n))]
            shutil.copytree(p, dst, symlinks=False, ignore=ignore, dirs_exist_ok=True)
            for db in p.rglob("*.db"):
                if db.is_file() and not db.is_symlink():
                    _copy_db(db, dst / db.relative_to(p))
    mirror_root.mkdir(parents=True, exist_ok=True)
    (mirror_root / _rel(root, sel.cwd)).mkdir(parents=True, exist_ok=True)
    return size


def listing(top: Path) -> Dict[str, Tuple[int, int, str]]:
    out = {}
    if not top.exists():
        return out
    for p in top.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                st = p.stat()
                h = hashlib.sha256(p.read_bytes()).hexdigest() if st.st_size <= (8 << 20) else ""
                out[p.relative_to(top).as_posix()] = (st.st_size, st.st_mtime_ns, h)
        except OSError:
            pass
    return out


# ------------------------------------------------------------------ normalization (S1)
NORM_RULES = (
    # the job script's trailing checksum (job_script_age.py) covers its lines, so it moves with the
    # install path and the ids; first, so a sum that looks like a Unix time is not half-normalized
    (re.compile(r"(?<=# MACE-generated; cksum of the lines above: )\d+ \d+"), "<CKSUM>"),
    (re.compile(r"\b9\d{8}\b"), "<JOB>"),
    (re.compile(r"(wf_[0-9a-f]{6,}|workflow_\d{8}_\d{6}(?:_[0-9a-f]{4})?|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"), "<WF>"),
    (re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?"), "<TS>"),
    (re.compile(r"(?<!\d)\d{8}_\d{6}\d*(?:_[0-9a-f]{4}(?![0-9A-Za-z]))?(?!\d)"), "<TS>"),
    (re.compile(r"\b1[6-9]\d{8}(\.\d+)?\b"), "<TS>"),
)


def normalize(text: str, mirror: Optional[Path] = None, real: Optional[Path] = None) -> str:
    if mirror is not None and real is not None:
        text = text.replace(str(mirror), str(real))
    for rx, tag in NORM_RULES:
        text = rx.sub(tag, text)
    return text


# ------------------------------------------------------------------ conflicts
_BUCKETS: Dict[Tuple[str, int, int], str] = {}


def out_bucket(p: Path) -> str:
    """The CLI's own classification of an output (completion_checker),
    cached by size and mtime; an .out still being written is "ongoing"."""
    try:
        st = p.stat()
    except OSError:
        return "missing"
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key in _BUCKETS:
        return _BUCKETS[key]
    from mace.completion_checker import categorize_output_file
    bucket = categorize_output_file(p)[0]
    try:
        from mace.utils import livefile
        if bucket not in ("completed",) and livefile.is_live(p):
            bucket = "ongoing"
    except Exception:
        pass
    _BUCKETS[key] = bucket
    return bucket


def queued_rows(dbs: Sequence[Path], decks: Sequence[Path]) -> List[Dict[str, Any]]:
    """Rows of these databases (read-only) whose input file is one of the
    decks and whose status is submitted/pending/running/held (a pending row
    only with a job id: without one it was never queued)."""
    want = {str(d.resolve()) for d in decks} | {str(d) for d in decks}
    names = {d.name for d in decks}
    out = []
    for db in dbs:
        if not db.is_file():
            continue
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
        except sqlite3.Error:
            continue
        try:
            rows = con.execute("SELECT calc_id, input_file, status, slurm_job_id FROM calculations "
                               f"WHERE lower(status) IN ({', '.join('?' * len(QUEUED_STATES))})",
                               QUEUED_STATES).fetchall()
        except sqlite3.Error:
            rows = []
        finally:
            con.close()
        for calc_id, inp, status, job in rows:
            if not inp:
                continue
            if not job and str(status or "").lower() == "pending":
                # recorded, never queued: a submission sbatch refused leaves its
                # rows like this ("recorded without a job id")
                continue
            if inp in want or (os.path.basename(inp) in names and str(Path(inp).resolve()) in want):
                out.append({"calc_id": calc_id, "input": inp, "status": status, "job_id": job, "db": str(db)})
    return out


def context_dbs(folders: Sequence[Path]) -> List[Path]:
    out = []
    for f in folders:
        p = f / "materials.db"
        if p.is_file():
            out.append(p)
        try:
            for ctx in f.glob(".mace_context_*"):
                out += [x for x in ctx.rglob("*.db") if x.is_file()]
        except OSError:
            pass
    return sorted(set(out))


_RESULTS: Dict[Tuple[Any, ...], List[Tuple[Path, str]]] = {}
#: the word a finished result of another code is shown with (its restart artifact's kind)
RESULT_WORDS = {"structure": "final structure", "trajectory": "trajectory", "log": "log"}


def _deck_code(d: Path, sel_code: Optional[str]) -> Optional[str]:
    """The code of an input: None for a CRYSTAL deck, else the selection's code or the one that claims it."""
    if d.suffix in DECK_SUFFIXES:
        return None
    if sel_code:
        return sel_code
    from .code_setup import claimed_input
    b = claimed_input(d)
    return b.name if b is not None else None


def _code_results(d: Path, code: str) -> List[Tuple[Path, str]]:
    """[(file, word)]: the finished results a run of another code's input ``d`` writes again, where they exist: its
    output (``output_for``: QE's .pwo, LAMMPS's .log; the word is its code's classification) and the files a
    follow-up reads (``restart_artifacts``: QE's .xml, LAMMPS's final frame and trajectory). Cached by the names,
    sizes and times of the run's files (``restart_artifacts`` hashes a trajectory, which may be large)."""
    import glob
    from mace import codes
    try:
        sig = tuple(sorted((x.name, x.stat().st_size, x.stat().st_mtime_ns)
                           for x in d.parent.glob(glob.escape(d.stem) + "*") if x.is_file()))
    except OSError:
        sig = ()
    key = (str(d), code, sig)
    if key in _RESULTS:
        return list(_RESULTS[key])
    backend = codes.get(code)
    out: List[Tuple[Path, str]] = []
    main = Path(backend.output_for(d))
    if main.is_file():
        try:
            word = str(backend.classify(main)[0] or "unknown")
        except Exception:  # boundary: a code's classifier is not trusted to be total
            word = "unknown"
        out.append((main, word))
    try:
        from mace.core.run import RunHandle
        run = RunHandle(material_id=d.stem, code=backend.name, work_dir=str(d.parent), job_name=d.stem)
        for a in backend.restart_artifacts(run):
            p = Path(a.path)
            if p.is_file() and p not in [q for q, _ in out]:
                out.append((p, RESULT_WORDS.get(a.kind, a.kind)))
    except Exception:  # boundary: a code's artifact list is not trusted to be total
        pass
    if len(_RESULTS) > 256:
        _RESULTS.clear()
    _RESULTS[key] = list(out)
    return out


def finished_results(sel: Selection) -> List[Path]:
    """The finished results a run of the selection writes again, where they exist (D23; the one rule of GUI Submit
    and MCP's ``job_submit``): each CRYSTAL deck's .out; each other code's input's output and restart artifacts
    (``_code_results``). A CRYSTAL deck's .f9 is a wavefunction (``conflicts``), not a result."""
    out: List[Path] = []
    for d in sel.decks:
        code = _deck_code(d, sel.code)
        files = [d.with_suffix(".out")] if code is None else [p for p, _ in _code_results(d, code)]
        for f in files:
            if f.is_file() and f not in out:
                out.append(f)
    return out


def job_writes_of(root: Path, sel: Selection, d: Path, local: bool = False) -> List[str]:
    """What a run of input ``d`` writes beside it, served-relative: a CRYSTAL deck's .out (and its .f9 on the
    cluster); another code's output (``output_for``: QE's .pwo, LAMMPS's .log) and, on the cluster, the restart
    files it has (``_code_results``)."""
    code = _deck_code(d, sel.code)
    if code is None:
        return [_rel(root, d.with_suffix(".out"))] + ([] if local else [_rel(root, d.with_suffix(".f9"))])
    from mace import codes
    out = [_rel(root, Path(codes.get(code).output_for(d)))]
    if not local:
        out += [w for w in (_rel(root, p) for p, _ in _code_results(d, code)) if w not in out]
    return out


def in_place_writes(root: Path, sel: Selection, decks: Sequence[Path]) -> List[str]:
    """The folders a ``--no-scratch`` run of ``decks`` fills in their own folders, served-relative, with ``/``:
    ``local_run.in_place_dir``'s rule (CRYSTAL's ``crys23/<job>/``, ``crys23/prop/<job>/`` for a .d3, QE's
    ``qe/<job>/``); none for an input that runs in its folder itself (LAMMPS: its outputs are listed already)."""
    from mace import codes
    from mace.submission import local_run
    out: List[str] = []
    for d in decks:
        code = _deck_code(d, sel.code)
        try:
            where = Path(local_run.in_place_dir(local_run.Deck(d, None if code is None else codes.get(code))))
        except Exception:  # boundary: an input its code refuses is the CLI's to refuse (the preview says why)
            continue
        if where != d.parent:
            out.append(_rel(root, where) + "/")
    return list(dict.fromkeys(out))


def input_notes(sel: Selection, decks: Sequence[Path]) -> List[str]:
    """The line ``mace run`` and ``mace submit`` print for an input of another code before it runs (its runtime's
    ``foreign_inputs``, read only here: a hand-edited input's ``EDIT_LINE``), once each: the dialog's Notes row on
    both routes (F456-208). A CRYSTAL deck has none; an input its check refuses is the CLI's to refuse."""
    from mace import codes
    from mace.submission import local_run
    out: List[str] = []
    for d in decks:
        code = _deck_code(d, sel.code)
        if code is None:
            continue
        foreign = getattr(local_run._code_rt(codes.get(code)), "foreign_inputs", None)
        if foreign is None:
            continue
        try:
            line = foreign(d, write=False)
        except (ValueError, OSError):
            continue
        if isinstance(line, str) and line and line not in out:
            out.append(line)
    return out


def code_texts(sel: Selection) -> Dict[str, Any]:
    """The dialog's words for the selection's code: ``code`` (crystal or the code's name), ``unit`` (deck or
    input, as the CLI names them) and ``scratch_default`` (the job script's own first scratch folder:
    ``$SCRATCH/crys23`` for CRYSTAL, ``$SCRATCH/<code's subfolder>`` for another code)."""
    if not sel.code:
        return {"code": "crystal", "unit": "deck", "scratch_default": "$SCRATCH/crys23"}
    from mace import codes
    try:
        sub = codes.get(sel.code).scratch_subdir("scf")
    except Exception:  # boundary: a code without a scratch rule keeps the job script's default unnamed
        sub = ""
    return {"code": sel.code, "unit": "input", "scratch_default": f"$SCRATCH/{sub}" if sub else ""}


def code_modules(sel: Selection, env: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """The modules another code's job script loads (the code's ``runtime(site)``: ``[modules] <code>`` when a
    settings file sets it, else the code's built-in list), for the dialog's Site row in place of CRYSTAL's module;
    None for CRYSTAL decks (the row shows ``site.describe``'s CRYSTAL module)."""
    if not sel.code:
        return None
    from mace import codes
    from mace.submission import site as site_mod
    try:
        s = site_mod.load(env)
        mods = list(codes.get(sel.code).runtime(s).modules)
    except Exception as exc:  # boundary: an invalid [modules] value; mace submit reports it too (the preview's log)
        return {"modules": [], "source": "", "error": str(exc)}
    written = ((getattr(s, "code_values", None) or {}).get("modules") or {})
    return {"modules": mods, "source": f"[modules] {sel.code}" if sel.code in written else "built-in"}


def conflicts(root: Path, sel: Selection, decks: Sequence[Path], own_jobs: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    finished, wave, queued = [], [], []
    for d in decks:
        code = _deck_code(d, sel.code)
        if code is not None:                # another code's run: its own output and restart artifacts, each once
            for p, word in _code_results(d, code):
                if _rel(root, p) not in [f["out_rel"] for f in finished]:
                    finished.append({"deck": d.name, "out_rel": _rel(root, p), "bucket": word,
                                     "bytes": p.stat().st_size})
            continue
        out = d.with_suffix(".out")
        if out.is_file():
            finished.append({"deck": d.name, "out_rel": _rel(root, out), "bucket": out_bucket(out),
                             "bytes": out.stat().st_size})
        f9 = d.with_suffix(".f9")
        if f9.is_file():
            wave.append({"rel": _rel(root, f9), "bytes": f9.stat().st_size})
    for j in own_jobs or []:
        wd = j.get("workdir") or ""
        for d in decks:
            if j.get("name") == d.stem and wd and os.path.realpath(wd) == os.path.realpath(str(d.parent)):
                queued.append({"deck": d.name, "job_id": j.get("id"), "source": "squeue"})
    for r in queued_rows(context_dbs({sel.cwd} | {d.parent for d in decks}), decks):
        queued.append({"deck": os.path.basename(r["input"]), "calc_id": r["calc_id"], "job_id": r.get("job_id"),
                       "source": "database"})
    return {"finished": finished, "wavefunction": wave, "queued": queued}


# ------------------------------------------------------------------ fingerprint
def _sha(p: Path) -> str:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return ""


def _stamp(p: Path) -> List[Any]:
    try:
        st = p.stat()
        return [str(p), st.st_size, st.st_mtime_ns, _sha(p)]
    except OSError:
        return [str(p), None]


def _exists(p: Path) -> bool:
    try:
        return p.exists()
    except OSError:              # a folder this user cannot read (/etc/xdg/... on some clusters)
        return False


def site_inputs(env: Dict[str, str]) -> Dict[str, Any]:
    from mace.submission import site
    path = site.config_path(env)
    # every settings layer (group files too) and every variable that sets a value
    groups = [str(p) for tag, p, _ in site.config_layers(env) if tag == "group" and _exists(p)]
    names = sorted({"MACE_SITE_CONFIG", "MACE_SITE_GROUP_CONFIG", "XDG_CONFIG_DIRS", "MACE_SLURM_ACCOUNT",
                    "MACE_SLURM_PARTITION", "MACE_CRYSTAL_MODULE"}
                   | {k for k in env if k.startswith(("MACE_SLURM_", "MACE_MPI_", "MACE_CRYSTAL_", "MACE_SCRATCH_",
                                                      "MACE_MODULE_", "MACE_RUN_"))})
    return {"path": str(path) if path else None, "file": _stamp(path) if path and path.exists() else None,
            "group": [_stamp(Path(g)) for g in groups], "env": {k: env.get(k) for k in names}}


def site_resolution(env: Dict[str, str]) -> Dict[str, Any]:
    from mace.submission import site
    try:
        res = site.crystal_module(env)
        return {"modules": res.modules, "source": res.source, "root_from_path": res.root_from_path}
    except site.SiteConfigError as exc:
        return {"error": str(exc)}


def fingerprint(root_gen: Any, cmds: Sequence[Command], decks: Sequence[Path], conf: Dict[str, Any],
                env: Dict[str, str]) -> Dict[str, Any]:
    files = []
    for d in decks:
        files.append(_stamp(d))
        sh = d.with_suffix(".sh")
        files.append(_stamp(sh) if sh.exists() else [str(sh), "absent"])
    outs = sorted([c["out_rel"], c["bucket"]] for c in conf["finished"])
    waves = sorted(c["rel"] for c in conf["wavefunction"])
    queued = sorted(json.dumps(q, sort_keys=True) for q in conf["queued"])
    fp = {"root_gen": root_gen, "argv": [c.argv for c in cmds], "stdin": [c.stdin for c in cmds],
          "cwd": [str(c.cwd) for c in cmds], "files": files, "outs": outs, "waves": waves, "queued": queued,
          "site": site_inputs(env), "module": site_resolution(env)}
    # a project folder's mace-folder.toml ([submit] job size, walltime): only when there is one
    folder = {str(f) for f in (folder_file(c.cwd, env) for c in cmds) if f is not None}
    if folder:
        fp["folder"] = [_stamp(Path(f)) for f in sorted(folder)]
    return fp


def folder_file(cwd: Path, env: Dict[str, str]) -> Optional[Path]:
    """The mace-folder.toml `mace submit` reads when it runs in ``cwd``."""
    from mace.utils import folder_settings
    return folder_settings.find(cwd, env)


# ------------------------------------------------------------------ previews
@dataclass
class Preview:
    id: str
    created: float
    where: str
    cmds: List[Command]
    decks: List[Path]
    fp: Dict[str, Any]
    result: Dict[str, Any]
    needs: Dict[str, bool]
    scripts: Dict[str, str] = field(default_factory=dict)       # real <deck>.sh -> normalized preview text
    modified: List[str] = field(default_factory=list)            # real rel paths the CLI changes
    tracked: bool = False                   # through the queue manager (--track, --progress): lock and backup
    recorded: bool = False                  # the default route records the jobs: lock only
    used: bool = False


class Store:
    """The server's previews (15 minutes, single use) and its secret."""

    def __init__(self):
        self.secret = secrets.token_bytes(32)
        self.lock = threading.Lock()
        self.items: Dict[str, Preview] = {}
        self.session_jobs: Dict[str, Dict[str, Any]] = {}     # job id -> {name, workdir, t}
        self.running = 0                                     # submit tasks in flight (shutdown waits)

    def sign(self, fp: Dict[str, Any]) -> str:
        body = json.dumps(fp, sort_keys=True, default=str).encode()
        return hmac.new(self.secret, body + secrets.token_bytes(8), hashlib.sha256).hexdigest()[:40]

    def put(self, p: Preview) -> None:
        with self.lock:
            now = time.time()
            for k in [k for k, v in self.items.items() if now - v.created > PREVIEW_TTL_S or v.used]:
                del self.items[k]
            self.items[p.id] = p

    def take(self, pid: str) -> Preview:
        with self.lock:
            p = self.items.get(str(pid or ""))
            if p is None:
                raise SubmitConflict("No such preview; preview again")
            if p.used:
                raise SubmitConflict("This preview was already used; preview again")
            if time.time() - p.created > PREVIEW_TTL_S:
                raise SubmitConflict("This preview has expired; preview again")
            p.used = True
            return p


def _resources(script_text: str) -> Dict[str, Any]:
    from mace.submission.job_array import request_of
    req = request_of(script_text)
    return {"ntasks": req.get("--ntasks"), "mem_per_cpu": req.get("--mem-per-cpu"), "mem": req.get("--mem"),
            "walltime": req.get("--time"), "account": req.get("--account"), "partition": req.get("--partition"),
            "nodes": req.get("--nodes"), "exclude": req.get("--exclude"), "array": req.get("--array"),
            "qos": req.get("--qos"), "constraint": req.get("--constraint")}


def _module_lines(script_text: str) -> List[str]:
    return [l.strip() for l in script_text.splitlines()
            if l.strip().startswith("module load ") and "crystal" in l.lower()]


#: what the commands put before a refusal (``ui.err``'s tag, plain or rich, and the command's own "Error: "): the
#: dialog shows the refusal's sentence without it (U-043); a line that does not start with one is kept as it is
REFUSAL_TAGS = ("[ERROR] Error: ", "✗ Error: ")


def refusal_text(log: str) -> str:
    """``log`` with each line's refusal tag (``REFUSAL_TAGS``) cut."""
    out = []
    for line in log.split("\n"):
        tag = next((t for t in REFUSAL_TAGS if line.startswith(t)), "")
        out.append(line[len(tag):])
    return "\n".join(out)


def _cli_warnings(log: str) -> List[str]:
    out = []
    for line in log.splitlines():
        # the plain terminal's level tag ("[WARN] Warning: ...") is not part of the sentence shown
        s = re.sub(r"^\[(?:WARN|WARNING|ERROR|INFO)\]\s*", "", line.strip())
        if s.lower().startswith(("warning", "⚠")) or "warning:" in s.lower():
            if s not in out:
                out.append(s)
    return out[:20]


def scripts_came(cwd: Path, decks: Sequence[Path]) -> Dict[str, Any]:
    """The job scripts beside the inputs that the user's MACE did not write, as ``mace submit`` treats them without a
    terminal: ``scripts_came`` go out as they are (counted once per folder and content), ``scripts_refused`` do not, in
    a folder that the user has not allowed (``scripts_allow``: the command that allows it)."""
    from mace.submission.job_script_age import lost_nothing_written_again
    found = trust.unwritten_scripts([sh for d in decks for sh in [d.with_suffix(".sh")]
                                     if sh.exists() and not lost_nothing_written_again(sh)], cwd)
    held = {**found["ask"], **found["refused"]}
    return {"scripts_came": len(found["named"]), "scripts_refused": sum(map(len, held.values())),
            "scripts_allow": next((trust.shown(trust.command(f / "materials.db")) for f in held), "")}


def foreign_scripts(root: Path, decks: Sequence[Path], options: Dict[str, Any],
                    env: Dict[str, str]) -> List[Dict[str, str]]:
    """The job scripts a submit here would reuse that were written for another scheduler (U-048): ``[{script,
    written_for, has, lacks}]`` (the script relative to the root, that scheduler's label, its directive and the queue's).
    A script is written for a scheduler when it has that scheduler's directive lines (``Scheduler.directive``) and none
    of the queue's own (``scheduler.for_site``, the queue ``mace submit`` uses); a queue with no directive of its own
    (MACE's local queue reads SLURM's) finds none. Nothing when the scripts are written again (Regenerate)."""
    if options.get("overwrite_sh"):
        return []
    from mace.submission import scheduler
    try:
        here = scheduler.for_site(env=env)
    except Exception:  # boundary: no queue here; the preview's mace submit says why
        return []
    own = here.directive
    if not own:
        return []
    others = [b for b in (scheduler.get(n) for n in scheduler.names() if n != here.name)
              if b.directive and b.directive != own]
    out = []
    for d in decks:
        sh = d.with_suffix(".sh")
        try:
            lines = [l.lstrip() for l in sh.read_text(errors="replace").splitlines()] if sh.is_file() else []
        except OSError:
            continue
        if not lines or any(l.startswith(own) for l in lines):
            continue
        b = next((b for b in others if any(l.startswith(b.directive) for l in lines)), None)
        if b is not None:
            out.append({"script": _rel(root, sh), "written_for": b.label, "has": b.directive, "lacks": own})
    return out


def preview(root: Path, root_gen: Any, where: str, sel: Selection, options: Dict[str, Any],
            mixed_choice: Optional[str], work: Path, ctx=None, own_jobs=None, network: bool = False,
            store: Optional[Store] = None) -> Tuple[Preview, Dict[str, Any]]:
    """Run the commands in a staged mirror (``work``) and describe them."""
    env = submit_env()
    real_cmds = build_commands(root, where, sel, options, mixed_choice)
    decks = submitted_decks(sel, mixed_choice) if where == "slurm" else list(sel.decks)
    # --progress runs each deck in its workflow's step folder: nothing beside a deck is overwritten
    # (a finished output is not run again), and its job script there is a new one
    progress = where == "slurm" and bool(str(options.get("progress") or "").strip())
    warnings: List[str] = []
    if network:
        warnings.append("Submitting is turned off while MACE GUI is open to the network")
    conf = conflicts(root, sel, decks, own_jobs) if where == "slurm" else {"finished": [], "wavefunction": [], "queued": []}
    fp = fingerprint(root_gen, real_cmds, decks, conf, env)
    if "error" in fp["module"]:
        raise SubmitError(fp["module"]["error"])
    mirror = work / "mirror"
    mirror.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Any] = {"where": where, "commands": [c.display for c in real_cmds],
                              "command": " ; ".join(c.display for c in real_cmds),
                              "argv": [["mace", *c.argv] for c in real_cmds],
                              "stdin": real_cmds[0].stdin if real_cmds else None,
                              "cwd_rel": _rel(root, sel.cwd), "decks": [_rel(root, d) for d in decks],
                              "conflicts": dict(conf, finished=[], wavefunction=[]) if progress else conf,
                              "warnings": warnings, "notes": input_notes(sel, decks), "mixed": sel.mixed,
                              "no_scratch_why": no_scratch_why(sel),
                              "no_scratch_warning": _no_scratch_warning(),
                              # CRYSTAL's chains (mace submit --progress takes decks only; another code's inputs: none)
                              "templates": templates_for(sorted({deck_calc_type(d) for d in decks}))
                              if where == "slurm" and not sel.code else [],
                              "existing_scripts": [] if progress else [_rel(root, d.with_suffix(".sh")) for d in decks
                                                                       if d.with_suffix(".sh").exists()],
                              # job scripts that came with the folder and go out as they are: said at the dialog's top
                              **scripts_came(sel.cwd, [] if progress or options.get("overwrite_sh") or where == "local"
                                             else decks),
                              "n_decks": len(decks), **code_texts(sel), "code_modules": code_modules(sel, env),
                              # the codes of the inputs (the Site row's Check: mace site check --code, U-044); "code"
                              # itself becomes the command's exit status below
                              "codes": [code_texts(sel)["code"]]}
    if where == "local":
        # mace run --dry-run on the selected decks, in the real folder: it writes nothing (spike S3)
        cmds = build_commands(root, where, sel, options, mixed_choice, dry_run=True)
        r = clirun.run(mace_argv(*cmds[0].argv), sel.cwd, ctx, timeout=PREVIEW_TIMEOUT_S, env=local_env())
        log = refusal_text(r.log.replace(str(root) + os.sep, ""))
        result.update(code=r.returncode, cli_log=log[-8000:], writes=[], job_writes=[], resources=[],
                      arrays=[], refused=(refusal_text(r.stderr).strip() if r.returncode else ""),
                      run_writes=sorted({_rel(root, x.parent / ".mace_local") + "/" for x in decks})
                      + (in_place_writes(root, sel, decks) if options.get("no_scratch") else [])
                      + list(dict.fromkeys(w for x in decks for w in job_writes_of(root, sel, x, local=True))))
        p = Preview(id="", created=time.time(), where=where, cmds=real_cmds, decks=decks, fp=fp, result=result,
                    needs={})
        return p, result
    # --- SLURM: the staged mirror + the recording shim
    staged = stage(sel, root, mirror, progress=progress)
    mcwd = mirror / _rel(root, sel.cwd)
    shim_dir = work / "shim"
    log_file = work / "shim.log"
    real = {t: which(t, env) for t in shim.TOOLS}
    shim.install(shim_dir, real, log_file)
    # the warning names the queue `mace submit` uses here (MACE's local queue without SLURM)
    queue_name = scheduler_info(env)["name"]
    no_slurm = NO_SLURM_LOCAL if queue_name == "none" else NO_SLURM
    if not real.get("sbatch") and queue_name in ("slurm", "none"):
        warnings.append(no_slurm)
    penv = dict(env)
    penv["PATH"] = f"{shim_dir}{os.pathsep}{env.get('PATH', '')}"
    # the preview never queues a job for real (preview_env: the local queue's folder unwritable, and a site that
    # names the local queue itself previewed through a copy of its site.toml that says auto)
    penv.update(preview_env(env, work, penv["PATH"], log_file), **trust.preview_list(root, mirror, work / "trust.json"))
    # the staged copy reads the real folder's mace-folder.toml, as the real run will (or none)
    from mace.utils import folder_settings
    ff = folder_file(sel.cwd, env)
    penv[folder_settings.ENV] = str(ff) if ff is not None else "none"
    penv = clirun.folder_env(root, penv, copy=mirror)
    before = listing(mirror)
    logs, codes = [], []
    for c in real_cmds:
        r = clirun.run(mace_argv(*c.argv), mcwd, ctx, timeout=PREVIEW_TIMEOUT_S, stdin_text=c.stdin, env=penv)
        logs.append(r.log)
        codes.append(r.returncode)
    after = listing(mirror)
    calls = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()] if log_file.exists() else []
    if any(c.get("no_slurm") for c in calls) and no_slurm not in warnings and queue_name in ("slurm", "none"):
        warnings.append(no_slurm)

    def unmirror(argv):
        return [a.replace(str(mirror), str(root)) for a in argv]
    for c in calls:
        c["argv"] = unmirror(c["argv"])
        c["cwd"] = c.get("cwd", "").replace(str(mirror), str(root))
    writes = sorted(k for k in after if k not in before or after[k][2] != before[k][2] or after[k][0] != before[k][0])
    modified = sorted(k for k in writes if k in before)
    log = "\n".join(logs)
    log = log.replace(str(mirror) + os.sep, "").replace(str(mirror), ".")
    sbatches = [c for c in calls if c["tool"] in SUBMIT_TOOLS and c.get("intercepted")]
    resources, arrays, singles, scripts = [], [], [], {}
    from mace.submission.job_array import read_manifest
    for c in sbatches:
        text = c.get("script_text") or ""
        spath = Path(c.get("script") or "")
        try:
            srel = spath.relative_to(mirror).as_posix()
        except ValueError:
            srel = spath.name
        res = _resources(text)
        if res.get("array"):
            members = []
            for m in (spath.parent.glob("*manifest*") if spath.parent.exists() else []):
                try:
                    members = read_manifest(m)
                    break
                except OSError:
                    pass
            names = [m["job"] for m in members]
            for m in members:
                mp = Path(m["script"])
                try:
                    scripts[Path(m["dir"]).relative_to(mirror).as_posix() + f"/{m['job']}.sh"] = normalize(
                        mp.read_text(), mirror, root)
                except (OSError, ValueError):
                    pass
            arrays.append({"wrapper": srel, "decks": names, "request": res, "throttle": res.get("array"),
                           "tasks": len(names), "argv": c["argv"]})
            for n in names:
                resources.append({"deck": n, "script": srel, **res, "array": True,
                                  "reused_script": False, "modules": _module_lines(text)})
        else:
            deck = spath.stem
            singles.append({"deck": deck, "script": srel, "argv": c["argv"]})
            existed = (root / srel).exists()
            resources.append({"deck": deck, "script": srel, **res,
                              "reused_script": bool(existed and not options.get("overwrite_sh")),
                              "modules": _module_lines(text)})
            scripts[srel] = normalize(text, mirror, root)
    job_writes = list(dict.fromkeys(w for d in decks for w in job_writes_of(root, sel, d)))
    if progress:            # beside the job scripts in the step folders
        job_writes = [w for rel in scripts if ".mace_arrays/" not in rel for w in (rel[:-3] + ".out", rel[:-3] + ".f9")]
    elif options.get("no_scratch"):         # the folders an in-place run fills (RF456-R3-5)
        job_writes = in_place_writes(root, sel, decks) + job_writes
    intercepted = [c["argv"] for c in calls if c.get("intercepted")]
    passed = [c["argv"] for c in calls if c.get("passed")]
    # a reused script written for another scheduler is a state the dialog says itself (with Regenerate beside it);
    # when every input the command did not submit is one of those, its failure lines are left out of the preview
    foreign = [] if progress else foreign_scripts(root, decks, options, env)
    n_jobs = len(singles) + sum(a["tasks"] for a in arrays)
    foreign_only = bool(foreign) and any(codes) and len(decks) - n_jobs == len(foreign)
    names = [Path(f["script"]).name for f in foreign]
    warnings += [w for w in _cli_warnings(log) if w not in warnings
                 and not (foreign_only and any(n in w for n in names))]
    own_templates = trust.TEMPLATES_LINE.split("{")[0]      # (workflow_scripts/ of the folder: not run, here or later)
    warnings += list(dict.fromkeys(normalize(s.strip(), mirror, root) for s in log.splitlines()
                                   if s.strip().startswith(own_templates)))
    # the queue manager's route (backup and lock as before); the default route records the jobs and only locks
    tracked = bool(managed(options) or options.get("progress"))
    recorded = not tracked and options.get("record") is not False
    result.update(foreign_scripts=foreign, foreign_only=foreign_only)
    result.update(code=max(codes) if codes else 0, cli_log=refusal_text(log)[-8000:], writes=writes, modified=modified,
                  job_writes=job_writes, resources=resources, arrays=arrays, singles=singles,
                  staged_bytes=staged, intercepted=intercepted, passed=passed, tracked=tracked, recorded=recorded,
                  n_jobs=len(singles) + sum(a["tasks"] for a in arrays),
                  # the size-aware suggestion per deck, and whether [resources] auto applied it
                  suggestions=suggestions(root, decks, env))
    if tracked and (sel.cwd / "materials.db").is_file():
        result["writes"] = sorted(set(result["writes"]) | {_rel(root, sel.cwd / "backups") + "/materials_backup_<TS>.db"})
    needs = {"overwrite": bool(conf["finished"] or conf["wavefunction"]) and not progress,
             "duplicate": bool(conf["queued"])}
    p = Preview(id="", created=time.time(), where=where, cmds=real_cmds, decks=decks, fp=fp, result=result,
                needs=needs, scripts=scripts, modified=modified, tracked=tracked, recorded=recorded)
    return p, result


def suggestions(root: Path, decks: Sequence[Path], env: Optional[Dict[str, str]] = None,
                calc_type: Optional[str] = None) -> List[Dict[str, Any]]:
    """The size-aware job sizes of ``decks`` (mace site suggest: the same
    function, site.suggest_decks), deck paths relative to the root."""
    from mace.submission import site
    try:
        out = site.suggest_decks(list(decks), env=submit_env() if env is None else env, calc_type=calc_type)
    except site.SiteConfigError as exc:
        return [{"deck": _rel(root, Path(d)), "error": str(exc), "suggestion": None, "applies": None,
                 "auto": False, "calc_type": None} for d in decks]
    for e in out:
        try:
            e["deck"] = _rel(root, Path(e["deck"]))
        except ValueError:
            pass
    return out


def finalize(store: Store, p: Preview, account_check: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Sign and keep the preview; the answer for the dialog."""
    if account_check and account_check.get("status") == "not_member" and p.where == "slurm":
        p.needs["account"] = True
        p.result["account_check"] = account_check
    p.id = store.sign(p.fp)
    store.put(p)
    p.result["preview_id"] = p.id
    p.result["needs"] = dict(p.needs)
    return p.result


# ------------------------------------------------------------------ run
def check_run(store: Store, pid: str, root: Path, root_gen: Any, ticks: Dict[str, bool], own_jobs=None) -> Preview:
    """The preview, if it still holds and every needed tick was given (409 otherwise)."""
    p = store.take(pid)
    if p.fp.get("root_gen") != root_gen:
        raise SubmitConflict("The folder changed; reload")
    env = submit_env()
    sel_cwd = p.cmds[0].cwd if p.cmds else root
    if p.where == "slurm":
        conf = conflicts(root, Selection(sel_cwd, [], p.decks, False), p.decks, own_jobs)
    else:
        conf = {"finished": [], "wavefunction": [], "queued": []}
    now = fingerprint(root_gen, p.cmds, p.decks, conf, env)
    if now["files"] != p.fp["files"] or now["argv"] != p.fp["argv"]:
        raise SubmitConflict("The files changed since the preview; preview again")
    if now["site"] != p.fp["site"]:
        raise SubmitConflict("Site settings changed since the preview; preview again")
    if now.get("folder") != p.fp.get("folder"):
        raise SubmitConflict("The folder settings (mace-folder.toml) changed since the preview; preview again")
    if now["module"] != p.fp["module"]:
        old = " ".join(p.fp["module"].get("modules") or []) or "?"
        new = " ".join(now["module"].get("modules") or []) or "?"
        raise SubmitConflict(f"The CRYSTAL module MACE would load changed since the preview ({old} → {new}); preview again")
    if now["outs"] != p.fp["outs"] or now["waves"] != p.fp["waves"] or now["queued"] != p.fp["queued"]:
        raise SubmitConflict("The outputs or the queue changed since the preview; preview again")
    if p.needs.get("overwrite") and not ticks.get("confirm_overwrite"):
        raise SubmitConflict("Tick “Overwrite finished results” to submit these decks", need="overwrite")
    if p.needs.get("duplicate") and not ticks.get("confirm_duplicate"):
        raise SubmitConflict("Tick “Submit again although … already queued” to submit these decks", need="duplicate")
    if p.needs.get("account") and not ticks.get("confirm_account"):
        raise SubmitConflict("Tick “Submit with this account anyway”, or set your account first", need="account")
    if p.needs.get("limits") and not ticks.get("confirm_limits"):
        raise SubmitConflict("Tick “Submit anyway” (SLURM will refuse some jobs)", need="limits")
    if p.result.get("scripts_refused") and scripts_came(sel_cwd, p.decks)["scripts_refused"]:
        raise SubmitConflict("Job scripts in this folder were not written by your MACE, and you have not allowed the folder: "
                             "regenerate them, or allow it with " + p.result["scripts_allow"], need="scripts")
    if p.result.get("code"):
        raise SubmitConflict("The preview failed; nothing can be submitted (see its log)")
    return p


def _keep_history(root: Path, rels: Sequence[str], reason: str, kind: str = "input") -> List[str]:
    """File History copies before the CLI changes these files (C20); raises
    SubmitConflict when the store cannot be written. Without the history
    module (before the merge) nothing is kept here."""
    try:
        from . import history
    except ImportError:
        return []
    kept = []
    for rel in rels:
        p = root / rel
        if not p.is_file():
            continue
        try:
            e = history.keep(p, reason, route="submit", kind=kind)
        except getattr(history, "HistoryUnavailable", OSError) as exc:
            raise SubmitConflict(f"MACE could not keep the previous version of {rel} ({exc}); nothing was submitted.")
        if e is not None:
            kept.append(rel)
    return kept


def _backup_db(db: Path) -> Optional[Path]:
    """One backup of a tracked submit's database before the CLI writes it (C20.6)."""
    if not db.is_file():
        return None
    try:
        from .dbsafety_loader import dbsafety as _dbsafety
        dbsafety = _dbsafety()
    except (ImportError, OSError):
        dbsafety = None
    if dbsafety is not None and hasattr(dbsafety, "snapshot_backup"):
        try:
            made = dbsafety.snapshot_backup(db, db.parent / "backups", "materials_backup")
        except getattr(dbsafety, "BackupTimeout", TimeoutError) as exc:
            raise SubmitConflict(str(exc))
        if hasattr(dbsafety, "prune_backups"):
            dbsafety.prune_backups(db.parent / "backups", keep=3, out=None)
        return made
    from datetime import datetime
    d = db.parent / "backups"
    d.mkdir(exist_ok=True)
    dst = d / f"materials_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
    n = 2
    while dst.exists():
        dst = d / f"materials_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{n}.db"
        n += 1
    _copy_db(db, dst)
    olds = sorted(x for x in d.glob("materials_backup_*.db"))
    for x in olds[:-3]:
        try:
            x.unlink()
        except OSError:
            pass
    return dst


class _NoLock:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


@contextlib.contextmanager
def _record_lock(db: Path):
    """The one GUI writer of a recorded (not queue-managed) submission: yields None while it holds the database,
    or the holder's sentence when another GUI writer has it (the jobs are then submitted unrecorded)."""
    try:
        from . import dbwriters
    except ImportError:
        yield None
        return
    try:
        token = dbwriters.acquire(db, "Submit (mace submit)")
    except dbwriters.WriterBusy as exc:
        yield str(exc)
        return
    try:
        yield None
    finally:
        dbwriters.release(db, token)


def _unrecorded(c: Command) -> Command:
    """``c`` (a ``mace submit``) with --no-track: the database is another GUI writer's at the moment."""
    return Command([c.argv[0], "--no-track", *c.argv[1:]], c.stdin, c.cwd,
                   c.display.replace("mace submit ", "mace submit --no-track ", 1))


def _writer_lock(db: Path, tracked: bool):
    if not tracked:
        return _NoLock()
    try:
        from . import dbwriters
    except ImportError:
        return _NoLock()
    try:
        return dbwriters.holding(db, "Submit (mace submit --track)")
    except Exception as exc:          # WriterBusy
        raise SubmitConflict(str(exc))


def _file_names(top: Path) -> set:
    """The relative names of the regular files below ``top`` (no symlink
    followed, nothing read or hashed: a submit may run in a large folder)."""
    out = set()
    for d, dirs, files in os.walk(top):
        dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
        for f in files:
            full = os.path.join(d, f)
            if not os.path.islink(full):
                out.add(os.path.relpath(full, top).replace(os.sep, "/"))
    return out


def array_dirs(cmds: Sequence[Command]) -> List[Path]:
    """The folders whose .mace_arrays/ a submit of ``cmds`` can write (each
    command's cwd and its folder target): never a walk of the whole tree."""
    out: List[Path] = []
    for c in cmds:
        for d in (c.cwd, c.cwd / c.argv[-1] if c.argv else c.cwd):
            if d.is_dir() and d not in out:
                out.append(d)
    return out


def job_ids_of(log: str, dirs, since: float) -> List[str]:
    ids: List[str] = []
    for m in JOB_ID_RE.finditer(log):
        if m.group(1) not in ids:
            ids.append(m.group(1))
    for m in IDS_LINE_RE.finditer(log):
        for t in TASK_ID_RE.findall(m.group(1)):
            if t not in ids:
                ids.append(t)
    # job arrays: every task of each array this run submitted
    dirs = [dirs] if isinstance(dirs, Path) else list(dirs)
    found = [f for d in dirs for f in d.glob(".mace_arrays/*/submitted.json")]
    for f in found[:200]:
        try:
            if f.stat().st_mtime < since - 1:
                continue
            data = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        a = data.get("array_job_id")
        if a:
            ids = [i for i in ids if i != str(a)]
            for m in data.get("members") or []:
                t = f"{a}_{m.get('task')}"
                if t not in ids:
                    ids.append(t)
    return ids


def run_marks(decks: Sequence[Path]) -> List[Tuple[Any, Any, Any]]:
    """Before a local run: each input as ``mace run`` runs it (``local_run.Deck``: the output and the job log it
    writes for that input) with the signatures of those two files, so ``local_runs`` reads only what this run wrote."""
    from mace.submission import local_run
    marks = []
    for d in decks:
        try:
            deck = local_run.Deck(Path(d), local_run.input_backend(Path(d)))
        except Exception:  # boundary: an input mace run refuses is reported by mace run itself
            continue
        marks.append((deck, local_run.file_sig(deck.out), local_run.file_sig(deck.log)))
    return marks


def local_runs(root: Path, marks, t0: float) -> List[Dict[str, Any]]:
    """One row per input a local run ran (U-039): ``input`` and ``output_rel`` (None when it wrote no output),
    ``state`` (completed or failed), ``seconds``, ``error_type`` and ``error_text`` (``failure_text.sentence``).

    ``mace run`` keeps no per-input record a program can read unless it tracks the run (each input's job log holds
    sentences only), so the state and the class come from the output the input wrote, read by its code's own
    ``classify`` (what ``mace run``'s verdict reads), and the seconds from the job log's write times: ``mace run``
    writes it when the input starts and last when it ends, and the inputs run one after another, so an input
    starts when the one before it ended (the first when the run started). An input whose job log this run did not
    write did not run: no row."""
    from mace import codes
    from mace.recovery import failure_text
    from mace.submission import local_run
    ran = []
    for deck, out_before, log_before in marks:
        if not local_run.rewritten(deck.log, log_before):
            continue
        try:
            ran.append((deck.log.stat().st_mtime, deck, out_before))
        except OSError:
            continue
    rows, start = [], t0
    for end, deck, out_before in sorted(ran, key=lambda x: x[0]):
        written = local_run.rewritten(deck.out, out_before)
        if written:
            status, error_type = (deck.backend or codes.get()).classify(deck.out)
            # an output that names no cause
            error_type = error_type or "unknown_error"
        else:
            status, error_type = "failed", "no_output"
        ok = status == "completed"
        rows.append({"input": _rel(root, deck.path), "output_rel": _rel(root, deck.out) if written else None,
                     "state": "completed" if ok else "failed", "seconds": round(max(0.0, end - start), 1),
                     "error_type": None if ok else error_type,
                     "error_text": None if ok else failure_text.sentence(error_type)})
        start = end
    return rows


def run(store: Store, p: Preview, root: Path, ctx=None, problems=None, on_output=None) -> Dict[str, Any]:
    """The real run of a checked preview (submit: no cancel, no time limit)."""
    env = clirun.folder_env(root, submit_env())      # it settles an earlier recorded row of the same input
    t0 = time.time()
    if p.where == "local":
        from mace.submission import local_run
        grace = local_run.KILL_GRACE + 10
        killed = []

        def stopper(proc):
            return clirun.stop_gracefully(proc, grace, on_kill=lambda s: killed.append(s))
        n = max(1, len(p.decks))
        try:
            tmo = local_run.parse_duration(str(_opt_of(p.cmds[0].argv, "--timeout") or "30m"))
        except Exception:
            tmo = local_run.DEFAULT_TIMEOUT
        marks = run_marks(p.decks)
        try:
            r = clirun.run(mace_argv(*p.cmds[0].argv), p.cmds[0].cwd, ctx, timeout=n * tmo + 300,
                           env=clirun.folder_env(root, local_env()),
                           nice=False, stopper=stopper, on_output=on_output)
        finally:
            if killed and problems:
                problems("mace run did not stop in %d s; check for leftover CRYSTAL processes with: "
                         "pgrep -u $USER -f Pcrystal" % grace)
        log = r.log.replace(str(root) + os.sep, "")
        return {"code": r.returncode, "log": log[-8000:], "job_ids": [], "script_drift": [],
                "runs": local_runs(root, marks, t0)}
    # SLURM
    store.running += 1
    try:
        kept = _keep_history(root, p.modified, f"Submit: {p.result.get('command', '')}")
        if p.needs.get("overwrite"):
            outs = [c["out_rel"] for c in p.result["conflicts"]["finished"]] + \
                   [c["rel"] for c in p.result["conflicts"]["wavefunction"]]
            kept += _keep_history(root, outs, "Submit overwrote this finished result", kind="output")
        cwd = p.cmds[0].cwd
        db = cwd / "materials.db"
        backups = []
        logs, codes = [], []
        cmds, not_recorded = p.cmds, []
        with (_writer_lock(db, True) if p.tracked else _record_lock(db) if p.recorded else _NoLock()) as held:
            if p.tracked:
                b = _backup_db(db)
                if b:
                    backups.append(str(Path(b).relative_to(root)))
            elif p.recorded and held:
                # busy: the jobs go in all the same, unrecorded, in mace submit's own sentence (never a 409)
                cmds = [_unrecorded(c) for c in p.cmds]
                not_recorded = [f"mace submit: {c.argv[-1]} is not recorded in materials.db: {held}." for c in p.cmds]
            try:
                from . import history as _history          # File History (area C), when present
            except ImportError:
                _history = None
            before = _file_names(cwd) if _history is not None else set()
            for c in cmds:
                r = clirun.run(mace_argv(*c.argv), c.cwd, ctx, timeout=None, stdin_text=c.stdin, env=env,
                               nice=False, cancelable=False, on_output=on_output)
                logs.append(r.log)
                codes.append(r.returncode)
        log = "\n".join(not_recorded + logs)
        ids = job_ids_of(log, array_dirs(p.cmds), t0)
        for j in ids:
            store.session_jobs[j] = {"t": time.time(), "workdir": str(cwd)}
        # File History lists the files the CLI created (restore = delete them while unchanged)
        if _history is not None:
            for rel in sorted(_file_names(cwd) - before)[:500]:
                _history.record_created(cwd / rel, f"Submit: {p.result.get('command', '')}", route="submit")
        # the job scripts against the preview's (cluster state may have changed in between)
        drift = []
        for rel, text in p.scripts.items():
            real = root / rel
            if not real.exists():
                # in a workflow's step folder (--progress): the real run's workflow id is not the preview's
                found = sorted(root.glob(NORM_RULES[2][0].sub("*", rel)), key=os.path.getmtime)
                real = found[-1] if found else real
            try:
                now = normalize(real.read_text())
            except OSError:
                continue
            if now != text:
                import difflib
                diff = "".join(difflib.unified_diff(text.splitlines(True), now.splitlines(True),
                                                    "preview/" + rel, rel, n=1))
                drift.append({"script": rel, "diff": diff[-4000:]})
        code = max(codes) if codes else 0
        if code and problems:
            problems("mace submit exited with %d:\n%s" % (code, "\n".join(log.splitlines()[-40:])))
        return {"code": code, "log": refusal_text(log.replace(str(root) + os.sep, ""))[-8000:], "job_ids": ids,
                "script_drift": drift, "backups": backups, "history": kept, "not_recorded": not_recorded}
    finally:
        store.running -= 1


def _opt_of(argv: Sequence[str], name: str) -> Optional[str]:
    if name in argv:
        i = list(argv).index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    return None


# ------------------------------------------------------------------ capabilities
NO_SLURM = "No SLURM here: the preview uses default cluster limits"
#: provisional
NO_SLURM_LOCAL = ("No SLURM here: mace submit queues these jobs in MACE's local queue on this machine; the preview "
                  "shows the job scripts it queues, with default cluster limits")
#: the dialog's words for the queue `mace submit` uses (its "Run on" choice and the dialog's title; provisional)
QUEUE_WORDS = {"slurm": ("SLURM (sbatch)", "Submit to SLURM"),
               "none": ("This machine's queue (MACE's local queue)", "Submit to MACE's local queue")}


#: The Submit dialog's Site rows (its keys) and, per queue, those it does not draw because the queue cannot answer
#: them (U-049; round 228, item 19 (a): hide what the backend cannot answer and say once what the view covers). Each
#: row becomes a job script option: Resources and By type --ntasks (and By type --time), Walltime --time, QOS --qos,
#: Constraint and Node types --constraint, Extra its own #SBATCH lines; MPI launch, Scratch, Executables and
#: Suggestions are the job script's own text, which every queue runs. PBS has no form for --qos and --constraint
#: (``scheduler/pbs.py`` ``render`` refuses them, ``_refusal`` says why). MACE's local queue reads only --ntasks,
#: --cpus-per-task, --array and --job-name of a script, whose other #SBATCH lines are comments there
#: (``scheduler/local.py`` ``submit``), so walltime, QOS, constraints, node types and extra lines do not reach it.
SITE_ROWS = ("resources", "walltime", "by-type", "suggestions", "mpi-launch", "scratch", "qos", "constraint",
             "node-types", "extra", "executables")
NOT_ANSWERED = {"pbs": ("qos", "constraint", "node-types"),
                "none": ("walltime", "qos", "constraint", "node-types", "extra")}
SITE_NOTES = {"pbs": "PBS site: the QOS, constraint and node-type settings are SLURM's and are not shown.",
              "none": "No scheduler on this machine: jobs run in MACE's local queue, at most {cores} at once. "
                      "No account applies."}


def scheduler_info(env: Dict[str, str]) -> Dict[str, Any]:
    """The queue ``mace submit`` uses here (``scheduler.for_site``, the CLI's own choice): ``name``, ``label``,
    the dialog's ``choice`` and ``title``, ``can_submit`` and its ``reason``; for MACE's local queue also the facts
    ``mace submit`` prints after a submit (``local.queued_line``): ``cores`` (at most that many at once here),
    ``cores_source`` and ``cores_note``. A site that names ``none`` itself submits there as ``mace submit`` does;
    its preview queues nothing (``preview_env``)."""
    from mace.submission import scheduler, site as site_mod
    try:
        explicit = getattr(site_mod.load(env), "scheduler", scheduler.AUTO) or scheduler.AUTO
    except Exception:  # boundary: an unreadable site file (mace submit reports it); the queue reads keep auto
        explicit = scheduler.AUTO
    try:
        backend = scheduler.for_site(env=env)
        ok, why = backend.available(env)
    except scheduler.SchedulerUnavailable as exc:
        backend, ok, why = scheduler.get(explicit), False, str(exc)
    if not ok and explicit == scheduler.AUTO:
        # auto found no queue it can use here: no SLURM, and why MACE's local queue cannot run jobs here either
        none_ok, none_why = scheduler.get("none").available(env)
        why = "No SLURM on this machine" + ("" if none_ok or not none_why else f". {none_why}")
    choice, title = QUEUE_WORDS.get(backend.name, (backend.label, f"Submit to {backend.label}"))
    out = {"name": backend.name, "label": backend.label, "choice": choice, "title": title, "can_submit": bool(ok),
           "reason": "" if ok else why}
    # the Site rows this queue can answer, and the one line that says what the dialog leaves out (U-049)
    out["site_rows"] = [k for k in SITE_ROWS if k not in NOT_ANSWERED.get(backend.name, ())]
    if backend.name in SITE_NOTES:
        out["site_note"] = SITE_NOTES[backend.name]
    if backend.name == "none":
        from mace.submission.scheduler import local
        try:
            s = site_mod.load(env)
        except site_mod.SiteConfigError:
            s = site_mod.Site()
        limit, note = local.core_limit(s)
        out.update(cores=limit, cores_note=note, cores_source="[scheduler.none] cores" if s.scheduler_none_cores
                   else "built-in: half this machine's cores")
        out["site_note"] = out["site_note"].format(cores=f"{limit} core" + ("" if limit == 1 else "s"))
    return out


#: the commands that submit, in the preview's call log (the scripts the preview shows)
SUBMIT_TOOLS = ("sbatch", "qsub")
_RECORDER = """import fcntl, json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
log, counter = json.load(open(os.path.join(here, "record.json")))["log"], os.path.join(here, "counter")
tool, args = sys.argv[1], sys.argv[2:]
entry = {"tool": tool, "argv": [tool] + args, "cwd": os.getcwd(), "intercepted": True}
out = ""
if tool == "qsub":
    script = next((a for a in reversed(args) if not a.startswith("-")), None)
    text = ""
    if script:
        path = os.path.abspath(script)
        try:
            text = open(path, errors="replace").read()
        except OSError:
            text = ""
        entry["script"] = path
    entry["script_text"] = text
    if not script or not text:
        sys.stderr.write("qsub: script file cannot be loaded\\n")
        status = 1
    else:
        with open(counter, "a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.seek(0)
            raw = fh.read().strip()
            n = int(raw) + 1 if raw.isdigit() else 900000000
            fh.seek(0)
            fh.truncate()
            fh.write(str(n))
        entry["job_id"] = str(n)
        array = any(line.startswith(("#PBS -J", "#PBS -t")) for line in text.splitlines())
        out = f"{n}[].preview\\n" if array else f"{n}.preview\\n"
        status = 0
else:
    status = 0
with open(log, "a") as fh:
    fcntl.flock(fh, fcntl.LOCK_EX)
    fh.write(json.dumps(entry) + "\\n")
sys.stdout.write(out)
sys.exit(status)
"""


def _record_launchers(work: Path, tools: Sequence[str], log: Path) -> Path:
    """A folder of recording launchers for ``tools`` (each call goes to ``log``, as the SLURM shim's do; qsub
    answers a made-up id from 900000000 up); nothing they are named after is ever run."""
    d = Path(work) / "shim-recorded"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    (d / "record.py").write_text(_RECORDER)
    (d / "record.json").write_text(json.dumps({"log": str(log)}))
    for tool in tools:
        # the launcher names no folder of the user's (PBS's wrapper check reads a qsub's first lines for "slurm")
        p = d / tool
        p.write_text(f"#!/bin/sh\nexec '{sys.executable}' -I \"$(dirname \"$0\")/record.py\" {tool} \"$@\"\n")
        os.chmod(p, 0o700)
    return d


def _staged_site(env: Dict[str, str], work: Path, backend: str) -> str:
    """A copy of the user's site.toml in ``work`` that says ``[scheduler] backend = <backend>`` (``site_edit``:
    every other line as written; a new file when the user has none)."""
    from mace.submission import site as site_mod, site_edit
    src = site_mod.config_path(env)
    try:
        text = src.read_text() if src is not None and src.is_file() else ""
        staged, _ = site_edit.edit_text(text, ("scheduler",), "backend", backend)
        copy = Path(work) / "preview-site.toml"
        copy.write_text(staged)
        copy.chmod(0o600)
    except (OSError, site_edit.EditError) as exc:
        raise SubmitError(f"The preview cannot keep the scheduler from running these jobs: {exc}")
    return str(copy)


def preview_env(env: Dict[str, str], work: Path, path: Optional[str] = None,
                log: Optional[Path] = None) -> Dict[str, str]:
    """The variables a preview's CLI children get over ``env`` (``path``: the preview's PATH, the SLURM recording
    shim first; ``log``: that shim's call log) so that the preview reaches no submit command on any backend (the
    GUI never submits on its own) and renders the job scripts the real run writes:

    * SLURM: the shim records sbatch and SLURM's other state changes;
    * PBS (auto's pick here, or named): recording launchers for qsub and PBS's job actions go first on PATH (qstat
      reads pass through), the SLURM shim covers only the SLURM commands this machine has, and the preview's site
      copy names ``pbs``; the scripts get PBS's header as the real run's do;
    * MACE's local queue: its folder is one the children cannot write; a site that names it itself
      (``[scheduler] backend = "none"``) would refuse that folder, so the preview's site copy says ``auto``, which
      takes the shim's SLURM (the local queue's scripts are SLURM's form);
    * a backend that declares no preview (``Scheduler.preview`` empty): no preview (SubmitError).

    Each backend declares which of these is its own (``Scheduler.preview``: "shim", "recorded" with its
    ``preview_launchers``, "local").

    The site copy is the user's site.toml with that one line (``_staged_site``); the real run reads the user's own
    file. No account is built in, so the preview's job scripts name the account exactly as the real run's do.
    Submit's preview and the workflow builder's take the same variables. A preview reads the site record
    (site_detected.json) and never writes it: versions.READ_ONLY_ENV (brief PX-ACCT section 8.2)."""
    from mace.codes import versions
    out = {"MACE_LOCAL_QUEUE_DIR": os.path.join(os.devnull, "mace-preview-queue"), versions.READ_ONLY_ENV: "1"}
    from mace.submission import scheduler, site as site_mod
    try:
        conf = site_mod.load(env)
    except Exception:  # boundary: an unreadable site file; the preview's mace submit refuses it, as the real one does
        return out
    named = getattr(conf, "scheduler", scheduler.AUTO) or scheduler.AUTO
    try:
        backend = scheduler.for_site(conf, env).name
    except scheduler.SchedulerUnavailable:
        # the named backend cannot act here: the preview's mace submit refuses it as the real one does
        backend = named
        if scheduler.get(backend).preview == "recorded":
            return out
    sched = scheduler.get(backend)
    if sched.preview == "recorded":
        d = _record_launchers(work, sched.preview_launchers, Path(log) if log else Path(work) / "shim.log")
        # SLURM's recording shim only for the SLURM commands this machine has (a SLURM command on PATH makes the
        # workflow's scripts keep SLURM's form, so the shim's full set would show scripts the run does not write)
        front = [d]
        shim_dir = Path(path.split(os.pathsep, 1)[0]) if path else None
        if shim_dir is not None and (shim_dir / "sbatch").is_file():
            import shutil
            here = Path(work) / "shim-present"
            here.mkdir(mode=0o700, exist_ok=True)
            for tool in shim.TOOLS:
                if shutil.which(tool, path=env.get("PATH", os.defpath)) and not (here / tool).exists():
                    (here / tool).symlink_to(shim_dir / tool)
            front.append(here)
        out["PATH"] = os.pathsep.join([*map(str, front), env.get("PATH", "")])
        if named != backend:
            out["MACE_SITE_CONFIG"] = _staged_site(env, work, backend)
    elif sched.preview == "local":
        # the site names the local queue itself (auto is never a registry name: for_site resolved it above)
        if named != scheduler.AUTO and scheduler.get(named).preview == "local":
            out["MACE_SITE_CONFIG"] = _staged_site(env, work, scheduler.AUTO)
    elif sched.preview != "shim":
        raise SubmitError(f"A preview cannot keep {sched.label} from running these jobs yet; "
                          "use mace submit --nosubmit in a terminal to see the job scripts")
    return out


def capabilities(network: bool) -> Dict[str, Any]:
    from mace.utils import node_exclusion
    env = submit_env()
    from mace.queue.slurm_ids import own_job_ids
    from mace.submission.local_run import gateway_reason
    try:
        user = getpass.getuser()
    except Exception:
        user = ""
    tools = {t: bool(which(t, env)) for t in ("sbatch", "squeue", "scancel", "sacct")}
    le = login_env()
    # the runtime estimate's least number of similar finished runs (mace cluster estimate's rule), for its one line
    from mace.cluster.history import MIN_NEIGHBORS
    return {**tools, "in_slurm_job": bool(le.get("SLURM_JOB_ID")), "slurm_job_id": le.get("SLURM_JOB_ID") or None,
            "own_job_ids": sorted(own_job_ids(le)), "user": user,
            "local_run_hint": gateway_reason(le, socket.gethostname()), "network": network,
            "auto_preview_max": AUTO_PREVIEW_MAX, "exclude_groups": node_exclusion.submit_groups(env),
            "estimate_min_runs": MIN_NEIGHBORS,
            "scheduler": scheduler_info(env)}
