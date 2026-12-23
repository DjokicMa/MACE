"""Run CRYSTAL decks on the node you are on, without SLURM (`mace run`).

For the calculations that take seconds or minutes - a MATDUMP, BAND/DOSS/POTC
properties, a small SP, a quick rerun - on a cluster's development node.

Each deck runs through the job script `mace submit` would submit: the shipped
generator (submitcrystal23.sh for a .d12, submit_prop.sh for a .d3) writes it
into <deck dir>/.mace_local/<job>.sh, and it runs under `bash --login` the way
SLURM runs it, with SLURM_SUBMIT_DIR=<deck dir> and SLURM_NTASKS=<ranks>. So
the staging (INPUT, fort.9/fort.20/fort.34), the per-job scratch directory
($SCRATCH/crys23/<job>, crys23/prop/<job>) and the copy-back names (.out, .f9,
.BAND.DAT, .DOSS.DAT, .f25, ...) are the ones a SLURM job has; there is no
second copy of them here. MACE_LOCAL_RUN=1 makes the script skip its completion
callback (it would submit follow-up jobs from the dev node).

What this module adds around the script:

* guards before anything is written: not on the login gateway, not inside a
  SLURM job, CRYSTAL loadable, cores and timeout below the dev-node limits
  (every process there is stopped after 2 h of CPU time), deck names the
  script can use;
* the order: every .d12 first, then each .d3 after the SCF that feeds it, with
  the SCF's fresh <scf>.f9 copied to <d3>.f9 (the copy opt2d3 makes);
* supervision: the script runs in a session of its own. Ctrl-C, a hang-up or
  the timeout stops the whole session (SIGTERM to the process group, then
  SIGKILL to anything left in the session), so no CRYSTAL rank is left behind
  and no half-written .f9 is copied back;
* the verdict, read from this run's <job>.out with MACE's completion check.

The job's own log (what SLURM would write to <job>-<jobid>.o) is
<job>-local.o; "local" is no number, so nothing reads it as a SLURM job id.
"""

import argparse
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

SUBMISSION_DIR = Path(__file__).resolve().parent
LOCAL_MARKER = "# LOCAL RUN."

DEFAULT_CORES = 4
MAX_CORES = 16
POLITE_CORES = 8
DEFAULT_TIMEOUT = 30 * 60
MAX_TIMEOUT = 115 * 60          # MSU HPCC dev nodes stop a process at 2 h of CPU time
CPU_LIMIT_MARGIN = 5 * 60
TIMEOUT_HELP = ("wall time per deck: 90s, 30m, 1h or H:MM:SS (default: 30m; at most the node's CPU-time "
                "limit (ulimit -t) minus 5m, 1h55m on MSU HPCC, or [local_run] max_time)")
KILL_GRACE = 15                 # seconds between SIGTERM and SIGKILL
CLAIM_REFRESH = 15              # a running mace run touches its claims this often
CLAIM_STALE = 120               # a claim not touched for this long is a dead run's
STOP_MARK = "mace run: STOPPED"     # completion_checker reads this line in the .out

# What the job script can take: it uses $DIR/$JOB unquoted, as under SLURM.
# '+' is in MACE's own names (<base>_charge+potential.d3).
PATH_OK = re.compile(r"^[A-Za-z0-9._+,=^/-]+$")
# opt2d3's deck names after the base: the type, and "_pato" for the second deck of a difference density
PROP_TYPE_RE = re.compile(r"(charge\+potential(?:_pato)?|transport|potential|charge(?:_pato)?|orbitals|coop|xfac(?:_pato)?|spolbp(?:_ref|_pol)?|band"
                          r"|doss)\d*", re.IGNORECASE)
PARENT_SUFFIXES = ("_opt", "_sp", "_OPT", "_SP")      # what opt2d3 strips
# Point the queue manager at a workflow context database or plan; never
# carried into a local run.
WORKFLOW_ENV = ("MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE", "MACE_DB_PATH")

EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_TIMEOUT = 0, 1, 2, 124


class Refusal(Exception):
    """Nothing was run: a guard or the command line said no."""


# --------------------------------------------------------------------------
# --scratch DIR (mace run and mace submit, decision 29)
# --------------------------------------------------------------------------

SCRATCH_TOKEN = ".mace_scratch"
#: --no-scratch (mace run and mace submit; forty-second round; for CRYSTAL and QE Marcus, round 207: "Actually
#: lets keep the default for crystal and QE to run in scratch but give option to run it locally"): the run stays
#: in the input's own folder. LAMMPS's job template has an in-place branch (the anchor below); a CRYSTAL or QE job
#: script gets NO_SCRATCH_GUARD instead (with_scratch), so their generators and default scripts are unchanged.
#: The scratch choice it stands for is not a path, so no --scratch value (scratch_choice) ever resolves to it.
NO_SCRATCH = "--no-scratch"
#: the line of such a template before its scratch guard, and the line written after it for --no-scratch
NO_SCRATCH_ANCHOR = 'MACE_NO_SCRATCH=""'
NO_SCRATCH_LINE = "MACE_NO_SCRATCH=1"
#: --no-scratch in a job script whose template has no in-place branch (CRYSTAL decks, QE inputs): these lines
#: after the scratch guard's $TMPDIR candidate (SCRATCH_ANCHORS[0]) leave the guard one directory, the input's
#: folder with the scratch subfolder of the job (crys23/<job>, crys23/prop/<job>, qe/<job>): CRYSTAL's work
#: files (INPUT, fort.9, OPTINFO.DAT ...) have fixed names, which two decks of one folder would otherwise share.
NO_SCRATCH_GUARD = (NO_SCRATCH_LINE,
                    'MACE_SCRATCH_TRY=("$DIR$MACE_SCRATCH_SUFFIX"); MACE_SCRATCH_WANTED=$DIR$MACE_SCRATCH_SUFFIX')
#: the one warning of a run in place (Marcus, round 206), printed by mace run and mace submit and shown by the
#: GUI's Submit and Run dialog beside its "No scratch folder" box
NO_SCRATCH_WARNING = "--no-scratch: the run's files go into the input's folder and can fill that drive quickly"
SCRATCH_HELP = ("put DIR (or .mace_scratch, the deck folder's) first in the job script's scratch list; "
                "default $SCRATCH/crys23")
NO_SCRATCH_HELP = ("run in the input's own folder instead of a scratch folder (CRYSTAL and Quantum ESPRESSO: in its "
                   "crys23/ or qe/ subfolder); the run's files can fill that drive quickly; not with --scratch")
#: --no-scratch with --scratch DIR, refused in these words by both commands and by the GUI's submit dialog
NO_SCRATCH_WITH_DIR = "give --scratch DIR or --no-scratch, not both"
#: mace submit --scratch with --track/--progress (the queue manager writes those job scripts; P5-D, 1.1.7),
#: refused in these words by the CLI and by the GUI's submit dialog
SCRATCH_TRACKED_REFUSAL = ("--scratch is not applied to tracked submissions in this release; submit without "
                           "--track/--progress, or run the decks with mace run --scratch")
NO_SCRATCH_TRACKED_REFUSAL = ("--no-scratch is not applied to tracked submissions in this release; submit without "
                              "--track/--progress, or run the input with mace run --no-scratch")


def scratch_choice(value: str, cwd: Path) -> str:
    """The --scratch value as the job script takes it: .mace_scratch as given
    (the deck folder's, $DIR/.mace_scratch in the job), anything else
    ~-expanded, made absolute against ``cwd`` and normalized. Raises Refusal
    for a value the job script cannot use."""
    from mace.submission.site import SCRATCH_RE
    if value == SCRATCH_TOKEN:
        return value
    if not value or not value.strip():
        raise Refusal("--scratch needs a directory: an absolute path, ~/..., a path relative to here, "
                      "or .mace_scratch")
    path = os.path.normpath(os.path.join(str(cwd), os.path.expanduser(value)))
    if not path.strip("/"):
        raise Refusal("--scratch /: the file system root cannot be the scratch directory; "
                      "give a directory below it")
    if not SCRATCH_RE.fullmatch(path) or any(c in path for c in "${}"):
        raise Refusal("--scratch: the job script takes only letters, digits and . _ + @ - / in this path "
                      "(at most 250 characters); choose another directory")
    if os.path.exists(path) and not os.path.isdir(path):
        raise Refusal(f"--scratch {path}: it exists and is not a directory")
    return path


def scratch_root(deck_dir: Path, choice: Optional[str]) -> str:
    """The chosen directory of one deck (the token: <deck dir>/.mace_scratch);
    "$SCRATCH" without the flag."""
    if not choice:
        return "$SCRATCH"
    if choice == NO_SCRATCH:
        return str(deck_dir)
    return str(deck_dir / SCRATCH_TOKEN) if choice == SCRATCH_TOKEN else choice


def no_scratch_refusal(label: str) -> str:
    """The refusal of --no-scratch for code ``label``, whose job template has no in-place branch."""
    return f"{label} always runs in a scratch folder"


def scratch_line(choice: str) -> str:
    """The line that names ``choice`` in the job script."""
    if choice == NO_SCRATCH:
        return NO_SCRATCH_LINE
    root = "$DIR/.mace_scratch" if choice == SCRATCH_TOKEN else choice
    stop = "$DIR" if choice == SCRATCH_TOKEN else choice
    return f"MACE_SCRATCH_CHOSEN={root}; MACE_SCRATCH_STOP={stop}"


def carries_scratch(text: str, choice: str) -> bool:
    """True when a job script's ``text`` puts ``choice`` first."""
    return scratch_line(choice) in text.splitlines()


# The generators (submitcrystal23.sh, submit_prop.sh) are never changed for
# --scratch: a job script is generated exactly as without it, and the two
# blocks below go into the written <job>.sh, each after its anchor line of the
# SCRATCH GUARD. A script without both anchors (an older or custom generator)
# cannot carry the flag.
SCRATCH_ANCHORS = ('[ -n "$TMPDIR" ] && MACE_SCRATCH_TRY+=("$TMPDIR$MACE_SCRATCH_SUFFIX")',
                   "# END SCRATCH FALLBACK CLEANUP")
SCRATCH_PREPEND = ('MACE_SCRATCH_TRY=("$MACE_SCRATCH_CHOSEN$MACE_SCRATCH_SUFFIX" "${MACE_SCRATCH_TRY[@]}"); '
                   'MACE_SCRATCH_WANTED=$MACE_SCRATCH_CHOSEN$MACE_SCRATCH_SUFFIX')
SCRATCH_CLEANUP = (
    "# CHOSEN SCRATCH CLEANUP (--scratch): after a normal end, the per-deck directory MACE made under the",
    "# chosen directory is removed with its empty parents, never the chosen directory itself.",
    'if [ "$scratch" = "$MACE_SCRATCH_WANTED" ]; then',
    '  if grep -q "EEEEEEEEEE TERMINATION" "$DIR/$JOB.out" 2>/dev/null; then',
    '    rm -rf "$scratch/$JOB"',
    "    MACE_D=$scratch",
    '    while [ "$MACE_D" != "$MACE_SCRATCH_STOP" ] && [ "$MACE_D" != "/" ] && rmdir "$MACE_D" 2>/dev/null; '
    'do MACE_D=$(dirname "$MACE_D"); done',
    '    echo "scratch: removed $scratch/$JOB after the run (--scratch)" | tee -a "$DIR/$JOB.out"',
    "  else",
    '    echo "scratch: kept $scratch/$JOB, as the run did not reach its normal end (remove it by hand once no '
    'restart needs it)" | tee -a "$DIR/$JOB.out"',
    "  fi",
    "fi",
)


def has_scratch_anchors(text: str, choice: Optional[str] = None) -> bool:
    """True when a generator's or job script's ``text`` holds each anchor line
    of the --scratch blocks exactly once (for ``choice`` NO_SCRATCH, the
    --no-scratch choice: the line before the in-place branch, or the scratch
    guard's $TMPDIR candidate that NO_SCRATCH_GUARD follows)."""
    lines = text.splitlines()
    if choice == NO_SCRATCH:
        return lines.count(NO_SCRATCH_ANCHOR) == 1 or lines.count(SCRATCH_ANCHORS[0]) == 1
    return all(lines.count(a) == 1 for a in SCRATCH_ANCHORS)


def with_scratch(text: str, choice: str, *, out: str = ".out", finished: str = "EEEEEEEEEE TERMINATION") -> str:
    """The job script ``text`` with ``choice`` first in its scratch list (after
    the $TMPDIR candidate) and the chosen directory's cleanup (after the
    fallback cleanup). ``out``/``finished``: the suffix of the job's output and
    the line its normal end prints (CRYSTAL's by default; another code's from
    its runtime module). Raises ValueError when an anchor line is missing or the
    script already names a chosen directory. ``choice`` NO_SCRATCH: only the line
    that turns on the in-place branch, after its anchor (no chosen directory,
    so nothing to put first or clean up); in a script without that branch
    (CRYSTAL, QE) NO_SCRATCH_GUARD after the $TMPDIR candidate."""
    lines = text.split("\n")
    if any(l.startswith("MACE_SCRATCH_CHOSEN=") or l == NO_SCRATCH_LINE for l in lines):
        raise ValueError("it already names a --scratch directory")
    if choice == NO_SCRATCH:
        if lines.count(NO_SCRATCH_ANCHOR) == 1:
            i = lines.index(NO_SCRATCH_ANCHOR) + 1
            lines[i:i] = [NO_SCRATCH_LINE]
        elif lines.count(SCRATCH_ANCHORS[0]) == 1:
            i = lines.index(SCRATCH_ANCHORS[0]) + 1
            lines[i:i] = list(NO_SCRATCH_GUARD)
        else:
            raise ValueError(f"neither {NO_SCRATCH_ANCHOR!r} nor {SCRATCH_ANCHORS[0]!r} is in it exactly once")
        return "\n".join(lines)
    if choice != SCRATCH_TOKEN and not choice.startswith("/"):
        raise ValueError(f"--scratch {choice} is neither .mace_scratch nor an absolute directory")
    for anchor in SCRATCH_ANCHORS:
        if lines.count(anchor) != 1:
            raise ValueError(f"the line {anchor!r} is not in it exactly once")
    j = lines.index(SCRATCH_ANCHORS[1]) + 1
    cleanup = list(SCRATCH_CLEANUP)
    if (out, finished) != (".out", "EEEEEEEEEE TERMINATION"):
        cleanup = [l.replace('"$DIR/$JOB.out"', f'"$DIR/$JOB{out}"').replace(
            '"EEEEEEEEEE TERMINATION"', f'"{finished}"') for l in cleanup]
    lines[j:j] = cleanup
    i = lines.index(SCRATCH_ANCHORS[0]) + 1
    lines[i:i] = [scratch_line(choice), SCRATCH_PREPEND]
    return "\n".join(lines)


def add_scratch(script, choice: str, **output) -> None:
    """Write the --scratch blocks into the generated job script ``script`` and,
    when the generator stamped it, stamp it again (as
    job_script_age.set_in_place does), so it still counts as a script MACE
    wrote and nobody changed. Raises ValueError (nothing written) when an
    anchor line is missing."""
    from mace.submission import job_script_age as age
    script = Path(script)
    data = script.read_bytes().decode("utf-8")
    stamped = age.generated_unmodified(script)
    body = data.rstrip("\n").rpartition("\n")[0] + "\n" if stamped else data
    body = with_scratch(body, choice, **output)
    if stamped:
        raw = body.encode("utf-8")
        body += f"{age.MARKER_PREFIX}{age.posix_cksum(raw)} {len(raw)}\n"
    script.write_bytes(body.encode("utf-8"))


def check_scratch_generators(decks, choice: Optional[str] = None) -> None:
    """Refuse --scratch (nothing run) when a deck's generator would write a
    job script without the anchor lines of the --scratch blocks; --no-scratch
    (``choice`` NO_SCRATCH) at the first deck whose generator has no in-place
    branch, in words that name its code."""
    for d in decks:
        generator = d.generator
        try:
            text = Path(generator).read_text(errors="ignore")
            if d.backend is not None:
                text = _site_mod().expand_prelude(text, generator=generator)
        except (OSError, ValueError):
            text = ""
        if choice == NO_SCRATCH and not has_scratch_anchors(text, choice):
            from mace import codes
            name = d.backend.name if d.backend is not None else codes.code_or_default(None)
            raise Refusal(no_scratch_refusal(codes.entry(name).label))
        if choice != NO_SCRATCH and not has_scratch_anchors(text):
            raise Refusal(f"{d.job}.sh would be written by a generator that predates --scratch ({generator}); "
                          f"nothing was run")


def _short_hash(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()[:10]


def say(*parts, err: bool = False) -> None:
    """Print, and survive a terminal that has gone away (after a hang-up the
    cleanup must still reach the SIGKILL sweep)."""
    try:
        print(*parts, file=sys.stderr if err else sys.stdout, flush=True)
    except (OSError, ValueError):
        pass


def fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s"


def parse_duration(text: str) -> int:
    """'90s', '30m', '1h', '1:30:00' or a bare number of seconds."""
    t = text.strip().lower()
    m = re.fullmatch(r"(\d+)\s*([smh]?)", t)
    if m:
        value = int(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)]
    else:
        m = re.fullmatch(r"(\d+):([0-5]?\d):([0-5]?\d)", t)
        if not m:
            raise ValueError(f"cannot read the time {text!r} (use 90s, 30m, 1h or H:MM:SS)")
        value = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    if value <= 0:
        raise ValueError(f"the timeout must be positive, not {text!r}")
    return value


def _cpu_limit() -> Optional[int]:
    """This process's CPU-time limit in seconds (ulimit -t), or None."""
    try:
        import resource
        soft = resource.getrlimit(resource.RLIMIT_CPU)[0]
        unlimited = resource.RLIM_INFINITY
    except (ImportError, OSError, ValueError):
        return None
    if soft == unlimited or soft < 0:
        return None
    return soft


def timeout_cap():
    """(longest timeout allowed or None for no cap, the CPU-time limit
    behind it or None, why): [local_run] max_time when set; else on MSU HPCC
    1h55m (its dev nodes stop a process at 2 h of CPU time); elsewhere the
    node's own CPU-time limit minus 5 minutes, or no cap."""
    soft = _cpu_limit()
    ulimit_text = (f"this node stops any process after {fmt_duration(soft)} of CPU time (ulimit -t)"
                   if soft is not None else "")
    site = _site_mod()
    configured = site.safe_load().run_max_time
    if configured:
        if soft is not None and soft - CPU_LIMIT_MARGIN < configured:
            return soft - CPU_LIMIT_MARGIN, soft, ulimit_text
        return configured, None, f"[local_run] max_time allows at most {fmt_duration(configured)}"
    if site.msu_hpcc():
        if soft is None:
            return MAX_TIMEOUT, None, f"mace run allows at most {fmt_duration(MAX_TIMEOUT)}"
        return min(MAX_TIMEOUT, soft - CPU_LIMIT_MARGIN), soft, ulimit_text
    if soft is not None:
        return soft - CPU_LIMIT_MARGIN, soft, ulimit_text
    return None, None, ""


def available_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def gateway_reason(env, hostname: str) -> Optional[str]:
    if "/gateway/" in env.get("MODULEPATH", ""):
        return "its MODULEPATH is the gateway's"
    host = hostname.lower()
    if host.startswith("gateway") or host.endswith(".dmz"):
        return f"the host is {hostname}"
    return None


def _site_mod():
    from mace.submission import site
    return site


def _rt():
    from mace.codes.crystal import runtime
    return runtime


def _code_rt(backend):
    """The run-time module of a code other than CRYSTAL: ``<package>.runtime`` beside its backend
    module (``mace.codes.<code>.runtime``; CODES §14), reached through the backend, never by name."""
    import importlib
    return importlib.import_module(type(backend).__module__.rpartition(".")[0] + ".runtime")


def input_backend(path: Path):
    """The code that claims ``path`` by its content (``mace.codes.for_input``), or None."""
    from mace import codes
    return codes.for_input(path)


# Import-compatible names, served by mace/codes/crystal/runtime.py (imported
# on first use, so `mace --help`, which imports this module, loads none of it).
_RUNTIME_NAMES = {"GENERATORS": lambda rt: rt.generators(), "SCRATCH_SUBDIR": lambda rt: rt.SCRATCH_SUBDIR,
                  "CRYSTAL_MODULE": lambda rt: rt.builtin_module(), "BINARIES": lambda rt: rt.BINARIES}


def __getattr__(name):
    if name in _RUNTIME_NAMES:
        return _RUNTIME_NAMES[name](_rt())
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _site_resolution():
    """The CRYSTAL module(s) the job script loads: ``runtime.site_resolution``."""
    return _rt().site_resolution()


def crystal_root():
    """Where the job script's CRYSTAL will come from, (source, root): ``runtime.crystal_root``."""
    return _rt().crystal_root()


# --------------------------------------------------------------------------
# Decks and the order they run in
# --------------------------------------------------------------------------

class Deck:
    def __init__(self, path: Path, backend=None):
        self.path = path
        self.dir = path.parent
        self.job = path.stem
        # backend: the code that claimed an input that is not a .d12/.d3 deck (input_backend)
        self.backend = backend
        self.kind = "scf" if path.suffix == ".d12" or backend is not None else "prop"
        self.parent: Optional["Deck"] = None
        self.ambiguous: List["Deck"] = []
        self.parts: List["Deck"] = []        # SPOLBP's third deck: its two POLARI decks in this run
        if backend is None:
            self.calc_type = deck_calc_type(path, self.kind)
        else:
            from mace.codes.input_kind import kind_or_refusal
            self.calc_type, why = kind_or_refusal(backend, path, path.read_text(errors="replace"))
            if why:
                raise Refusal(f"{path.name}: {why}")
        self.status = "not run"
        self.note = ""
        self.f9_fresh = False
        self.out_fresh = False

    @property
    def out(self) -> Path:
        if self.backend is not None:
            return Path(self.backend.output_for(self.path))
        return self.dir / f"{self.job}.out"

    @property
    def code(self) -> Optional[str]:
        return None if self.backend is None else self.backend.name

    @property
    def generator(self) -> Path:
        if self.backend is not None:
            return Path(self.backend.job_template(self.kind))
        return _rt().generators()[self.kind]

    @property
    def scratch_subdir(self) -> str:
        if self.backend is not None:
            return self.backend.scratch_subdir(self.kind)
        return _rt().SCRATCH_SUBDIR[self.kind]

    @property
    def f9(self) -> Path:
        return self.dir / f"{self.job}.f9"

    @property
    def log(self) -> Path:
        return self.dir / f"{self.job}-local.o"


def deck_calc_type(path: Path, kind: str) -> str:
    try:
        from mace.utils.calc_detection import deck_records, d3_calc_type, d12_calc_type
        records = deck_records(path.read_text(errors="ignore"), is_d3=(kind == "prop"))
        if kind == "prop":
            return d3_calc_type(records) or "properties"
        return d12_calc_type(records)
    except Exception:
        return "properties" if kind == "prop" else "SCF"


def collect_decks(targets) -> List[Deck]:
    paths = []
    backends = {}        # an input another code claims by its content (a .pwi)
    for target in targets or ["."]:
        p = Path(os.path.abspath(target))
        if p.is_dir():
            found = sorted(p.glob("*.d12")) + sorted(p.glob("*.d3"))
            if not found:
                say(f"mace run: no .d12 or .d3 decks in {p}")
            paths.extend(found)
        elif p.is_file():
            if p.suffix not in (".d12", ".d3"):
                backend = input_backend(p)
                if backend is None:
                    raise Refusal(f"{target} is not a .d12 or .d3 deck")
                backends[p] = backend
            paths.append(p)
        else:
            raise Refusal(f"{target}: no such file or directory")
    seen, unique = set(), []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    if not unique:
        raise Refusal("no decks to run")
    for p in unique:
        if not PATH_OK.match(str(p)):
            raise Refusal(f"{p}: the job script cannot use this path (it takes letters, digits "
                          "and . _ + , = ^ - only, as under SLURM); rename or move the deck")
    return [Deck(p, backends.get(p)) for p in unique]


def parent_matches(scf_job: str, prop_job: str) -> bool:
    """opt2d3 names the deck of <scf> <base>_<type>[N], where <base> is the SCF
    name with one trailing _opt/_sp taken off - or the whole name, when the
    _opt and _sp outputs sit side by side."""
    bases = {scf_job}
    for suffix in PARENT_SUFFIXES:
        if scf_job.endswith(suffix):
            bases.add(scf_job[:-len(suffix)])
            break
    for base in bases:
        if prop_job.startswith(base + "_") and PROP_TYPE_RE.fullmatch(prop_job[len(base) + 1:]):
            return True
    return False


def plan(decks: List[Deck], scratch: Optional[str] = None) -> List[Deck]:
    """Every .d12 first, then the .d3 decks, each knowing its parent SCF.
    ``scratch``: the --scratch choice (decks clash in the directory it names)."""
    by_name = {}
    for d in decks:
        clash = by_name.get((d.dir, d.job))
        if clash:
            raise Refusal(f"{clash.path.name} and {d.path.name} would both write {d.job}.out "
                          f"in {d.dir}; run them separately")
        by_name[(d.dir, d.job)] = d
    by_scratch = {}
    for d in decks:
        root = scratch_root(d.dir, scratch)
        clash = by_scratch.get((root, d.kind, d.job))
        if clash:
            raise Refusal(f"{clash.path} and {d.path} would share the scratch directory "
                          f"{root}/{d.scratch_subdir}/{d.job}; run them separately")
        by_scratch[(root, d.kind, d.job)] = d
    scf = sorted((d for d in decks if d.kind == "scf"), key=lambda d: str(d.path))
    # SPOLBP's third deck after its two POLARI decks, whose unit 27 it reads (the others by path, as before)
    prop = sorted((d for d in decks if d.kind == "prop"),
                  key=lambda d: str(d.dir / d.job) + "_~" if _is_spolbp_main(d) else str(d.path))
    for d in prop:
        if _is_spolbp_main(d):
            d.parts = [p for p in prop if p.dir == d.dir and p.job in (f"{d.job}_ref", f"{d.job}_pol")]
        if d.calc_type == "SPOLBP" and d.job.endswith("_ref"):
            continue        # the reference structure's POLARI deck: its own .f9 (opt2d3's copy), not the SCF's
        parents = [s for s in scf if s.dir == d.dir and parent_matches(s.job, d.job)]
        if len(parents) == 1:
            d.parent = parents[0]
        elif len(parents) > 1:
            d.ambiguous = parents
    return scf + prop


# --------------------------------------------------------------------------
# Running one deck
# --------------------------------------------------------------------------

def file_sig(path: Path):
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def rewritten(path: Path, before) -> bool:
    """Written by this run: not there before, or changed since."""
    now = file_sig(path)
    return now is not None and now != before


class StopFlag:
    def __init__(self):
        self.signum = None
        self.count = 0

    def __call__(self, signum, frame):
        if self.signum is None:
            self.signum = signum
        self.count += 1


def session_members(sid: int) -> List[int]:
    """Live processes of session ``sid`` (Linux /proc; [] elsewhere)."""
    if not os.path.isdir("/proc"):
        return []
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == os.getpid():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as fh:
                data = fh.read().decode("ascii", "replace")
        except OSError:
            continue
        fields = data[data.rfind(")") + 2:].split()
        if len(fields) >= 4 and fields[0] != "Z" and fields[3] == str(sid):
            found.append(int(name))
    return found


def _signal_group(pgid: int, sig) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def stop_session(proc, sid: int, stop: StopFlag, grace: float = KILL_GRACE) -> List[int]:
    """SIGTERM the job's process group (bash, mpirun, hydra - which hands it to
    the ranks), then SIGKILL whatever is left in its session. A second Ctrl-C
    skips the wait. Returns the pids still alive afterwards."""
    asked = stop.count
    _signal_group(sid, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if proc.poll() is not None and not session_members(sid):
            break
        if stop.count > asked:
            break
        time.sleep(0.2)
    for pid in session_members(sid):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    _signal_group(sid, signal.SIGKILL)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    deadline = time.monotonic() + 5
    while session_members(sid) and time.monotonic() < deadline:
        time.sleep(0.1)
    return session_members(sid)


def append_log(log: Path, text: str) -> None:
    try:
        with open(log, "a") as fh:
            fh.write(text.rstrip("\n") + "\n")
    except OSError:
        pass


def child_env(deck: Deck, ranks: int) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("SLURM_") and k not in WORKFLOW_ENV}
    env["SLURM_SUBMIT_DIR"] = str(deck.dir)
    env["SLURM_NTASKS"] = str(ranks)
    env["MACE_LOCAL_RUN"] = "1"
    return env


def generate_script(deck: Deck, scratch: Optional[str] = None, timeout: Optional[int] = None,
                    ranks: Optional[int] = None) -> Path:
    """The job script `mace submit` would submit, written to .mace_local/ so a
    <job>.sh of the user's own is never touched, and always fresh (an old one
    could lack the LOCAL RUN block and would run the completion callback).
    ``scratch``: the --scratch choice, written into the generated script.
    The input of another code (``deck.backend``) is generated from its job
    template with the prelude expanded and its generation-time inputs
    (``timeout``: the --timeout seconds; ``ranks``: the MPI ranks)."""
    local = deck.dir / ".mace_local"
    local.mkdir(exist_ok=True)
    script = local / f"{deck.job}.sh"
    if script.exists():
        script.unlink()
    output = {}
    if deck.backend is not None:
        rt = _code_rt(deck.backend)
        output = {"out": deck.out.suffix, "finished": rt.NORMAL_END}
        r = _generate_code_script(deck, local, rt, timeout or DEFAULT_TIMEOUT, ranks or DEFAULT_CORES)
    else:
        # the site's account, partition and modules (mace/submission/site.py)
        generator, cleanup, _ = _site_mod().generator_for(_rt().generators()[deck.kind], deck.kind, local)
        try:
            r = subprocess.run(["bash", str(generator), deck.job], cwd=str(local),
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        finally:
            cleanup()
    if r.returncode != 0 or not script.is_file():
        raise RuntimeError(f"the job script generator failed: {(r.stderr or r.stdout).strip()}")
    if LOCAL_MARKER not in script.read_text(errors="ignore"):
        raise RuntimeError(f"{script} has no LOCAL RUN block (generator "
                           f"{deck.generator} is older than this mace run)")
    if scratch:
        try:
            add_scratch(script, scratch, **output)
        except ValueError:
            raise RuntimeError(f"{script} was written by a generator that predates --scratch "
                               f"({deck.generator})")
    return script


def _generate_code_script(deck: Deck, local: Path, rt, timeout: int, ranks: int):
    """Run the job template of ``deck``'s code in ``local``: the prelude expanded, the site's values
    applied (``site.customize_generator_text(..., code=)``), and the generation-time inputs of the
    code's runtime module (the sidecars of a hand-written input first) in the generator's
    environment (``generator_run.run_script_generator(..., env=)``)."""
    from mace.submission.generator_run import run_script_generator
    site = _site_mod()
    env = dict(os.environ)
    conf = site.load(env)
    site.resolve(conf, env, lambda t: say(f"  {t}"))
    template = deck.generator
    text = site.expand_prelude(template.read_text(), generator=template, env=env)
    text, _, _ = site.customize_generator_text(text, deck.kind, conf, None, calc_type=deck.calc_type,
                                               code=deck.code)
    gen_env = rt.local_generation_env(deck.path, site=conf, ntasks=ranks, timeout_s=timeout)
    generator = local / f".{template.stem}_site.{os.getpid()}.sh"
    fd = os.open(str(generator), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    try:
        return run_script_generator(generator, deck.job, local, env={**env, **gen_env})
    finally:
        try:
            generator.unlink()
        except OSError:
            pass


def verdict(deck: Deck, out_before):
    """(completed?, reason) from the .out this run wrote; another code's output
    by its backend's classify (completed, or failed with the error class)."""
    if not rewritten(deck.out, out_before):
        return False, f"no {deck.out.suffix} written"
    if deck.backend is not None:
        outcome, error_class = deck.backend.classify(deck.out)
        if outcome == "completed":
            return True, ""
        return False, f"the run did not finish ({error_class or outcome})"
    from mace.completion_checker import categorize_output_file
    category, _ = categorize_output_file(deck.out)
    if category.startswith("complete"):
        return True, ""
    from mace.submission.preflight import first_error_line
    try:
        text = deck.out.read_text(errors="ignore")
    except OSError:
        text = ""
    return False, first_error_line(text) or f"CRYSTAL did not finish ({category})"


def scratch_used(deck: Deck, record_before, scratch: Optional[str] = None) -> str:
    record = deck.dir / f".{deck.job}.scratch"
    if rewritten(record, record_before):
        try:
            return record.read_text().strip()
        except OSError:
            pass
    return scratch_text(deck, scratch)


def in_place_dir(deck: Deck) -> str:
    """Where --no-scratch runs ``deck``: the input's folder itself (a job template with the in-place branch,
    LAMMPS) or the job's scratch subfolder in it (NO_SCRATCH_GUARD: CRYSTAL decks, QE inputs)."""
    try:
        text = Path(deck.generator).read_text(errors="ignore")
    except (OSError, NotImplementedError):
        text = ""
    if NO_SCRATCH_ANCHOR in text.splitlines():
        return str(deck.dir)
    return f"{deck.dir}/{deck.scratch_subdir}/{deck.job}"


def scratch_text(deck: Deck, scratch: Optional[str] = None) -> str:
    """Where the job script runs ``deck`` before it runs: the chosen directory
    first with --scratch, the input's folder with --no-scratch, else $SCRATCH."""
    if scratch == NO_SCRATCH:
        return f"{in_place_dir(deck)} (the input's folder: --no-scratch)"
    where = f"{scratch_root(deck.dir, scratch)}/{deck.scratch_subdir}/{deck.job}"
    return f"{where} (first; then the job script's list)" if scratch else where


def run_deck(deck: Deck, opts, stop: StopFlag, host: str) -> None:
    """Run one deck's job script and set deck.status / deck.note."""
    try:
        script = generate_script(deck, getattr(opts, "scratch", None), getattr(opts, "timeout", None),
                                 getattr(opts, "cores", None))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        deck.status, deck.note = "failed", str(exc)
        return
    if stop.signum:
        deck.status = "not run"
        return
    out_before = file_sig(deck.out)
    f9_before = file_sig(deck.f9)
    record_before = file_sig(deck.dir / f".{deck.job}.scratch")
    how = f"{opts.cores} ranks"
    start = time.monotonic()
    with open(deck.log, "w") as fh:
        fh.write(f"mace run: {deck.job} on {host} ({how}, timeout "
                 f"{fmt_duration(opts.timeout)}), started {datetime.now().isoformat(timespec='seconds')}\n"
                 f"mace run: job script {script}\n")
    with open(deck.log, "ab") as logf:
        proc = subprocess.Popen(["bash", "--login", str(script)], cwd=str(deck.dir),
                                env=child_env(deck, opts.cores),
                                stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                                start_new_session=True)
    sid = proc.pid
    append_log(deck.log, f"mace run: session {sid}; if mace run itself is killed, stop the job "
                         f"with: pkill -s {sid}")
    deadline = start + opts.timeout
    reason = None
    while True:
        try:
            proc.wait(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            pass
        if stop.signum:
            reason = "interrupted"
            break
        if time.monotonic() >= deadline:
            reason = "timeout"
            break
    elapsed = time.monotonic() - start
    if reason:
        left = stop_session(proc, sid, stop)
        why = (f"timeout {fmt_duration(opts.timeout)}" if reason == "timeout"
               else f"interrupted ({signal.Signals(stop.signum).name})")
        used = scratch_used(deck, record_before, getattr(opts, "scratch", None))
        note = f"mace run: stopped ({why}) after {fmt_duration(elapsed)} on {host}; scratch kept at {used}"
        tmpdir = os.environ.get("TMPDIR")
        if tmpdir and used.startswith(tmpdir.rstrip("/") + "/"):
            note += " (in $TMPDIR, which nothing removes after a local run)"
        if left:
            note += f"; still running: {' '.join(map(str, left))}"
        append_log(deck.log, note)
        if rewritten(deck.out, out_before):
            # mpirun's "BAD TERMINATION" banner in the .out would read as a crash
            mark = ("DUE TO TIME LIMIT (mace run --timeout " + fmt_duration(opts.timeout) + ")"
                    if reason == "timeout"
                    else f"(interrupted, {signal.Signals(stop.signum).name})")
            append_log(deck.out, f"{STOP_MARK} {mark} on {host} after "
                                 f"{fmt_duration(elapsed)}; the calculation did not finish")
        deck.out_fresh = rewritten(deck.out, out_before)      # its partial output, for its row (U-301)
        deck.status = reason
        deck.note = why + (f"; still running: {' '.join(map(str, left))}" if left else "")
        deck.elapsed = elapsed
        return
    deck.elapsed = elapsed
    deck.out_fresh = rewritten(deck.out, out_before)
    ok, why = verdict(deck, out_before)
    deck.f9_fresh = rewritten(deck.f9, f9_before) and deck.f9.stat().st_size > 0
    deck.status = "completed" if ok else "failed"
    deck.note = why
    append_log(deck.log, f"mace run: {deck.status} after {fmt_duration(elapsed)}"
                         + (f" ({why})" if why else ""))


def hand_off(src: Path, dst: Path, stop: StopFlag) -> Optional[bool]:
    """Copy the SCF's .f9 to the properties deck's .f9 by an atomic replace.

    Returns whether an existing file was replaced, or None when interrupted (the
    old file is then left as it was). A symlinked destination is replaced, not
    written through.
    """
    if stop.signum:
        return None
    tmp = dst.with_name(dst.name + ".mace_tmp")
    if os.path.lexists(tmp):
        os.unlink(tmp)
    replaced = os.path.lexists(dst)
    try:
        shutil.copyfile(src, tmp)
        shutil.copystat(src, tmp)
        if stop.signum:
            os.unlink(tmp)
            return None
        os.replace(tmp, dst)
    except OSError:
        # A full quota, say: no half-copied temp file is left beside the deck.
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return replaced


def _is_spolbp_main(deck: Deck) -> bool:
    """SPOLBP's third deck (not one of its two POLARI decks)."""
    if deck.calc_type != "SPOLBP":
        return False
    from mace.codes.crystal.properties import spolbp
    return spolbp.is_spolbp_deck(deck.path)


def prop_ready(deck: Deck, stop: StopFlag) -> Optional[str]:
    """None when the properties deck can run (after any .f9 hand-off and, for SPOLBP's third deck, its two
    POLARI runs' unit 27 copied to <job>.f28 and <job>.f29), else why not."""
    why = _wavefunction_ready(deck, stop)
    if why is not None or not _is_spolbp_main(deck):
        return why
    for part in getattr(deck, "parts", []):
        if part.status != "completed":
            return f"its POLARI run {part.job} did not complete"
    from mace.codes.crystal.properties import spolbp
    why = spolbp.stage_units(deck.path)
    if why is None:
        say(f"      {deck.job}_ref.f27 -> {deck.job}.f28, {deck.job}_pol.f27 -> {deck.job}.f29")
    return why


def _wavefunction_ready(deck: Deck, stop: StopFlag) -> Optional[str]:
    """None when the properties deck has its wavefunction (after any .f9 hand-off), else why not."""
    if deck.ambiguous:
        names = ", ".join(p.job for p in deck.ambiguous)
        return f"ambiguous parent ({names}): run the one you mean with it"
    parent = deck.parent
    if parent is not None:
        if parent.status != "completed":
            return f"parent {parent.job} did not complete"
        if not parent.f9_fresh:
            return f"parent {parent.job} wrote no new {parent.job}.f9"
        try:
            replaced = hand_off(parent.f9, deck.f9, stop)
        except OSError as exc:
            return f"cannot copy {parent.job}.f9 to {deck.job}.f9: {exc.strerror or exc}"
        if replaced is None:
            return "interrupted"
        say(f"      {parent.job}.f9 -> {deck.job}.f9"
            + (" (replaced the existing one)" if replaced else ""))
        return None
    try:
        size = deck.f9.stat().st_size
    except OSError:
        size = 0
    if size == 0:
        stem = deck.job
        return (f"no {stem}.f9 - run the SCF first (mace run <scf>.d12 {stem}.d3) "
                "or regenerate the deck with opt2d3")
    return None


# --------------------------------------------------------------------------
# --track: the run recorded in ./materials.db
# --------------------------------------------------------------------------

WORKFLOW_MARKERS = ("workflow_scripts", "workflow_configs", "workflow_outputs", "workflow_inputs")


def workflow_tree(dirs) -> Optional[Path]:
    """The workflow directory above any of ``dirs`` (as the queue manager
    detects one), or None."""
    for d in dirs:
        d = Path(d)
        for candidate in [d, *list(d.parents)[:7]]:
            if any((candidate / m).exists() for m in WORKFLOW_MARKERS):
                return candidate
    return None


class Tracker:
    """Records each local run in ./materials.db, as `mace submit --track` does,
    without the SLURM parts: no job id (none is faked), no job script, no
    error recovery (it would resubmit through sbatch), no workflow progression.
    The verdict is this run's own, from this deck's own .out."""

    def __init__(self, host: str, lost: bool = True):
        import contextlib
        import io
        from mace.queue.manager import EnhancedCrystalQueueManager
        with contextlib.redirect_stdout(io.StringIO()):
            self.manager = EnhancedCrystalQueueManager(
                d12_dir=os.getcwd(), enable_tracking=True, organize_outputs=False,
                enable_error_recovery=False, db_path=str(Path.cwd() / "materials.db"))
        self.manager.auto_submit_followups = False
        self.manager.workflow_enabled = False
        self.db = self.manager.db
        self.host = host
        if lost:
            self.mark_lost()

    def mark_lost(self) -> None:
        """A run whose mace run was killed outright is left 'running', and the
        queue manager, which goes by SLURM job ids, can never settle it."""
        import json
        for calc in self.db.get_calculations_by_status("running"):
            try:
                settings = json.loads(calc.get("settings_json") or "{}")
                pid = int(settings.get("pid"))
            except (TypeError, ValueError):
                continue
            if settings.get("run_mode") != "local" or settings.get("host") != self.host:
                continue
            if os.name == "nt":
                from mace.gui.registry import pid_alive     # os.kill(pid, 0) would end the process on Windows
                if pid_alive(pid):
                    continue                            # still running
            else:
                try:
                    os.kill(pid, 0)
                    continue                            # still running
                except ProcessLookupError:
                    pass
                except PermissionError:
                    continue
            self.db.update_calculation_status(
                calc["calc_id"], "failed", error_type="local_lost",
                error_message=f"mace run (pid {pid} on {self.host}) ended without recording a result")
            say(f"mace run: marked {calc['calc_id']} failed (local_lost): its mace run is gone")

    def start(self, deck: Deck, opts) -> str:
        m = self.manager
        m.note_prefix = "mace run: "        # the line of a run recorded as a material of its own, before it starts
        if deck.backend is not None:
            # another code's input: the row of its run record (sidecar material id, the code's run
            # columns), as the queue callback registers it; never the .d12 reader's
            return m.register_run(deck.path, work_dir=deck.dir, status="running",
                                  settings={"run_mode": "local", **m.run_node(self.host), "pid": os.getpid(),
                                            "ranks": opts.cores})
        else:
            name, formula, metadata = m.extract_material_info_from_d12(deck.path)
            calc_type, source_type = m.determine_calc_type_from_file(deck.path), "d12"
        # the material of the name only when the run is the same input, continues one of its runs or is the same
        # structure; a lineage record's parent first (names_join.material_for); an input recorded only after it
        # ran (LateTracker) is also read from its output
        from mace.codes.crystal.formula_extractor import registration_info
        material_id = m.material_for_run(
            name, deck.path,
            # the folder build's dimensionality of the deck (U-297), never CRYSTAL for a slab
            lambda: dict(formula=formula, source_type=source_type, source_file=str(deck.path), metadata=metadata,
                         dimensionality=registration_info(deck.path)["dimensionality"] or 'CRYSTAL'),
            output_file=deck.out if deck.out_fresh else None)
        calc_id = self.db.create_calculation(
            material_id=material_id, calc_type=calc_type, input_file=str(deck.path),
            work_dir=str(deck.dir),
            settings={"run_mode": "local", **m.run_node(self.host), "pid": os.getpid(),
                      "ranks": opts.cores})
        from mace.codes.next import store_deck_lineage     # a deck mace next wrote from another code's run
        store_deck_lineage(self.db, calc_id, deck.path)
        self.db.update_calculation_status(calc_id, "running")
        return calc_id

    def started_at(self, calc_id: str, when: str) -> None:
        """The row's start: the run's real one (an input recorded only when it ended, LateTracker)."""
        with self.db._get_connection() as conn:
            conn.execute("UPDATE calculations SET started_at = ? WHERE calc_id = ?", (when, calc_id))

    def finish(self, calc_id: str, deck: Deck) -> None:
        if deck.backend is not None:
            # another code's run: its own verdict, store path and file records (the queue callback's
            # finish_run), never CRYSTAL's handlers; a failed run keeps its code's class, unprefixed
            # (no recovery sweep resubmits another code's row)
            stopped = deck.status in ("timeout", "interrupted", "not run")
            if deck.status == "completed" or (deck.out_fresh and not stopped):
                self.manager.finish_run(calc_id)
                return
            from mace import codes
            label = codes.entry(deck.code).label
            if stopped:
                error_type = "local_timeout" if deck.status == "timeout" else "local_interrupted"
                message = deck.note or f"interrupted before {label} started"
            else:
                error_type, message = "local_no_output", deck.note or f"no {deck.out.name} written"
            self.db.update_calculation_status(calc_id, "failed", output_file=str(deck.out) if deck.out_fresh else None,
                                              error_type=error_type, error_message=message)
            return
        if deck.status == "completed":
            self.db.update_calculation_status(calc_id, "completed", output_file=str(deck.out))
            self.manager.handle_completed_calculation(calc_id)
            __import__("mace.magnetic.study", fromlist=["say_note"]).say_note(self.db, calc_id)  # a study run's note
            return
        out = str(deck.out) if deck.out_fresh else None
        if deck.status in ("timeout", "interrupted", "not run"):
            error_type = "local_timeout" if deck.status == "timeout" else "local_interrupted"
            message = deck.note or "interrupted before CRYSTAL started"
        elif out:
            self.db.update_calculation_status(calc_id, "failed", output_file=out)
            analyzed, message = self.manager.analyze_calculation_error(self.db.get_calculation(calc_id))
            # Prefixed, so no recovery sweep ever takes it for a SLURM job to resubmit.
            error_type = f"local_{analyzed}"
        else:
            error_type, message = "local_no_output", deck.note or "no .out written"
        self.db.update_calculation_status(calc_id, "failed", output_file=out,
                                          error_type=error_type, error_message=message)


class LateTracker:
    """--track when ./materials.db could not be opened at the start (U-298, round 238): every input runs as
    without --track, and when one ends the database is opened again to record it (``open``: a Tracker that
    leaves mark_lost alone, or None with the reason kept)."""

    def __init__(self, host: str, reason: str):
        self.host = host
        self.reason = reason

    def open(self) -> Optional[Tracker]:
        try:
            return Tracker(self.host, lost=False)
        except Exception as exc:  # boundary: any reason the database cannot be opened is said, the run goes on
            self.reason = reason_of(exc)
            return None


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mace run",
        description="Run CRYSTAL decks now on the node you are on (an interactive or development node), "
                    "without SLURM, through the same job script mace submit uses.")
    p.add_argument("targets", nargs="*", metavar="FILE|DIR",
                   help=".d12/.d3 decks or directories of them (default: current directory)")
    p.add_argument("-n", "--cores", type=int, default=None, metavar="N",
                   help=f"MPI ranks (default: {DEFAULT_CORES}, or fewer on a smaller machine; "
                        f"at most {MAX_CORES})")
    p.add_argument("--timeout", default=None, metavar="T", help=TIMEOUT_HELP)
    p.add_argument("--track", action="store_true",
                   help="record the runs in ./materials.db (the default; refused in a workflow's folder)")
    p.add_argument("--no-track", action="store_true",
                   help="record nothing: no materials.db is opened or created")
    p.add_argument("--dry-run", action="store_true",
                   help="print the order, scratch directories and .f9 hand-offs; run nothing")
    p.add_argument("--scratch", metavar="DIR", default=None, help=SCRATCH_HELP)
    p.add_argument("--no-scratch", action="store_true", help=NO_SCRATCH_HELP)
    return p


def check_options(opts) -> List[str]:
    """Validate cores and timeout in place; returns warnings. Raises Refusal."""
    warnings = []
    cpus = available_cores()
    if opts.cores is None:
        opts.cores = min(DEFAULT_CORES, cpus)
    else:
        limit = min(MAX_CORES, cpus)
        if not 1 <= opts.cores <= limit:
            raise Refusal(f"-n {opts.cores}: use 1 to {limit} ranks here "
                          f"({cpus} cores available to this process; mace run stops at "
                          f"{MAX_CORES}) - for more, use mace submit")
        if opts.cores > POLITE_CORES:
            warnings.append(f"-n {opts.cores}: dev nodes are shared; {DEFAULT_CORES}-"
                            f"{POLITE_CORES} ranks is polite")
    cap, cpu_limit, limit_text = timeout_cap()
    if cap is not None and cap <= 0:
        raise Refusal(f"{limit_text}: too little for a run; use mace submit")
    if opts.timeout is None:
        opts.timeout = DEFAULT_TIMEOUT
        if cap is not None and opts.timeout > cap:
            opts.timeout = cap
            warnings.append(f"timeout {fmt_duration(cap)} per deck: {limit_text}")
    else:
        try:
            opts.timeout = parse_duration(opts.timeout)
        except ValueError as exc:
            raise Refusal(str(exc))
        if cap is not None and opts.timeout > cap:
            raise Refusal(f"--timeout {fmt_duration(opts.timeout)}: {limit_text}, so at most "
                          f"{fmt_duration(cap)}; use mace submit for longer runs")
    return warnings


def check_node(decks: List[Deck]) -> str:
    """Refuse where CRYSTAL cannot run as the job script would run it."""
    if os.environ.get("SLURM_JOB_ID"):
        raise Refusal(f"inside a SLURM job ({os.environ['SLURM_JOB_ID']}): use sbatch, or run "
                      "the job script directly - mace run is for a dev node outside SLURM")
    host = socket.gethostname()
    gateway = gateway_reason(os.environ, host)
    if gateway:
        raise Refusal(_site_mod().safe_load().message("gateway_message", reason=gateway, host=host))
    decks = [d for d in decks if d.backend is None]     # another code's input: its job script loads it
    if not decks:
        return host
    source, root = crystal_root()
    if not root:
        if source == "module":
            raise Refusal(_site_mod().safe_load().message(
                "module_message", module=_site_resolution().module, host=host))
        raise Refusal(f"no CRYSTAL here: $EBROOTCRYSTAL is not set and there is no module "
                      f"command to load {_site_resolution().module}")
    names = dict(zip(("scf", "prop"), _site_mod().safe_load().binaries()))
    needed = sorted({names[d.kind] for d in decks})
    bindir = root if source == "site" else os.path.join(root, "bin")
    missing = [b for b in needed if not os.access(os.path.join(bindir, b), os.X_OK)]
    if missing:
        raise Refusal(f"{', '.join(missing)} not found in {bindir}")
    if source in ("environment", "site") and not shutil.which("mpirun"):
        raise Refusal("no mpirun on PATH")
    return host


def check_gpus(decks: List[Deck]) -> None:
    """Refuse, before anything is planned or written, an input whose job asks for more GPUs than ``mace run``
    gives its code: the code's run-time module names the limit (``RUN_MAX_GPUS``) and the text
    (``RUN_GPUS_REFUSAL``); a code without one has no limit here (FIX-W20: LAMMPS, whose job script exposes only
    the one device of ``[lammps] gpu_device``; the run itself refuses the same in ``local_generation_env``)."""
    limited = []
    for d in decks:
        if d.backend is None:
            continue
        try:
            rt = _code_rt(d.backend)
        except ModuleNotFoundError as exc:      # a code without a run-time module (a dev fake): no limit
            if not (exc.name or "").endswith(".runtime"):
                raise
            continue
        if getattr(rt, "RUN_MAX_GPUS", None) is not None:
            limited.append((d, rt))
    if not limited:
        return
    site = _site_mod()
    conf = site.load(dict(os.environ))
    for d, rt in limited:
        gpus = site.code_job_size(conf, d.backend, "scf", d.calc_type).get("gpus") or 0
        if isinstance(gpus, int) and not isinstance(gpus, bool) and gpus > rt.RUN_MAX_GPUS:
            raise Refusal(f"{d.path.name}: {rt.RUN_GPUS_REFUSAL}")


def check_slurm_jobs(decks: List[Deck]) -> None:
    """Refuse a deck whose name a SLURM job of this user has: they would share
    the scratch directory and write the same output names. (Conservative - a
    workflow step of that name uses another scratch directory - and one way
    only: mace submit does not look for mace run.)"""
    squeue = shutil.which("squeue")
    if not squeue:
        return
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or str(os.getuid())
    try:
        r = subprocess.run([squeue, "-h", "-u", user, "-o", "%j %i %T"],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, SLURM_BITSTR_LEN="0"))
    except (OSError, subprocess.SubprocessError) as exc:
        say(f"mace run: warning: could not ask squeue for running jobs ({exc})", err=True)
        return
    if r.returncode != 0:
        say(f"mace run: warning: squeue failed ({r.stderr.strip()}); not checked for "
            "SLURM jobs of the same name", err=True)
        return
    jobs = {}
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            jobs.setdefault(parts[0], (parts[1], parts[2]))
    for d in decks:
        if d.job in jobs:
            job_id, state = jobs[d.job]
            raise Refusal(f"{d.job} is also SLURM job {job_id} ({state}): it uses the same "
                          f"scratch directory and output names - wait for it or scancel it")
    # A task of a MACE job array runs under the array's name (mace_arr_...):
    # its deck is found through the array's manifest, next to its wrapper.
    if any(name.startswith("mace_arr") for name in jobs):
        tasks = array_tasks_by_job(squeue, user)
        for d in decks:
            if d.job in tasks:
                task_id, state = tasks[d.job]
                raise Refusal(f"{d.job} is SLURM array task {task_id} ({state}): it uses the "
                              f"same scratch directory and output names - wait for it or "
                              f"scancel {task_id}")


def array_tasks_by_job(squeue: str, user: str) -> dict:
    """{job name: (A_T, state)} for every task of this user's MACE job arrays."""
    try:
        r = subprocess.run([squeue, "-h", "-u", user, "-r", "-o", "%j|%i|%T|%o"],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, SLURM_BITSTR_LEN="0"))
    except (OSError, subprocess.SubprocessError):
        return {}
    if r.returncode != 0:
        return {}
    tasks, manifests = {}, {}
    for line in r.stdout.splitlines():
        parts = line.split("|", 3)
        if len(parts) < 4 or not parts[0].startswith("mace_arr") or "_" not in parts[1]:
            continue
        task_id, state, command = parts[1].strip(), parts[2].strip(), parts[3].strip()
        manifest = Path(command).parent / "manifest.tsv"
        if manifest not in manifests:
            try:
                from mace.submission.job_array import read_manifest
                manifests[manifest] = {m["task"]: m["job"] for m in read_manifest(manifest)}
            except (OSError, ImportError):
                manifests[manifest] = {}
        job = manifests[manifest].get(task_id.rsplit("_", 1)[1])
        if job:
            tasks.setdefault(job, (task_id, state))
    return tasks


def lock_dir() -> Path:
    """$XDG_RUNTIME_DIR/mace-run-<uid> (/tmp/mace-run-<uid> without it), and
    only when it is this user's alone: in /tmp anyone could create it first."""
    import stat
    base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    d = Path(base) / f"mace-run-{os.getuid()}"
    d.mkdir(mode=0o700, exist_ok=True)
    st = os.lstat(d)
    if (not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid()
            or st.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
        raise Refusal(f"the lock directory {d} is not private to you (owner and mode); "
                      "remove it, or set XDG_RUNTIME_DIR to a directory of your own")
    return d


def acquire_locks(decks: List[Deck], host: str, scratch: Optional[str] = None) -> List[int]:
    """One lock per scratch directory ($SCRATCH/crys23[/prop]/<job>), held for
    the whole run, so two runs on this node never share one. The lock files
    are never removed: unlinking one while another run waits on it would let
    both hold a lock, each on its own inode. With --scratch the lock is the
    chosen directory's (<kind>-<job>-<hash of the directory>.lock)."""
    import fcntl
    held = []
    try:
        locks = lock_dir()
        for d in decks:
            root = scratch_root(d.dir, scratch)
            name = f"{d.kind}-{d.job}-{_short_hash(root)}" if scratch else f"{d.kind}-{d.job}"
            path = locks / f"{name}.lock"
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                try:
                    owner = os.pread(fd, 400, 0).decode(errors="replace").strip()
                except OSError:
                    owner = ""
                os.close(fd)
                raise Refusal(f"another mace run has {d.job} ({root}/{_rt().SCRATCH_SUBDIR[d.kind]}/"
                              f"{d.job}){' - ' + owner if owner else ''}; wait for it to finish")
            os.ftruncate(fd, 0)
            os.pwrite(fd, f"pid {os.getpid()} on {host}: {d.path}\n".encode(), 0)
            held.append(fd)
    except BaseException:
        for fd in held:
            os.close(fd)
        raise
    return held


def claim_dir() -> Optional[Path]:
    """<scratch>/.mace_run: on the file system the scratch directories are on,
    which every node sees ($SCRATCH, or [paths] scratch or scratch_fallback
    where the job script falls back to them)."""
    scratch = os.environ.get("SCRATCH")
    if scratch:
        return Path(scratch) / ".mace_run"
    user = os.environ.get("USER") or os.environ.get("LOGNAME")
    # [paths] scratch (site.py), in the job script's order
    conf = _site_mod().safe_load()
    base = conf.scratch
    if base:
        home = os.environ.get("HOME") or os.path.expanduser("~")
        path = base
        for tok, val in (("${SLURM_JOB_ID}", ""), ("$SLURM_JOB_ID", ""), ("${USER}", user or ""),
                         ("$USER", user or ""), ("${HOME}", home), ("$HOME", home)):
            path = path.replace(tok, val)
        if os.path.isdir(path):
            return Path(path) / ".mace_run"
    # then [paths] scratch_fallback, as the job script tries it
    fallback = _site_mod().fallback_scratch(conf, user=user or "")
    if fallback and os.path.isdir(fallback):
        return Path(fallback) / ".mace_run"
    return None


class Claims:
    """One claim file per scratch directory on the shared scratch file system,
    so that a run of the same job name on another node is refused too (the node
    locks cannot see it). A claim names its run ("pid N on HOST: deck") and is
    touched every CLAIM_REFRESH seconds while the run lasts; one that is not
    touched for CLAIM_STALE seconds, or whose pid is gone on this node, is a
    dead run's and is taken over."""

    def __init__(self, host: str):
        self.host = host
        self.held = {}            # path -> the text written
        self._stop = None
        self._thread = None

    def _live(self, path: Path, text: str) -> bool:
        try:
            age = time.time() - path.stat().st_mtime
        except FileNotFoundError:
            return False
        if age > CLAIM_STALE:
            return False
        m = re.match(r"pid (\d+) on (\S+):", text)
        if m and m.group(2) == self.host:
            # On this node, where we hold the node lock: only a live other pid counts
            pid = int(m.group(1))
            if pid == os.getpid():
                return False
            if os.name == "nt":
                from mace.gui.registry import pid_alive     # os.kill(pid, 0) would end the process on Windows
                return pid_alive(pid)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                pass
        return True

    def take(self, decks: List[Deck]) -> None:
        d = claim_dir()
        if d is None:
            return
        try:
            d.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as exc:
            say(f"mace run: warning: cannot write claims to {d} ({exc}); a run of the same "
                "job name on another node would not be noticed", err=True)
            return
        try:
            for deck in decks:
                self._take_one(d / f"{deck.kind}-{deck.job}.claim", deck)
        except BaseException:
            self.release()
            raise
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._refresh, daemon=True)
        self._thread.start()

    def _take_one(self, path: Path, deck: Deck) -> None:
        text = f"pid {os.getpid()} on {self.host}: {deck.path}\n"
        for _ in range(3):
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                pass
            else:
                with os.fdopen(fd, "w") as fh:
                    fh.write(text)
                self.held[path] = text
                return
            try:
                owner = path.read_text(errors="replace")
            except FileNotFoundError:
                continue
            if self._live(path, owner):
                raise Refusal(f"another mace run has {deck.job} ($SCRATCH/"
                              f"{_rt().SCRATCH_SUBDIR[deck.kind]}/{deck.job}) - {owner.strip()}; "
                              "wait for it to finish")
            # A dead run's claim: move it aside, and give it back if what was
            # moved is not the file just read (another run took it over first).
            aside = path.with_name(f"{path.name}.stale-{self.host}-{os.getpid()}")
            try:
                os.rename(path, aside)
            except FileNotFoundError:
                continue
            try:
                moved = aside.read_text(errors="replace")
            except OSError:
                moved = owner
            if moved != owner:
                try:
                    os.link(aside, path)
                except OSError:
                    pass
                aside.unlink(missing_ok=True)
                continue
            aside.unlink(missing_ok=True)
            say(f"mace run: took over the stale claim on {deck.job} ({owner.strip()}; not "
                f"refreshed for over {CLAIM_STALE}s or its process is gone)", err=True)
        raise Refusal(f"could not claim {deck.job} in {path.parent}: other runs keep taking it")

    def _refresh(self) -> None:
        while not self._stop.wait(CLAIM_REFRESH):
            for path in list(self.held):
                try:
                    os.utime(path)
                except OSError:
                    pass

    def release(self) -> None:
        if self._stop:
            self._stop.set()
        for path, text in list(self.held.items()):
            try:
                if path.read_text(errors="replace") == text:
                    path.unlink()
            except OSError:
                pass
        self.held.clear()


def prepare_inputs(decks: List[Deck], write: bool = True) -> None:
    """Before anything runs: each input of another code gets the sidecars its
    job script stages from (a hand-written one has none; contracts/QE.md QC13),
    or is refused (a pseudopotential file it names is missing, ...). ``write``
    False checks only (a dry run writes nothing)."""
    for d in decks:
        if d.backend is None:
            continue
        foreign = getattr(_code_rt(d.backend), "foreign_inputs", None)
        if foreign is None:
            continue
        try:
            edited = foreign(d.path, write=write)
        except ValueError as exc:
            raise Refusal(f"{d.path.name}: {exc}")
        if isinstance(edited, str) and edited:
            # the input was changed after MACE wrote it (LIV D6): the line its check returns
            say(f"mace run: {edited}")


def counted(n: int, word: str) -> str:
    """``n`` and ``word`` with a real plural ("1 input", "2 inputs")."""
    return f"{n} {word}" + ("" if n == 1 else "s")


def print_plan(decks: List[Deck], opts) -> None:
    how = counted(opts.cores, "rank")
    say(f"mace run: {counted(len(decks), 'input')}, {how}, timeout {fmt_duration(opts.timeout)} each, "
        "in this order:")
    for i, d in enumerate(decks, 1):
        say(f"  {i}. {d.path}  ({d.calc_type})")
        if getattr(opts, "scratch", None):
            say(f"     scratch {scratch_text(d, opts.scratch)}")
        else:
            say(f"     scratch $SCRATCH/{d.scratch_subdir}/{d.job} (resolved by the job script)")
        if d.ambiguous:
            say(f"     skipped: ambiguous parent ({', '.join(p.job for p in d.ambiguous)})")
        elif d.parent:
            say(f"     after {d.parent.job}: {d.parent.job}.f9 -> {d.job}.f9")
        elif d.kind == "prop":
            say(f"     uses the {d.job}.f9 beside it")


def as_typed(path) -> str:
    """``path`` relative to the working folder when it is inside it (as a user names it), else as it is."""
    try:
        rel = os.path.relpath(str(path), os.getcwd())
    except ValueError:
        return str(path)
    return str(path) if rel.startswith("..") else rel


def reason_of(exc) -> str:
    """The sentence of an exception for a user: its text, with the working folder's paths written relative to
    it and no closing period (the line adds one); never the class name."""
    text = str(exc).strip() or "no reason given"
    cwd = os.getcwd().rstrip("/") + "/"
    for prefix in {cwd, os.path.realpath(cwd).rstrip("/") + "/"}:
        text = text.replace(prefix, "")
    return text.rstrip(".")


def build_records(deck: "Deck") -> bool:
    """Whether a folder build (``mace analyze --extract-properties <folder>``, which registers a folder) would
    record ``deck``'s run now: its output exists and the build's own classification (``db_build.classify``:
    another code's run by its reader, a CRYSTAL output by the build's CRYSTAL branch) does not skip it. Read
    with the folder's database if there is one, else none (``open_ro``: nothing is created)."""
    if not deck.out.is_file():
        return False
    from mace.utils import db_build
    try:
        row = db_build.classify([deck.out], deck.dir / "materials.db", register=True, scan_dir=deck.dir)[0]
    except Exception:  # boundary: an advice line, never a failure of the run
        return False
    return row.get("class") not in (db_build.SKIPPED, "unreadable", None)


def not_recorded(deck: "Deck", exc) -> None:
    """A tracked run that could not be recorded (U-298): one line now; the closing summary says it again."""
    deck.unrecorded = reason_of(exc)
    say(f"mace run: {as_typed(deck.path)} is not recorded in materials.db: {deck.unrecorded}.", err=True)


def unrecorded_lines(decks) -> List[str]:
    """The closing summary's line for each run that could not be recorded, with the command that records it
    afterwards when a folder build would."""
    out = []
    for d in decks:
        why = getattr(d, "unrecorded", None)
        if not why:
            continue
        line = f"Not recorded in materials.db: {as_typed(d.path)} ({why})."
        if build_records(d):
            line += f" mace analyze --extract-properties {as_typed(d.dir) or '.'} records it afterwards."
        out.append(line)
    return out


#: the line after the report of a run with --no-track that failed (DBV-SPEC §12.1 WO-4 (3))
NOT_RECORDED = ("Not recorded in materials.db. Record it: Update from Folder… "
                "(mace analyze --extract-properties . --register).")
#: the same line when a folder build would skip the run (no output, or one the build does not record) (U-299)
NOT_RECORDED_NO_BUILD = "Not recorded in materials.db. Run it with --track to record it."


def report(deck: Deck, i: int, n: int) -> None:
    elapsed = getattr(deck, "elapsed", None)
    took = f" in {fmt_duration(elapsed)}" if elapsed is not None else ""
    if deck.status == "completed":
        say(f"      completed{took}")
        return
    label = {"failed": "FAILED", "timeout": "TIMED OUT", "interrupted": "STOPPED",
             "skipped": "skipped"}.get(deck.status, deck.status)
    say(f"      {label}{took}" + (f": {deck.note}" if deck.note else ""))
    if deck.status in ("failed", "timeout", "interrupted") and deck.log.exists():
        say(f"      job log: {deck.log}")
        if deck.note == "no .out written":
            try:
                tail = [l for l in deck.log.read_text(errors="ignore").splitlines() if l.strip()]
            except OSError:
                tail = []
            for line in tail[-10:]:
                say(f"        {line}")


def main(argv=None) -> int:
    # Ctrl-C before the run's own handlers are in place (the module probe and
    # squeue can take seconds) is an ordinary way to stop it, not a traceback.
    started = []
    try:
        return _main(argv, started)
    except KeyboardInterrupt:
        say("mace run: interrupted" + ("" if started else
                                       " before any deck started - nothing was run"), err=True)
        return 128 + int(signal.SIGINT)


def _main(argv, started) -> int:
    # started by MACE GUI: the folder it has open; no program run here inherits the variable
    from mace.utils import recorded_files
    folder_rule = recorded_files.of_environment()
    given = list(sys.argv[1:] if argv is None else argv)
    if any(a in ("--array", "--max-running") or a.startswith(("--array=", "--max-running="))
           for a in given):
        say("mace run: mace run runs decks one after another on this node; job arrays are "
            "for `mace submit --array`", err=True)
        return EXIT_REFUSED
    parser = build_parser()
    opts = parser.parse_args(argv)
    site = _site_mod()
    try:
        site.load()
    except site.SiteConfigError as exc:        # before anything is generated
        say(f"mace run: {exc}", err=True)
        return EXIT_REFUSED
    try:
        if opts.no_scratch:
            if opts.scratch is not None:
                raise Refusal(NO_SCRATCH_WITH_DIR)
            opts.scratch = NO_SCRATCH
        elif opts.scratch is not None:
            opts.scratch = scratch_choice(opts.scratch, Path(os.getcwd()))
        decks = plan(collect_decks(opts.targets), opts.scratch)
        if opts.scratch:
            check_scratch_generators(decks, opts.scratch)
        warnings = check_options(opts)
        host = check_node(decks)
        check_gpus(decks)
        check_slurm_jobs(decks)
        if opts.track and opts.no_track:
            raise Refusal("give --track or --no-track, not both")
        in_workflow = None
        if not opts.no_track:
            in_workflow = workflow_tree([Path(os.getcwd())] + [d.dir for d in decks])
            if in_workflow and opts.track:
                raise Refusal(f"--track inside a workflow tree ({in_workflow}): its calculations are "
                              "recorded by the workflow - use mace workflow")
    except Refusal as exc:
        say(f"mace run: {exc}", err=True)
        return EXIT_REFUSED
    for w in warnings:
        say(f"mace run: warning: {w}", err=True)
    if opts.scratch == NO_SCRATCH:
        say(f"mace run: warning: {NO_SCRATCH_WARNING}", err=True)
    for d in decks:
        if d.calc_type in ("OPT", "FREQ"):
            from mace.workflow.spec import _a
            say(f"mace run: warning: {d.path.name} is {_a(d.calc_type)}, which rarely fits on a dev "
                f"node; it is stopped at the timeout ({fmt_duration(opts.timeout)})", err=True)
    from mace.queue import trust
    why = trust.linked_outputs([d.path for d in decks], os.getcwd()) or next(
        (trust.links.refusal(p) for d in decks for p in (d.dir / ".mace_local", d.log) if trust.links.refusal(p)), None)
    if why:
        say(f"mace run: {why.replace(' Nothing was submitted.', '')}", err=True)
        return EXIT_REFUSED
    try:
        prepare_inputs(decks, write=not opts.dry_run)
    except Refusal as exc:
        say(f"mace run: {exc}", err=True)
        return EXIT_REFUSED
    if opts.dry_run:
        print_plan(decks, opts)
        say("mace run: dry run - nothing was written")
        return EXIT_OK

    try:
        locks = acquire_locks(decks, host, opts.scratch)
    except Refusal as exc:
        say(f"mace run: {exc}", err=True)
        return EXIT_REFUSED
    except OSError as exc:
        say(f"mace run: cannot take the run lock: {exc}", err=True)
        return EXIT_REFUSED
    claims = Claims(host)
    try:
        claims.take(decks)
    except Refusal as exc:
        for fd in locks:
            os.close(fd)
        say(f"mace run: {exc}", err=True)
        return EXIT_REFUSED

    tracker = None
    if in_workflow:
        # a plain mace run in a workflow's folder runs unrecorded (the workflow's own database records its steps)
        from mace.database.run_record import IN_WORKFLOW
        say(IN_WORKFLOW)
    elif not opts.no_track:
        # recorded by default (--track means the same). A workflow context in the environment would send the
        # records to its database and let a completion progress the workflow.
        for key in WORKFLOW_ENV:
            os.environ.pop(key, None)
        if folder_rule is not None:
            # a reference energy reads the database's reference runs in that folder only, as an extraction does (the
            # run itself is asked for)
            from mace.properties import reference
            reference.RULE = folder_rule
        trust.consent("materials.db", out=lambda line: say(line, err=True))
        why = trust.linked_db("materials.db")
        if why:
            say(f"mace run: not recorded: {why}", err=True)
        try:
            tracker = None if why else Tracker(host)
        except Exception as exc:
            # the inputs run all the same; each is recorded when it ends if the database opens then (round 238)
            tracker = LateTracker(host, reason_of(exc))
            say(f"mace run: materials.db cannot be opened: {tracker.reason}. The inputs run; recording is tried "
                "again when each one ends.", err=True)

    started.append(True)
    stop = StopFlag()
    previous = {signal.SIGINT: signal.signal(signal.SIGINT, stop),
                signal.SIGTERM: signal.signal(signal.SIGTERM, stop)}
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:      # nohup keeps it ignored
        previous[signal.SIGHUP] = signal.signal(signal.SIGHUP, stop)
    if hasattr(signal, "SIGTSTP"):
        # Suspended, the runner would stop supervising the job and its timeout.
        previous[signal.SIGTSTP] = signal.signal(signal.SIGTSTP, signal.SIG_IGN)
    try:
        run_all(decks, opts, stop, host, tracker)
    finally:
        for sig, handler in previous.items():
            try:
                signal.signal(sig, handler)
            except (OSError, ValueError, TypeError):
                pass
        claims.release()
        for fd in locks:
            os.close(fd)
    return summarize(decks, stop)


def _run_record():
    from mace.database import run_record
    return run_record


def run_all(decks: List[Deck], opts, stop: StopFlag, host: str, tracker=None) -> None:
    n = len(decks)
    how = counted(opts.cores, "rank")
    said_sets = set()
    for i, d in enumerate(decks, 1):
        if stop.signum:
            break
        where = "" if d.dir == Path(os.getcwd()) else f" in {d.dir}"
        say(f"[{i}/{n}] {d.path.name} ({d.calc_type}, {how}){where}")
        if d.kind == "prop":
            why = prop_ready(d, stop)
            if why == "interrupted":
                break
            if why:
                d.status, d.note = "skipped", why
                report(d, i, n)
                continue
        calc_id = None
        late = isinstance(tracker, LateTracker)
        displacement_set = tracker is not None and _run_record().phonopy_set(d.dir)
        if displacement_set and d.dir not in said_sets:
            said_sets.add(d.dir)                # not recorded (round 253): its analysis records the set
            say(_run_record().PHONOPY_SET)
        if tracker and not late and not displacement_set:
            try:
                calc_id = tracker.start(d, opts)
            except Exception as exc:
                not_recorded(d, exc)            # the deck runs all the same (round 226)
        began = datetime.now().isoformat()
        run_deck(d, opts, stop, host)
        report(d, i, n)
        if tracker is None and getattr(opts, "no_track", False) and d.status in ("failed", "timeout"):
            # round 145: a run with --no-track that did not complete is in no database until a build records it
            say(f"      {NOT_RECORDED if build_records(d) else NOT_RECORDED_NO_BUILD}")
        if late and not displacement_set:
            # the database could not be opened at the start: recorded now if it opens, from its real start
            opened = tracker.open()
            if opened is None:
                not_recorded(d, tracker.reason)
            else:
                tracker = opened
                try:
                    calc_id = tracker.start(d, opts)
                    tracker.started_at(calc_id, began)
                except Exception as exc:  # boundary: an input that cannot be recorded is said, the run goes on
                    calc_id = None
                    not_recorded(d, exc)
        if tracker and calc_id:
            why = None
            try:
                tracker.finish(calc_id, d)
            except Exception as exc:
                say(f"mace run: warning: --track could not record the result of "
                    f"{d.path.name}: {exc}", err=True)
                why = f"its result could not be recorded: {exc}"
            if d.backend is not None and d.status == "completed":
                # another code's run whose results could not be stored (its row: failed, STORE_FAILED) or
                # recorded is counted as failed, never as completed with nothing stored
                if why is None:
                    import sqlite3
                    try:
                        row = tracker.db.get_calculation(calc_id) or {}
                    except (sqlite3.Error, OSError) as exc:
                        row = {"status": "failed", "error_message": f"its row could not be read: {exc}"}
                    if row.get("status") == "failed":
                        why = row.get("error_message") or "its row was recorded failed"
                if why:
                    d.status, d.note = "failed", why
                    say(f"mace run: {d.path.name} counted as failed: {why}", err=True)


def summarize(decks: List[Deck], stop: StopFlag) -> int:
    counts = {}
    for d in decks:
        counts[d.status] = counts.get(d.status, 0) + 1
    say("mace run: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    for line in unrecorded_lines(decks):
        say(line)
    not_run = [d for d in decks if d.status == "not run"]
    if not_run:
        say("mace run: not run: " + " ".join(d.path.name for d in not_run))
    if stop.signum:
        return 128 + int(stop.signum)
    if any(d.status == "timeout" for d in decks):
        return EXIT_TIMEOUT
    if any(d.status != "completed" for d in decks):
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
