"""The ``pbs`` backend (decision 51): PBS Pro, OpenPBS and Torque.

Two dialects (``[scheduler] pbs_variant``): ``openpbs`` for PBS Pro and
OpenPBS, which share qsub/qstat (one code base, "PBS Professional" in the
OpenPBS manual pages), and ``torque``. ``auto`` (the default) tells them apart
by ``qstat --version`` (``pbs_version = ...`` for PBS Pro and OpenPBS,
``Version: ...`` for Torque).

Job scripts: every MACE generator writes a SLURM header (K2). On a PBS site
``render_header`` turns that finished header into ``#PBS`` lines with the same
values (so both renderings come from one resource model) and writes, right
after them, the compatibility block of ``compat.py`` (decision 55, K3): it
enters ``$PBS_O_WORKDIR`` (PBS starts a job in the home folder) and exports
the ``$SLURM_*`` variables the job body reads, so the body after it is the
SLURM rendering's, byte for byte. Its values keep a variable already set (a
task of a MACE job array runs its job script inside the array wrapper, as
under SLURM), and it does nothing unless ``PBS_JOBID`` is set (``mace run``
and ``bash job.sh`` run the body as before). The job's output goes, live, to
``<deck>-<id>.o`` in the submit folder (the name the SLURM header gives it,
which MACE's readers look for); PBS's own ``<job name>.o<sequence number>``
keeps what came before. A directive without a PBS form (qos, constraint,
node exclusion, ``[slurm] extra``, ``srun``) is refused with its reason.

Job ids: MACE records a PBS job by its sequence number in SLURM's shape,
``1234`` for a job or a job array and ``1234_5`` for a subjob (``1234.srv``,
``1234[].srv``, ``1234[5].srv`` as PBS prints them), so the database, the
GUI's checks and the array tasks' ``A_T`` ids read them as they read SLURM's;
the commands get them back in PBS's form (``1234[5]``, ``1234[]`` for an
array this process submitted or listed). PBS takes a job id without its
server part ("If the .server_name is omitted, the name of the default server
will be used", Torque 6.1 qstat).

Queue reads run this module as a command (``python pbs.py own|acct|state``):
it runs qstat, keeps the user's jobs (``-u`` does not combine with qstat's
full format) and prints rows in ``mace.cluster.reader``'s shapes, as JSON
lines, which ``parse_own_jobs`` / ``parse_accounting`` read; ``state`` prints
``<STATE> [<end>]`` as the local queue's does. ``parse_qstat`` reads qstat's
full format: OpenPBS ``-f -F json``, Torque ``-f -1`` (``Job Id:`` and
``attribute = value`` lines). Stdlib only at module level; every other MACE
import is function-local.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __name__ == "__main__":       # run as a command (the backend's argv): the install's package first, not this folder
    sys.path[0] = str(Path(__file__).resolve().parents[3])

from mace.submission.scheduler.base import Scheduler  # noqa: E402

# qsub, qstat and qdel: all three, or PBS cannot be used here (mace site check names the missing ones)
TOOLS = ("qsub", "qstat", "qdel")
VARIANTS = ("openpbs", "torque")
CHOICES = ("auto",) + VARIANTS
LABELS = {"openpbs": "PBS Pro / OpenPBS", "torque": "Torque"}
QSTAT_TIMEOUT_S = 60
VERSION_TIMEOUT_S = 10
# a job id as PBS prints it: <sequence number>[.<server>], an array <seq>[].<server>, a subjob <seq>[<index>].<server>
PBS_ID_RE = re.compile(r"^(\d+)(?:\[(\d*)\])?(?:\.[\w.-]+)?$")
MACE_ID_RE = re.compile(r"^(\d+)(?:_(\d+))?$")

# one plain sentence each (CODES R-1: no "[...]", which Rich reads as markup)
WRAPPER_REASON = ("qsub and qstat here are SLURM's PBS-compatible wrappers, not PBS: SLURM's own commands "
                  "submit on this machine")
VARIANT_REASON = ("MACE cannot tell OpenPBS from Torque here ({why}); set it: mace site set scheduler.pbs_variant "
                  "openpbs, or torque")
SLURM_SCRIPT_REASON = ("{name} was written for SLURM (it has #SBATCH lines and no #PBS line); write it again for "
                       "this PBS site: mace submit --overwrite-sh")
MIXED_SCRIPT_REASON = ("{name} has #SBATCH lines that PBS does not read ({lines}); SLURM-only settings such as node "
                       "exclusion have no PBS form in this release: write the script again without them "
                       "(mace submit --overwrite-sh)")

# The job states of qstat (OpenPBS qstat(1B) "The job's state"; Torque 6.1 qstat, "the job state"), as the
# SLURM words MACE reads. H is pending with reason JobHeldUser (a user hold, Hold_Types u) or JobHeldAdmin
# (an operator's or the system's hold). F (OpenPBS: finished), X (OpenPBS: a subjob completed or deleted)
# and C (Torque: completed) are read from the exit status (FINISHED).
STATE_MAP = {"Q": "PENDING", "W": "PENDING", "T": "PENDING", "M": "PENDING", "H": "PENDING",
             "R": "RUNNING", "B": "RUNNING", "E": "COMPLETING", "S": "SUSPENDED", "U": "SUSPENDED"}
FINISHED = ("F", "X", "C")
# exit codes PBS gives a job it ended itself: OpenPBS src/include/job.h (JOB_EXEC_KILL_WALLTIME -29,
# JOB_EXEC_KILL_MEM -27); Torque 6.1 "Job Exit Status" (JOB_EXEC_OVERLIMIT_WT -11, JOB_EXEC_OVERLIMIT_MEM -10)
END_CODES = {"openpbs": {-29: "TIMEOUT", -27: "OUT_OF_MEMORY"}, "torque": {-11: "TIMEOUT", -10: "OUT_OF_MEMORY"}}
_MONTHS = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                                       "Dec"), 1)}

# the array ids this process submitted or listed (the commands need 1234[] for an array, 1234 for a job)
_ARRAYS: set = set()
_VARIANT_CACHE: Dict[str, Tuple[Optional[str], str]] = {}


# ------------------------------------------------------------------ ids
def mace_id(text: str) -> Optional[str]:
    """``1234.srv`` -> ``1234``, ``1234[].srv`` -> ``1234``, ``1234[5].srv`` -> ``1234_5``; None if not a PBS id."""
    m = PBS_ID_RE.match((text or "").strip())
    if not m:
        return None
    seq, index = m.group(1), m.group(2)
    return f"{seq}_{index}" if index else seq


def pbs_id(job_id: str) -> str:
    """MACE's id in PBS's form: ``1234_5`` -> ``1234[5]``, an array ``1234`` -> ``1234[]``; others as given."""
    text = str(job_id).strip()
    m = MACE_ID_RE.match(text)
    if not m:
        return text
    seq, index = m.group(1), m.group(2)
    if index is not None:
        return f"{seq}[{index}]"
    return f"{seq}[]" if seq in _ARRAYS else seq


def is_wrapper(path: Optional[str]) -> bool:
    """True when ``path`` is one of SLURM's PBS-compatible wrapper scripts (slurm-torque's qstat, a Perl script
    that names Slurm in its first lines)."""
    if not path:
        return False
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
    except OSError:
        return False
    return b"slurm" in head.lower()


def detect_variant(env: Optional[Dict[str, str]] = None) -> Tuple[Optional[str], str]:
    """(``openpbs`` | ``torque`` | None, what qstat --version said or why it could not be asked); cached per qstat."""
    env = os.environ if env is None else env
    qstat = shutil.which("qstat", path=env.get("PATH", os.defpath))
    if not qstat:
        return None, "qstat is not on PATH"
    if qstat in _VARIANT_CACHE:
        return _VARIANT_CACHE[qstat]
    try:
        r = subprocess.run([qstat, "--version"], capture_output=True, text=True, timeout=VERSION_TIMEOUT_S,
                           stdin=subprocess.DEVNULL, env=dict(env))
        text = ((r.stdout or "") + (r.stderr or "")).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"qstat --version did not answer: {exc}"
    first = text.splitlines()[0].strip() if text else ""
    if re.match(r"pbs_version\s*=", first):
        found = ("openpbs", first)
    elif re.match(r"Version:\s*\S", first):
        found = ("torque", first)
    else:
        found = (None, f"qstat --version said {first!r}" if first else "qstat --version printed nothing")
    _VARIANT_CACHE[qstat] = found
    return found


def site_variant() -> str:
    """The site's [scheduler] pbs_variant (``auto`` when the settings cannot be read: the command then asks qstat)."""
    from mace.submission import site as site_mod
    try:
        return getattr(site_mod.load(), "scheduler_pbs_variant", "auto") or "auto"
    except site_mod.SiteConfigError:
        return "auto"


def resolve_variant(setting: str, env: Optional[Dict[str, str]] = None) -> Tuple[Optional[str], str]:
    """(the variant, "") for a setting, or (None, the reason) when ``auto`` cannot tell."""
    if setting in VARIANTS:
        return setting, ""
    found, said = detect_variant(env)
    return (found, "") if found else (None, VARIANT_REASON.format(why=said))


# ------------------------------------------------------------------ the header
_SB_RE = re.compile(r"^echo '#SBATCH (?P<body>[^']*)'(?P<var>\$\w+)?\s*>> \$1\.sh\s*$")
_GPU_RE = re.compile(r'^(?P<ind>\s*)echo "#SBATCH --gpus=\$MACE_GPUS" >> \$1\.sh\s*$')
_SHORT = {"-J": "--job-name", "-o": "--output", "-e": "--error", "-c": "--cpus-per-task", "-n": "--ntasks",
          "-N": "--nodes", "-t": "--time", "-A": "--account", "-p": "--partition", "-x": "--exclude",
          "-q": "--qos", "-C": "--constraint"}
_MEM_RE = re.compile(r"^(\d+)([KMGT]?)$", re.I)
_NAME_FIRST = {"openpbs": "[A-Za-z0-9]", "torque": "[A-Za-z]"}


def _options(body: str, var: Optional[str]) -> List[Tuple[str, Optional[str]]]:
    """``-J `` + ``$1`` -> [('--job-name', '$1')]; a comment after the directive is dropped."""
    tokens = re.split(r"\s#", body + (var or ""), maxsplit=1)[0].split()
    out, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if tok.startswith("--"):
            name, eq, value = tok.partition("=")
            if eq:
                out.append((name, value))
            elif i < len(tokens) and not tokens[i].startswith("-"):
                out.append((name, tokens[i]))
                i += 1
            else:
                out.append((name, None))
        elif tok.startswith("-") and len(tok) >= 2:
            name, rest = _SHORT.get(tok[:2], tok[:2]), tok[2:]
            if rest:
                out.append((name, rest.lstrip("=")))
            elif i < len(tokens) and not tokens[i].startswith("-"):
                out.append((name, tokens[i]))
                i += 1
            else:
                out.append((name, None))
        else:
            out.append((tok, None))
    return out


def _kb(text: str) -> Optional[int]:
    """A SLURM memory size (megabytes without a unit) in kilobytes."""
    m = _MEM_RE.match(text or "")
    if not m:
        return None
    return int(m.group(1)) * {"K": 1, "": 1024, "M": 1024, "G": 1024 ** 2, "T": 1024 ** 3}[m.group(2).upper()]


def size_text(kb: int) -> str:
    """Kilobytes as a PBS size ("mem=1gb", "mem=320kb": the qsub(1B) and Torque 6.1 examples)."""
    for unit, n in (("tb", 1024 ** 3), ("gb", 1024 ** 2), ("mb", 1024)):
        if kb % n == 0:
            return f"{kb // n}{unit}"
    return f"{kb}kb"


def duration_text(seconds: int) -> str:
    """Seconds as PBS's walltime, hours:minutes:seconds with the days in the hours (OpenPBS "walltime=1:00:00";
    Torque "[[HH:]MM:]SS")."""
    h, rest = divmod(int(seconds), 3600)
    m, s = divmod(rest, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# the account line ([scheduler] pbs_account_directive): Torque's -P is not a project (Torque 6.1.2 qsub synopsis:
# "[ -P user[:group]]")
TORQUE_PROJECT_REFUSAL = ('the setting [scheduler] pbs_account_directive = "project" writes #PBS -P, which on Torque '
                          'names a proxy user, not a project; set account or group_list (mace site set '
                          'scheduler.pbs_account_directive account)')
# a site that requires the line (ALCF's user guide: "If you don't include it you will get `qsub: Account_Name is
# required to be set.`"; the only refusal text with a source, so the only one matched)
ACCOUNT_REQUIRED = "qsub: Account_Name is required to be set."
ACCOUNT_HINT = ("This PBS site refused the job over its account line. Name yours: mace site set slurm.account <name> "
                "(the line: scheduler.pbs_account_directive = account, project or group_list); mace site shows what "
                "MACE writes.")
NO_ACCOUNT_CHANGE = "no account line (PBS: the site's default)"
SLURM_NO_ACCOUNT_CHANGE = "no account (the SLURM default account)"


def _account(opts: Dict[str, Optional[str]], site, variant: str, refusals: List[str], notes: List[str]
             ) -> Optional[str]:
    """The account the PBS header names: the SLURM header's -A, else [scheduler] pbs_account_default's, else None
    (the site's default applies). No account is built in (the templates carry only the marker)."""
    from mace.submission.site import PBS_NO_ACCOUNT_NOTE, SiteConfigError, pbs_default_account
    account = opts.get("--account")
    nobody = (getattr(site, "sources", None) or {}).get("account", "built-in") == "built-in"
    if not account and nobody:
        try:
            account, why = pbs_default_account(site)
        except SiteConfigError as exc:
            refusals.append(str(exc))
            return None
        if not account:
            notes.append(PBS_NO_ACCOUNT_NOTE.format(why=why))
    if account and getattr(site, "scheduler_pbs_account_directive", "account") == "project" and variant == "torque":
        refusals.append(TORQUE_PROJECT_REFUSAL)
    return account or None


def _refusal(name: str, value: Optional[str], site) -> str:
    if name == "--qos":
        return "the SLURM setting [slurm] qos has no PBS form; unset it for a PBS site (mace site unset slurm.qos)"
    if name == "--constraint":
        if getattr(site, "node_features", None) and value == site.node_features:
            return ("the SLURM setting [crystal] node_features (a --constraint) has no PBS form; unset it for a PBS "
                    "site (mace site unset crystal.node_features)")
        return ("the SLURM setting [slurm] constraint has no PBS form; unset it for a PBS site "
                "(mace site unset slurm.constraint)")
    if name == "--exclude":
        return ("node exclusion (#SBATCH --exclude, from mace submit's --exclude-* options) has no PBS form; submit "
                "without it on a PBS site")
    shown = name + (f"={value}" if value is not None else "")
    if f"{shown}" in [x.strip() for x in getattr(site, "extra", ()) or ()] or \
            any(x.strip().startswith(name) for x in getattr(site, "extra", ()) or ()):
        return (f"the SLURM directive {shown} ([slurm] extra) has no PBS form; remove it for a PBS site "
                "(mace site unset slurm.extra)")
    return f"the SLURM directive {shown} has no PBS form in this release; remove it from the job script generator"


#: a workflow spec step's resources PBS has no form for: refused when the spec is read (``mace.workflow.spec``; Marcus,
#: round 209 item 8: "a workflow that asks to exclude nodes or set a node constraint is refused when its spec is read,
#: with a message naming the setting"), so the workflow never stops at that step's submission
SPEC_NO_PBS_FORM = {"exclude": "node exclusion (#SBATCH --exclude)",
                    "constraint": "a SLURM node constraint (#SBATCH --constraint)"}


def spec_refusal(step: str, key: str) -> str:
    """Why a spec step's ``resources.<key>`` (a key of ``SPEC_NO_PBS_FORM``) is refused on a PBS site."""
    return (f"steps.{step}.resources.{key}: {SPEC_NO_PBS_FORM[key]} has no PBS form; leave it out of the spec on a "
            "PBS site")


def _whole(value: Optional[str], what: str, refusals: List[str]) -> int:
    if value is None or not value.isdigit() or int(value) < 1:
        refusals.append(f"{what} = {value!r} is not a whole number from 1, which the PBS header needs")
        return 1
    return int(value)


def _walltime(lines: List[str], upto: int, value: str) -> Optional[int]:
    """The walltime of a ``-t`` value: ``$timewall`` from the generator's time=/wall= lines above it."""
    from mace.submission.site import parse_walltime
    if value.startswith("$"):
        found: Dict[str, str] = {}
        for line in lines[:upto]:
            m = re.match(r"^(time|wall)=(\S*)\s*$", line)
            if m:
                found[m.group(1)] = m.group(2)
        if value != "$timewall" or "time" not in found:
            return None
        value = found["time"] + found.get("wall", "")
    return parse_walltime(value)


def block_values(ntasks: int, cpus: int) -> Dict[str, str]:
    """The compatibility block's words for a job script (each keeps a value already set)."""
    return {"SLURM_SUBMIT_DIR": '"${SLURM_SUBMIT_DIR:-$PBS_O_WORKDIR}"',
            "SLURM_JOB_ID": '"${SLURM_JOB_ID:-${PBS_JOBID%%.*}}"',
            "SLURM_NTASKS": f'"${{SLURM_NTASKS:-{ntasks}}}"',
            "SLURM_CPUS_PER_TASK": f'"${{SLURM_CPUS_PER_TASK:-{cpus}}}"',
            "SLURM_JOB_NAME": '"${SLURM_JOB_NAME:-$PBS_JOBNAME}"'}


BLOCK_CD = '"${SLURM_SUBMIT_DIR:-$PBS_O_WORKDIR}"'
# the job's output, live, under the SLURM header's name <deck>-<id>.o (not inside a MACE array task: the wrapper's)
LOG_LINE = ('if [ -n "${PBS_JOBID:-}" ] && [ -z "${MACE_ARRAY_TASK:-}" ]; then exec >"$SLURM_SUBMIT_DIR/{name}'
            '-$SLURM_JOB_ID.o" 2>&1; fi')


def render(lines: List[str], *, site, variant: str, changes: List[str], notes: List[str]) -> None:
    """The finished SLURM header of a generator (``echo '#SBATCH ...' >> $1.sh`` lines) as #PBS lines and the
    compatibility block, in place; raises SiteConfigError with every directive that has no PBS form."""
    from mace.submission.scheduler import compat
    from mace.submission.site import SiteConfigError
    hits = [(i, _SB_RE.match(l.rstrip("\n"))) for i, l in enumerate(lines)]
    sb = [(i, m) for i, m in hits if m]
    gpu = [i for i, l in enumerate(lines) if _GPU_RE.match(l)]
    stray = [l.strip() for i, l in enumerate(lines) if "#SBATCH" in l and not l.lstrip().startswith("#")
             and i not in {j for j, _ in sb} and i not in gpu]
    if not sb and not gpu:
        return                           # no SLURM header: a PBS rendering already, or a generator of its own
    refusals: List[str] = []
    if stray:
        refusals.append("a #SBATCH line MACE cannot translate: " + stray[0])
    if site.launcher == "srun" or any(re.match(r"^\s*srun\s", l) for l in lines):
        refusals.append('the setting [mpi] launcher = "srun" starts MPI through SLURM; set it to mpirun for a PBS '
                        'site (mace site set mpi.launcher mpirun)')
    opts: Dict[str, Optional[str]] = {}
    t_at = None
    for i, m in sb:
        for name, value in _options(m.group("body"), m.group("var")):
            if name in ("--qos", "--constraint", "--exclude") or name not in (
                    "--job-name", "--output", "--error", "--cpus-per-task", "--ntasks", "--nodes", "--time",
                    "--account", "--partition", "--mem", "--mem-per-cpu"):
                refusals.append(_refusal(name, value, site))
                continue
            opts[name] = value
            if name == "--time":
                t_at = i
    ntasks = _whole(opts.get("--ntasks", "1"), "--ntasks", refusals)
    cpus = _whole(opts.get("--cpus-per-task", "1"), "--cpus-per-task", refusals)
    nodes = _whole(opts.get("--nodes", "1"), "-N (nodes)", refusals)
    if ntasks % nodes:
        refusals.append(f"--ntasks={ntasks} on {nodes} nodes: a PBS request asks for the same chunk on every node; "
                        "use a task count the node count divides")
    per_node = max(ntasks // nodes, 1)
    wall = None
    if "--time" in opts:
        wall = _walltime(lines, t_at if t_at is not None else len(lines), opts["--time"] or "")
        if wall is None:
            refusals.append(f"the walltime {opts['--time']!r} cannot be read as a PBS walltime")
    mem_kb = None
    mem_key = "--mem-per-cpu" if "--mem-per-cpu" in opts else ("--mem" if "--mem" in opts else None)
    if mem_key:
        mem_kb = _kb(opts[mem_key] or "")
        if mem_kb is None:
            refusals.append(f"{mem_key}={opts[mem_key]} is not a memory size PBS can take")
    if "," in (opts.get("--partition") or ""):
        refusals.append(f"the SLURM setting [slurm] partition = {opts['--partition']!r} is a list SLURM picks from, "
                        "and a PBS job goes to one queue (qsub -q <destination>): set one (mace site set "
                        "slurm.partition <queue>)")
    account = _account(opts, site, variant, refusals, notes)
    if refusals:
        raise SiteConfigError(f"this site's jobs go to PBS ({LABELS[variant]}): " + "; ".join(refusals)
                              + "; nothing was generated")
    name_value = opts.get("--job-name") or "$1"
    first = sb[0][0] if sb else gpu[0]
    # generator variables, where the SLURM header began
    setup = []
    if name_value == "$1":
        # OpenPBS Job_Name: "up to 236 characters, first character must be alphabetic or numeric"; Torque -N: "with
        # the first character alphabetic" (JOB=$1, the files' names, stays the deck's name)
        setup.append(f'case "$1" in {_NAME_FIRST[variant]}*) MACE_PBS_NAME=$1 ;; *) MACE_PBS_NAME=M$1 ;; esac')
        if variant == "openpbs":
            setup.append("MACE_PBS_NAME=${MACE_PBS_NAME:0:236}")
        name_line = "echo '#PBS -N '$MACE_PBS_NAME >> $1.sh"
    else:
        name_line = f"echo '#PBS -N {name_value}' >> $1.sh"
    if gpu:
        setup.append("MACE_PBS_GPUS=")
    # the #PBS lines
    if variant == "openpbs":
        chunk = f"select={nodes}:ncpus={per_node * cpus}:mpiprocs={per_node}:ompthreads={cpus}"
        if mem_kb is not None:
            chunk += ":mem=" + size_text(mem_kb * per_node * cpus if mem_key == "--mem-per-cpu" else mem_kb)
        size_lines = [f"echo '#PBS -l {chunk}' >> $1.sh"]
    else:
        size_lines = [f"echo '#PBS -l nodes={nodes}:ppn={per_node * cpus}'" + ("$MACE_PBS_GPUS" if gpu else "")
                      + " >> $1.sh"]
        if mem_kb is not None:
            if mem_key == "--mem-per-cpu":
                size_lines.append(f"echo '#PBS -l pmem={size_text(mem_kb * cpus)}' >> $1.sh")
            elif nodes == 1:
                size_lines.append(f"echo '#PBS -l mem={size_text(mem_kb)}' >> $1.sh")
            else:
                # Torque: "The mem resource will only work for single-node jobs. If your job requires multiple
                # nodes, use pmem instead."
                size_lines.append(f"echo '#PBS -l pmem={size_text(max(mem_kb // per_node, 1))}' >> $1.sh")
    pbs = [name_line, "echo '#PBS -j oe' >> $1.sh"] + size_lines
    if wall is not None:
        pbs.append(f"echo '#PBS -l walltime={duration_text(wall)}' >> $1.sh")
    if account:
        # the line [scheduler] pbs_account_directive names. OpenPBS qsub(1B): -A "Sets job's Account_Name
        # attribute", -P "Sets job's project attribute", -W "Format: -W <attribute name>=<value>[,<attribute
        # name>=<value>...]" (group_list=<group list>); Torque 6.1.2 qsub: -A "Defines the account string", -W
        # "attr_name=attr_value" ("You can use multiple -W options"), group_list=g_list. This is the only -W line
        # MACE writes; a second attribute takes the form each page gives: comma-joined in this line on OpenPBS,
        # a -W line of its own on Torque
        from mace.submission.site import PBS_ACCOUNT_OPTIONS
        option = PBS_ACCOUNT_OPTIONS[getattr(site, "scheduler_pbs_account_directive", "account") or "account"]
        pbs.append(f"echo '#PBS {option}{account}' >> $1.sh")
    if opts.get("--partition"):
        pbs.append(f"echo '#PBS -q {opts['--partition']}' >> $1.sh")
    if variant == "torque":
        # Torque: "If the -S option is not specified ... the execution will use the user's login shell"
        pbs.append("echo '#PBS -S /bin/bash' >> $1.sh")
    values = block_values(ntasks, cpus)
    blk = compat.block(values, guard="PBS_JOBID", cd=BLOCK_CD) + [LOG_LINE.replace("{name}", "'$1'")]
    pbs += [f"echo '{line}' >> $1.sh" for line in blk]
    # the body starts at the first unindented echo after the SLURM header (echo 'export JOB='$1)
    last = max([i for i, _ in sb] + gpu)
    body_at = next((i for i in range(last + 1, len(lines)) if lines[i].startswith("echo ")), last + 1)
    for i in gpu:
        ind = _GPU_RE.match(lines[i]).group("ind")
        if variant == "torque":
            # Torque's nodes resource (Requesting Resources, 5.0.1): "[:ppn=<ppn>][:gpus=<gpu>] [:<property>...]",
            # "gpus=# - Specify the number of GPUs per node": the count (MACE_N, set before this line), and the GPU
            # type of [lammps] gpu_type as a node property after it, never SLURM's <type>:<n> (N6)
            lines[i] = f'{ind}MACE_PBS_GPUS=":gpus=${{MACE_N:-$MACE_GPUS}}${{MACE_GPU_TYPE:+:$MACE_GPU_TYPE}}"'
        else:
            # (mace run writes the same script for this machine, MACE_LOCAL_RUN=1: no request is made)
            lines[i] = (f'{ind}[ -n "$MACE_LOCAL_RUN" ] || {{ echo "ERROR: MACE cannot ask PBS Pro or OpenPBS '
                        f'for GPUs (they have no built-in GPU resource; each site names its own): run this job '
                        f'without GPUs on this PBS site" >&2; exit 1; }}')
    out = []
    drop = {i for i, _ in sb}
    for i, line in enumerate(lines):
        if i == first:
            out += setup
        if i == body_at:
            out += pbs
        if i not in drop:
            out.append(line)
    if body_at >= len(lines):
        out += pbs
    lines[:] = out
    changes[:] = [c for c in changes if c != SLURM_NO_ACCOUNT_CHANGE]
    changes.append(f"scheduler pbs ({variant})")
    if not account:
        changes.append(NO_ACCOUNT_CHANGE)


# ------------------------------------------------------------------ the array wrapper
def pbs_directives(text: str) -> List[str]:
    """The #PBS lines qsub reads: the leading block (Torque 6.1 qsub: scanning ends at the first executable line)."""
    out = []
    for i, line in enumerate(text.splitlines()):
        s = line.strip()
        if i == 0 and s.startswith("#!"):
            continue
        if not s:
            continue
        if re.match(r"#PBS(\s|$)", s):
            out.append(s)
            continue
        if s.startswith("#"):
            continue
        break
    return out


def _request(lines: Sequence[str]) -> List[str]:
    """The request of #PBS lines: all but the name and the output paths."""
    return [l for l in lines if not re.match(r"#PBS\s+-(N|o|e|j)\b", l)]


def array_text(text: str, variant: str) -> str:
    """job_array's SLURM-form wrapper as a PBS job array: the members' own #PBS request, ``-J``/``-t``, the
    block with the array variables, the task log as SLURM names it, then the wrapper's body unchanged.
    Raises ValueError with the reason."""
    from mace.submission import job_array
    from mace.submission.scheduler import compat
    lines = text.split("\n")
    directives = job_array.sbatch_directives(text)
    opts: Dict[str, Optional[str]] = {}
    other = []
    for d in directives:
        for name, value in job_array.parse_directive(d):
            if name in ("--job-name", "--output", "--error", "--array"):
                opts[name] = value
            else:
                other.append(d.strip())
    if other:
        raise ValueError("its tasks are SLURM scripts (" + "; ".join(other[:3]) + "); write them again for this PBS "
                         "site: mace submit --overwrite-sh")
    m = re.search(r"^MANIFEST='([^']*)'", text, re.M)
    if not m:
        raise ValueError("the array has no manifest line")
    members = job_array.read_manifest(Path(m.group(1)))
    requests = []
    for mem in members:
        try:
            script_text = Path(mem["script"]).read_text()
        except OSError as exc:
            raise ValueError(f"task {mem['task']}'s job script cannot be read ({exc})") from None
        req = _request(pbs_directives(script_text))
        if not req:
            raise ValueError(SLURM_SCRIPT_REASON.format(name=Path(mem["script"]).name))
        requests.append(req)
    if any(r != requests[0] for r in requests[1:]):
        raise ValueError("its tasks ask PBS for different resources, and the tasks of one job array share one "
                         "request; submit these decks without --array")
    spec = opts.get("--array") or ""
    flag = "-J" if variant == "openpbs" else "-t"
    if variant == "openpbs" and "%" in spec:
        # qsub(1B): -J <range> [%<max subjobs>]
        rng, _, limit = spec.partition("%")
        spec = f"{rng}%{limit}"
    head = [lines[0] if lines and lines[0].startswith("#!") else "#!/bin/bash --login",
            f"#PBS -N {opts.get('--job-name') or 'mace_array'}", "#PBS -j oe", *requests[0], f"#PBS {flag} {spec}"]
    if variant == "torque" and "#PBS -S /bin/bash" not in head:
        head.append("#PBS -S /bin/bash")
    index = "$PBS_ARRAY_INDEX" if variant == "openpbs" else "$PBS_ARRAYID"
    array_id = '"${PBS_ARRAY_ID%%\\[*}"' if variant == "openpbs" else '"${PBS_JOBID%%\\[*}"'
    seq = ['MACE_PBS_SEQ=${PBS_JOBID%%.*}; MACE_PBS_SEQ=${MACE_PBS_SEQ//\\[/_}; MACE_PBS_SEQ=${MACE_PBS_SEQ//\\]/}']
    values = {"SLURM_SUBMIT_DIR": '"$PBS_O_WORKDIR"', "SLURM_JOB_ID": '"$MACE_PBS_SEQ"',
              "SLURM_ARRAY_TASK_ID": f'"{index}"', "SLURM_JOB_NAME": '"$PBS_JOBNAME"',
              "SLURM_ARRAY_JOB_ID": array_id}
    blk = compat.block(values, guard="PBS_JOBID", cd='"$PBS_O_WORKDIR"')
    out_pat = (opts.get("--output") or "").replace("%A", "${SLURM_ARRAY_JOB_ID}").replace("%a", "${SLURM_ARRAY_TASK_ID}")
    log = []
    if out_pat:
        err_pat = (opts.get("--error") or "").replace("%A", "${SLURM_ARRAY_JOB_ID}").replace(
            "%a", "${SLURM_ARRAY_TASK_ID}")
        redirect = f'exec >"{out_pat}"' + (f' 2>"{err_pat}"' if err_pat else " 2>&1")
        log = [f'if [ -n "${{PBS_JOBID:-}}" ]; then {redirect}; fi']
    # the body: every line after the leading #SBATCH block
    k = 1 if lines and lines[0].startswith("#!") else 0
    while k < len(lines) and (not lines[k].strip() or re.match(r"\s*#SBATCH(\s|$)", lines[k])):
        k += 1
    return "\n".join(head + seq + blk + log + lines[k:])


# ------------------------------------------------------------------ qstat's full format
def _flatten(prefix: str, value: Any, out: Dict[str, str]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    else:
        out[prefix] = str(value)


def parse_qstat(text: str) -> List[Dict[str, str]]:
    """The jobs of ``qstat -f`` output (OpenPBS ``-F json``, or the ``Job Id:`` / ``attribute = value`` form of
    both dialects), each a flat dict with "Job Id" and dotted names (``Resource_List.walltime``,
    ``Variable_List.PBS_O_WORKDIR``)."""
    text = (text or "").strip()
    jobs: List[Dict[str, str]] = []
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            return []
        for jid, attrs in (data.get("Jobs") or {}).items():
            flat = {"Job Id": str(jid)}
            _flatten("", attrs if isinstance(attrs, dict) else {}, flat)
            jobs.append(flat)
        return jobs
    cur: Optional[Dict[str, str]] = None
    last = None
    for raw in text.splitlines():
        if raw.startswith("Job Id:"):
            cur = {"Job Id": raw.split(":", 1)[1].strip()}
            jobs.append(cur)
            last = None
            continue
        if cur is None or not raw.strip():
            continue
        m = re.match(r"^\s+([A-Za-z_][\w.]*) = (.*)$", raw)
        if m:
            last = m.group(1)
            cur[last] = m.group(2).rstrip()
        elif last is not None:           # a folded line (qstat -f without -1)
            cur[last] = cur[last].rstrip() + raw.strip()
    for job in jobs:
        vl = job.pop("Variable_List", None)
        if vl is not None:
            for item in vl.split(","):
                k, eq, v = item.partition("=")
                if eq:
                    job[f"Variable_List.{k.strip()}"] = v
    return jobs


def _when(text: Optional[str]) -> str:
    """A qstat time (seconds since the epoch, or "Fri Nov 11 17:57:05 2016") as ISO-8601 local time, else ""."""
    text = (text or "").strip()
    if not text:
        return ""
    if text.isdigit():
        return datetime.fromtimestamp(int(text)).isoformat(timespec="seconds")
    m = re.match(r"^\w{3}\s+(\w{3})\s+(\d{1,2})\s+(\d{1,2}):(\d{2}):(\d{2})\s+(\d{4})$", text)
    if not m or m.group(1) not in _MONTHS:
        return ""
    mon, day, hh, mm, ss, year = m.groups()
    return datetime(int(year), _MONTHS[mon], int(day), int(hh), int(mm), int(ss)).isoformat(timespec="seconds")


def _exit(job: Dict[str, str]) -> Optional[int]:
    v = job.get("Exit_status", job.get("exit_status"))
    try:
        return int(v) if v is not None and str(v).strip() != "" else None
    except ValueError:
        return None


def state_of(job: Dict[str, str]) -> Tuple[str, str]:
    """(the SLURM state word, the reason) of one job (STATE_MAP; an unknown state or end code is UNKNOWN)."""
    letter = (job.get("job_state") or "").strip()
    if letter in FINISHED:
        code = _exit(job)
        if code == 0:
            return "COMPLETED", ""
        if code is None:
            return "UNKNOWN", ""
        named = END_CODES["torque" if letter == "C" else "openpbs"].get(code)
        return (named, "") if named else ("FAILED", "")
    if letter == "H":
        holds = (job.get("Hold_Types") or "").strip()
        return "PENDING", "JobHeldUser" if holds and set(holds) <= {"u"} else "JobHeldAdmin"
    if letter in STATE_MAP:
        word = STATE_MAP[letter]
        if word == "RUNNING":
            return word, "None"
        if word == "PENDING":
            return word, (job.get("comment") or "Queued").strip()[:120]
        return word, ""
    return "UNKNOWN", ""


def _owner(job: Dict[str, str]) -> str:
    return (job.get("Job_Owner") or "").split("@", 1)[0].strip()


def _hosts(text: str) -> str:
    return ",".join(dict.fromkeys(h.split("/", 1)[0] for h in (text or "").split("+") if h.strip()))


def _cpus(job: Dict[str, str]) -> str:
    if job.get("Resource_List.ncpus"):
        return job["Resource_List.ncpus"]
    m = re.match(r"^(\d+):ppn=(\d+)", job.get("Resource_List.nodes") or "")
    return str(int(m.group(1)) * int(m.group(2))) if m else ""


def _end(job: Dict[str, str]) -> str:
    if (job.get("job_state") or "") not in FINISHED:
        return ""
    # Torque keeps comp_time; OpenPBS's mtime is "the time that the job was last modified, changed state"
    return _when(job.get("comp_time")) or _when(job.get("mtime"))


def _pairs(jobs: Sequence[Dict[str, str]], user: Optional[str] = None, live: bool = True
           ) -> List[Tuple[Dict[str, str], Dict[str, str]]]:
    """(qstat's job, its reader.SQUEUE_FIELDS row) for ``user``'s jobs (all when None; ``live``: queued and running
    only). An array whose subjobs are listed gives its subjobs, as ``squeue -r`` does, each held while the array is
    (a subjob of a held array may show Q)."""
    parents: Dict[str, Dict[str, str]] = {}
    with_subjobs = set()
    for job in jobs:
        m = PBS_ID_RE.match(job.get("Job Id", ""))
        if m and m.group(2) is not None:
            if m.group(2) == "":
                parents[m.group(1)] = job
            else:
                with_subjobs.add(m.group(1))
    out = []
    for job in jobs:
        m = PBS_ID_RE.match(job.get("Job Id", ""))
        if not m or (user and _owner(job) != user):
            continue
        seq, index = m.group(1), m.group(2)
        if index == "":
            _ARRAYS.add(seq)
            if seq in with_subjobs:
                continue
        if live and (job.get("job_state") or "") in FINISHED:
            continue
        state, reason = state_of(job)
        parent = parents.get(seq) if index else None
        if parent is not None and state == "PENDING" and (parent.get("job_state") or "") == "H":
            state, reason = state_of(parent)
        out.append((job, {"id": f"{seq}_{index}" if index else seq, "state": state, "reason": reason,
                          "start": _when(job.get("stime") or job.get("start_time")), "time_left": "",
                          "time_limit": job.get("Resource_List.walltime", ""),
                          "elapsed": job.get("resources_used.walltime", ""),
                          "nodes": job.get("Resource_List.nodect", ""), "cpus": _cpus(job),
                          "partition": job.get("queue", ""), "account": job.get("Account_Name", ""),
                          "nodelist": _hosts(job.get("exec_host", "")),
                          "workdir": job.get("Variable_List.PBS_O_WORKDIR") or job.get("init_work_dir", ""),
                          "array_job": seq if index is not None else "", "array_task": index or "",
                          "name": job.get("Job_Name", "")}))
    return out


def rows(jobs: Sequence[Dict[str, str]], user: Optional[str] = None, live: bool = True) -> List[Dict[str, str]]:
    """reader.SQUEUE_FIELDS rows of qstat's jobs (``_pairs``)."""
    return [row for _, row in _pairs(jobs, user, live)]


def records(jobs: Sequence[Dict[str, str]], user: Optional[str] = None, ids: Sequence[str] = (),
            exact: bool = False) -> Dict[str, Dict[str, str]]:
    """reader.SACCT_FIELDS records of qstat's jobs, keyed by MACE's id: ``ids`` only (an array id also gives its
    subjobs unless ``exact``), else ``user``'s (every job when None)."""
    want = {str(i) for i in ids}
    out = {}
    for job, row in _pairs(jobs, None if want else user, live=False):
        if want and row["id"] not in want and (exact or row["array_job"] not in want):
            continue
        code = _exit(job)
        out[row["id"]] = {"JobID": row["id"], "JobName": row["name"], "State": row["state"],
                          "Elapsed": row["elapsed"], "Timelimit": row["time_limit"], "NCPUS": row["cpus"],
                          "ReqMem": job.get("Resource_List.mem", ""), "MaxRSS": job.get("resources_used.mem", ""),
                          "TotalCPU": job.get("resources_used.cput", ""), "AllocTRES": "",
                          "NodeList": row["nodelist"],
                          "ExitCode": "" if code is None else (f"{code}:0" if code >= 0 else "1:0"),
                          "Start": row["start"], "End": _end(job), "WorkDir": row["workdir"], "NTasks": "",
                          "AveCPU": "", "NNodes": row["nodes"]}
    return out


# ------------------------------------------------------------------ the commands (python pbs.py ...)
def qstat_argv(variant: str, finished: bool, ids: Sequence[str] = ()) -> List[str]:
    """OpenPBS: ``qstat -f -F json -t`` (``-x``: "finished and moved jobs in addition to queued and running
    jobs"); Torque: ``qstat -f -1 -t`` (completed jobs stay listed while the server keeps them)."""
    if variant == "openpbs":
        return ["qstat", "-f", "-F", "json", "-t"] + (["-x"] if finished else []) + [pbs_id(i) for i in ids]
    return ["qstat", "-f", "-1", "-t"] + [pbs_id(i) for i in ids]


def _qstat(variant: str, finished: bool, ids: Sequence[str]) -> Tuple[int, List[Dict[str, str]], str]:
    argv = qstat_argv(variant, finished, ids)
    exe = shutil.which(argv[0])
    if not exe:
        return 2, [], "qstat is not on PATH"
    try:
        r = subprocess.run([exe, *argv[1:]], capture_output=True, text=True, timeout=QSTAT_TIMEOUT_S,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        return 2, [], f"qstat did not answer: {exc}"
    jobs = parse_qstat(r.stdout)
    # an id the server no longer knows ("Unknown Job Id") is not an error for a state read
    if r.returncode != 0 and not jobs and not (ids and "unknown job" in (r.stderr or "").lower()):
        return r.returncode, [], (r.stderr or r.stdout or "qstat failed").strip()
    return 0, jobs, ""


def main(args: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if args is None else args)
    if len(args) < 3 or args[0] not in ("own", "acct", "state"):
        sys.stderr.write("usage: pbs.py {own,acct,state} VARIANT USER [ID ...]\n")
        return 2
    sub, setting, user, ids = args[0], args[1], args[2], args[3:]
    variant, why = resolve_variant(setting)
    if variant is None:
        sys.stderr.write(why + "\n")
        return 2
    rc, jobs, err = _qstat(variant, sub != "own", ids)
    if rc:
        sys.stderr.write(err + "\n")
        return rc
    if sub == "own":
        sys.stdout.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows(jobs, user)))
    elif sub == "acct":
        recs = records(jobs, user, ids)
        if not ids:
            recs = {k: v for k, v in recs.items() if v["End"]}
        sys.stdout.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs.values()))
    else:
        for rec in records(jobs, None, ids, exact=True).values():
            sys.stdout.write(f"{rec['State']} {rec['End']}".rstrip() + "\n")
    return 0


def command(sub: str, user: str, *ids: str) -> List[str]:
    """The argv of one of this module's commands (the backend's read members)."""
    return [sys.executable, str(Path(__file__).resolve()), sub, site_variant(), str(user), *[str(i) for i in ids]]


def _json_lines(text: str, key: str) -> List[Dict[str, Any]]:
    """The JSON objects with ``key`` of this module's commands' output (one per line)."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict) and key in obj:
                out.append(obj)
    return out


class PbsScheduler(Scheduler):
    name = "pbs"
    label = "PBS"
    directive = "#PBS"
    # the command a person types to see their jobs (the workflow's hints)
    queue_hint = "qstat -u $USER"
    # a preview records qsub and PBS's job actions (its qstat reads pass through)
    preview = "recorded"
    preview_launchers = ("qsub", "qdel", "qrls", "qhold", "qalter", "qsig", "qrerun", "qmove")

    def spec_resource_refusal(self, step: str, key: str) -> Optional[str]:
        """A spec's node exclusion or constraint (``SPEC_NO_PBS_FORM``) has no PBS form: ``spec_refusal``."""
        return spec_refusal(step, key) if key in SPEC_NO_PBS_FORM else None

    def available(self, env: Optional[Dict[str, str]] = None) -> Tuple[bool, str]:
        env = os.environ if env is None else env
        path = env.get("PATH", os.defpath)
        found = {t: shutil.which(t, path=path) for t in TOOLS}
        missing = [t for t, p in found.items() if not p]
        if missing:
            return False, f"PBS's {', '.join(missing)} not found on PATH"
        if is_wrapper(found["qstat"]) or is_wrapper(found["qsub"]):
            return False, WRAPPER_REASON
        return True, ""

    # ------------------------------------------------------------------ directives
    def rewrite_directives(self, *a, **kw):
        """The SLURM form first (K2); render_header turns it into #PBS lines."""
        from mace.submission import scheduler
        return scheduler.get("slurm").rewrite_directives(*a, **kw)

    def rewrite_job_size(self, *a, **kw):
        from mace.submission import scheduler
        return scheduler.get("slurm").rewrite_job_size(*a, **kw)

    def render_header(self, lines: List[str], *, kind: str, site: Any, changes: List[str],
                      notes: List[str]) -> None:
        if not any("#SBATCH" in l for l in lines):
            return
        from mace.submission.site import SiteConfigError
        variant, why = resolve_variant(getattr(site, "scheduler_pbs_variant", "auto") or "auto")
        if variant is None:
            raise SiteConfigError(f"[scheduler] pbs_variant: {why}")
        render(lines, site=site, variant=variant, changes=changes, notes=notes)

    # ------------------------------------------------------------------ submit
    def submit(self, argv: Sequence[str], cwd: str, quiet: bool = True, env: Optional[Dict[str, str]] = None,
               **kw):
        """qsub of the script of ``argv`` (an sbatch command line: ``--hold`` is qsub's -h); job_array's SLURM-form
        wrapper is written as a PBS job array beside it first. A mace.queue.budget.Outcome; SLURM's
        MaxSubmitJobs budget does not apply (it counts with squeue)."""
        from mace.queue.budget import Outcome
        argv = list(argv)
        hold = any(a in ("--hold", "-H") for a in argv[1:-1])
        script = Path(cwd) / argv[-1]
        try:
            text = script.read_text()
        except OSError as exc:
            return Outcome("failed", message=f"{script.name} cannot be read ({exc})", returncode=1)
        from mace.submission import site as site_mod
        site_mod.say_script_account(script, env)      # its own account line, or the pending PBS note (row 79)
        from mace.submission import job_array
        sb = job_array.sbatch_directives(text)
        target = script.name
        if sb and any(name == "--array" for d in sb for name, _ in job_array.parse_directive(d)):
            variant, why = resolve_variant(site_variant(), env)
            if variant is None:
                return Outcome("failed", message=why, returncode=1)
            try:
                rendered = array_text(text, variant)
            except ValueError as exc:
                return Outcome("failed", message=f"the job array {script.name} cannot go to PBS: {exc}",
                               returncode=1)
            target = script.with_suffix(".pbs").name
            (Path(cwd) / target).write_text(rendered)
        elif sb:
            if pbs_directives(text):
                msg = MIXED_SCRIPT_REASON.format(name=script.name, lines="; ".join(s.strip() for s in sb[:3]))
            else:
                msg = SLURM_SCRIPT_REASON.format(name=script.name)
            return Outcome("failed", message=msg, returncode=1)
        run_env = dict(os.environ if env is None else env)
        exe = shutil.which("qsub", path=run_env.get("PATH", os.defpath))
        if not exe:
            return Outcome("failed", message="qsub is not on PATH", returncode=1)
        try:
            r = subprocess.run([exe, *(["-h"] if hold else []), target], cwd=str(cwd), env=run_env,
                               capture_output=True, text=True, timeout=QSTAT_TIMEOUT_S, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            return Outcome("failed", message=f"qsub did not answer: {exc}", returncode=1)
        if r.returncode != 0:
            first = next((l for l in (r.stderr or r.stdout or "").splitlines() if l.strip()), "qsub failed").strip()
            if first == ACCOUNT_REQUIRED:
                first += " " + ACCOUNT_HINT
            return Outcome("failed", message=first, stdout=r.stdout, stderr=r.stderr,
                           returncode=r.returncode)
        jid = self.parse_job_id(r.stdout)
        from mace.queue.slurm_ids import note_submission
        note_submission()
        if not quiet:
            print(f"Submitted batch job {jid}")
        return Outcome("submitted", job_id=jid, stdout=r.stdout, stderr=r.stderr)

    def submit_array(self, *args, untracked: bool = False, **kw):
        """job_array.submit_prepared (tracked) or submit_untracked_arrays: the backend switch is inside
        job_array.py, whose wrapper this backend's submit writes as a PBS job array."""
        from mace.submission import job_array
        if untracked:
            return job_array.submit_untracked_arrays(*args, **kw)
        return job_array.submit_prepared(*args, **kw)

    def parse_job_id(self, stdout: str) -> Optional[str]:
        """qsub's job identifier ("<sequence number>.<server name>", an array "<sequence number>[].<server
        name>": qsub(1B)) as MACE's id."""
        for line in (stdout or "").splitlines():
            m = PBS_ID_RE.match(line.strip())
            if m:
                if m.group(2) == "" and m.group(2) is not None:
                    _ARRAYS.add(m.group(1))
                return mace_id(line.strip())
        return None

    def valid_job_id(self, text: str) -> bool:
        """A job id as PBS prints it (1234, 1234.srv, 1234[].srv, 1234[5].srv)."""
        return bool(PBS_ID_RE.match(str(text or "").strip()))

    # ------------------------------------------------------------------ queue reads
    def own_jobs_argv(self, user: str, fmt: str) -> List[str]:
        return command("own", user)

    def accounting_argv(self, user: str, ids: Sequence[str], fields: Sequence[str]) -> List[str]:
        return command("acct", user, *ids)

    def parse_own_jobs(self, text: str) -> List[Dict[str, Any]]:
        found = _json_lines(text, "id")
        if not found and (text or "").lstrip()[:1] in ("{", "J"):
            found = rows(parse_qstat(text))
        for r in found:
            if r.get("array_job"):
                _ARRAYS.add(str(r["array_job"]))
        return found

    def parse_accounting(self, text: str) -> Dict[str, Dict[str, Any]]:
        found = {r["JobID"]: r for r in _json_lines(text, "JobID")}
        if not found and (text or "").lstrip()[:1] in ("{", "J"):
            found = records(parse_qstat(text))
        return found

    # ------------------------------------------------------------------ actions
    def state_argv(self, job_id: str) -> List[str]:
        return command("state", os.environ.get("USER", ""), job_id)

    def cancel_argv(self, ids: Sequence[str]) -> List[str]:
        return ["qdel", *[pbs_id(i) for i in ids]]

    def release_argv(self, ids: Sequence[str]) -> List[str]:
        return ["qrls", *[pbs_id(i) for i in ids]]


if __name__ == "__main__":
    sys.exit(main())
