"""Site settings: what MACE writes into the job scripts it generates on this cluster.

MACE's job-script templates (``submitcrystal23.sh``, ``submit_prop.sh``) were
written for one cluster (MSU's HPCC): its SLURM account, its CRYSTAL module
and its Python modules. This module is the one Python home of those values
(``DEFAULTS``) and lets a user on any cluster replace them, without editing
the templates:

* ``~/.config/mace/site.toml`` (``$XDG_CONFIG_HOME``; ``MACE_SITE_CONFIG=<path>``
  replaces it, ``MACE_SITE_CONFIG=none`` ignores it), keys ``[slurm] account,
  partition``, ``[modules] crystal, crystal_minimum, crystal_maximum,
  python``, ``[queue] max_jobs, reserve`` and ``[local_run]
  gateway_message, module_message``;
* the environment: ``MACE_SLURM_ACCOUNT``, ``MACE_SLURM_PARTITION`` and
  ``MACE_CRYSTAL_MODULE`` (an exact pin, comma-separated for several
  modules; ``none`` keeps the template's line). Precedence: env > site.toml >
  built-in.

With no setting of the user's own, MACE checks the built-in values against
the cluster it runs on (``resolve``), so it works on any SLURM cluster and
the cluster the built-ins come from keeps byte-identical scripts:

* account: kept when the user is a member of it (``sacctmgr``, cached a day),
  and where that cannot be checked only on MSU HPCC or on a host with no
  SLURM at all (a workstation, CI); otherwise the ``#SBATCH -A`` line is
  dropped and SLURM charges the user's default account (said once);
* Python modules: kept when they load here (an Lmod/Tcl probe, cached) or
  when there is no module system; otherwise the job runs its completion
  step with the Python that runs MACE (``sys.executable``, said once);
* queue limits of the completion callback (``--max-jobs 950 --reserve 50``,
  a 1000-job MaxSubmitJobs): from the user's association
  (``scontrol show assoc_mgr``, cached a day) when SLURM reports one, else
  the built-in numbers; ``[queue] max_jobs, reserve`` set them.

Beyond these, every other part of the job script has an optional key
(``[resources]`` job size, ``[mpi]`` launch, ``[crystal]`` bin_dir,
executable names and node_features, ``[modules] purge``, ``[slurm] qos/constraint/extra``,
``[paths] scratch`` and ``scratch_fallback``, ``[local_run] max_time``), each changing only its own
lines and only when set. Group files (``/etc/mace/site.toml``,
``$XDG_CONFIG_DIRS/mace/site.toml`` or ``MACE_SITE_GROUP_CONFIG``) sit below
the user's file; precedence per key: env > site.toml > group > built-in
(``config_layers``). A group file others can modify is refused; a settings
file this Python cannot read (no tomllib) stops generation. Values that
reach an executed line of the job script are allow-listed data (no shell
metacharacters), in ``load()`` and again in a workflow plan's replay.

The CRYSTAL module is resolved by ``crystal_module``: a pin as given; inside
a SLURM job (a completion callback) never a probe, but the module the job
loaded; without a module system (a workstation, CI) the preferred module
unchecked; else the preferred module when it loads and provides Pcrystal and
Pproperties, and only otherwise the best CRYSTAL module of the same major
version (never another major unless allowed by crystal_maximum/minimum).

``customize_generator_text`` rewrites only the default literals of a
template (matched after ``rstrip()``), so with no settings and a module that
loads (or no module system) every generated script keeps its bytes.
``generator_for`` applies it to MACE's own shipped templates only; copies
(a workflow's ``workflow_scripts/``, a user's ``<job>.sh``) run as written.

Standard library plus ``mace.utils.envmodules`` only: the generators also run
on a cluster's module Python.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import socket
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from mace.utils import envmodules
except ImportError:          # pragma: no cover - imported as a bare module next to mace/utils
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("envmodules", Path(__file__).resolve().parents[1] / "utils" / "envmodules.py")
    envmodules = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(envmodules)
try:
    from mace.utils import folder_settings
except ImportError:          # pragma: no cover - imported as a bare module next to mace/utils
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("folder_settings", Path(__file__).resolve().parents[1] / "utils" / "folder_settings.py")
    folder_settings = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(folder_settings)
try:
    from mace.workflow.common.constants import PROPERTIES_MEMORY, PROPERTIES_NTASKS
except ImportError:          # pragma: no cover - imported as a bare module next to mace/workflow
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("mace_constants", Path(__file__).resolve().parents[1] / "workflow" / "common" / "constants.py")
    _constants = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_constants)
    PROPERTIES_NTASKS = _constants.PROPERTIES_NTASKS
    PROPERTIES_MEMORY = _constants.PROPERTIES_MEMORY

SUBMISSION_DIR = Path(__file__).resolve().parent
TEMPLATES = {"scf": SUBMISSION_DIR / "submitcrystal23.sh", "prop": SUBMISSION_DIR / "submit_prop.sh"}
BINARIES = ("Pcrystal", "Pproperties")

# The built-in values: MSU HPCC's, which the templates carry. The only
# Python home of these literals (the templates hold them as text). No account is built in: a job script
# names the one the user set or chose (resolve_account), else none.
DEFAULTS: Dict[str, Any] = {
    "account": None,
    "partition": None,
    "crystal": ["CRYSTAL/23-intel-2023a"],
    "python": ["Python/3.11.3-GCCcore-12.3.0", "Python-bundle-PyPI/2023.06-GCCcore-12.3.0", "SciPy-bundle/2023.07-gfbf-2023a"],
    "gateway_message": ("This is a login node ({reason}): CRYSTAL cannot run here. Log in to an interactive "
                        "or development node first and rerun mace run."),
    "module_message": ("the {module} module cannot be loaded on {host}; run mace run on a node where it loads "
                       "(an interactive or development node)"),
    # the completion callback's queue limits: MaxSubmitJobs 1000 minus a reserve
    "max_jobs": 950,
    "reserve": 50,
    "max_submit": 10,
}
# the scratch guard's fallback directory after $SCRATCH and [paths] scratch: MSU HPCC's, where its profile
# script points $SCRATCH ([paths] scratch_fallback replaces it; "" tries none)
DEFAULT_SCRATCH_FALLBACK = "/mnt/scratch/$USER"
# The built-in messages name MSU's development nodes only where the host is
# verifiably one of MSU HPCC's (msu_hpcc), as an example.
MSU_EXAMPLES = {"gateway_message": " On MSU HPCC: ssh dev-amd20, dev-amd24 or dev-intel18.",
                "module_message": " (on MSU HPCC: ssh dev-amd20)"}
# MSU HPCC's own signals: its profile script (it sets $SCRATCH), its domain
# and its node names (development nodes, compute node families).
MSU_PROFILE = "/etc/profile.d/hpcc.sh"
MSU_HOST_RE = re.compile(r"^(dev-(amd|intel)\d+|(amr|nvf|agg|agx|nfh|neh|nel|acm|nal|nif|skl|nvl)-\d+)$")
# the four templates' account place (a comment: nothing reaches the job script); MACE writes the account line
# after it when an account is set (scheduler/slurm.py, set_account_line)
ACCOUNT_MARKER = "# MACE writes the account line here when an account is set (mace site)"
ACCOUNT_LINES = {"scf": ACCOUNT_MARKER, "prop": ACCOUNT_MARKER}
# an account line of a generator copied by MACE 1.1.4-1.1.6 (workflow_scripts/, a user's <job>.sh) or written
# after the marker: any account name, with the optional trailing comment those versions had
LEGACY_ACCOUNT_RE = re.compile(r"^echo '#SBATCH -A [A-Za-z0-9._-]{1,64}( #[^']*)?' >> \$1\.sh\s*$")
CRYSTAL_LINE = "module load CRYSTAL/23-intel-2023a"
PYTHON_LINES = ("module load Python/3.11.3-GCCcore-12.3.0", "module load Python-bundle-PyPI/2023.06-GCCcore-12.3.0", "module load SciPy-bundle/2023.07-gfbf-2023a")
QUEUE_TEXT = "--max-jobs 950 --reserve 50 --max-submit 10"
PYTHON_FUNCTION = 'python() {{ "{exe}" "$@"; }}'
PYTHON_COMMENT = ("# MACE: the built-in Python modules do not load here; the completion step runs the Python "
                  "that runs MACE")
SAFE_EXE_RE = re.compile(r"^/[A-Za-z0-9._+/@:,=-]{1,400}$")
ROOT_FROM_PATH_LINE = ('[ -n "$EBROOTCRYSTAL" ] || export EBROOTCRYSTAL="$(dirname "$(dirname "$(command -v '
                       'Pcrystal)")")"')
# the templates' default walltime lines (time=..., wall=...) and their seconds
WALLTIME_LINES = {"scf": ("time=7", "wall=-00:00:00", 7 * 86400), "prop": ("time=2", "wall=:00:00", 2 * 3600)}
SLURM_CACHE_TTL_S = 24 * 3600
SLURM_TIMEOUT_S = 10

ACCOUNT_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# a node name of [slurm] exclude_group (node_exclusion.py's rule for other clusters' names)
NODE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")
MAX_LIST = 64
# [scheduler] pbs_account_directive: account (#PBS -A), project (#PBS -P), group_list (#PBS -W group_list=)
PBS_ACCOUNT_DIRECTIVES = ("account", "project", "group_list")
PARTITION_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}(,[A-Za-z0-9._-]{1,64}){0,15}$")
MODULE_RE = re.compile(r"^[A-Za-z0-9._+/-]{1,128}$")
MAJOR_RE = re.compile(r"^[0-9]{1,3}$")
PLACEHOLDERS = {"reason", "module", "host"}
# the site.toml keys no code adds; KNOWN (below) adds each code's site_tables()
_CORE_KNOWN = {"slurm": {"account", "partition", "qos", "constraint", "extra", "general_accounts", "detect_account",
                         "exclude_group", "exclude_group_partition"},
               "modules": {"python", "purge"},
               "queue": {"max_jobs", "reserve", "budget", "limit", "order", "followup_share", "sentinel",
                         "accounting_max_age_days"},
               "local_run": {"gateway_message", "module_message", "max_time"},
               "resources": {"ntasks", "nodes", "cpus_per_task", "mem", "mem_per_cpu", "walltime", "auto",
                             "properties"},
               "database": {"arrays"},
               "properties": {"dos_temperature_k"},
               "mpi": {"launcher", "srun_mpi", "env"},
               "paths": {"scratch", "scratch_fallback"},
               "folders": {"allow", "partitions", "max_ntasks", "max_walltime"},
               "workflow": {"parent_search"},
               "scheduler": {"backend", "none", "pbs_variant", "pbs_account_directive", "pbs_account_default"}}
# the order of KNOWN's sections (the order `mace site` writes them in)
_KNOWN_ORDER = ("slurm", "modules", "queue", "local_run", "resources", "mpi", "paths", "database", "properties",
                "crystal", "folders", "workflow", "scheduler")
RESOURCE_KEYS = ("ntasks", "nodes", "cpus_per_task", "mem", "mem_per_cpu")
# the keys of a [resources] level: the job size and the default walltime
LEVEL_KEYS = RESOURCE_KEYS + ("walltime",)
# a level may also turn size-aware suggestions on or off (resources_suggest.py)
TABLE_KEYS = LEVEL_KEYS + ("auto",)
# a level of a code other than CRYSTAL ([resources.<code>], [resources.<code>.<KIND>]) may also set the
# GPUs of its jobs (contracts/LAMMPS.md LK33) when the code runs on GPUs (code_level_keys); [resources] and
# CRYSTAL's levels do not
CODE_TABLE_KEYS = TABLE_KEYS + ("gpus",)
from mace.core.calc_types import base_kind as _base_kind, kinds as _kinds
_ELECTRONIC = _kinds(domains={"electronic"})
# the calculation types a [resources.<TYPE>] table names (mace.utils.calc_detection:
# d12_calc_type, PROPERTY_CALC_TYPES); a properties type also takes [resources.properties]
SCF_TYPES = tuple(k.name for k in _ELECTRONIC if k.stage in ("scf", "module"))
PROP_TYPES = tuple(k.name for k in _ELECTRONIC if k.stage == "properties")
RESOURCE_TYPES = SCF_TYPES + PROP_TYPES
from mace.codes.crystal.site import CrystalSite as _CrystalSite
# every site.toml key MACE reads: the core's plus the tables a code gives meaning to
# (CODES §4: site_tables() merged into KNOWN); a code's own section goes after the others
_CODE_TABLES = _CrystalSite().site_tables()
KNOWN = {s: _CORE_KNOWN.get(s, set()) | _CODE_TABLES.get(s, set()) for s in _KNOWN_ORDER}
KNOWN.update({s: set(v) for s, v in _CODE_TABLES.items() if s not in KNOWN})
# a default walltime: D-HH:MM:SS, D-HH:MM, D-HH or HH:MM:SS (SLURM's forms without the
# ambiguous MM and MM:SS); at most a year
WALLTIME_RE = folder_settings.WALLTIME_RE      # D-HH:MM:SS, D-HH:MM, D-HH or HH:MM:SS (one rule for both files)
MAX_WALLTIME_S = folder_settings.MAX_WALLTIME_S
# the tables of the same file that `mace cluster` reads (mace/cluster/config.py),
# [gui] (gateway: the login host `mace gui` names in its tunnel hint), [plots] (backend: the
# renderer of mace plotting's band/DOS figures, plotly or matplotlib) and [naming] (tokens:
# mace/config/naming.py)
FOREIGN_TABLES = {"cluster", "quota", "scan", "devnodes", "gui", "plots", "naming"}
INVALID_ACCOUNT_TEXT = "Invalid account or account/partition combination"

# ------------------------------------------------------------------ the layers
# Group settings (a cluster's admins, a lab): /etc/mace/site.toml, then
# <dir>/mace/site.toml for each $XDG_CONFIG_DIRS entry (the first wins), or
# the files named in MACE_SITE_GROUP_CONFIG instead. The user's own file and
# the environment override them per key.
SYSTEM_FILE = Path("/etc/mace/site.toml")

# ------------------------------------------------------------------ the values
# Every value lands in a single-quoted `echo '...' >> $1.sh` block of a
# template; the ones on an executed line of the job script use charsets with
# no shell metacharacters, so bash can run nothing from them.
INT_LIMITS = {"ntasks": (1, 4096), "nodes": (1, 64), "cpus_per_task": (1, 256), "gpus": (0, 64)}
MEM_RE = re.compile(r"^[0-9]{1,7}[KMGT]?$")
QOS_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
CONSTRAINT_RE = re.compile(r"^[A-Za-z0-9._&|\[\]*:,!()-]{1,200}$")
# [crystal] node_features: the node types CRYSTAL jobs may run on, SLURM features joined by "|" (any of
# them). Only that plain form: on MSU HPCC (SLURM 26.05.3, 2026-11-01) a negation ("!amd20") is refused
# ("Invalid feature specification") and a bracket list ("[amd22|amd24]") was placed on a node with
# neither feature
NODE_FEATURES_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}(\|[A-Za-z0-9_-]{1,64}){0,31}$")
# features SLURM itself refuses, with its reason
REFUSED_FEATURES = {"intel16": "The intel16 cluster has been retired"}
EXTRA_RE = re.compile(r"^--([a-z][a-z-]{1,30})(=[A-Za-z0-9._:,@%+\[\]-]{1,200})?$")
# directives MACE writes itself (and the key that sets each)
EXTRA_REFUSED = {"ntasks": "[resources] ntasks", "nodes": "[resources] nodes",
                 "cpus-per-task": "[resources] cpus_per_task", "mem": "[resources] mem",
                 "mem-per-cpu": "[resources] mem_per_cpu", "time": "mace submit --walltime",
                 "account": "[slurm] account", "partition": "[slurm] partition", "qos": "[slurm] qos",
                 "constraint": "[slurm] constraint", "job-name": "(MACE names the job after the deck)",
                 "output": "(MACE names the output after the deck)", "error": "(MACE writes one output file)",
                 "array": "mace submit --array", "exclude": "mace submit --exclude",
                 "chdir": "(MACE runs the job in the deck's folder)"}
MAX_EXTRA = 16
LAUNCHERS = ("mpirun", "srun")
SRUN_MPI = ("pmix", "pmi2", "pmix_v3", "pmix_v4", "none")
ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
ENV_VALUE_RE = re.compile(r"^[A-Za-z0-9_./:,=+@%^-]{0,300}$")
MAX_ENV = 16
# never set from site settings: they change how the job script, bash or
# MACE itself run (a superset of mace/cluster/config.py's list)
REFUSED_ENV_PREFIXES = ("LD_", "DYLD_", "PYTHON", "PERL5", "RUBY", "BASH_", "MACE_", "SLURM_")
REFUSED_ENV_NAMES = {"PATH", "BASH_ENV", "ENV", "IFS", "SHELLOPTS", "BASHOPTS", "CDPATH", "GLOBIGNORE",
                     "POSIXLY_CORRECT", "PS4", "PROMPT_COMMAND", "HOME", "USER",
                     "LOGNAME", "SHELL", "SCRATCH", "TMPDIR", "DIR", "JOB", "scratch", "MODULEPATH"}
BIN_DIR_RE = re.compile(r"^/[A-Za-z0-9._+@/-]{1,300}$")
EXE_RE = re.compile(r"^[A-Za-z0-9._+-]{1,64}$")
SCRATCH_RE = re.compile(r"^(/|\$HOME/|\$\{HOME\}/)[A-Za-z0-9._+@/${}-]{0,250}$")
# a bare $NAME token ends where a shell name ends: "$USERNAME" is not "$USER"
SCRATCH_TOKEN_RE = re.compile(r"\$\{(?:SLURM_JOB_ID|USER|HOME)\}|\$(?:SLURM_JOB_ID|USER|HOME)(?![A-Za-z0-9_])")
# the templates' built-in job size and walltime: the one Python home of these numbers
TEMPLATE_WALLTIME = {"scf": "7-00:00:00", "prop": "2:00:00"}
TEMPLATE_RESOURCES = {"scf": {"ntasks": 32, "nodes": 1, "cpus_per_task": 1, "mem_form": "mem_per_cpu", "mem": "5G"},
                      "prop": {"ntasks": PROPERTIES_NTASKS, "nodes": 1, "cpus_per_task": 1, "mem_form": "mem", "mem": PROPERTIES_MEMORY}}
# the templates' job-size lines (compared after rstrip()), from those numbers
_MEM_FLAGS = {"mem": "--mem=", "mem_per_cpu": "--mem-per-cpu="}
RESOURCE_LINES = {kind: {"cpus_per_task": f"echo '#SBATCH --cpus-per-task={r['cpus_per_task']}' >> $1.sh",
                         "ntasks": f"echo '#SBATCH --ntasks={r['ntasks']}' >> $1.sh",
                         "nodes": f"echo '#SBATCH -N {r['nodes']}' >> $1.sh",
                         "memory": f"echo '#SBATCH {_MEM_FLAGS[r['mem_form']]}{r['mem']}' >> $1.sh"}
                  for kind, r in TEMPLATE_RESOURCES.items()}
# how the templates start CRYSTAL
LAUNCH_LINES = {k: ('I_MPI_HYDRA_BOOTSTRAP="ssh" mpirun -n "$SLURM_NTASKS" "$EBROOTCRYSTAL/bin/' + exe
                    + '" 2>&1 >& "$DIR/${JOB}.out"') for k, exe in (("scf", "Pcrystal"), ("prop", "Pproperties"))}
# the same line as earlier templates wrote it (a template copied into a
# workflow folder by an earlier MACE still has it): unquoted before the 1.1.5
# release, and before 1.1.5 with an unquoted output path too
_UNQUOTED_LAUNCH = {k: l.replace('"$SLURM_NTASKS"', "$SLURM_NTASKS").replace('"$EBROOTCRYSTAL/bin/' + exe + '"',
                                                                               "$EBROOTCRYSTAL/bin/" + exe)
                    for (k, l), exe in zip(LAUNCH_LINES.items(), ("Pcrystal", "Pproperties"))}
LEGACY_LAUNCH_LINES = {k: l.replace('"$DIR/${JOB}.out"', "$DIR/${JOB}.out") for k, l in _UNQUOTED_LAUNCH.items()}
OLDER_LAUNCH_LINES = {k: (_UNQUOTED_LAUNCH[k], LEGACY_LAUNCH_LINES[k]) for k in LAUNCH_LINES}
PURGE_LINE = "module purge"
PURGE_COMMENT = "# MACE: module purge skipped ([modules] purge = false)"
# the scratch guard's fallback candidate (DEFAULT_SCRATCH_FALLBACK; [paths] scratch goes before it)
SCRATCH_LINES = ('if [ -n "$MACE_USER" ] && [ -d "/mnt/scratch/$MACE_USER" ]; then',
                 '  MACE_SCRATCH_TRY+=("$(readlink -f "/mnt/scratch/$MACE_USER")$MACE_SCRATCH_SUFFIX")')

INIT_TEXT = """\
# MACE site settings: what MACE writes into the job scripts it generates on this cluster.
# Every line is commented out: MACE uses its built-in values, checked against this cluster
# (an account you are not in is left out, Python modules that do not load are replaced by
# the Python that runs MACE), until you uncomment a line and set your own value.
# Check the result with: mace site
# MACE submits jobs with SLURM, PBS Pro, OpenPBS or Torque (LSF and SGE/UGE arrive in MACE 1.2.1), or runs them in its local queue.
# Before your first real job: mace site check
[slurm]
# account   = "my_account"                 # #SBATCH -A ...  (find yours with: sacctmgr show assoc user=$USER format=account); "" = no account line
# partition = ""                           # #SBATCH -p ...  ("" = none; "a,b" = a list SLURM picks from)
# qos        = "normal"                    # #SBATCH --qos=...
# constraint = "epyc"                      # #SBATCH --constraint=...  (node features: sinfo -o "%P %f")
# extra      = ["--exclusive"]             # more #SBATCH options, e.g. "--reservation=x", "--clusters=c2"
# general_accounts = ["open_q"]           # the site's open accounts, listed so MACE can tell them from yours (default: none)
# detect_account = true                    # read your SLURM accounts (sacctmgr) to offer a choice once and name the one used
# exclude_group = ["node-001", "node-002"] # the nodes the "group nodes" exclusion choice avoids (built-in on MSU HPCC: five nodes; [] = no such choice)
# exclude_group_partition = ""             # the partition those nodes are checked against ("" = the account your job uses)
[resources]
# ntasks        = 32                       # #SBATCH --ntasks=...   (MPI ranks; built-in: 32, properties @PROP_NTASKS@)
# nodes         = 1                        # #SBATCH -N ...         (above 1 needs [paths] scratch shared by all nodes)
# cpus_per_task = 1                        # #SBATCH --cpus-per-task=...
# mem_per_cpu   = "5G"                     # #SBATCH --mem-per-cpu=...  } set one of the two
# mem           = "250G"                   # #SBATCH --mem=...          } (built-in: 5G per CPU, properties @PROP_MEM@)
# walltime      = "24:00:00"               # #SBATCH -t ... (D-HH:MM:SS or HH:MM:SS; built-in: 7 days, properties 2 hours)
# auto          = true                     # size each job from its deck (AOs, k-points, spins, type) below the
#                                          # values set here; per type too: [resources.BAND] auto = true.
#                                          # mace site suggest DECK shows a deck's suggestion and why
[resources.properties]
# ntasks = @PROP_NTASKS_PADDED@# the same keys, for Pproperties jobs only
# mem    = "@PROP_MEM@"
# A table per calculation type wins over [resources.properties] and [resources] (OPT, SP, FREQ,
# ELASTIC, EOS, QHA, CPHF, BAND, DOSS, TRANSPORT, "CHARGE+POTENTIAL", ORBITALS, COOP, XFAC, SPOLBP), for example 16 cores for every job, 4 for properties
# jobs and 64 cores for 3 days for frequencies:
#   [resources]            ntasks = 16
#   [resources.properties] ntasks = 4
#   [resources.FREQ]       ntasks = 64, walltime = "3-00:00:00"
# or from the shell: mace site set resources.FREQ.ntasks 64
[mpi]
# launcher = "mpirun"                      # or "srun" (srun reads the task count from SLURM)
# srun_mpi = "pmix"                        # srun --mpi=...  (pmix, pmi2, pmix_v3, pmix_v4, none)
# env = ["OMPI_MCA_btl=^openib"]           # exported before CRYSTAL starts (NAME=value, no spaces)
[properties]
# dos_temperature_k = 298.15               # the carrier temperature (K) of the DOS-derived properties (default 298.15)
[modules]
# crystal = "CRYSTAL/23-foss-2023a"        # tried first; or a list loaded in order for Lmod hierarchies:
# crystal = ["foss/2023a", "CRYSTAL/23-foss-2023a"]
# crystal_minimum = "23"                   # if crystal does not load here, MACE uses the best CRYSTAL module
# crystal_maximum = "23"                   # between these major versions (default: the major of crystal)
# python = ["Python/3.11"]                 # loaded for the completion step; [] = load none
# purge = false                            # keep the modules loaded at login (Cray PE); default true
[crystal]
# bin_dir    = "/opt/crystal23/bin"        # CRYSTAL without a module: Pcrystal and Pproperties are here
# scf        = "Pcrystal"                  # or "MPPcrystal"
# properties = "Pproperties"
# node_features = "milan|genoa"            # applies to CRYSTAL jobs: #SBATCH --constraint=milan|genoa (any of
#                                          # these node types: sinfo -N -o "%N %f"); not with [slurm] constraint
[paths]
# scratch = "/scratch/$USER"               # tried after $SCRATCH; only a directory every compute node shares
# scratch_fallback = "/work/$USER"         # tried after scratch when it exists (built-in: /mnt/scratch/$USER); "" = none
[database]
# arrays = ["band", "dos"]                 # the arrays extraction stores in materials.db (default: all of band, dos, f25, coop, map, xfac, geometry, opt_history, transport, phonon, modes, spectra, scf, cube, trajectory; [] = none; cube is the one that matters for size)
[queue]
# reserve  = 100                           # queue slots MACE never uses (urgent jobs of your own); budget = limit - reserve
# max_jobs = 950                           # older form: budget = max_jobs - reserve (use budget instead)
# budget   = 940                           # the most jobs MACE keeps queued (running + pending), all workflows together
# limit    = 1040                          # your SLURM submit limit (default: read from SLURM, MaxSubmitJobs)
# order    = "depth"                       # held jobs start: depth (next steps first), breadth (first steps first), mixed
# followup_share = 0.75                    # order = "mixed": the share of free slots offered to next steps first
# sentinel = true                          # false: no mace-drain job restarts held work when no MACE job is queued
# accounting_max_age_days = 3              # days a failed run's job is asked about in the scheduler's accounting (default 3)
[local_run]
# max_time = "4h"                          # longest mace run per deck (default: the node's ulimit -t; 1h55m on MSU HPCC)
# gateway_message = "This is a login node ({reason}): CRYSTAL cannot run here. Log in to a compute or dev node first and rerun mace run."
# module_message  = "the {module} module cannot be loaded on {host}; run mace run on a node where it loads"
[folders]
# what a project folder's mace-folder.toml [submit] table may set (mace site shows what a folder set):
# allow = ["ntasks", "walltime", "partition"]   # the default; [] lets a folder set none of them
# partitions = ["general"]                 # the partitions a folder may choose (default: none)
# max_ntasks = 128                         # a folder's ntasks above this is ignored
# max_walltime = "7-00:00:00"              # likewise its walltime
[workflow]
# parent_search = false                    # true: a folder above with workflow folders is a workflow root (1.1.6's search; MACE_WORKFLOW_PARENT_SEARCH=1/0 overrides)
[scheduler]
# backend = "auto"                         # the job scheduler MACE submits to: auto (the default: SLURM where it is found, then PBS, else MACE's local queue except on a login node), slurm, pbs (PBS Pro, OpenPBS, Torque), none (the local queue)
# pbs_variant = "auto"                     # PBS only: auto (the default: what qstat --version says), openpbs (PBS Pro and OpenPBS) or torque
# pbs_account_directive = "account"        # PBS only: account (#PBS -A, the default), project (#PBS -P, PBS Pro and OpenPBS only) or group_list (#PBS -W group_list=)
# pbs_account_default = ""                 # PBS only: "" (no line: the site's default) or "env:NAME" (the name from that variable when the script is written)
# [scheduler.none]
# cores = 4                                # the local queue's core limit (default: half this machine's cores, never all)
# keep_days = 7                            # how many days the local queue keeps finished jobs in its list (default 7)
""".replace("@PROP_NTASKS_PADDED@", f"{PROPERTIES_NTASKS:<32}").replace("@PROP_NTASKS@", str(PROPERTIES_NTASKS)).replace("@PROP_MEM@", PROPERTIES_MEMORY)


class SiteConfigError(ValueError):
    """An invalid site setting: nothing may be generated."""


@dataclass
class Site:
    # None: no #SBATCH -A line (SLURM's default account), set by resolve()
    account: Optional[str] = DEFAULTS["account"]
    partition: Optional[str] = None
    crystal: List[str] = field(default_factory=lambda: list(DEFAULTS["crystal"]))
    crystal_minimum: Optional[int] = None
    crystal_maximum: Optional[int] = None
    python: List[str] = field(default_factory=lambda: list(DEFAULTS["python"]))
    gateway_message: str = DEFAULTS["gateway_message"]
    module_message: str = DEFAULTS["module_message"]
    max_jobs: int = DEFAULTS["max_jobs"]
    reserve: int = DEFAULTS["reserve"]
    # [queue] budget, limit, order, followup_share, sentinel (mace/queue/budget.py)
    queue_budget: Optional[int] = None
    queue_limit: Optional[int] = None
    queue_order: str = "depth"
    queue_followup_share: float = 0.75
    queue_sentinel: bool = True
    # [queue] accounting_max_age_days: how long the completion sweep asks the scheduler's accounting about a failed
    # run's job it has no record of (F456-64; manager._revisit_unknown_ends)
    queue_accounting_max_age_days: float = 3.0
    path: Optional[Path] = None
    exists: bool = False
    sources: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    pin: Optional[List[str]] = None           # MACE_CRYSTAL_MODULE, validated
    pin_none: bool = False                    # MACE_CRYSTAL_MODULE=none
    # set by resolve(): the Python the completion step runs when the Python
    # modules do not load here, and what was checked (for mace site)
    python_executable: Optional[str] = None
    walltime_cap: Optional[int] = None        # seconds: the partition's MaxTime, when below a template's
    cap_partition: Optional[str] = None
    # seconds: the partition's MaxTime, whatever its size (resolve, resolve_limit; None on
    # MSU HPCC, without SLURM or without a limit): a folder's and a suggested walltime stay below it
    max_time: Optional[int] = None
    notes: List[str] = field(default_factory=list)
    checks: Dict[str, Any] = field(default_factory=dict)
    # where each set value comes from (a path, an env name), for mace site
    origins: Dict[str, str] = field(default_factory=dict)
    group_paths: List[Path] = field(default_factory=list)
    group_owners: Dict[str, str] = field(default_factory=dict)
    # [resources]: "" = both job kinds, "properties" = Pproperties jobs only,
    # "OPT", "BAND", ... = that calculation type only; only the keys someone set
    res_raw: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {"": {}, "properties": {}})
    # [resources] walltime per level (the same levels), as written
    wall_raw: Dict[str, str] = field(default_factory=dict)
    # [resources] auto per level: size-aware suggestions (resources_suggest.py)
    auto_raw: Dict[str, bool] = field(default_factory=dict)
    # [mpi]
    launcher: str = "mpirun"
    srun_mpi: Optional[str] = None
    mpi_env: List[str] = field(default_factory=list)
    # [paths] scratch (None: the template's candidates only)
    scratch: Optional[str] = None
    # [paths] scratch_fallback: the directory tried after it ("": none)
    scratch_fallback: str = DEFAULT_SCRATCH_FALLBACK
    # [database] arrays: the classes of arrays extraction stores in materials.db (None: every class;
    # mace.database.arrays)
    db_arrays: Optional[Tuple[str, ...]] = None
    # [crystal]
    crystal_bin_dir: Optional[str] = None
    crystal_exe: Dict[str, str] = field(default_factory=lambda: {"scf": "Pcrystal", "prop": "Pproperties"})
    # [crystal] node_features: #SBATCH --constraint= of CRYSTAL jobs (None: no line)
    node_features: Optional[str] = None
    # [slurm] qos, constraint, extra
    qos: Optional[str] = None
    constraint: Optional[str] = None
    extra: List[str] = field(default_factory=list)
    # [modules] purge
    module_purge: bool = True
    # [local_run] max_time (seconds)
    run_max_time: Optional[int] = None
    # [folders]: what a project folder's mace-folder.toml [submit] table may set
    folder_allow: Tuple[str, ...] = folder_settings.SITE_ALLOW_DEFAULT
    folder_partitions: List[str] = field(default_factory=list)
    folder_max_ntasks: Optional[int] = None
    folder_max_walltime: Optional[int] = None         # seconds
    # what the folder file set: its path, and the walltime per job kind ('scf', 'prop') in seconds
    folder_path: Optional[Path] = None
    folder_walltime: Dict[str, int] = field(default_factory=dict)
    # the [resources] levels whose walltime a project folder set (Site.walltime caps those
    # at the partition's MaxTime, as folder_walltime does)
    folder_wall_levels: set = field(default_factory=set)
    # [workflow] parent_search: a workflow root may be any folder above with workflow folders
    # (1.1.6's search; mace.queue.manager.parent_search_enabled, MACE_WORKFLOW_PARENT_SEARCH)
    workflow_parent_search: bool = False
    # [properties] dos_temperature_k: the carrier temperature (K) of the DOS-derived properties (None: unset; the
    # one DOS temperature setting gives 298.15 K; MACE_DOS_TEMPERATURE_K and mace analyze --dos-temperature win)
    dos_temperature_k: Optional[float] = None
    # [scheduler] backend: the job scheduler MACE submits to, "auto" or a registered backend's name
    # (mace.submission.scheduler: for_site; "auto" picks SLURM where it is found, else the local queue except on a
    # login or gateway node)
    scheduler: str = "auto"
    # [scheduler.none] keep_days: how many days the local queue keeps an ended job (None: 7; scheduler/local.py)
    scheduler_none_keep_days: Optional[int] = None
    # every key as the settings files write it: table ("scheduler.none") -> key -> {value, source, origin}, the
    # last file to write a key winning (describe's "tables")
    written: Dict[str, Dict[str, Dict[str, Any]]] = field(default_factory=dict)
    # [scheduler.none] cores: the local queue's core limit (None: half this machine's cores; scheduler/local.py)
    scheduler_none_cores: Optional[int] = None
    # [scheduler] pbs_variant: the PBS dialect, "auto" (qstat --version tells), "openpbs" (PBS Pro, OpenPBS) or "torque"
    # (mace.submission.scheduler.pbs)
    scheduler_pbs_variant: str = "auto"
    # [slurm] general_accounts: the site's open accounts (none built in), told apart from the user's own when MACE
    # names or offers an account
    general_accounts: List[str] = field(default_factory=list)
    # [slurm] detect_account: read the user's SLURM associations for the offer, the note and the names in summaries
    # (MACE_ACCOUNT_DETECT=0/1)
    detect_account: bool = True
    # [slurm] exclude_group: the nodes of the group-nodes exclusion choice (None: the built-in list where MSU
    # HPCC's choices apply, mace.utils.node_exclusion.group_nodes; []: no such choice)
    exclude_group: Optional[List[str]] = None
    # [slurm] exclude_group_partition: the partition those nodes are checked against ("": the account a job uses)
    exclude_group_partition: str = ""
    # [scheduler] pbs_account_directive: the line naming the account on PBS (account: #PBS -A, project: #PBS -P,
    # group_list: #PBS -W group_list=); [scheduler] pbs_account_default: "" or "env:NAME" (where a PBS account
    # name comes from when none is set)
    scheduler_pbs_account_directive: str = "account"
    scheduler_pbs_account_default: str = ""
    # the keys a registered code other than CRYSTAL gives meaning to (its site_tables(), CODES §4), as
    # written: section -> {key: value} (e.g. [qe] and [modules] qe); the code validates them
    # (its runtime(site)). Its [resources.<code>] and [resources.<code>.<TYPE>] tables are res_raw /
    # wall_raw levels "<code>" and "<code>.<TYPE>" (code_resources).
    code_values: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def code_resources(self, code: str, builtin: Dict[str, Any], calc_type: Optional[str] = None
                       ) -> Dict[str, Any]:
        """The job size and walltime of a ``code`` job (a code other than CRYSTAL, whose numbers are
        its templates'): ``builtin`` (the code's own: ntasks, nodes, cpus_per_task, mem_form, mem,
        walltime), then [resources], [resources.<TYPE>], [resources.<code>] and
        [resources.<code>.<TYPE>] (contracts/QE.md Q15), each key from the highest level that sets it;
        <TYPE> of the code's own level may be a kind of the code's own (MD). For a code with GPUs (``gpus``
        in ``builtin``) the code's own levels may set ``gpus``; with one or more and neither of those levels
        setting ``ntasks``, the job has one task per GPU (contracts/LAMMPS.md LK33), whatever [resources] or
        [resources.<TYPE>] sets for CPU jobs. A walltime nobody set stays below the
        partition's MaxTime (``walltime_cap``)."""
        t = base_calc_type(calc_type)
        own = t or (_base_kind(calc_type) if calc_type else None)
        mine = [code] + ([f"{code}.{own}"] if own else [])          # the code's own levels
        levels = [""] + ([t] if t in SCF_TYPES else []) + mine
        out = dict(builtin)
        wall_set = ntasks_set = False
        keys = ("ntasks", "nodes", "cpus_per_task")
        for level in levels:
            layer = self.res_raw.get(level, {})
            # gpus, and the ntasks that cancels one task per GPU, only from the code's own levels (LK33)
            for k in keys + (("gpus",) if "gpus" in builtin and level in mine else ()):
                if k in layer:
                    out[k] = layer[k]
            ntasks_set = ntasks_set or (level in mine and "ntasks" in layer)
            if "mem" in layer:
                out["mem_form"], out["mem"] = "mem", layer["mem"]
            elif "mem_per_cpu" in layer:
                out["mem_form"], out["mem"] = "mem_per_cpu", layer["mem_per_cpu"]
            if level in self.wall_raw:
                out["walltime"], wall_set = self.wall_raw[level], True
        if out.get("gpus") and not ntasks_set:
            out["ntasks"] = out["gpus"]
        if not wall_set and out.get("walltime") and self.walltime_cap \
                and walltime_seconds(out["walltime"]) > self.walltime_cap:
            out["walltime"] = walltime_text(self.walltime_cap)
        return out

    def is_set(self, key: str) -> bool:
        """The value is the user's (site.toml, a group file, the environment)."""
        return self.sources.get(key, "built-in") != "built-in"

    def levels(self, kind: str, calc_type: Optional[str] = None) -> List[str]:
        """The [resources] levels of a ``kind`` job of ``calc_type``, lowest
        first: [resources], [resources.properties] (properties jobs), then
        [resources.<TYPE>] when the type is of this kind."""
        out = ["", "properties"] if kind == "prop" else [""]
        t = base_calc_type(calc_type)
        if t and type_kind(t) == kind:
            out.append(t)
        return out

    def typed(self, kind: str) -> List[str]:
        """The calculation types of ``kind`` with a [resources.<TYPE>] value someone set."""
        return [t for t in (PROP_TYPES if kind == "prop" else SCF_TYPES)
                if self.res_raw.get(t) or t in self.wall_raw]

    def walltime(self, kind: str, calc_type: Optional[str] = None,
                 auto: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """The default walltime someone set for this job ([resources] walltime,
        MACE_SLURM_WALLTIME), else the ``auto`` suggestion's (never above the
        partition's MaxTime), else None: the template's own."""
        found, at = None, None
        for level in self.levels(kind, calc_type):
            if level in self.wall_raw:
                found, at = self.wall_raw[level], level
        # a project folder's walltime: never above the partition's MaxTime
        if at in self.folder_wall_levels and self.max_time and walltime_seconds(found) > self.max_time:
            found = walltime_text(self.max_time)
        if found is None and auto and auto.get("walltime"):
            found = auto["walltime"]
            if self.max_time and walltime_seconds(found) > self.max_time:
                found = walltime_text(self.max_time)
        return found

    def auto(self, kind: str, calc_type: Optional[str] = None) -> bool:
        """Size-aware suggestions are on for a ``kind`` job of ``calc_type``:
        ``auto`` of the highest level that sets it ([resources.<TYPE>] over
        [resources.properties] over [resources]); off by default."""
        on = False
        for level in self.levels(kind, calc_type):
            if level in self.auto_raw:
                on = self.auto_raw[level]
        return on

    def auto_types(self, kind: str) -> List[str]:
        """The calculation types of ``kind`` whose suggestions are on."""
        return [t for t in (PROP_TYPES if kind == "prop" else SCF_TYPES) if self.auto(kind, t)]

    def _layers(self, kind: str, calc_type: Optional[str], auto: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The [resources] layers of a job, lowest first: a size-aware
        suggestion (``auto``), then the levels someone set."""
        layers = [self.res_raw.get(level, {}) for level in self.levels(kind, calc_type)]
        if auto:
            mem_key = TEMPLATE_RESOURCES[kind]["mem_form"]
            layer = {k: auto[k] for k in ("ntasks",) if auto.get(k)}
            if auto.get(mem_key):
                layer[mem_key] = auto[mem_key]
            layers.insert(0, layer)
        return layers

    def effective_resources(self, kind: str, calc_type: Optional[str] = None,
                            auto: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """The job size of ``kind`` ('scf' / 'prop'), for ``calc_type`` when
        given: the template's numbers with a size-aware suggestion (``auto``)
        and then the keys someone set. ``mem_form`` is 'mem' or 'mem_per_cpu'."""
        out = dict(TEMPLATE_RESOURCES[kind])
        layers = self._layers(kind, calc_type, auto)
        for layer in layers:
            for k in ("ntasks", "nodes", "cpus_per_task"):
                if k in layer:
                    out[k] = layer[k]
            if "mem" in layer:
                out["mem_form"], out["mem"] = "mem", layer["mem"]
            elif "mem_per_cpu" in layer:
                out["mem_form"], out["mem"] = "mem_per_cpu", layer["mem_per_cpu"]
        return out

    def resources_set(self, kind: str, calc_type: Optional[str] = None,
                      auto: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Only the job-size keys someone set (or the ``auto`` suggestion
        gives) for ``kind`` (memory as mem_form/mem)."""
        eff = self.effective_resources(kind, calc_type, auto)
        layers = self._layers(kind, calc_type, auto)
        keys = set().union(*[set(l) for l in layers])
        out = {k: eff[k] for k in ("ntasks", "nodes", "cpus_per_task") if k in keys}
        if keys & {"mem", "mem_per_cpu"}:
            out["mem_form"], out["mem"] = eff["mem_form"], eff["mem"]
        return out

    def binaries(self) -> Tuple[str, str]:
        return self.crystal_exe["scf"], self.crystal_exe["prop"]

    @property
    def window(self) -> Tuple[int, int]:
        # the preferred module's major; a name without a version (a site's own
        # module name) falls back to the built-in module's major
        major = (envmodules.version_key(self.crystal[-1]) or envmodules.version_key(DEFAULTS["crystal"][-1]) or (0,))[0]
        lo = self.crystal_minimum if self.crystal_minimum is not None else major
        hi = self.crystal_maximum if self.crystal_maximum is not None else major
        return lo, hi

    def message(self, key: str, env: Optional[Dict[str, str]] = None, **values) -> str:
        text = getattr(self, key)
        if self.sources.get(key, "built-in") == "built-in" and key in MSU_EXAMPLES and msu_hpcc(env):
            text += MSU_EXAMPLES[key]
        return text.format(**{k: values.get(k, "") for k in PLACEHOLDERS})

    def resource_defaults(self) -> Dict[str, Dict[str, Any]]:
        """``workflow.common.constants.SLURM_RESOURCE_DEFAULTS`` with this site's
        account and the [resources] keys someone set (property calc types take
        the properties level), in the site's memory form."""
        from mace.workflow.common.constants import SLURM_RESOURCE_DEFAULTS
        out = {}
        for k, v in SLURM_RESOURCE_DEFAULTS.items():
            out[k] = overlay_resources({**v, "account": self.account}, self, type_kind(k), k)
        return out

    @property
    def queue_text(self) -> str:
        """The completion callback's queue options for these limits."""
        return f"--max-jobs {self.max_jobs} --reserve {self.reserve} --max-submit {min(DEFAULTS['max_submit'], self.max_jobs)}"


def base_calc_type(name: Optional[str]) -> Optional[str]:
    """'OPT', 'SP', ..., 'CHARGE+POTENTIAL' for a calculation type ('sp2',
    'BAND3' included), else None. The view of mace.core.calc_types.base_kind
    limited to the types with a [resources.<TYPE>] table, so TAU and MD give None."""
    t = _base_kind(name)
    return t if t in RESOURCE_TYPES else None


def type_kind(calc_type: str) -> str:
    """'prop' for a properties type, else 'scf'."""
    return "prop" if calc_type in PROP_TYPES else "scf"


def deck_calc_type(path) -> Optional[str]:
    """The calculation type of a .d12 or .d3 deck (mace.utils.calc_detection),
    None when it cannot be read or told."""
    try:
        from mace.utils import calc_detection as cd
    except ImportError:          # pragma: no cover - run as a bare module next to mace/utils
        import importlib.util as _ilu
        spec = _ilu.spec_from_file_location("calc_detection", Path(__file__).resolve().parents[1] / "utils"
                                            / "calc_detection.py")
        cd = _ilu.module_from_spec(spec)
        spec.loader.exec_module(cd)
    p = Path(path)
    try:
        text = p.read_text(errors="replace")
    except OSError:
        return None
    if p.suffix.lower() == ".d3":
        return cd.d3_calc_type(cd.deck_records(text, is_d3=True)) or base_calc_type(cd.calc_type_from_filename(p))
    return cd.d12_calc_type(cd.deck_records(text))


def group_decks(folder, names: List[str], kind: str, env: Optional[Dict[str, str]] = None
                ) -> Dict[Optional[str], List[str]]:
    """{calculation type: deck names} of the decks in ``folder`` whose type has
    a [resources.<TYPE>] table of its own; every other deck under None. Just
    {None: names} when the settings have no such table (or cannot be read:
    the caller's own check reports that)."""
    try:
        typed = load(env).typed(kind)
    except SiteConfigError:
        typed = []
    if not typed:
        return {None: list(names)}
    out: Dict[Optional[str], List[str]] = {}
    for name in names:
        t = deck_calc_type(Path(folder) / name)
        out.setdefault(t if t in typed else None, []).append(name)
    # the other decks first, then the types in MACE's order (OPT, SP, FREQ, BAND, ...)
    return {k: out[k] for k in sorted(out, key=lambda t: -1 if t is None else RESOURCE_TYPES.index(t))}


# ------------------------------------------------------------------ size-aware suggestions
def auto_key(auto: Dict[str, Any]) -> str:
    """A short name for a suggestion's job size (generator file names)."""
    import hashlib
    text = json.dumps({k: auto.get(k) for k in ("ntasks", "mem_per_cpu", "mem", "walltime")}, sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:6]


def auto_for(deck, kind: Optional[str] = None, calc_type: Optional[str] = None, site: Optional[Site] = None,
             env: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    """The size-aware suggestion for ``deck`` when the site turned them on for
    its type ([resources] auto, [resources.<TYPE>] auto), else None. A core
    count someone set wins, and the memory and walltime then follow it. Never
    raises: a deck MACE cannot size gets None (the other values apply)."""
    try:
        site = site if site is not None else load_resolved(env)
        ct = base_calc_type(calc_type) or deck_calc_type(deck)
        if not ct:
            return None
        kind = kind or type_kind(ct)
        if type_kind(ct) != kind or not site.auto(kind, ct):
            return None
        from mace.submission import resources_suggest as rs
        fixed = site.resources_set(kind, ct).get("ntasks")
        return rs.suggest_for_deck(deck, site=site, env=env, calc_type=ct, ntasks=fixed)
    except SiteConfigError:
        return None
    except Exception:          # pragma: no cover - a suggestion never stops a submission
        return None


def deck_groups(folder, names: List[str], kind: str, env: Optional[Dict[str, str]] = None
                ) -> List[Tuple[Optional[str], Optional[Dict[str, Any]], List[str]]]:
    """[(calculation type, suggestion, deck names)]: group_decks, with the
    decks of a type whose size-aware suggestions are on split further by the
    job size each deck gets. Just [(None, None, names)] when the settings
    have neither [resources.<TYPE>] tables nor ``auto``."""
    try:
        site = load(env)
        autos = site.auto_types(kind)
        typed = site.typed(kind)
    except SiteConfigError:
        autos, typed = [], []
    if not autos:
        return [(t, None, n) for t, n in group_decks(folder, names, kind, env).items()]
    resolve_limit(site, env)            # a suggestion's walltime: never above the partition's MaxTime
    groups: Dict[Tuple[Optional[str], str], Tuple[Optional[Dict[str, Any]], List[str]]] = {}
    for name in names:
        t = deck_calc_type(Path(folder) / name)
        auto = auto_for(Path(folder) / name, kind, t, site, env) if t in autos else None
        key_t = t if (t in typed or auto) else None
        key = (key_t, auto_key(auto) if auto else "")
        groups.setdefault(key, (auto, []))[1].append(name)
    order = sorted(groups, key=lambda k: (-1 if k[0] is None else RESOURCE_TYPES.index(k[0]),
                                          int((groups[k][0] or {}).get("ntasks") or 0), k[1]))
    return [(k[0], groups[k][0], groups[k][1]) for k in order]


def auto_for_inputs(inputs, kind: str, calc_type: Optional[str], env: Optional[Dict[str, str]] = None,
                    basis: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """auto_for for a plan step: one suggestion fitting every input (decks or
    CIFs) of a ``calc_type`` step, when the site turned suggestions on for it."""
    try:
        site = load(env)
        ct = base_calc_type(calc_type)
        if not ct or type_kind(ct) != kind or not site.auto(kind, ct):
            return None
        resolve_limit(site, env)        # a suggestion's walltime: never above the partition's MaxTime
        from mace.submission import resources_suggest as rs
        fixed = site.resources_set(kind, ct).get("ntasks")
        return rs.suggest_for_inputs(inputs, ct, site=site, env=env, basis=basis, ntasks=fixed)
    except SiteConfigError:
        return None
    except Exception:          # pragma: no cover - a suggestion never stops planning
        return None


def suggest_decks(paths, env: Optional[Dict[str, str]] = None, calc_type: Optional[str] = None
                  ) -> List[Dict[str, Any]]:
    """`mace site suggest` and the GUI's Submit dialog (one function, the same
    answer): per deck {deck, calc_type, auto (on for its type?), suggestion
    (resources_suggest; also when auto is off), applies (what its job script
    gets: ntasks, mem_form, mem, walltime, with the suggestion only when auto
    is on), error}."""
    from mace.submission import resources_suggest as rs
    env = dict(os.environ if env is None else env)
    site = load(env)
    out = []
    for p in paths:
        p = Path(p)
        entry: Dict[str, Any] = {"deck": str(p), "calc_type": None, "auto": False, "suggestion": None,
                                 "applies": None, "error": None}
        out.append(entry)
        if not p.is_file():
            entry["error"] = "not found"
            continue
        ct = base_calc_type(calc_type) or deck_calc_type(p)
        entry["calc_type"] = ct
        if not ct:
            entry["error"] = "calculation type not known (not a .d12 or .d3 deck MACE reads)"
            continue
        kind = type_kind(ct)
        entry["auto"] = site.auto(kind, ct)
        try:
            entry["suggestion"] = rs.suggest_for_deck(p, site=site, env=env, calc_type=ct)
        except Exception as exc:       # pragma: no cover - reported, never raised
            entry["error"] = f"could not size this deck: {exc}"
        if entry["suggestion"] is None and not entry["error"]:
            entry["error"] = "could not size this deck (no AO count from the deck or a parent .out)"
        auto = auto_for(p, kind, ct, site, env) if entry["auto"] else None
        eff = site.effective_resources(kind, ct, auto)
        entry["applies"] = {"ntasks": eff["ntasks"], "mem_form": eff["mem_form"], "mem": eff["mem"],
                            "walltime": site.walltime(kind, ct, auto) or TEMPLATE_WALLTIME[kind]}
    return out


def say_suggestion(auto: Optional[Dict[str, Any]], names: List[str], out=print) -> None:
    """One line per suggestion group: the decks and the reason."""
    if not auto:
        return
    shown = ", ".join(names[:3]) + (", ..." if len(names) > 3 else "")
    out(f"  MACE: suggested job size for {shown}: {auto['ntasks']} cores, "
        f"{auto['mem_per_cpu'] if auto['calc_type'] in SCF_TYPES else auto['mem']} "
        f"{'per core' if auto['calc_type'] in SCF_TYPES else 'memory'}, {auto['walltime']} ([resources] auto)")
    out(f"        {auto['reason']}")


PIPED_GROUPS_ENV = "MACE_SUBMIT_PIPED_GROUPS"


def piped_groups_refusal(groups, stdin=None) -> Optional[str]:
    """Why ``mace submit -i`` cannot read its answers from a pipe here, or None.

    With [resources.<TYPE>] tables or ``auto`` the decks of one kind are split
    into groups, each asked its own resource prompts. MACE 1.1.5 asked one
    set per kind, so an answer stream written for it lands on the wrong group
    (an SP job with a BAND job's size) and is submitted. On a terminal the
    prompts name the group; on a pipe the split is refused, naming the groups
    in the order they are asked."""
    stdin = sys.stdin if stdin is None else stdin
    if len(groups) < 2 or os.environ.get(PIPED_GROUPS_ENV, "").strip() == "1":
        return None
    try:
        if stdin.isatty():
            return None
    except (AttributeError, ValueError):
        pass
    order = []
    for calc_type, auto, names in groups:
        label = calc_type or "other decks"
        if auto:
            label += f" ({auto.get('ntasks')} cores suggested)"
        shown = ", ".join(names[:3]) + (", ..." if len(names) > 3 else "")
        order.append(f"  {len(order) + 1}. {label}: {shown}")
    return ("mace submit -i is reading its answers from a pipe, but the site settings "
            "([resources.<TYPE>] or auto) split these decks into "
            f"{len(groups)} groups, each asked its own resource prompts, in this order:\n"
            + "\n".join(order)
            + "\nAnswers written for one set of prompts would be applied to the wrong group, so nothing "
            "was submitted. Run it at a terminal, or leave out -i: the [resources.<TYPE>] tables "
            "(and --walltime / --exclude-nodes) then size each group. A script that answers each "
            f"group in this order sets {PIPED_GROUPS_ENV}=1.")


# ------------------------------------------------------------------ config
def config_path(env: Optional[Dict[str, str]] = None) -> Optional[Path]:
    """The site.toml MACE reads (None for MACE_SITE_CONFIG=none)."""
    env = os.environ if env is None else env
    raw = (env.get("MACE_SITE_CONFIG") or "").strip()
    if raw.lower() == "none":
        return None
    if raw:
        return Path(raw).expanduser()
    base = env.get("XDG_CONFIG_HOME") or os.path.join(env.get("HOME") or os.path.expanduser("~"), ".config")
    return Path(base) / "mace" / "site.toml"


def _bad(source: str, what: str, value: Any) -> SiteConfigError:
    return SiteConfigError(f"{source} is not a valid {what}: {value!r}; nothing was generated")


def is_crystal_module(name: str) -> bool:
    """A CRYSTAL module name: ``CRYSTAL/...`` as EasyBuild names it, or
    ``crystal/...`` (any case) as many hand-written modulefiles do."""
    return str(name).lower().startswith("crystal/")


def _check_modules(value: Any, source: str, *, crystal: bool) -> List[str]:
    mods = [value] if isinstance(value, str) else value
    if not isinstance(mods, list) or not all(isinstance(m, str) for m in mods):
        raise _bad(source, "module list (a name or a list of names)", value)
    limit = 6 if crystal else 10
    if (crystal and not 1 <= len(mods) <= limit) or len(mods) > limit:
        raise _bad(source, f"module list (1 to {limit} names)" if crystal else f"module list (at most {limit})", value)
    for m in mods:
        if not MODULE_RE.fullmatch(m):
            raise _bad(source, "module name (letters, digits, . _ + / - only)", m)
    if crystal and not is_crystal_module(mods[-1]):
        raise _bad(source, "CRYSTAL module list (the last entry must start with CRYSTAL/ or crystal/)", value)
    return list(mods)


def _check_message(value: Any, source: str) -> str:
    if not isinstance(value, str) or "'" in value or "\n" in value or len(value) > 400:
        raise _bad(source, "message (one line, no single quote)", value)
    names = set(re.findall(r"\{([^{}]*)\}", value))
    if names - PLACEHOLDERS:
        raise _bad(source, "message (placeholders {reason}, {module} and {host} only)", value)
    return value


def config_layers(env: Optional[Dict[str, str]] = None) -> List[Tuple[str, Path, bool]]:
    """The settings files MACE reads, lowest precedence first, as (tag,
    path, explicit): group files ('group': /etc/mace/site.toml, then
    $XDG_CONFIG_DIRS/mace/site.toml with the first directory winning, or
    instead the files named in MACE_SITE_GROUP_CONFIG, a colon list whose
    first entry wins; 'none' drops them), then the user's own ('site.toml').
    MACE_SITE_CONFIG=none drops every file. A file need not exist."""
    env = os.environ if env is None else env
    if (env.get("MACE_SITE_CONFIG") or "").strip().lower() == "none":
        return []
    layers: List[Tuple[str, Path, bool]] = []
    named = (env.get("MACE_SITE_GROUP_CONFIG") or "").strip()
    if named.lower() == "none":
        pass
    elif named:
        for p in reversed([p for p in named.split(":") if p.strip()]):
            layers.append(("group", Path(p.strip()).expanduser(), True))
    else:
        layers.append(("group", SYSTEM_FILE, False))
        dirs = [d for d in (env.get("XDG_CONFIG_DIRS") or "/etc/xdg").split(":") if d.strip()]
        for d in reversed(dirs):
            layers.append(("group", Path(d.strip()) / "mace" / "site.toml", False))
    user = config_path(env)
    if user is not None:
        layers.append(("site.toml", user, True))
    return layers


def _owner(uid: int) -> str:
    try:
        import pwd
        return pwd.getpwuid(uid).pw_name
    except (ImportError, KeyError):
        return str(uid)


def _check_permissions(site: Site, tag: str, path: Path, explicit: bool, st=None, dst=None) -> None:
    """A group file is code-adjacent input that every member runs: refuse it
    when someone other than its owner can change it, or when it sits in an
    implicit location and belongs to neither root nor this user. The user's
    own file only gets a warning (umask 002 is common on clusters)."""
    st = path.stat() if st is None else st
    if dst is None:
        # a symlink: the folder of the link and the folder of the file it
        # names (whoever can write either can swap the settings)
        real = path.resolve()
        dirs = [(path.parent, path.parent.stat())]
        if real.parent != path.parent:
            dirs.append((real.parent, real.parent.stat()))
    else:
        dirs = [(path.parent, dst)]
    me = os.getuid() if hasattr(os, "getuid") else -1
    mode = st.st_mode & 0o7777
    if tag != "group":
        if st.st_mode & 0o022:
            site.warnings.append(f"{path} is writable by group or others (mode {mode:04o}); "
                                 f"chmod 644 {path} so only you can change your settings")
        return
    owner = _owner(st.st_uid)
    fix = f"chmod 644 {path}; chmod 755 {path.parent}"
    if st.st_mode & 0o022:
        raise SiteConfigError(f"{path}: refused: the group settings file is writable by group or others "
                              f"(mode {mode:04o}, owner {owner}); its owner should run: {fix}")
    for folder, dst in dirs:
        if dst.st_mode & 0o022:
            sticky_root = bool(dst.st_mode & 0o1000) and dst.st_uid == 0 and st.st_uid in (0, me)
            if not sticky_root:
                raise SiteConfigError(f"{path}: refused: its directory {folder} is writable by group or "
                                      f"others (mode {dst.st_mode & 0o7777:04o}); its owner should run: "
                                      f"chmod 644 {path}; chmod 755 {folder}")
    if not explicit and st.st_uid not in (0, me):
        raise SiteConfigError(f"{path}: refused: a group settings file in a shared location must belong to "
                              f"root or to you (owner {owner}); name a file you trust with "
                              "MACE_SITE_GROUP_CONFIG")
    site.group_owners[str(path)] = owner


def _read_toml(path: Path) -> Dict[str, Any]:
    try:
        import tomllib
    except ImportError:          # Python < 3.11: never fall back to the built-in values
        raise SiteConfigError(f"{path}: MACE needs Python 3.11 or newer to read site settings (this is "
                              f"Python {sys.version_info.major}.{sys.version_info.minor}); nothing was generated")
    try:
        return tomllib.loads(path.read_text())
    except OSError as exc:
        raise SiteConfigError(f"{path}: cannot read it: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        line = re.search(r"line (\d+)", str(exc))
        raise SiteConfigError(f"{path}:{line.group(1) if line else '?'}: {exc}") from exc


def load(env: Optional[Dict[str, str]] = None) -> Site:
    """The site settings: built-in, then group files, then site.toml, then
    the environment (per key). Raises SiteConfigError (with the source and
    the value) on any invalid value, on a group file others can change, and
    when a settings file exists but this Python cannot read TOML; unknown
    keys only give a warning."""
    env = os.environ if env is None else env
    site = Site()
    for k in ("account", "partition", "crystal", "python", "gateway_message", "module_message",
              "crystal_minimum", "crystal_maximum", "max_jobs", "reserve"):
        site.sources[k] = "built-in"
    site.path = config_path(env)
    for tag, path, explicit in config_layers(env):
        try:
            present = path.is_file()
        except OSError:
            present = False
        if not present:
            if tag == "group" and explicit:
                site.warnings.append(f"MACE_SITE_GROUP_CONFIG names {path}, which does not exist")
            continue
        _check_permissions(site, tag, path, explicit)
        data = _read_toml(path)
        if tag == "site.toml":
            site.exists = True
        else:
            site.group_paths.append(path)
        _apply_toml(site, data, path, tag)
    _apply_folder(site, env)
    _apply_env(site, env)
    if site.node_features and site.constraint:
        # one --constraint per job: which of the two was meant cannot be told
        raise SiteConfigError(
            f"[slurm] constraint = {site.constraint!r} ({site.origins.get('constraint', '?')}) and [crystal] "
            f"node_features = {site.node_features!r} ({site.origins.get('node_features', '?')}) are both set, "
            "and SLURM takes one --constraint per job: set only one of them; nothing was generated")
    if site.srun_mpi and site.launcher != "srun":
        site.warnings.append(f"[mpi] srun_mpi = \"{site.srun_mpi}\" is ignored: it applies only with "
                             f"[mpi] launcher = \"srun\" (the launcher is {site.launcher})")
    return site


def load_tables(env: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, Any], Optional[Path], str]:
    """(every table of every settings file merged per key, lowest layer
    first; the user's site.toml; its text) for the tables other parts of
    MACE own (``mace cluster``: [cluster] [quota] [scan] [devnodes])."""
    env = os.environ if env is None else env
    merged: Dict[str, Any] = {}
    user_path, user_text = config_path(env), ""
    checked = Site()
    for tag, path, explicit in config_layers(env):
        try:
            present = path.is_file()
        except OSError:
            present = False
        if not present:
            continue
        # a group file others can change is refused here as in load()
        _check_permissions(checked, tag, path, explicit)
        data = _read_toml(path)
        if tag == "site.toml":
            user_text = path.read_text()
        _merge(merged, data)
    return merged, user_path, user_text


def _merge(into: Dict[str, Any], data: Dict[str, Any]) -> None:
    for k, v in data.items():
        if isinstance(v, dict) and isinstance(into.get(k), dict):
            _merge(into[k], v)
        else:
            into[k] = json.loads(json.dumps(v, default=str)) if isinstance(v, (dict, list)) else v


def _set(site: Site, key: str, value: Any, tag: str, origin: str) -> None:
    if hasattr(site, key) and key not in ("res_raw",):
        setattr(site, key, value)
    site.sources[key] = tag
    site.origins[key] = origin


# ------------------------------------------------------------------ validators (load and plan replay)
def _valid_int(value: Any, source: str, key: str) -> int:
    lo, hi = INT_LIMITS[key]
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,5}", value):
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise _bad(source, f"number ({lo} to {hi})", value)
    return value


def _valid_mem(value: Any, source: str) -> str:
    if not isinstance(value, str) or not MEM_RE.fullmatch(value):
        raise _bad(source, "memory size (a number with K, M, G or T: \"3900M\", \"250G\")", value)
    return value


def _valid_walltime(value: Any, source: str) -> str:
    """A default walltime as SLURM reads it: D-HH:MM:SS, D-HH:MM, D-HH or HH:MM:SS."""
    v = value.strip() if isinstance(value, str) else value
    secs = folder_settings.walltime_seconds(v) if isinstance(v, str) else None     # the same rules as a folder's
    if not secs:
        raise _bad(source, 'walltime (D-HH:MM:SS, D-HH or HH:MM:SS, e.g. "24:00:00" or "2-00:00:00"; '
                           'at most 366 days)', value)
    return v


def walltime_seconds(value: str) -> int:
    """Seconds of a validated walltime (_valid_walltime)."""
    return parse_walltime(value) or 0


def _valid_qos(value: Any, source: str) -> str:
    if not isinstance(value, str) or not QOS_RE.fullmatch(value):
        raise _bad(source, "QOS (letters, digits, . _ - only)", value)
    return value


def _valid_constraint(value: Any, source: str) -> str:
    if not isinstance(value, str) or not CONSTRAINT_RE.fullmatch(value):
        raise _bad(source, "constraint (node features with & | , [ ] * ! ( ) : only)", value)
    return value


def _valid_node_features(value: Any, source: str) -> str:
    if not isinstance(value, str) or not NODE_FEATURES_RE.fullmatch(value):
        raise _bad(source, 'node feature list (features of letters, digits, _ and - joined by | only, e.g. '
                           '"amd22|amd24": SLURM refuses a negation with "Invalid feature specification", '
                           'and &, commas and brackets are not taken)', value)
    for feature in value.split("|"):
        if feature in REFUSED_FEATURES:
            raise SiteConfigError(f"{source} names {feature}, which SLURM refuses (\"{REFUSED_FEATURES[feature]}\"): "
                                  f"{value!r}; nothing was generated")
    return value


def _valid_extra(value: Any, source: str) -> List[str]:
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(i, str) for i in items) or len(items) > MAX_EXTRA:
        raise _bad(source, f"list of #SBATCH options (at most {MAX_EXTRA})", value)
    for item in items:
        m = EXTRA_RE.fullmatch(item)
        if not m:
            raise _bad(source, "#SBATCH option (--name or --name=value; letters, digits, . _ : , @ % + [ ] - "
                               "in the value; no spaces or quotes)", item)
        # sbatch also takes an unambiguous prefix of a long option (--part=x)
        hit = m.group(1) if m.group(1) in EXTRA_REFUSED else next(
            (r for r in EXTRA_REFUSED if r.startswith(m.group(1))), None)
        if hit:
            raise SiteConfigError(f"{source}: MACE writes --{hit} itself; use "
                                  f"{EXTRA_REFUSED[hit]} instead (not {item!r}); nothing was generated")
    return list(items)


def _valid_launcher(value: Any, source: str) -> str:
    if value not in LAUNCHERS:
        if isinstance(value, str) and ("{" in value or " " in value):
            raise SiteConfigError(f"{source} is not a valid launcher: {value!r}; custom launchers are planned "
                                  "for a later release; use mpirun or srun; nothing was generated")
        raise _bad(source, "launcher (mpirun or srun)", value)
    return value


def _valid_srun_mpi(value: Any, source: str) -> str:
    if value not in SRUN_MPI:
        raise _bad(source, "srun MPI type (" + ", ".join(SRUN_MPI) + ")", value)
    return value


def env_name_refused(name: str) -> bool:
    return name in REFUSED_ENV_NAMES or name.startswith(REFUSED_ENV_PREFIXES)


def _valid_env(value: Any, source: str) -> List[str]:
    if not isinstance(value, list) or not all(isinstance(i, str) for i in value) or len(value) > MAX_ENV:
        raise _bad(source, f"list of NAME=value (at most {MAX_ENV})", value)
    for item in value:
        name, eq, val = item.partition("=")
        if not eq or not ENV_NAME_RE.fullmatch(name):
            raise _bad(source, "NAME=value (a name of letters, digits and _)", item)
        if env_name_refused(name):
            raise SiteConfigError(f"{source}: {name} cannot be set from site settings (it changes how the "
                                  f"job script or MACE itself runs): {item!r}; nothing was generated")
        if not ENV_VALUE_RE.fullmatch(val):
            raise _bad(source, "value (letters, digits and . _ / : , = + @ % ^ - only; no spaces, quotes "
                               "or shell characters)", item)
    return list(value)


def _no_dotdot(path: str) -> bool:
    return ".." not in path.split("/")


def _valid_bin_dir(value: Any, source: str) -> str:
    if not isinstance(value, str) or not BIN_DIR_RE.fullmatch(value) or not _no_dotdot(value):
        raise _bad(source, "directory (an absolute path of letters, digits and . _ + @ / -; no ..)", value)
    return value.rstrip("/") or "/"


def _valid_exe(value: Any, source: str) -> str:
    if not isinstance(value, str) or not EXE_RE.fullmatch(value) or value in (".", ".."):
        raise _bad(source, "program name (letters, digits and . _ + - only)", value)
    return value


def _valid_scratch(value: Any, source: str) -> str:
    if not isinstance(value, str) or not SCRATCH_RE.fullmatch(value) or not _no_dotdot(value):
        raise _bad(source, "directory (/... or $HOME/...; $USER, $HOME and $SLURM_JOB_ID allowed; no ..)", value)
    rest = SCRATCH_TOKEN_RE.sub("", value)
    if any(c in rest for c in "${}"):
        raise _bad(source, "directory (only $USER, $HOME and $SLURM_JOB_ID may be used)", value)
    return value.rstrip("/") or "/"


def _valid_bool(value: Any, source: str) -> bool:
    if isinstance(value, str) and value.strip().lower() in ("1", "true", "yes", "0", "false", "no"):
        return value.strip().lower() in ("1", "true", "yes")
    if not isinstance(value, bool):
        raise _bad(source, "true or false", value)
    return value


def parse_duration(value: Any, source: str) -> int:
    """'90s', '30m', '4h', 'H:MM:SS' or a number of seconds."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    t = value.strip().lower() if isinstance(value, str) else ""
    m = re.fullmatch(r"(\d{1,7})\s*([smh]?)", t)
    if m:
        secs = int(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)]
    else:
        m = re.fullmatch(r"(\d{1,4}):([0-5]?\d):([0-5]?\d)", t)
        secs = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) if m else 0
    if secs <= 0:
        raise _bad(source, "time (90s, 30m, 4h or H:MM:SS)", value)
    return secs


def level_name(level: str) -> str:
    """The table of a [resources] level as site.toml spells it."""
    if not level:
        return "[resources]"
    # a code's level is "<code>" or "<code>.<TYPE>" ([resources.qe.OPT])
    return f'[resources."{level}"]' if not re.fullmatch(r"[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)?", level) \
        else f"[resources.{level}]"


# the code whose site keys are in KNOWN and whose literal tables (TEMPLATES, ACCOUNT_LINES, ...) these are;
# every other registered code's keys come from its backend (code_site_tables), its job script lines from its
# backend's runtime(), default_resources() and job_template() (customize_generator_text's code=)
TABLES_CODE = "crystal"


def code_site_tables() -> Dict[str, set]:
    """The site keys the registered codes other than ``TABLES_CODE`` give meaning to (each backend's
    ``site_tables()``, CODES §4), merged. Imports those backends: called only when a site file names a
    section or key ``KNOWN`` lacks, so a default site file imports none of them."""
    from mace import codes
    out: Dict[str, set] = {}
    for name in codes.names():
        if name == TABLES_CODE:
            continue
        try:
            tables = codes.get(name).site_tables()
        except (codes.CodeUnavailable, NotImplementedError):
            continue
        for section, keys in tables.items():
            out.setdefault(section, set()).update(keys)
    return out


def known_keys(section: str, key: Optional[str] = None) -> set:
    """The keys MACE reads in ``section`` of a site file: ``KNOWN[section]``, plus the registered codes'
    (``code_site_tables``) when ``section`` (or ``key`` in it) is not in ``KNOWN``. Empty: an unknown
    section. ``KNOWN`` itself stays the core's and CRYSTAL's."""
    have = KNOWN.get(section)
    if have is not None and (key is None or key in have):
        return set(have)
    return set(have or ()) | code_site_tables().get(section, set())


def _apply_resources(site: Site, table: Dict[str, Any], level: str, src: str, tag: str, origin: str,
                     gpus: bool = False) -> None:
    """One [resources] level of a site file; ``gpus``: the level takes ``gpus`` (a level of a code with GPUs,
    ``code_level_keys``), else that key is left out (the caller warned it as unknown)."""
    name = level_name(level)
    if "auto" in table:
        site.auto_raw[level] = _valid_bool(table["auto"], f"{src}: {name} auto")
        key = f"resources.{level + '.' if level else ''}auto"
        site.sources[key], site.origins[key] = tag, origin
    if "walltime" in table:
        site.wall_raw[level] = _valid_walltime(table["walltime"], f"{src}: {name} walltime")
        key = f"resources.{level + '.' if level else ''}walltime"
        site.sources[key], site.origins[key] = tag, origin
    if "mem" in table and "mem_per_cpu" in table:
        raise SiteConfigError(f"{src}: {name} sets mem and mem_per_cpu; set mem or mem_per_cpu, not both; "
                              "nothing was generated")
    raw = site.res_raw.setdefault(level, {})
    for k in ("ntasks", "nodes", "cpus_per_task") + (("gpus",) if gpus else ()):
        if k in table:
            raw[k] = _valid_int(table[k], f"{src}: {name} {k}", k)
            site.sources[f"resources.{level + '.' if level else ''}{k}"] = tag
            site.origins[f"resources.{level + '.' if level else ''}{k}"] = origin
    for k, other in (("mem", "mem_per_cpu"), ("mem_per_cpu", "mem")):
        if k in table:
            raw[k] = _valid_mem(table[k], f"{src}: {name} {k}")
            raw.pop(other, None)            # one memory form per level: the higher layer's
            key = f"resources.{level + '.' if level else ''}"
            site.sources.pop(key + other, None)
            site.origins.pop(key + other, None)
            site.sources[key + k], site.origins[key + k] = tag, origin


def code_calc_kinds(code: str) -> set:
    """The calculation kinds ``code`` runs (the supported and experimental ``calc_kinds`` of its capability
    record): the ``[resources.<code>.<KIND>]`` tables it takes besides ``RESOURCE_TYPES``. Imports the
    backend: called only when a site file has such a table."""
    from mace import codes
    try:
        kinds = codes.get(code).capabilities.calc_kinds
    except (codes.UnknownCode, codes.CodeUnavailable):
        return set()
    return {k for k, v in kinds.items() if v and v[0] in ("supported", "experimental")}


def code_level_keys(code: str) -> Tuple[str, ...]:
    """The keys of ``code``'s ``[resources.<code>[.<KIND>]]`` tables: a level's, and ``gpus`` for a code that
    runs on GPUs (its runtime has a GPU device; site_edit._level_keys' rule, so the loader and `mace site set`
    agree). Imports the backend: called only when a site file has such a table."""
    from mace import codes
    try:
        gpus = codes.get(code).runtime(Site()).gpu_device is not None
    except (codes.UnknownCode, codes.CodeUnavailable, NotImplementedError):
        gpus = False
    return TABLE_KEYS + (("gpus",) if gpus else ())


def _apply_toml(site: Site, data: Dict[str, Any], path: Path, tag: str = "site.toml") -> None:
    unknown = []
    claimed: Dict[str, Dict[str, Any]] = {}     # the keys another code gives meaning to (known_keys)
    for section, keys in data.items():
        if section in FOREIGN_TABLES:
            continue
        if not isinstance(keys, dict) or not known_keys(section):
            unknown.append(section)
            continue
        for k in keys:
            if k not in known_keys(section, k):
                unknown.append(f"{section}.{k}")
            elif section == "resources" and (k == "properties" or k in RESOURCE_TYPES):
                if not isinstance(keys[k], dict):
                    unknown.append(f"resources.{k}")
                    continue
                for kk in keys[k]:
                    if kk not in TABLE_KEYS:
                        unknown.append(f"resources.{k}.{kk}")
            elif section == "scheduler" and k == "none":
                # [scheduler.none]: the local queue's sub-table (like [resources.properties])
                if not isinstance(keys[k], dict):
                    unknown.append("scheduler.none")
                    continue
                for kk in keys[k]:
                    if kk not in SUB_TABLES["scheduler"]["none"]:
                        unknown.append(f"scheduler.none.{kk}")
            elif k not in KNOWN.get(section, ()):
                if section == "resources":
                    # [resources.<code>]: the level keys, and [resources.<code>.<TYPE>] tables of them
                    if not isinstance(keys[k], dict):
                        unknown.append(f"resources.{k}")
                        continue
                    level_keys = code_level_keys(k)
                    for kk, vv in keys[k].items():
                        if isinstance(vv, dict) and (kk in RESOURCE_TYPES or kk in code_calc_kinds(k)):
                            bad = [x for x in vv if x not in level_keys]
                            unknown.extend(f"resources.{k}.{kk}.{x}" for x in bad)
                        elif kk not in level_keys:
                            unknown.append(f"resources.{k}.{kk}")
                claimed.setdefault(section, {})[k] = keys[k]
    if unknown:
        site.warnings.append(f"{path}: unknown keys ignored: {', '.join(sorted(unknown))}")
    for section, items in claimed.items():
        if section == "resources":
            for code, table in items.items():
                level_keys = code_level_keys(code)
                gpus = "gpus" in level_keys
                _apply_resources(site, {k: v for k, v in table.items() if k in level_keys}, code,
                                 f"{path}", tag, str(path), gpus=gpus)
                for kind, sub in table.items():
                    if isinstance(sub, dict) and (kind in RESOURCE_TYPES or kind in code_calc_kinds(code)):
                        _apply_resources(site, {k: v for k, v in sub.items() if k in level_keys},
                                         f"{code}.{kind}", f"{path}", tag, str(path), gpus=gpus)
            continue
        site.code_values.setdefault(section, {}).update(items)
        for k in items:
            site.sources[f"{section}.{k}"], site.origins[f"{section}.{k}"] = tag, str(path)

    def table(name):
        return data.get(name) if isinstance(data.get(name), dict) else {}
    slurm, mods, local = table("slurm"), table("modules"), table("local_run")
    src = f"{path}"
    origin = str(path)
    if "account" in slurm:
        v = slurm["account"]
        if not isinstance(v, str) or (v and not ACCOUNT_RE.fullmatch(v)):
            raise _bad(f"{src}: [slurm] account", "account (letters, digits, . _ - only; \"\" = no account line)", v)
        # "": no account line, the user's own choice (SLURM charges the default account)
        _set(site, "account", v or None, tag, origin)
    if "general_accounts" in slurm:
        v = slurm["general_accounts"]
        if not isinstance(v, list) or not all(isinstance(a, str) and ACCOUNT_RE.fullmatch(a) for a in v) \
                or len(v) > MAX_LIST:
            raise _bad(f"{src}: [slurm] general_accounts", "list of account names (letters, digits, . _ - only; "
                       f"at most {MAX_LIST}; [] = none)", v)
        _set(site, "general_accounts", list(v), tag, origin)
    if "detect_account" in slurm:
        _set(site, "detect_account", _valid_bool(slurm["detect_account"], f"{src}: [slurm] detect_account"),
             tag, origin)
    if "exclude_group" in slurm:
        v = slurm["exclude_group"]
        if not isinstance(v, list) or not all(isinstance(n, str) and NODE_NAME_RE.fullmatch(n) for n in v) \
                or len(v) > MAX_LIST:
            raise _bad(f"{src}: [slurm] exclude_group", "list of node names (letters, digits, . _ -, starting "
                       f"with a letter or digit; at most {MAX_LIST}; [] = no group-nodes choice)", v)
        _set(site, "exclude_group", list(v), tag, origin)
    if "exclude_group_partition" in slurm:
        v = slurm["exclude_group_partition"]
        if not isinstance(v, str) or (v and not ACCOUNT_RE.fullmatch(v)):
            raise _bad(f"{src}: [slurm] exclude_group_partition", "partition (letters, digits, . _ - only; \"\" = "
                       "the account a job uses)", v)
        _set(site, "exclude_group_partition", v, tag, origin)
    if "partition" in slurm:
        v = slurm["partition"]
        if not isinstance(v, str) or (v and not PARTITION_RE.fullmatch(v)):
            raise _bad(f"{src}: [slurm] partition", "partition (letters, digits, . _ -, comma-separated)", v)
        _set(site, "partition", v or None, tag, origin)
    if "qos" in slurm:
        v = slurm["qos"]
        _set(site, "qos", _valid_qos(v, f"{src}: [slurm] qos") if v != "" else None, tag, origin)
    if "constraint" in slurm:
        v = slurm["constraint"]
        _set(site, "constraint", _valid_constraint(v, f"{src}: [slurm] constraint") if v != "" else None,
             tag, origin)
    if "extra" in slurm:
        _set(site, "extra", _valid_extra(slurm["extra"], f"{src}: [slurm] extra"), tag, origin)
    if "crystal" in mods:
        _set(site, "crystal", _check_modules(mods["crystal"], f"{src}: [modules] crystal", crystal=True), tag, origin)
    for key in ("crystal_minimum", "crystal_maximum"):
        if key in mods:
            v = mods[key]
            v = str(v) if isinstance(v, int) and not isinstance(v, bool) else v
            if not isinstance(v, str) or not MAJOR_RE.fullmatch(v):
                raise _bad(f"{src}: [modules] {key}", "major version (1 to 3 digits)", mods[key])
            _set(site, key, int(v), tag, origin)
    if site.crystal_minimum is not None and site.crystal_maximum is not None \
            and site.crystal_minimum > site.crystal_maximum:
        raise SiteConfigError(f"{src}: [modules] crystal_minimum ({site.crystal_minimum}) is above crystal_maximum "
                              f"({site.crystal_maximum}); nothing was generated")
    if "python" in mods:
        _set(site, "python", _check_modules(mods["python"], f"{src}: [modules] python", crystal=False), tag, origin)
    if "purge" in mods:
        _set(site, "module_purge", _valid_bool(mods["purge"], f"{src}: [modules] purge"), tag, origin)
    queue = table("queue")
    for key, low in (("max_jobs", 1), ("reserve", 0)):
        if key in queue:
            v = queue[key]
            if isinstance(v, bool) or not isinstance(v, int) or not low <= v <= 100000:
                raise _bad(f"{src}: [queue] {key}", f"number ({low} to 100000)", v)
            _set(site, key, v, tag, origin)
    for key, low in (("budget", 1), ("limit", 1)):
        if key in queue:
            v = queue[key]
            if isinstance(v, bool) or not isinstance(v, int) or not low <= v <= 100000:
                raise _bad(f"{src}: [queue] {key}", f"number ({low} to 100000)", v)
            _set(site, f"queue_{key}", v, tag, origin)
    if "order" in queue:
        v = queue["order"]
        if not isinstance(v, str) or v.strip().lower() not in ("depth", "breadth", "mixed"):
            raise _bad(f"{src}: [queue] order", "depth, breadth or mixed", v)
        _set(site, "queue_order", v.strip().lower(), tag, origin)
    if "followup_share" in queue:
        v = queue["followup_share"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= float(v) <= 1:
            raise _bad(f"{src}: [queue] followup_share", "number from 0 to 1", v)
        _set(site, "queue_followup_share", float(v), tag, origin)
    if "sentinel" in queue:
        _set(site, "queue_sentinel", _valid_bool(queue["sentinel"], f"{src}: [queue] sentinel"), tag, origin)
    if "accounting_max_age_days" in queue:
        v = queue["accounting_max_age_days"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < float(v) <= 3650:
            raise _bad(f"{src}: [queue] accounting_max_age_days", "number of days above 0 (at most 3650)", v)
        _set(site, "queue_accounting_max_age_days", float(v), tag, origin)
    for key in ("gateway_message", "module_message"):
        if key in local:
            _set(site, key, _check_message(local[key], f"{src}: [local_run] {key}"), tag, origin)
    if "max_time" in local:
        _set(site, "run_max_time", parse_duration(local["max_time"], f"{src}: [local_run] max_time"), tag, origin)
    res = table("resources")
    if res:
        _apply_resources(site, {k: v for k, v in res.items() if k != "properties" and k not in RESOURCE_TYPES},
                         "", src, tag, origin)
        for level in ("properties",) + RESOURCE_TYPES:
            if isinstance(res.get(level), dict):
                _apply_resources(site, res[level], level, src, tag, origin)
    mpi = table("mpi")
    if "launcher" in mpi:
        _set(site, "launcher", _valid_launcher(mpi["launcher"], f"{src}: [mpi] launcher"), tag, origin)
    if "srun_mpi" in mpi:
        _set(site, "srun_mpi", _valid_srun_mpi(mpi["srun_mpi"], f"{src}: [mpi] srun_mpi"), tag, origin)
    if "env" in mpi:
        _set(site, "mpi_env", _valid_env(mpi["env"], f"{src}: [mpi] env"), tag, origin)
    props = table("properties")
    if "dos_temperature_k" in props:
        v = props["dos_temperature_k"]
        try:            # a number, or its text (mace site set properties.dos_temperature_k 350 writes "350")
            kelvin = None if isinstance(v, bool) else float(v)
        except (TypeError, ValueError):
            kelvin = None
        if kelvin is None or not 0 < kelvin < float("inf"):        # NaN fails the comparison too
            raise SiteConfigError(f"{src}: [properties] dos_temperature_k must be a positive number of kelvin, "
                                  f"not {v!r}")
        _set(site, "dos_temperature_k", kelvin, tag, origin)
    paths = table("paths")
    if "scratch" in paths:
        v = paths["scratch"]
        _set(site, "scratch", _valid_scratch(v, f"{src}: [paths] scratch") if v != "" else None, tag, origin)
    if "scratch_fallback" in paths:
        v = paths["scratch_fallback"]
        _set(site, "scratch_fallback", _valid_scratch(v, f"{src}: [paths] scratch_fallback") if v != "" else "",
             tag, origin)
    database = table("database")
    if "arrays" in database:
        # the fifteen classes of mace.database.arrays.CLASSES (a test keeps them equal; not imported here)
        classes = ("band", "dos", "f25", "coop", "map", "xfac", "geometry", "opt_history", "transport", "phonon", "modes", "spectra", "scf",
                   "cube", "trajectory")
        v = names = database["arrays"]
        if isinstance(v, str):          # "all", "none" or "band,dos" (mace site set database.arrays band,dos)
            names = list(classes) if v.strip().lower() == "all" else [
                x.strip() for x in v.split(",") if x.strip() and x.strip().lower() != "none"]
        if not isinstance(names, list) or not all(isinstance(x, str) and x in classes for x in names):
            raise _bad(f"{src}: [database] arrays", "list of " + ", ".join(classes) + ' (or "all", "none")', v)
        _set(site, "db_arrays", tuple(c for c in classes if c in names), tag, origin)
    crys = table("crystal")
    if "bin_dir" in crys:
        v = crys["bin_dir"]
        _set(site, "crystal_bin_dir", _valid_bin_dir(v, f"{src}: [crystal] bin_dir") if v != "" else None,
             tag, origin)
    for key, kind in (("scf", "scf"), ("properties", "prop")):
        if key in crys:
            site.crystal_exe[kind] = _valid_exe(crys[key], f"{src}: [crystal] {key}")
            site.sources[f"crystal_exe.{kind}"], site.origins[f"crystal_exe.{kind}"] = tag, origin
    if "node_features" in crys:
        v = crys["node_features"]
        _set(site, "node_features", _valid_node_features(v, f"{src}: [crystal] node_features") if v != "" else None,
             tag, origin)
    folders = table("folders")
    if "allow" in folders:
        v = folders["allow"]
        if not isinstance(v, list) or not all(x in FOLDER_ALLOWABLE for x in v):
            raise _bad(f"{src}: [folders] allow", "list of " + ", ".join(FOLDER_ALLOWABLE), v)
        _set(site, "folder_allow", tuple(v), tag, origin)
    if "partitions" in folders:
        v = folders["partitions"]
        if not isinstance(v, list) or len(v) > 64 or not all(isinstance(x, str) and PARTITION_RE.fullmatch(x)
                                                              and "," not in x for x in v):
            raise _bad(f"{src}: [folders] partitions", "list of partition names", v)
        _set(site, "folder_partitions", list(v), tag, origin)
    if "max_ntasks" in folders:
        _set(site, "folder_max_ntasks", _valid_int(folders["max_ntasks"], f"{src}: [folders] max_ntasks", "ntasks"),
             tag, origin)
    if "max_walltime" in folders:
        v = folders["max_walltime"]
        secs = folder_settings.walltime_seconds(v) if isinstance(v, str) else None
        if not secs:
            raise _bad(f"{src}: [folders] max_walltime", 'walltime (D-HH:MM:SS, D-HH or HH:MM:SS, e.g. '
                                                        '"2-00:00:00")', v)
        _set(site, "folder_max_walltime", secs, tag, origin)
    workflow = table("workflow")
    if "parent_search" in workflow:
        _set(site, "workflow_parent_search",
             _valid_bool(workflow["parent_search"], f"{src}: [workflow] parent_search"), tag, origin)
    sched = table("scheduler")
    if "backend" in sched:
        from mace.submission import scheduler
        v = sched["backend"]
        if not isinstance(v, str) or v not in scheduler.choices():
            raise _bad(f"{src}: [scheduler] backend", "scheduler backend (" + ", ".join(scheduler.choices()) + ")", v)
        _set(site, "scheduler", v, tag, origin)
    if "pbs_variant" in sched:
        from mace.submission.scheduler.pbs import CHOICES as PBS_CHOICES
        v = sched["pbs_variant"]
        if not isinstance(v, str) or v not in PBS_CHOICES:
            raise _bad(f"{src}: [scheduler] pbs_variant", "PBS variant (" + ", ".join(PBS_CHOICES) + ")", v)
        _set(site, "scheduler_pbs_variant", v, tag, origin)
    if "pbs_account_directive" in sched:
        v = sched["pbs_account_directive"]
        if not isinstance(v, str) or v not in PBS_ACCOUNT_DIRECTIVES:
            raise _bad(f"{src}: [scheduler] pbs_account_directive", "PBS account line ("
                       + ", ".join(PBS_ACCOUNT_DIRECTIVES) + ")", v)
        _set(site, "scheduler_pbs_account_directive", v, tag, origin)
    if "pbs_account_default" in sched:
        v = sched["pbs_account_default"]
        if not isinstance(v, str) or (v and not (v.startswith("env:") and ENV_NAME_RE.fullmatch(v[4:]))):
            raise _bad(f"{src}: [scheduler] pbs_account_default", "PBS account source (\"\" = none, or "
                       "\"env:NAME\" with NAME a variable name)", v)
        _set(site, "scheduler_pbs_account_default", v, tag, origin)
    none_t = sched.get("none") if isinstance(sched.get("none"), dict) else {}
    if "cores" in none_t:
        v = none_t["cores"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise _bad(f"{src}: [scheduler.none] cores", "number of cores (1 or more)", v)
        _set(site, "scheduler_none_cores", v, tag, origin)
    if "keep_days" in none_t:
        v = none_t["keep_days"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise _bad(f"{src}: [scheduler.none] keep_days", "number of days (1 or more)", v)
        _set(site, "scheduler_none_keep_days", v, tag, origin)
    # every key as this file writes it, by table (describe's "tables"; a later file's key wins)
    for section, keys in data.items():
        if section in FOREIGN_TABLES or not isinstance(keys, dict):
            continue
        for k, v in keys.items():
            items = [(f"{section}.{k}", kk, vv) for kk, vv in v.items()] if isinstance(v, dict) else [(section, k, v)]
            for name, key, value in items:
                if not isinstance(value, dict):
                    site.written.setdefault(name, {})[key] = {"value": value, "source": tag, "origin": origin}


# the sub-tables of a KNOWN section that describe lists with their keys ([scheduler.none] always; the
# [resources] levels, each with TABLE_KEYS, when a file writes one)
SUB_TABLES = {"scheduler": {"none": ("cores", "keep_days")}}


FOLDER_ALLOWABLE = ("ntasks", "walltime", "partition")


def _folder_wall_level(site: Site, level: str, secs: int, tag: str, origin: str) -> None:
    """A project folder's walltime as a [resources] level's (over site.toml's at that
    level; a [resources.<TYPE>] table and MACE_SLURM_WALLTIME still win), so the
    job scripts, -i and the planner all take it through Site.walltime."""
    site.wall_raw[level] = walltime_text(secs)
    site.folder_wall_levels.add(level)
    key = f"resources.{level + '.' if level else ''}walltime"
    site.sources[key], site.origins[key] = tag, origin


def use_folder(folder) -> None:
    """Read the mace-folder.toml of ``folder`` (the decks' folder of `mace
    submit DIR`) instead of the working folder's, as the completion callback
    that runs in that folder does."""
    folder_settings.use_folder(folder)


def say_warnings(env: Optional[Dict[str, str]] = None) -> None:
    """Print the settings' warnings (an unknown mace-folder.toml key, a
    [submit] value the site does not allow, ...) once per process, as `mace
    site` lists them: a job must not silently get other values than the
    folder file asks for. An invalid setting is left to the caller's load."""
    try:
        warnings = load(env).warnings
    except SiteConfigError:
        return
    for w in warnings:
        folder_settings.note(w)


def _apply_folder(site: Site, env: Dict[str, str]) -> None:
    """The [submit] table of a project folder's mace-folder.toml
    (mace/utils/folder_settings.py), within what [folders] allows: job
    size and walltime per job kind, and a partition from the site's list.
    A value the site does not allow is ignored with a warning (never an
    error: the folder's file is shared, the site's rules are the user's)."""
    fs = folder_settings.load(env=env)
    site.warnings += [w for w in fs.warnings]
    sub = folder_settings.submit_values(fs)
    if not sub:
        return
    path = fs.path
    site.folder_path = path
    tag, origin = "folder", str(path)

    def refuse(key, why):
        site.warnings.append(f"{path}: [submit] {key} is ignored: {why} (site.toml [folders]; mace site shows it)")
    for level, kind, prefix in (("", "scf", ""), ("properties", "prop", "properties.")):
        if prefix + "ntasks" in sub:
            v = sub[prefix + "ntasks"]
            cap = site.folder_max_ntasks
            if "ntasks" not in site.folder_allow:
                refuse(prefix + "ntasks", "the site does not let a folder set ntasks")
            elif cap is not None and v > cap:
                refuse(prefix + "ntasks", f"the site allows at most {cap}")
            else:
                site.res_raw.setdefault(level, {})["ntasks"] = v
                key = f"resources.{level + '.' if level else ''}ntasks"
                site.sources[key], site.origins[key] = tag, origin
        if prefix + "walltime" in sub:
            v = sub[prefix + "walltime"]
            secs = folder_settings.walltime_seconds(v)
            cap = site.folder_max_walltime
            if "walltime" not in site.folder_allow:
                refuse(prefix + "walltime", "the site does not let a folder set the walltime")
            elif not secs:
                refuse(prefix + "walltime", "it is not a walltime")
            elif cap is not None and secs > cap:
                refuse(prefix + "walltime", f"the site allows at most {walltime_text(cap)}")
            else:
                site.folder_walltime[kind] = secs
                site.sources[f"walltime.{kind}"], site.origins[f"walltime.{kind}"] = tag, origin
                _folder_wall_level(site, level, secs, tag, origin)
    # the plain [submit] walltime also covers properties jobs unless they have their own: the
    # folder's [submit.properties] walltime or site.toml's [resources.properties] walltime (as
    # with ntasks, the plain value is the [resources] level, below [resources.properties])
    if "scf" in site.folder_walltime and "prop" not in site.folder_walltime and "properties.walltime" not in sub \
            and "properties" not in site.wall_raw:
        site.folder_walltime["prop"] = site.folder_walltime["scf"]
        site.sources["walltime.prop"], site.origins["walltime.prop"] = tag, origin
        _folder_wall_level(site, "properties", site.folder_walltime["prop"], tag, origin)
    if "partition" in sub:
        v = sub["partition"]
        if "partition" not in site.folder_allow:
            refuse("partition", "the site does not let a folder choose the partition")
        elif v not in site.folder_partitions:
            refuse("partition", ("it is not one of the site's partitions for folders: "
                                 + ", ".join(site.folder_partitions)) if site.folder_partitions
                   else "the site lists no partitions a folder may choose")
        else:
            _set(site, "partition", v, tag, origin)


ENV_RESOURCES = (("MACE_SLURM_NTASKS", "ntasks"), ("MACE_SLURM_NODES", "nodes"),
                 ("MACE_SLURM_CPUS_PER_TASK", "cpus_per_task"), ("MACE_SLURM_MEM_PER_CPU", "mem_per_cpu"),
                 ("MACE_SLURM_MEM", "mem"))
# a workflow step's resources (workflow/spec.py RESOURCE_KEYS) as the variables this layer reads, for another code's
# step (F456-164): its walltime and node exclusion go as mace submit's own options; the only names submit_code_inputs
# takes from its caller (an allow-list: a plan sets nothing else in a submission's environment)
STEP_ENV = (("ntasks", "MACE_SLURM_NTASKS"), ("memory", "MACE_SLURM_MEM"), ("memory_per_cpu", "MACE_SLURM_MEM_PER_CPU"),
            ("partition", "MACE_SLURM_PARTITION"), ("constraint", "MACE_SLURM_CONSTRAINT"),
            ("account", "MACE_SLURM_ACCOUNT"))
STEP_ENV_NAMES = frozenset(name for _, name in STEP_ENV)


def step_env(resources: Dict[str, Any]) -> Dict[str, str]:
    """The ``MACE_SLURM_*`` values of a workflow step's ``resources`` (``STEP_ENV``), each checked where the
    environment layer reads it (``_apply_env``), as for ``MACE_SLURM_*`` set by hand."""
    return {name: str(resources[key]) for key, name in STEP_ENV if resources.get(key) not in (None, "")}


def allowed_step_env(given: Optional[Dict[str, str]]) -> Dict[str, str]:
    """``given`` without any name outside ``STEP_ENV_NAMES``."""
    return {k: str(v) for k, v in (given or {}).items() if k in STEP_ENV_NAMES}


def _apply_env(site: Site, env: Dict[str, str]) -> None:
    """The environment wins over every file (MACE_SLURM_*, MACE_MPI_LAUNCHER, ...)."""
    def get(name):
        v = env.get(name)
        return v if v is not None and v != "" else None
    det = get("MACE_ACCOUNT_DETECT")
    if det is not None:
        if det.strip() not in ("0", "1"):
            raise SiteConfigError(f"MACE_ACCOUNT_DETECT is not 0 or 1: {det!r}; nothing was generated")
        _set(site, "detect_account", det.strip() == "1", "env MACE_ACCOUNT_DETECT", "MACE_ACCOUNT_DETECT")
    acct = get("MACE_SLURM_ACCOUNT")
    if acct is not None:
        if not ACCOUNT_RE.fullmatch(acct):
            raise SiteConfigError(f"MACE_SLURM_ACCOUNT is not a valid account (letters, digits, . _ - only): "
                                  f"{acct!r}; nothing was generated")
        _set(site, "account", acct, "env MACE_SLURM_ACCOUNT", "MACE_SLURM_ACCOUNT")
    part = get("MACE_SLURM_PARTITION")
    if part is not None:
        if not PARTITION_RE.fullmatch(part):
            raise SiteConfigError(f"MACE_SLURM_PARTITION is not a valid partition (letters, digits, . _ -, "
                                  f"comma-separated): {part!r}; nothing was generated")
        _set(site, "partition", part, "env MACE_SLURM_PARTITION", "MACE_SLURM_PARTITION")
    pin = get("MACE_CRYSTAL_MODULE")
    if pin is not None:
        if pin.strip().lower() == "none":
            site.pin_none = True
        else:
            mods = pin.split(",")
            if not all(MODULE_RE.fullmatch(m) for m in mods) or not 1 <= len(mods) <= 6:
                raise SiteConfigError(f"MACE_CRYSTAL_MODULE is not a valid module name (letters, digits, "
                                      f". _ + / - only, comma-separated): {pin!r}; nothing was generated")
            site.pin = mods
    simple = (("MACE_SLURM_QOS", "qos", _valid_qos), ("MACE_SLURM_CONSTRAINT", "constraint", _valid_constraint),
              ("MACE_MPI_LAUNCHER", "launcher", _valid_launcher), ("MACE_SCRATCH_BASE", "scratch", _valid_scratch),
              ("MACE_SCRATCH_FALLBACK", "scratch_fallback", _valid_scratch),
              ("MACE_CRYSTAL_BIN_DIR", "crystal_bin_dir", _valid_bin_dir),
              ("MACE_MODULE_PURGE", "module_purge", _valid_bool))
    for name, key, check in simple:
        v = get(name)
        if v is not None:
            _set(site, key, check(v, name), f"env {name}", name)
    extra = get("MACE_SLURM_EXTRA")
    if extra is not None:
        items = [i.strip() for i in re.split(r",(?=\s*--)", extra) if i.strip()]
        _set(site, "extra", _valid_extra(items, "MACE_SLURM_EXTRA"), "env MACE_SLURM_EXTRA", "MACE_SLURM_EXTRA")
    t = get("MACE_RUN_MAX_TIME")
    if t is not None:
        _set(site, "run_max_time", parse_duration(t, "MACE_RUN_MAX_TIME"), "env MACE_RUN_MAX_TIME", "MACE_RUN_MAX_TIME")
    w = get("MACE_SLURM_WALLTIME")
    if w is not None:                        # every job kind and calculation type
        value = _valid_walltime(w, "MACE_SLURM_WALLTIME")
        site.folder_wall_levels.clear()
        for level in list(site.wall_raw):
            del site.wall_raw[level]
            key = f"resources.{level + '.' if level else ''}walltime"
            site.sources.pop(key, None)
            site.origins.pop(key, None)
        site.wall_raw[""] = value
        site.sources["resources.walltime"] = "env MACE_SLURM_WALLTIME"
        site.origins["resources.walltime"] = "MACE_SLURM_WALLTIME"
    for name, key in ENV_RESOURCES:
        v = get(name)
        if v is None:
            continue
        value = _valid_mem(v, name) if key.startswith("mem") else _valid_int(v, name, key)
        drop = {"mem": "mem_per_cpu", "mem_per_cpu": "mem"}.get(key)
        for level in ["", *[l for l in site.res_raw if l]]:   # both job kinds, every calculation type
            raw = site.res_raw.setdefault(level, {})
            prefix = f"resources.{level + '.' if level else ''}"
            if level:
                raw.pop(key, None)
                site.sources.pop(prefix + key, None)
                site.origins.pop(prefix + key, None)
            else:
                raw[key] = value
                site.sources[prefix + key], site.origins[prefix + key] = f"env {name}", name
            if drop:
                raw.pop(drop, None)
                site.sources.pop(prefix + drop, None)
                site.origins.pop(prefix + drop, None)


def folder_walltime(site: "Site", kind: str) -> Optional[str]:
    """The walltime a project folder's mace-folder.toml sets for ``kind``
    ('scf' / 'prop'), as D-HH:MM:SS (no longer than the partition allows
    when resolve() found a limit), else None."""
    secs = site.folder_walltime.get(kind)
    if not secs:
        return None
    if site.max_time and site.max_time < secs:
        secs = site.max_time
    return walltime_text(secs)


def overlay_resources(resources: Dict[str, Any], site: "Site", kind: str,
                      calc_type: Optional[str] = None, auto: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """An editor's resource dict (``-i``, the workflow planner) with the
    [resources] keys someone set (for ``calc_type`` when given: its
    [resources.<TYPE>] table too; below them the size-aware suggestion
    ``auto``): ntasks, nodes, cpus_per_task, the memory in the site's form
    (``memory_per_cpu`` or ``memory``, never both, plus ``mem_form``) and the
    walltime. Unchanged when nothing is set."""
    out = dict(resources)
    wall = site.walltime(kind, calc_type, auto)
    if wall:
        out["walltime"] = wall
    s = site.resources_set(kind, calc_type, auto)
    for k in ("ntasks", "nodes", "cpus_per_task"):
        if k in s:
            out[k] = s[k]
    if "mem_form" in s:
        out.pop("memory", None)
        out.pop("memory_per_cpu", None)
        out["memory" if s["mem_form"] == "mem" else "memory_per_cpu"] = s["mem"]
        out["mem_form"] = s["mem_form"]
    return out


def memory_line(line: str, resources: Dict[str, Any]) -> Optional[str]:
    """The memory directive an editor writes for a template line that holds
    either memory form: the form ``resources`` carries when the site chose one
    (``mem_form``), else the one memory key it holds (``memory`` or
    ``memory_per_cpu``: a plan without ``mem_form``, older or edited by hand),
    else None (both or neither: the editor's own rule, the line's form)."""
    s = line.rstrip()
    if not (s.startswith("echo '#SBATCH --mem=") or s.startswith("echo '#SBATCH --mem-per-cpu=")):
        return None
    form = resources.get("mem_form")
    if form is None and bool(resources.get("memory")) != bool(resources.get("memory_per_cpu")):
        form = "mem" if resources.get("memory") else "mem_per_cpu"
    if form == "mem" and resources.get("memory"):
        return f"echo '#SBATCH --mem={resources['memory']}' >> $1.sh"
    if form == "mem_per_cpu" and resources.get("memory_per_cpu"):
        return f"echo '#SBATCH --mem-per-cpu={resources['memory_per_cpu']}' >> $1.sh"
    return None



# ------------------------------------------------------------------ CRYSTAL module
@dataclass
class Resolution:
    modules: List[str]
    source: str
    note: str = ""
    rejected: List[Tuple[str, str]] = field(default_factory=list)
    root: Optional[str] = None
    root_from_path: bool = False
    probed_at: Optional[float] = None
    other_major: Optional[str] = None

    @property
    def module(self) -> str:
        # no module: CRYSTAL from [crystal] bin_dir
        return self.modules[-1] if self.modules else ""

    def record(self) -> Dict[str, Any]:
        return {"modules": list(self.modules), "module": self.module, "source": self.source, "note": self.note,
                "rejected": [list(r) for r in self.rejected], "root_from_path": self.root_from_path,
                "other_major": self.other_major}


_MEMO: Dict[str, Resolution] = {}


def _hostname(env: Optional[Dict[str, str]] = None) -> str:
    """This host's short name for notices; MACE_HOSTNAME replaces it, as in host_names()."""
    env = os.environ if env is None else env
    if (env.get("MACE_HOSTNAME") or "").strip():
        return host_names(env)[0]
    return socket.gethostname().split(".")[0] or "this host"


# ------------------------------------------------------------------ this cluster
def host_names(env: Optional[Dict[str, str]] = None) -> Tuple[str, str]:
    """(short, fully qualified) name of this host; ``MACE_HOSTNAME`` replaces
    both (a test, or a host whose name does not say where it is)."""
    env = os.environ if env is None else env
    fake = (env.get("MACE_HOSTNAME") or "").strip().lower()
    if fake:
        return fake.split(".")[0], fake
    try:
        fqdn = socket.getfqdn().lower()
    except OSError:
        fqdn = ""
    short = socket.gethostname().lower()
    return short.split(".")[0], (fqdn if "." in fqdn else short)


def msu_hpcc(env: Optional[Dict[str, str]] = None) -> bool:
    """True only where this is verifiably MSU HPCC: its domain, one of its
    node names, or its profile script. Gates the MSU examples in messages and
    the MSU node-exclusion choices."""
    short, fqdn = host_names(env)
    if fqdn.endswith(".msu.edu") or MSU_HOST_RE.match(short):
        return True
    env = os.environ if env is None else env
    return not env.get("MACE_HOSTNAME") and os.path.exists(MSU_PROFILE)


def slurm_here(tool: str = "scontrol", env: Optional[Dict[str, str]] = None) -> bool:
    import shutil
    env = os.environ if env is None else env
    return shutil.which(tool, path=env.get("PATH")) is not None


# what says SLURM is here (any of its client commands)
SLURM_CLIENTS = ("sbatch", "squeue", "scontrol", "sacctmgr")
# how a job script without an account line is described (mace site, the
# warning, the GUI's Submit preview)
NO_ACCOUNT_TEXT = ("no account line (SLURM's default account); set yours with MACE_SLURM_ACCOUNT "
                   "or site.toml")


# a PBS site: no account line unless one is set (OpenPBS qsub(1B) gives -A no default; Torque's -A is "an undefined
# string"; each site supplies its own default or requires the line: ALCF's qsub refuses a job without one)
PBS_NO_ACCOUNT_NOTE = ("MACE: no account line in PBS job scripts ({why}the site's default applies; a site that "
                       "requires one refuses the job at qsub). To name one: mace site set slurm.account <name>, or "
                       "MACE_SLURM_ACCOUNT; scheduler.pbs_account_directive chooses the line.")
# a SLURM user with several accounts and none chosen (brief section 8.3): printed once per command where nobody is
# asked; {accounts} the user's accounts, {default} " (<the SLURM default>)" or ""
NOTE_SEVERAL = ("MACE: you have several SLURM accounts here ({accounts}) and have not chosen one, so job scripts "
                "carry no #SBATCH -A and SLURM charges your default account{default}. Choose once: mace site set "
                "slurm.account <name> (or answer the question mace submit asks in a terminal, or in the GUI's "
                "Submit dialog).")
# the account record's section in site_detected.json (mace/codes/versions.py), keyed "<ClusterName>/<login>"
ACCOUNTS_SECTION = "accounts"
NOT_DETERMINED = "not determined yet: mace site check"
# the #PBS option each [scheduler] pbs_account_directive writes (qsub(1B) -A, -P, -W group_list=)
PBS_ACCOUNT_OPTIONS = {"account": "-A ", "project": "-P ", "group_list": "-W group_list="}


def pbs_site(site: "Site", env: Optional[Dict[str, str]] = None) -> bool:
    """``site``'s job scripts are PBS's (the backend scheduler.render_backend gives it, with ``env``'s PATH for
    auto); a backend that cannot be named here reads as not PBS."""
    return _backend_name(site, dict(os.environ if env is None else env)) == "pbs"


def pbs_default_account(site: "Site", env: Optional[Dict[str, str]] = None) -> Tuple[Optional[str], str]:
    """(the account [scheduler] pbs_account_default = "env:NAME" gives, "") when NAME holds one here, else (None,
    the words for the note: "$NAME is not set here; " or ""). The variable is read when the script is written (a
    #PBS line is not expanded by the shell). Raises SiteConfigError for a value that is not an account name."""
    spec = getattr(site, "scheduler_pbs_account_default", "") or ""
    if not spec.startswith("env:"):
        return None, ""
    var = spec[len("env:"):]
    value = (os.environ if env is None else env).get(var, "")
    if not value:
        return None, f"${var} is not set here; "
    if not ACCOUNT_RE.fullmatch(value):
        raise SiteConfigError(f'[scheduler] pbs_account_default = "{spec}": ${var} = {value!r} is not an account '
                              "name (letters, digits, '.', '_', '-', at most 64)")
    return value, ""


def msu_choices(env: Optional[Dict[str, str]] = None) -> bool:
    """The MSU HPCC node-exclusion choices (AMD20 nodes, ...) apply: on MSU
    HPCC, and where there is no SLURM to ask (a workstation keeps them)."""
    return not slurm_here("scontrol", env) or msu_hpcc(env)


def _user(env: Dict[str, str]) -> str:
    user = env.get("USER") or env.get("LOGNAME") or ""
    if not user:
        try:
            import getpass
            user = getpass.getuser()
        except Exception:
            user = ""
    return user


_SLURM_MEMO: Dict[str, Any] = {}


def _slurm_cached(key: str, env: Dict[str, str]) -> Optional[dict]:
    e = envmodules._read_cache(env).get(key)
    if isinstance(e, dict) and 0 <= time.time() - float(e.get("t", 0)) <= SLURM_CACHE_TTL_S:
        return e
    return None


def _slurm_run(argv: List[str], env: Dict[str, str]):
    import subprocess
    try:
        return subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=SLURM_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None


def slurm_associations(env: Optional[Dict[str, str]] = None, refresh: bool = False) -> Optional[Dict[str, Any]]:
    """{accounts, default}: this user's SLURM accounts and default account
    (``sacctmgr``, short timeout, cached a day), or None when they cannot be
    read here (no sacctmgr, no accounting, nothing recorded for the user)."""
    import shutil
    env = dict(os.environ if env is None else env)
    user = _user(env)
    exe = shutil.which("sacctmgr", path=env.get("PATH"))
    key = json.dumps(["SLURM-assoc", user, exe or ""])
    if not refresh:
        if key in _SLURM_MEMO:
            return _SLURM_MEMO[key]
        hit = _slurm_cached(key, env)
        if hit and hit.get("accounts"):
            _SLURM_MEMO[key] = {"accounts": list(hit["accounts"]), "default": hit.get("default")}
            return _SLURM_MEMO[key]
    accounts = None
    try:
        from mace.cluster import limits as _limits       # Area F, when present
        accounts = _limits.associations()
    except Exception:
        accounts = None
    if accounts is None and exe and user:
        r = _slurm_run([exe, "-nP", "show", "assoc", f"user={user}", "format=account"], env)
        if r is not None and r.returncode == 0:
            accounts = [l.strip().split("|")[0] for l in r.stdout.splitlines() if l.strip().split("|")[0]]
    if not accounts:
        _SLURM_MEMO[key] = None
        return None
    default = None
    if exe and user:
        r = _slurm_run([exe, "-nP", "show", "user", user, "format=defaultaccount"], env)
        if r is not None and r.returncode == 0:
            first = [l.strip().split("|")[0] for l in r.stdout.splitlines() if l.strip()]
            default = first[0] if first and ACCOUNT_RE.fullmatch(first[0]) else None
    out = {"accounts": sorted(set(accounts)), "default": default}
    envmodules.cache_put(key, {**out, "name": "SLURM"}, env)
    _SLURM_MEMO[key] = out
    return out


def in_job(env: Optional[Dict[str, str]] = None) -> bool:
    """Inside a running batch job (SLURM_JOB_ID or PBS_JOBID set): nothing is asked or recorded there."""
    env = os.environ if env is None else env
    return bool(env.get("SLURM_JOB_ID") or env.get("PBS_JOBID"))


def slurm_cluster_name(env: Optional[Dict[str, str]] = None) -> str:
    """``ClusterName`` from ``scontrol show config`` (cached a day), else the domain of this host, else "local":
    the rule of mace.cluster.query.cluster_name, read here with ``env``'s PATH (the record's key)."""
    import shutil
    env = dict(os.environ if env is None else env)
    exe = shutil.which("scontrol", path=env.get("PATH"))
    key = json.dumps(["SLURM-cluster", exe or ""])
    if key in _SLURM_MEMO:
        return _SLURM_MEMO[key]
    hit = _slurm_cached(key, env)
    name = hit.get("cluster") if hit else None
    if not name and exe:
        r = _slurm_run([exe, "show", "config"], env)
        for line in (r.stdout if r is not None and r.returncode == 0 else "").splitlines():
            if line.strip().lower().startswith("clustername") and "=" in line:
                name = line.split("=", 1)[1].strip() or None
                break
        if name and ACCOUNT_RE.fullmatch(name):
            envmodules.cache_put(key, {"cluster": name, "name": "SLURM"}, env)
        else:
            name = None
    if not name:
        fq = host_names(env)[1]
        name = fq.split(".", 1)[1] if "." in fq else "local"
    _SLURM_MEMO[key] = name
    return name


def account_record_key(env: Optional[Dict[str, str]] = None) -> str:
    """The account record's key: ``<ClusterName>/<login>`` (at MSU one home serves the gateway and every
    development node, so the host cannot key it; CRT M4)."""
    env = dict(os.environ if env is None else env)
    return f"{slurm_cluster_name(env)}/{_user(env) or 'unknown'}"


def _slurm_version(env: Dict[str, str]) -> Optional[str]:
    """SLURM's version from ``sacctmgr --version`` (sacctmgr(1): "-V, --version Display version number."), or
    None."""
    import shutil
    exe = shutil.which("sacctmgr", path=env.get("PATH"))
    r = _slurm_run([exe, "--version"], env) if exe else None
    found = re.findall(r"\b\d+(?:\.\d+)+\b", r.stdout) if r is not None and r.returncode == 0 else []
    return found[-1] if found else None


def detect_accounts(env: Optional[Dict[str, str]] = None, refresh: bool = False, version: bool = True) -> Dict[str, Any]:
    """This user's SLURM accounts as the record keeps them: {accounts, default, readable, detected_at, command,
    slurm}. sacctmgr(1) (slurm.schedmd.com/sacctmgr.html, read 2026-11-19): ``show assoc user=<login>
    format=account`` lists the user's associations, ``show user <login> format=defaultaccount`` the
    DefaultAccount ("the default account name to be used for a job if none is specified at submission time");
    ``-n`` prints no header and ``-P`` delimits by '|' without one at the end (slurm_associations). sshare is not
    used. ``readable`` is false when nothing can be read (no sacctmgr, no accounting, no association for the user)."""
    env = dict(os.environ if env is None else env)
    assoc = slurm_associations(env, refresh=refresh)
    return {"accounts": list(assoc["accounts"]) if assoc else [], "default": assoc.get("default") if assoc else None,
            "readable": assoc is not None,
            "detected_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "command": "sacctmgr", "slurm": _slurm_version(env) if version else None}


def _backend_name(site: "Site", env: Dict[str, str]) -> Optional[str]:
    """The scheduler backend ``site``'s job scripts are written for here (scheduler.render_backend's choice), or
    None when it cannot be named."""
    from mace.submission import scheduler
    name = getattr(site, "scheduler", scheduler.AUTO) or scheduler.AUTO
    try:
        backend = scheduler.for_site(site, env) if name == scheduler.AUTO else scheduler.get(name)
    except (scheduler.SchedulerUnavailable, KeyError):
        return None
    return backend.name


def account_detection_applies(site: "Site", env: Optional[Dict[str, str]] = None) -> bool:
    """Accounts are detected for ``site`` here: [slurm] detect_account (MACE_ACCOUNT_DETECT) is on, SLURM is on
    this host and is the backend in use. PBS keeps no record a user can read, Torque alone none (RESEARCH section
    1; Torque with Moab is not read): nothing is detected there, nor for the local queue or on a workstation."""
    env = dict(os.environ if env is None else env)
    return bool(getattr(site, "detect_account", True)) and any(slurm_here(t, env) for t in SLURM_CLIENTS) \
        and _backend_name(site, env) == "slurm"


def scheduler_words(site: "Site", backend: Optional[str]) -> str:
    """The scheduler in use as mace site and mace queue status name it: "SLURM", "PBS" (with the variant when
    [scheduler] pbs_variant names one), "MACE's local queue: the jobs run on this machine", or "not found here"."""
    from mace.submission.scheduler.pbs import LABELS
    variant = LABELS.get(getattr(site, "scheduler_pbs_variant", "auto"))
    return {"slurm": "SLURM", "pbs": f"PBS ({variant})" if variant else "PBS",
            "none": "MACE's local queue: the jobs run on this machine"}.get(backend or "", "not found here")


def slurm_in_use(site: Optional["Site"] = None, env: Optional[Dict[str, str]] = None) -> bool:
    """SLURM is the scheduler backend in use here: False where [scheduler] backend (or auto's pick) is PBS or
    MACE's local queue, so MACE runs no SLURM command and names no SLURM limit there (FIX-P456h decision 1);
    True for SLURM and where the backend cannot be named (today's reads)."""
    env = dict(os.environ if env is None else env)
    if site is None:
        try:
            site = load(env)
        except SiteConfigError:
            site = Site()
    return _backend_name(site, env) in ("slurm", None)


def stored_accounts(env: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    """This cluster's and user's entry of the account record, or None."""
    from mace.codes import versions
    env = dict(os.environ if env is None else env)
    part = versions.stored(env).get(ACCOUNTS_SECTION)
    entry = part.get(account_record_key(env)) if isinstance(part, dict) else None
    return dict(entry) if isinstance(entry, dict) and isinstance(entry.get("accounts"), list) else None


def _entry_age_s(entry: Dict[str, Any]) -> float:
    try:
        when = datetime.datetime.fromisoformat(str(entry.get("detected_at", "")))
        return time.time() - when.timestamp()
    except (TypeError, ValueError, OverflowError):
        return float("inf")


def update_account_record(site: "Site", env: Optional[Dict[str, str]] = None,
                          force: bool = False) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """(the entry before, the entry now) after the writers' rule (round 133; brief section 8.2): ``mace site check``
    (``force``: every run) and a submit route (when the entry is missing or older than a day) detect and store;
    never inside a job, never where detection does not apply ((None, None)). The record is the one file
    site_detected.json; ``MACE_SITE_CONFIG=none`` stores nothing (the entry now is this process's)."""
    from mace.codes import versions
    env = dict(os.environ if env is None else env)
    if in_job(env) or not account_detection_applies(site, env):
        return None, None
    old = stored_accounts(env)
    if not force and old is not None and _entry_age_s(old) < SLURM_CACHE_TTL_S:
        return old, old
    new = detect_accounts(env, refresh=force)
    versions.store_section(ACCOUNTS_SECTION, account_record_key(env), new, env)
    return old, new


def account_entry(site: "Site", env: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    """What the readers (resolve, mace site, previews, MCP, the GUI) use: the stored entry with ``stored`` True,
    else slurm_associations' answer (its own one-day cache) with ``stored`` False ("not determined yet: mace site
    check"); None where detection does not apply. Readers never write the record (CRT M3)."""
    env = dict(os.environ if env is None else env)
    if not account_detection_applies(site, env):
        return None
    entry = stored_accounts(env)
    if entry is not None:
        return {**entry, "stored": True}
    return {**detect_accounts(env, version=False), "stored": False}


def account_source_words(entry: Optional[Dict[str, Any]]) -> str:
    """Where the named SLURM default comes from: "detected <date>; mace site check updates it", or
    "not determined yet: mace site check"."""
    if not entry:
        return ""
    if not entry.get("stored"):
        return NOT_DETERMINED
    return f"detected {str(entry.get('detected_at', ''))[:10]}; mace site check updates it"


# Ask once and remember (brief section 9): where a SLURM user has several accounts and none is chosen, a terminal
# route asks once; the answer is the user's own [slurm] account (site_edit, as `mace site set` writes it)
ASK_HEAD = "MACE: you have more than one SLURM account here. Which should your job scripts name?"
ASK_NONE = "no account line (SLURM charges your default account)"
ASK_SAVED = ('Saved in {path} ([slurm] account = "{value}"). '
             "Change it with: mace site set slurm.account <name>")
ASK_REMEMBER = "Remember this for every job here? [Y/n]: "


def proposal(accounts: List[str], default: Optional[str], general: List[str]) -> Optional[str]:
    """The account preselected when MACE asks (brief section 13 Q1, reading (b)): the one account of the user's
    beyond the site's open ones ([slurm] general_accounts) when the SLURM default is open and exactly one account
    is not; the SLURM default in every other case (the first account when no default was read)."""
    if not accounts:
        return None
    beyond = [a for a in accounts if a not in general]
    if general and default in general and len(beyond) == 1:
        return beyond[0]
    return default if default in accounts else accounts[0]


def _writable(path: Optional[Path]) -> bool:
    """The site file can be written: it exists and is writable, or its nearest existing folder is."""
    if path is None:
        return False
    try:
        if path.exists():
            return os.access(path, os.W_OK)
        q = path.parent
        while not q.exists() and q != q.parent:
            q = q.parent
        return os.access(q, os.W_OK)
    except OSError:
        return False


def account_choice(site: "Site", env: Optional[Dict[str, str]] = None,
                   status: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The accounts a user can choose from here, for every route that offers them (the terminal question, the
    -i and planner Account answers, Settings › Advanced, the Submit dialog): {accounts: [{name, default, open}]
    (the proposal first, then the others sorted), proposal, none (the last choice's words), path (the site file
    the answer goes to), ask}. ``ask`` is the rule of brief section 9: nothing set (resolve_account's "several":
    SLURM, detection on, accounting read, more than one account), not inside a job, and a site file that can be
    written (MACE_SITE_CONFIG=none: nothing to remember). None where no list is known (no SLURM, PBS, detection
    off, accounting unreadable). ``status``: resolve_account's, when the caller has it."""
    env = dict(os.environ if env is None else env)
    if pbs_site(site, env):
        return None
    entry = account_entry(site, env)
    if not entry or not entry.get("readable") or not entry.get("accounts"):
        return None
    names = sorted(set(entry["accounts"]))
    default, general = entry.get("default"), list(getattr(site, "general_accounts", []) or [])
    first = proposal(names, default, general)
    names = [first] + [a for a in names if a != first]
    if status is None:
        status = resolve_account(site, env)[1]
    path = config_path(env)
    return {"accounts": [{"name": a, "default": a == default, "open": a in general} for a in names],
            "proposal": first, "none": ASK_NONE, "path": str(path) if path else None,
            "ask": status == "several" and not in_job(env) and _writable(path)}


def _terminal() -> bool:
    """stdin and stdout are terminals (a person can answer)."""
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def account_question(site: "Site", env: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    """account_choice when MACE asks here: its ``ask`` holds, stdin and stdout are terminals and this is no CI run
    (CI set); else None (no prompt: the route prints NOTE_SEVERAL as before)."""
    env = dict(os.environ if env is None else env)
    if not _terminal() or (env.get("CI") or "").strip().lower() not in ("", "0", "false"):
        return None
    try:
        choice = account_choice(site, env)
    except SiteConfigError:
        return None
    return choice if choice and choice["ask"] else None


def _shown_path(path: Optional[str], env: Dict[str, str]) -> str:
    home = env.get("HOME") or ""
    if path and home and (path == home or path.startswith(home.rstrip("/") + "/")):
        return "~" + path[len(home.rstrip("/")):]
    return path or "site.toml"


def remember_account(value: str, env: Optional[Dict[str, str]] = None, out=print) -> bool:
    """``value`` ("" = no account line) stored as the user's [slurm] account, through the editor `mace site set`
    uses; the Saved line said. False (and why) when it cannot be written."""
    from mace.submission import site_edit
    env = dict(os.environ if env is None else env)
    try:
        path, lines = site_edit.edit("slurm.account", value, env=env)
    except (site_edit.EditError, SiteConfigError, OSError) as exc:
        out(f"MACE: the account was not saved: {exc}")
        return False
    for line in lines:
        if line.startswith("Created "):
            out(line)
    out(ASK_SAVED.format(path=_shown_path(str(path), env), value=value))
    return True


def _choice_rows(choice: Dict[str, Any], indent: str) -> List[str]:
    width = max(12, max(len(a["name"]) for a in choice["accounts"]) + 1)
    rows = []
    for i, a in enumerate(choice["accounts"], 1):
        tags = [t for t, on in (("your SLURM default", a["default"]), ("open", a["open"])) if on]
        rows.append(f"{indent}{i}) {a['name'].ljust(width)} ({', '.join(tags)})" if tags else f"{indent}{i}) {a['name']}")
    return rows


def ask_account(site: "Site", env: Optional[Dict[str, str]] = None, inp=None, out=print) -> Optional[str]:
    """The terminal question of brief section 9 (``mace submit`` without -i), asked only where account_question
    says so: the accounts, the proposal preselected (Enter), the last choice no account line. The answer is
    stored (remember_account) and returned ("" = no line); None when nothing was asked or stored (end of input,
    three answers that are no choice: the route then says NOTE_SEVERAL)."""
    env = dict(os.environ if env is None else env)
    inp = inp or input
    choice = account_question(site, env)
    if choice is None:
        return None
    names = [a["name"] for a in choice["accounts"]]
    n = len(names) + 1
    out(ASK_HEAD)
    for row in _choice_rows(choice, "  "):
        out(row)
    out(f"  {n}) {ASK_NONE}")
    for _ in range(3):
        try:
            answer = inp("Account [1]: ").strip()
        except EOFError:
            out("")
            return None
        if not answer:
            value = names[0]
        elif answer.isdigit() and 1 <= int(answer) <= n:
            value = names[int(answer) - 1] if int(answer) < n else ""
        elif answer in names:
            value = answer
        else:
            out(f"Answer a number from 1 to {n}, or one of: {', '.join(names)}.")
            continue
        return value if remember_account(value, env, out) else None
    return None


# Notes about the account line that are true only of a script without one (resolve's "several" and PBS's "not
# written"): said per job script by say_script_account. A script that already names an account (a hand-written or
# edited <job>.sh, a 1.1.4-1.1.6 workflow copy's line) is used as written, as 1.1.6 did (brief section 8.5,
# "Corrected 2026-11-20"); MACE says so in one line and never that it has none.
DEFERRED_ACCOUNT_STATUS = ("several", "not written")
_PENDING_ACCOUNT_NOTE: List[Any] = []
# accounts MACE itself put into job scripts in this process (an -i answer, a plan's account through
# set_account_line): a script naming one of them is MACE's own, not "its own"
_CHOSEN_ACCOUNTS: set = set()
OWN_ACCOUNT_TEXT = "MACE: {script} keeps the account line already in it or in its copy, {account}: used as written{setting}."
OWN_ACCOUNT_SETTING = "; [slurm] account ({setting}) does not replace a line that is already there"
# The account line of MACE's own 1.1.4-1.1.6 templates, by its exact form (no name in the product):
# submitcrystal23.sh "echo '#SBATCH -A <name> # or general' >> $1.sh " (v1.1.4:12, v1.1.5:20, v1.1.6:20) and
# submit_prop.sh "echo '#SBATCH -A <name>' >> $1.sh" (v1.1.4:13, v1.1.5:21, v1.1.6:21). A copy of either in a
# 1.1.x workflow's workflow_scripts/ is MACE's line, not the user's: legacy_copy_account resolves it now. MACE 1.2.0
# writes a plan's account into its own copies in the second form too (set_account_line), so the rule applies only to
# a copy without ACCOUNT_MARKER whose plan records no account (every 1.1.x plan of a member: 1.1.x kept the built-in
# account implicit).
TEMPLATE_11X_ACCOUNT_RE = re.compile(r"^echo '#SBATCH -A [A-Za-z0-9._-]{1,64}( # or general)?' >> \$1\.sh *$")
LEGACY_UNKNOWN_TEXT = ("MACE: {script} holds the account line of MACE 1.1.x's own template, which is MACE's and not "
                       "yours; no account is set and your SLURM default account cannot be read here, so this step's "
                       "job script carries no #SBATCH -A and SLURM charges your default account (to name one: mace "
                       "site set slurm.account <name>).")


def legacy_account(site: "Site", env: Optional[Dict[str, str]] = None) -> Tuple[Optional[str], str]:
    """(account or None for no line, how) for a step of a workflow whose plan records no account (1.1.x), round 206
    "25 a1": the account set (MACE_SLURM_ACCOUNT, [slurm] account; "" = no line): "set"; on a PBS site resolve's
    rule: "pbs"; else the user's SLURM default account, read as account_label names it (account_entry: the record,
    else sacctmgr): "default"; else None: "unknown". Never SLURM_JOB_ACCOUNT: inside such a workflow's callback
    that is the parent job's charge, which the same 1.1.x line chose (V1-P456-late finding 1)."""
    env = dict(os.environ if env is None else env)
    if site.sources.get("account", "built-in") != "built-in" or site.account is not None:
        return site.account, "set"
    if pbs_site(site, env):
        return resolve_account(site, env)[0], "pbs"
    entry = account_entry(site, env)
    dflt = entry.get("default") if entry and entry.get("readable") else None
    if dflt and ACCOUNT_RE.fullmatch(dflt):
        return dflt, "default"
    return None, "unknown"


def plan_records_account(plan: Optional[Dict[str, Any]]) -> bool:
    """A workflow plan names its steps' account: a step's resources hold ``account_source`` (every 1.2.0 plan) or
    an account name (a 1.1.x plan of a user who had set one). A 1.1.x plan of a member holds neither."""
    def found(node: Any) -> bool:
        if isinstance(node, dict):
            if "account_source" in node or (isinstance(node.get("account"), str) and node.get("account")):
                return True
            return any(found(v) for v in node.values())
        return isinstance(node, list) and any(found(v) for v in node)
    return found((plan or {}).get("step_configurations") if isinstance(plan, dict) else None)


def legacy_copy_account(text: str, env: Optional[Dict[str, str]] = None, out=print, plan: Any = None,
                        script: str = "this workflow's job-script copy") -> str:
    """A 1.1.4-1.1.6 generator copy (``workflow_scripts/``) as the workflow's callback uses it: its account line in
    the 1.1.x template's own form (TEMPLATE_11X_ACCOUNT_RE) was written by MACE, so it is resolved now by
    legacy_account (the account set, else the user's SLURM default account, never the parent job's charge; with
    neither, no line and one sentence in the run log). Left as written: a copy carrying ACCOUNT_MARKER (made by
    1.2.0), a copy whose workflow ``plan`` (the plan, or a callable that loads it when needed) records an account
    (the plan wins), any other account line (a user's edit that changed its form, said by say_script_account), a
    PBS site, settings that cannot be read."""
    lines = text.split("\n")
    hits = [i for i, l in enumerate(lines) if TEMPLATE_11X_ACCOUNT_RE.match(l)]
    if not hits:
        return text
    if any(l.rstrip() == ACCOUNT_MARKER for l in lines) or plan_records_account(plan() if callable(plan) else plan):
        for i in hits:                    # the plan's account, written into the copy by MACE: not "its own"
            chosen_account(re.match(r"echo '#SBATCH -A ([A-Za-z0-9._-]+)", lines[i]).group(1))
        return text
    env = dict(os.environ if env is None else env)
    try:
        conf = load(env)
        if pbs_site(conf, env):
            return text
        acct, how = legacy_account(conf, env)
    except SiteConfigError:
        return text
    for i in reversed(hits):
        del lines[i]
    if acct:
        lines.insert(hits[0], f"echo '#SBATCH -A {acct}' >> $1.sh")
        chosen_account(acct)
    elif how == "unknown":
        say_once(LEGACY_UNKNOWN_TEXT.format(script=script), out)
    return "\n".join(lines)
_SCRIPT_ACCOUNT_RE = re.compile(r"^#(?:SBATCH\s+(?:-A\s*|--account[=\s]\s*)|PBS\s+(?:-A\s+|-P\s+|-W\s+group_list=))"
                                r"([A-Za-z0-9._-]{1,64})\s*(?:#.*)?$")


def chosen_account(name: Optional[str]) -> None:
    """Record an account MACE itself writes into a job script in this process (see say_script_account)."""
    if name:
        _CHOSEN_ACCOUNTS.add(name)


def script_account(text: str) -> Optional[str]:
    """The account a job script's own header line names (#SBATCH -A / --account, #PBS -A / -P / -W group_list=),
    or None."""
    for line in text.splitlines():
        m = _SCRIPT_ACCOUNT_RE.match(line.strip())
        if m:
            return m.group(1)
    return None


def say_script_account(script, env: Optional[Dict[str, str]] = None, out=print) -> None:
    """The account words for one job script MACE uses (it wrote or reuses it, or submits it), once per process for
    each text: a script naming an account that is neither the settings' nor one MACE chose here: "MACE: m.sh names
    its own account, grp_z: used as written" (and that a set account applies only to scripts MACE writes); a
    script without one: the pending note resolve left (NOTE_SEVERAL, PBS's "no account line"). A script that
    cannot be read or is not text: no sentence (the submit goes on). Never raises."""
    try:
        path = Path(script)
        data = path.read_bytes()
        if b"\0" in data:
            return
        text = data.decode("utf-8")
    except (OSError, UnicodeDecodeError, TypeError, ValueError):
        return
    try:
        acct = script_account(text)
        if acct is None:
            if _PENDING_ACCOUNT_NOTE:
                note, note_out = _PENDING_ACCOUNT_NOTE
                say_once(note, note_out or out)
            return
        if acct in _CHOSEN_ACCOUNTS:
            return
        env = dict(os.environ if env is None else env)
        try:
            conf = load(env)
            resolved, status, _ = resolve_account(conf, env)
        except SiteConfigError:
            resolved, status = None, ""
        if acct == resolved:
            return
        setting = OWN_ACCOUNT_SETTING.format(setting=resolved) if resolved and status == "set" else ""
        say_once(OWN_ACCOUNT_TEXT.format(script=path.name, account=acct, setting=setting), out)
    except Exception:     # boundary: a note never stops a submit
        return


def tui_account_answer(choice: Dict[str, Any], default: Optional[str], indent: str = "  ", inp=None,
                       out=print, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """The -i and planner Account answer where MACE asks (``choice``: account_question's): the accounts listed
    above it, the proposal preselected, a number or a name chooses, none is no line; the answer is stored when the
    user confirms "Remember this for every job here?" (Enter = yes). The account the job gets (None: no line)."""
    inp = inp or input
    names = [a["name"] for a in choice["accounts"]]
    out(f"{indent}You have more than one SLURM account here:")
    for row in _choice_rows(choice, indent + "  "):
        out(row)
    answer = inp(f"{indent}Account [{names[0]}] (a number, a name, or none: no account line): ").strip()
    if not answer:
        value = names[0]
    elif answer.lower() == "none":
        value = None
    elif answer.isdigit() and 1 <= int(answer) <= len(names):
        value = names[int(answer) - 1]
    else:
        value = answer
    if value is not None and not ACCOUNT_RE.fullmatch(value):
        out(f"{indent}{value!r} is not an account name; the job scripts get {account_label(default)}.")
        return default
    keep = inp(f"{indent}{ASK_REMEMBER}").strip().lower()
    if keep in ("", "y", "yes"):
        remember_account(value or "", env, lambda t: out(f"{indent}{t}"))
    return value


def _parse_submit_limit(text: str, user: str, account: Optional[str]) -> Optional[int]:
    try:
        from mace.submission.job_array import parse_submit_slots
    except ImportError:          # pragma: no cover - imported as a bare module
        import importlib.util as _ilu
        spec = _ilu.spec_from_file_location("mace_job_array", SUBMISSION_DIR / "job_array.py")
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        parse_submit_slots = mod.parse_submit_slots
    slots = parse_submit_slots(text, user, account)
    return slots[0] if slots and slots[0] > 0 else None


def submit_limit(account: Optional[str], env: Optional[Dict[str, str]] = None, refresh: bool = False) -> Optional[int]:
    """This user's MaxSubmitJobs for ``account`` (its default association
    when None) from ``scontrol show assoc_mgr`` (cached a day), or None (also where SLURM is not the backend in
    use: slurm_in_use)."""
    import shutil
    env = dict(os.environ if env is None else env)
    if not slurm_in_use(env=env):
        return None
    user = _user(env)
    exe = shutil.which("scontrol", path=env.get("PATH"))
    key = json.dumps(["SLURM-maxsubmit", user, account or "", exe or ""])
    if not refresh:
        if key in _SLURM_MEMO:
            return _SLURM_MEMO[key]
        hit = _slurm_cached(key, env)
        if hit and isinstance(hit.get("limit"), int):
            _SLURM_MEMO[key] = hit["limit"]
            return hit["limit"]
    limit = None
    if exe and user:
        argv = [exe, "show", "assoc_mgr", f"users={user}", "flags=assoc"]
        if account:
            argv.insert(4, f"accounts={account}")
        r = _slurm_run(argv, env)
        if r is not None and r.returncode == 0:
            limit = _parse_submit_limit(r.stdout, user, account)
    if limit is not None:
        envmodules.cache_put(key, {"limit": limit, "name": "SLURM"}, env)
    _SLURM_MEMO[key] = limit
    return limit


def resolve_account(site: Site, env: Optional[Dict[str, str]] = None) -> Tuple[Optional[str], str, str]:
    """(account or None for no -A line, status, note): the first that exists of (brief section 8.3) the job's own
    value (a caller's site.account), MACE_SLURM_ACCOUNT, [slurm] account (user file, group files, /etc/mace; ""
    = no line): status "set"; inside a running job SLURM_JOB_ACCOUNT, the account the job is charged to: "job";
    else no line. Detection never writes a name: it gives the note and the names in summaries. With nothing set
    on SLURM: "several" (more than one account: NOTE_SEVERAL), "default" (one account, or detection off: SLURM
    charges the default account), "unreadable" (accounting cannot be read here: its note), "no slurm" (a
    workstation, the local queue). A PBS site: [scheduler] pbs_account_default's name, or no line."""
    env = dict(os.environ if env is None else env)
    if site.sources.get("account", "built-in") != "built-in" or site.account is not None:
        return site.account, "set", ""
    if pbs_site(site, env):
        # PBS: nothing built in is written; [scheduler] pbs_account_default may name one (an invalid value is
        # refused where the script is written: scheduler/pbs.py)
        try:
            name, why = pbs_default_account(site, env)
        except SiteConfigError:
            name, why = None, ""
        if name:
            return name, "pbs_account_default", ""
        return None, "not written", PBS_NO_ACCOUNT_NOTE.format(why=why)
    job = env.get("SLURM_JOB_ACCOUNT") or ""
    if env.get("SLURM_JOB_ID") and ACCOUNT_RE.fullmatch(job):     # a callback: the parent's own charge (CRT m4)
        return job, "job", ""
    if not any(slurm_here(t, env) for t in SLURM_CLIENTS) or _backend_name(site, env) != "slurm":
        return None, "no slurm", ""
    entry = account_entry(site, env)
    if entry is None:                                              # detection off: nothing read, nothing said
        return None, "default", ""
    if not entry.get("readable"):
        where = config_path(env) or "~/.config/mace/site.toml"
        return None, "unreadable", (f"MACE: SLURM accounting cannot be read here, so job scripts get "
                                    f"{NO_ACCOUNT_TEXT} ([slurm] account in {where}).")
    if len(entry.get("accounts") or []) > 1:
        dflt = entry.get("default")
        return None, "several", NOTE_SEVERAL.format(accounts=", ".join(entry["accounts"]),
                                                    default=f" ({dflt})" if dflt else "")
    return None, "default", ""


def _python_cache_key(mods: List[str], env: Dict[str, str]) -> str:
    return envmodules.cache_key("PYTHON", mods, env.get("BASH_ENV") or "", env=env)


def resolve_python(site: Site, env: Optional[Dict[str, str]] = None) -> Tuple[Optional[str], str, str]:
    """(executable or None, status, note): None keeps the Python module lines
    (a user's own list, or the built-in ones where they load or where there
    is no module system); otherwise the Python that runs MACE, which the job
    script then calls for its completion step."""
    env = dict(os.environ if env is None else env)
    mods = list(site.python)
    if site.sources.get("python", "built-in") != "built-in" or mods != DEFAULTS["python"]:
        return None, "set", ""
    if envmodules.module_system(env) is None:
        return None, "unchecked", ""
    if msu_hpcc(env):
        # their own cluster: they load on its compute and dev nodes, even
        # where this node (the gateway) serves no modules
        return None, "MSU HPCC", ""
    if env.get("SLURM_JOB_ID"):                  # a callback: what the job itself loaded, never a probe
        loaded = [m for m in (env.get("LOADEDMODULES") or "").split(":") if m]
        if all(m in loaded for m in mods):
            return None, "inherited", ""
        ok = False
    else:
        key = _python_cache_key(mods, env)
        hit = _slurm_cached(key, env) if key not in _SLURM_MEMO else {"ok": _SLURM_MEMO[key]}
        if hit and isinstance(hit.get("ok"), bool):
            ok = hit["ok"]
        else:
            ok = envmodules.load_modules_env(mods, env, purge=True) is not None
            envmodules.cache_put(key, {"ok": ok, "name": "PYTHON"}, env)
        _SLURM_MEMO[key] = ok
        if ok:
            return None, "loads here", ""
    exe = os.path.abspath(sys.executable or "")
    if not SAFE_EXE_RE.fullmatch(exe):
        return None, "kept", (f"MACE: the built-in Python modules do not load here and the Python that runs MACE "
                              f"({exe}) cannot be written into a job script; set [modules] python in site.toml")
    note = (f"MACE: the built-in Python modules do not load here; the job scripts run their completion step "
            f"with the Python that runs MACE ({exe}). To load your cluster's Python module instead, "
            "set [modules] python in site.toml.")
    return exe, "this Python", note


def default_reserve(limit: int) -> int:
    """The queue slots MACE leaves free when [queue] reserve is not set: 100
    (a 1000-job limit or more), else a tenth of the limit (at least one)."""
    return 100 if limit >= 1000 else max(1, limit // 10)


def queue_from_limit(limit: int, reserve: Optional[int] = None) -> Tuple[int, int]:
    """(max_jobs, reserve) of the completion callback for a MaxSubmitJobs:
    max_jobs is the limit itself and the callback keeps max_jobs - reserve
    jobs queued (the reserve is counted once). When that is the built-in
    budget (900), the templates' own numbers (950, 50) say the same, and
    the job scripts keep every byte."""
    rs = min(default_reserve(limit) if reserve is None else reserve, max(0, limit - 1))
    if limit - rs == DEFAULTS["max_jobs"] - DEFAULTS["reserve"]:
        return DEFAULTS["max_jobs"], DEFAULTS["reserve"]
    return limit, rs


def resolve_queue(site: Site, account: Optional[str], env: Optional[Dict[str, str]] = None) -> Tuple[int, int, str]:
    """(max_jobs, reserve, source) of the completion callback, which keeps
    max_jobs - reserve jobs queued: [queue] budget (budget + reserve), the
    user's own max_jobs/reserve (site.toml, a group file), else the user's
    MaxSubmitJobs and the reserve, else the built-in."""
    limit = None
    if site.queue_budget is not None:
        if site.is_set("reserve"):
            rs = site.reserve
        else:
            limit = submit_limit(account, env)
            rs = default_reserve(limit) if limit else default_reserve(site.queue_budget + 100)
        src = site.sources.get("queue_budget")
        return site.queue_budget + rs, rs, ("site.toml" if src == "site.toml" else "group")
    if site.is_set("max_jobs"):
        return site.max_jobs, site.reserve, ("site.toml" if "site.toml" in (site.sources.get("max_jobs"),
                                                                           site.sources.get("reserve")) else "group")
    limit = site.queue_limit or submit_limit(account, env)
    if limit is None or limit < 2:
        if site.is_set("reserve"):
            return site.max_jobs, site.reserve, ("site.toml" if site.sources.get("reserve") == "site.toml"
                                                 else "group")
        return site.max_jobs, site.reserve, "built-in"
    mj, rs = queue_from_limit(limit, site.reserve if site.is_set("reserve") else None)
    return mj, rs, f"MaxSubmitJobs {limit}"


def clamp_queue(max_jobs: int, reserve: int, account: Optional[str], env: Optional[Dict[str, str]] = None
                ) -> Tuple[int, int, str]:
    """(max_jobs, reserve, note): lowered to this user's MaxSubmitJobs when
    max_jobs exceeds it (the callback keeps max_jobs - reserve queued, so
    the reserve is not added again); never raised. Unknown limit: unchanged."""
    try:
        limit = submit_limit(account, env)
    except Exception:
        limit = None
    if limit is None or limit < 2 or max_jobs <= limit:
        return max_jobs, reserve, ""
    mj, rs = queue_from_limit(limit, reserve)
    return mj, rs, (f"MACE: your SLURM MaxSubmitJobs is {limit}; the workflow keeps at most {mj - rs} jobs queued "
                    f"with {rs} slots in reserve (not {max_jobs - reserve}).")


def parse_walltime(value: str) -> Optional[int]:
    """SLURM time string to seconds; None for UNLIMITED or unparseable."""
    value = (value or "").strip()
    if not value or value.upper() in ("UNLIMITED", "INFINITE", "NONE", "N/A"):
        return None
    days, _, rest = value.rpartition("-") if "-" in value else ("0", "", value)
    try:
        nums = [int(p) for p in rest.split(":")]
        days_n = int(days)
    except ValueError:
        return None
    if "-" in value:
        nums += [0] * (3 - len(nums))
        h, m, sec = nums[:3]
    elif len(nums) == 1:
        h, m, sec = 0, nums[0], 0
    elif len(nums) == 2:
        h, m, sec = 0, nums[0], nums[1]
    else:
        h, m, sec = nums[:3]
    return days_n * 86400 + h * 3600 + m * 60 + sec


def partition_limit(partition: Optional[str], env: Optional[Dict[str, str]] = None,
                    refresh: bool = False) -> Tuple[Optional[int], Optional[str]]:
    """(MaxTime in seconds, partition name) of ``partition`` (a comma list:
    the longest of them) or, for None, of the cluster's default partition,
    from ``scontrol show partition`` (cached a day); (None, None) when SLURM
    does not say or sets no limit, or SLURM is not the backend in use (slurm_in_use)."""
    import shutil
    env = dict(os.environ if env is None else env)
    if not slurm_in_use(env=env):
        return None, None
    exe = shutil.which("scontrol", path=env.get("PATH"))
    key = json.dumps(["SLURM-maxtime", partition or "", exe or ""])
    if not refresh:
        if key in _SLURM_MEMO:
            return tuple(_SLURM_MEMO[key])
        hit = _slurm_cached(key, env)
        if hit and isinstance(hit.get("limit"), int):
            _SLURM_MEMO[key] = (hit["limit"], hit.get("partition"))
            return hit["limit"], hit.get("partition")
    found: Tuple[Optional[int], Optional[str]] = (None, None)
    if exe:
        r = _slurm_run([exe, "show", "partition", "-a", "-o"], env)
        if r is not None and r.returncode == 0:
            parts = {}
            default = None
            for line in r.stdout.splitlines():
                name = re.search(r"\bPartitionName=(\S+)", line)
                if not name:
                    continue
                mt = re.search(r"\bMaxTime=(\S+)", line)
                parts[name.group(1)] = parse_walltime(mt.group(1)) if mt else None
                if re.search(r"\bDefault=YES\b", line):
                    default = name.group(1)
            wanted = partition.split(",") if partition else ([default] if default else [])
            limits = [(parts.get(p), p) for p in wanted if p in parts]
            if limits and all(l is not None for l, _ in limits):
                found = max(limits, key=lambda t: t[0])
    if found[0] is not None:
        envmodules.cache_put(key, {"limit": found[0], "partition": found[1], "name": "SLURM"}, env)
    _SLURM_MEMO[key] = found
    return found


def walltime_text(seconds: int) -> str:
    d, rem = divmod(int(seconds), 86400)
    h, rem = divmod(rem, 3600)
    m, sec = divmod(rem, 60)
    return f"{d}-{h:02d}:{m:02d}:{sec:02d}"


def resolve_limit(site: Site, env: Optional[Dict[str, str]] = None) -> Tuple[Optional[int], Optional[str]]:
    """(MaxTime in seconds, partition) of the partition ``site``'s jobs go to,
    kept on ``site``: ``max_time`` always, ``walltime_cap`` when it is below
    the templates' 7 days (their own -t line then asks for it). Not on MSU
    HPCC: a submit plugin routes its jobs by walltime, so its default
    partition's MaxTime is not the limit (recovery/slurm_limits.py)."""
    env = dict(os.environ if env is None else env)
    cap, part = (None, None) if msu_hpcc(env) else partition_limit(site.partition, env)
    site.max_time, site.cap_partition = cap, part
    site.walltime_cap = cap if cap is not None and cap < WALLTIME_LINES["scf"][2] else None
    return cap, part


def load_resolved(env: Optional[Dict[str, str]] = None) -> Site:
    """``load()`` with the partition's MaxTime resolved (resolve_limit): the
    site the resource editors overlay (-i, --exclude-*, the planner, the
    quick-start), so a folder's or a suggested walltime stays below MaxTime.
    SiteConfigError as load()."""
    s = load(env)
    resolve_limit(s, env)
    return s


def resolve(site: Site, env: Optional[Dict[str, str]] = None, out=print) -> Site:
    """``site`` with the built-in values checked against this cluster
    (account, Python modules, queue limits); each change is said once."""
    env = dict(os.environ if env is None else env)
    acct, a_status, a_note = resolve_account(site, env)
    site.account = acct
    exe, p_status, p_note = resolve_python(site, env)
    site.python_executable = exe
    mj, rs, q_source = resolve_queue(site, acct, env)
    site.max_jobs, site.reserve = mj, rs
    cap, part = resolve_limit(site, env)
    w_note = ""
    if site.folder_path and (site.folder_walltime or any(v == "folder" for v in site.sources.values())):
        say_once(f"MACE: job settings from {site.folder_path} ([submit]; mace site shows them)", out)
    if site.walltime_cap:
        w_note = (f"MACE: partition {part} allows at most {walltime_text(cap)}; job scripts whose default "
                  f"walltime is longer ask for {walltime_text(cap)}.")
    site.checks = {"account": a_status, "python": p_status, "queue": q_source,
                   "walltime_cap": walltime_text(cap) if cap is not None else None}
    site.notes = [n for n in (a_note, p_note, w_note) if n]
    for n in site.notes:
        if n == a_note and a_status in DEFERRED_ACCOUNT_STATUS:
            # "no account line" is true only of a script without one: said by say_script_account when a job
            # script is used (written or reused), not up front
            _PENDING_ACCOUNT_NOTE[:] = [n, out]
            continue
        say_once(n, out)
    return site


def default_walltime(kind: str, default: str, env: Optional[Dict[str, str]] = None, out=print) -> str:
    """``default`` (the template's walltime for ``kind``), or the partition's
    MaxTime when that is shorter - what the template's own -t line becomes
    (customize_generator_text), for the job scripts `mace submit -i`,
    --walltime and --exclude-* write with a literal -t line."""
    try:
        site = load(env)
    except SiteConfigError:
        return default
    resolve(site, env, lambda t: out(f"  {t}"))
    want = parse_walltime(default)
    folder = site.folder_walltime.get(kind)
    if folder:
        want = folder
    if site.max_time and want and site.max_time < want:
        return walltime_text(site.max_time)
    return walltime_text(want) if folder else default


def walltime_over_limit(value: str, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """A warning when a walltime the user gave is longer than the partition
    allows (it is written as given: SLURM decides), else None."""
    secs = parse_walltime(value or "")
    if secs is None or msu_hpcc(env):     # MSU HPCC routes jobs by walltime (see resolve)
        return None
    try:
        site = load(env)
    except SiteConfigError:
        return None
    cap, part = partition_limit(site.partition, env)
    if cap is None or secs <= cap:
        return None
    return (f"Warning: walltime {value} is longer than partition {part} allows ({walltime_text(cap)}); "
            f"written as given - SLURM may reject the job or leave it pending.")


def _inherited(site: Site, env: Dict[str, str], parent_module: Optional[str]) -> Resolution:
    job = env.get("SLURM_JOB_ID", "")
    loaded = [m for m in (env.get("LOADEDMODULES") or "").split(":") if m]
    crys = [i for i, m in enumerate(loaded) if is_crystal_module(m)]
    if crys:
        i = crys[-1]
        before = [m for m in loaded[:i] if m in site.crystal[:-1]]
        return Resolution(before + [loaded[i]], f"inherited from job {job}")
    if parent_module and MODULE_RE.fullmatch(parent_module):
        return Resolution([m for m in site.crystal[:-1]] + [parent_module], "recorded by the parent calculation")
    return Resolution(list(site.crystal), "inside a SLURM job: not checked")


def crystal_module(env: Optional[Dict[str, str]] = None, site: Optional[Site] = None,
                   parent_module: Optional[str] = None, refresh: bool = False) -> Resolution:
    """The CRYSTAL module (list) the job scripts load, and why (see the module docstring)."""
    env = dict(os.environ if env is None else env)
    site = load(env) if site is None else site
    if site.crystal_bin_dir and not site.pin and not site.is_set("crystal"):
        # CRYSTAL from a directory, no module: nothing to probe
        return Resolution([], "bin_dir", f"CRYSTAL from {site.crystal_bin_dir} ([crystal] bin_dir)")
    binaries = site.binaries()
    if env.get("SLURM_JOB_ID") and not site.pin:          # a completion callback: never a probe
        if site.pin_none:
            return Resolution(list(DEFAULTS["crystal"]), "MACE_CRYSTAL_MODULE=none")
        return _inherited(site, env, parent_module)
    if site.pin:
        return Resolution(list(site.pin), "MACE_CRYSTAL_MODULE (pinned, not checked)")
    if site.pin_none:
        return Resolution(list(DEFAULTS["crystal"]), "MACE_CRYSTAL_MODULE=none")
    preferred = list(site.crystal)
    pref_source = {"site.toml": "site.toml", "group": "group"}.get(site.sources.get("crystal", ""), "default")
    if envmodules.module_system(env) is None:
        return Resolution(preferred, "unchecked")
    lo, hi = site.window
    memo_key = envmodules.cache_key("CRYSTAL", preferred, lo, hi, *([] if binaries == BINARIES else list(binaries)),
                                    env=env)
    if not refresh and memo_key in _MEMO:
        return _MEMO[memo_key]
    hit = None if refresh else envmodules.cache_get(memo_key, env, binaries)
    if hit:
        res = Resolution(list(hit["modules"]), hit["source"], hit.get("note", ""), [tuple(r) for r in hit.get("rejected", [])],
                         hit.get("root"), bool(hit.get("root_from_path")), hit.get("probed_at"))
        _MEMO[memo_key] = res
        return res
    host = _hostname(env)
    now = time.time()
    ok, root, from_path, why = envmodules.qualify(preferred, binaries, env)
    rejected: List[Tuple[str, str]] = []
    if ok:
        res = Resolution(preferred, pref_source, "", [], root, from_path, now)
    else:
        rejected.append((preferred[-1], why))
        # CRYSTAL/..., else a lower-case crystal/... (hand-written modulefiles)
        found = envmodules.candidates("CRYSTAL", env) or envmodules.avail_listing("crystal", env)
        names = [n for n in found if n != preferred[-1]]
        inside = [n for n in names if lo <= (envmodules.version_key(n) or (-1,))[0] <= hi]
        outside = [n for n in names if n not in inside]
        for n in outside:
            major = (envmodules.version_key(n) or ("?",))[0]
            rejected.append((n, f"major {major} outside {lo}..{hi}: set [modules] crystal_maximum to allow it"))
        res = None
        for n in envmodules.rank_candidates(inside, preferred[-1]):
            mods = preferred[:-1] + [n]
            q_ok, q_root, q_from, q_why = envmodules.qualify(mods, binaries, env)
            if q_ok:
                res = Resolution(mods, "discovered",
                                 f"{preferred[-1]} does not load on {host}; using {n} (best CRYSTAL "
                                 f"{lo if lo == hi else f'{lo}-{hi}'}.x module here with {binaries[0]} and {binaries[1]})",
                                 rejected, q_root, q_from, now)
                break
            rejected.append((n, q_why))
        if res is None:
            other = None
            for n in envmodules.rank_candidates(outside, preferred[-1])[:1]:
                if envmodules.qualify(preferred[:-1] + [n], binaries, env)[0]:
                    other = n
            note = (f"No CRYSTAL {lo if lo == hi else f'{lo}-{hi}'}.x module loads on {host} (this may be a login "
                    f"node); job scripts keep {preferred[-1]}")
            if other:
                note += (f". {other} loads here; MACE does not switch major versions on its own: set "
                         f"[modules] crystal_maximum = {envmodules.version_key(other)[0]} or [modules] crystal to use it")
            res = Resolution(preferred, "not found here", note, rejected, None, False, now, other)
    if res.source in ("default", "site.toml", "group", "discovered"):
        envmodules.cache_put(memo_key, {"modules": res.modules, "source": res.source, "note": res.note,
                                        "rejected": [list(r) for r in res.rejected], "root": res.root,
                                        "root_from_path": res.root_from_path, "probed_at": res.probed_at,
                                        "name": "CRYSTAL"}, env)
    _MEMO[memo_key] = res
    return res


def forget_crystal_cache(module: Optional[str] = None, env: Optional[Dict[str, str]] = None) -> int:
    """Drop the cached CRYSTAL resolutions (those that chose ``module``, or all); a file edit only."""
    _MEMO.clear()
    return envmodules.cache_forget(lambda k, v: isinstance(v, dict) and v.get("name") == "CRYSTAL"
                                   and (module is None or module in (v.get("modules") or [])), env)


MISSING_BINARY_RE = re.compile(r"bin/(Pcrystal|Pproperties): No such file or directory")


def missing_binary_re(site: Optional[Site] = None) -> "re.Pattern":
    """What a job's .out says when its CRYSTAL executable is missing, for this
    site's executable names and [crystal] bin_dir."""
    if site is None or (site.binaries() == BINARIES and not site.crystal_bin_dir):
        return MISSING_BINARY_RE
    where = "bin/" if not site.crystal_bin_dir else f"(?:bin/|{re.escape(site.crystal_bin_dir)}/)"
    names = "|".join(re.escape(n) for n in site.binaries())
    return re.compile(f"{where}({names}): No such file or directory")


# ------------------------------------------------------------------ rewrite
def launch_block(kind: str, site: Site) -> Optional[List[str]]:
    """The lines that start CRYSTAL in a ``kind`` job script for this site's
    [mpi], [crystal] and cpus_per_task, or None for the template's own line.
    Under srun, `mace run` (no SLURM step to srun into) keeps mpirun."""
    cpt = site.resources_set(kind).get("cpus_per_task", 1)
    name = site.crystal_exe[kind]
    exe = f"{site.crystal_bin_dir}/{name}" if site.crystal_bin_dir else f"$EBROOTCRYSTAL/bin/{name}"
    default_exe = f"$EBROOTCRYSTAL/bin/{dict(scf=BINARIES[0], prop=BINARIES[1])[kind]}"
    if site.launcher == "mpirun" and not site.mpi_env and cpt <= 1 and exe == default_exe:
        return None
    out = [LAUNCH_COMMENT]
    out += [f"export {item}" for item in site.mpi_env]
    if cpt > 1:
        out.append("export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK")
    mpirun = f'I_MPI_HYDRA_BOOTSTRAP="ssh" mpirun -n "$SLURM_NTASKS" "{exe}" 2>&1 >& "$DIR/${{JOB}}.out"'
    if site.launcher == "mpirun":
        out.append(mpirun)
    else:
        srun = ("srun" + (f" --mpi={site.srun_mpi}" if site.srun_mpi else "")
                + (' -c "$SLURM_CPUS_PER_TASK"' if cpt > 1 else "") + f' "{exe}" 2>&1 >& "$DIR/${{JOB}}.out"')
        out += ['if [ -n "$MACE_LOCAL_RUN" ] && [ -z "$SLURM_JOB_ID" ]; then', "  " + mpirun,
                "else", "  " + srun, "fi"]
    return out


LAUNCH_COMMENT = "# MACE: CRYSTAL started as the site settings say ([mpi], [crystal])"


def _scratch_shell(value: str) -> str:
    """[paths] scratch as the job script writes it: $USER is $MACE_USER there."""
    return value.replace("${USER}", "${MACE_USER}").replace("$USER", "$MACE_USER")


NO_FALLBACK_LINE = '# MACE: no fallback scratch directory ([paths] scratch_fallback = "")'


def fallback_guard(value: str) -> List[str]:
    """[paths] scratch_fallback as the scratch guard's two lines (the template's own form, SCRATCH_LINES)."""
    v = _scratch_shell(value)
    test = '[ -n "$MACE_USER" ] && ' if "MACE_USER" in v else ""
    return [f'if {test}[ -d "{v}" ]; then', f'  MACE_SCRATCH_TRY+=("$(readlink -f "{v}")$MACE_SCRATCH_SUFFIX")']


def fallback_scratch(site: Optional["Site"] = None, env: Optional[Dict[str, str]] = None,
                     user: Optional[str] = None) -> Optional[str]:
    """The directory the job scripts try after $SCRATCH and [paths] scratch, for this user: [paths]
    scratch_fallback (built-in DEFAULT_SCRATCH_FALLBACK) with $USER, $HOME and $SLURM_JOB_ID expanded; None
    when it is "" or names $USER and there is no user. Whether it exists here is the caller's question (the
    job script tries it only when it does). The one reader: mace run's claims, mace site check and the OPT
    restart call it."""
    env = dict(os.environ if env is None else env)
    value = (safe_load(env) if site is None else site).scratch_fallback
    if not value:
        return None
    user = _user(env) if user is None else user
    if not user and re.search(r"\$\{?USER\b", value):
        return None
    home = env.get("HOME") or os.path.expanduser("~")
    job = env.get("SLURM_JOB_ID", "")
    for tok, val in (("${SLURM_JOB_ID}", job), ("$SLURM_JOB_ID", job), ("${USER}", user), ("$USER", user),
                     ("${HOME}", home), ("$HOME", home)):
        value = value.replace(tok, val)
    return value


def code_backend(code: str):
    """The backend of a code other than ``TABLES_CODE`` (``mace.codes.get``): its job script lines come
    from it, never from a table keyed by its name."""
    from mace import codes
    return codes.get(code)


_CODE_SIZE_LINES = (("cpus_per_task", re.compile(r"^echo '#SBATCH --cpus-per-task=\d+' >> \$1\.sh$"),
                     "echo '#SBATCH --cpus-per-task={}' >> $1.sh"),
                    ("ntasks", re.compile(r"^echo '#SBATCH --ntasks=\d+' >> \$1\.sh$"),
                     "echo '#SBATCH --ntasks={}' >> $1.sh"),
                    ("nodes", re.compile(r"^echo '#SBATCH -N \d+' >> \$1\.sh$"), "echo '#SBATCH -N {}' >> $1.sh"))
_CODE_MEM_LINE = re.compile(r"^echo '#SBATCH --mem(-per-cpu)?=[0-9]+[KMGT]?' >> \$1\.sh$")
_CODE_TIME_LINE = re.compile(r"^time=(\S*)$")
_CODE_WALL_LINE = re.compile(r"^wall=(\S*)$")


def code_job_size(site: Site, backend, kind: str, calc_type: Optional[str] = None) -> Dict[str, Any]:
    """The job size and walltime of a ``kind`` job of ``backend``'s code for ``calc_type``: its
    ``default_resources`` (the CPUs per task from its ``OMP_NUM_THREADS``, e.g. [qe] threads), then
    the site's [resources] levels (``Site.code_resources``). The one rule for the job script header and
    the code's generation-time inputs."""
    rt = backend.runtime(site)
    b = backend.default_resources(kind, calc_type or "", None)
    builtin = {"ntasks": b.ntasks, "nodes": b.nodes, "cpus_per_task": b.cpus_per_task, "mem_form": b.mem_form,
               "mem": b.mem, "walltime": b.walltime}
    if rt.gpu_device is not None:                # a code with GPUs: [resources.<code>...] gpus
        builtin["gpus"] = b.gpus
    threads = str(rt.env.get("OMP_NUM_THREADS", ""))
    if threads.isdigit() and int(threads) >= 1:
        builtin["cpus_per_task"] = int(threads)
    return site.code_resources(rt.code, builtin, calc_type)


def code_job_lines(lines: List[str], kind: str, site: Site, backend, calc_type: Optional[str],
                   owned: Tuple[str, ...], changes: List[str], notes: List[str]) -> None:
    """Rewrite, in place, the lines of a generator of ``backend``'s code (contracts/QE.md Q14 "Site-layer
    changes") that depend on the site: its module lines (``runtime(site).modules`` for the built-in
    ones), its exported variables (``runtime(site).env``), the job size and walltime
    (``code_job_size``; ``owned`` lines left as written) and the launch line (``[mpi]``, the binary of
    ``runtime(site).binaries``): `mpirun -n "$SLURM_NTASKS" <binary> <arguments>`, the arguments kept."""
    rt, rt0 = backend.runtime(site), backend.runtime(Site())
    # modules
    if tuple(rt.modules) != tuple(rt0.modules):
        old = [f"module load {m}" for m in rt0.modules]
        new = [f"module load {m}" for m in rt.modules] \
            or [f"# MACE: no {rt.code} module ({rt.code} from [{rt.code}] bin_dir of the site settings)"]
        hits = [i for i in range(len(lines) - len(old) + 1)
                if [l.rstrip() for l in lines[i:i + len(old)]] == old] if old else []
        for i in reversed(hits):
            lines[i:i + len(old)] = new
        if hits:
            changes.append(f"{rt.code} modules " + (" ".join(rt.modules) or "(none)"))
        elif not all(any(l.rstrip() == n for l in lines) for n in new):
            notes.append(f"the {rt.code} module lines were not found; left as written")
    # exported variables (threads)
    for name, value in rt.env.items():
        before = rt0.env.get(name)
        if before is not None and value != before:
            hits = [i for i, l in enumerate(lines) if l.rstrip() == f"export {name}={before}"]
            for i in hits:
                lines[i] = f"export {name}={value}"
            if hits:
                changes.append(f"{name}={value}")
    # job size
    size = code_job_size(site, backend, kind, calc_type)
    done = []
    for key, pattern, fmt in _CODE_SIZE_LINES:
        if key in owned:
            continue
        for i, l in enumerate(lines):
            if pattern.match(l.rstrip()) and l.rstrip() != fmt.format(size[key]):
                lines[i] = fmt.format(size[key])
                done.append(fmt.format(size[key]).split("'")[1][len("#SBATCH "):])
    if "memory" not in owned and size.get("mem"):
        flag = "--mem" if size["mem_form"] == "mem" else "--mem-per-cpu"
        new_line = f"echo '#SBATCH {flag}={size['mem']}' >> $1.sh"
        for i, l in enumerate(lines):
            if _CODE_MEM_LINE.match(l.rstrip()) and l.rstrip() != new_line:
                lines[i] = new_line
                done.append(f"{flag}={size['mem']}")
    if done:
        changes.append("resources " + " ".join(done))
    # walltime: the generator's time=/wall= pair, as CRYSTAL's "as set" form
    wall = size.get("walltime")
    if wall and "walltime" not in owned:
        for i in range(len(lines) - 1):
            t, w = _CODE_TIME_LINE.match(lines[i].rstrip()), _CODE_WALL_LINE.match(lines[i + 1].rstrip())
            if t and w:
                if parse_walltime(t.group(1) + w.group(1)) != walltime_seconds(wall):
                    lines[i], lines[i + 1] = f"time={wall}", "wall="
                    changes.append(f"walltime {wall}")
                break
    # launch
    comment = f"# MACE: {rt.code} started as the site settings say ([mpi], [{rt.code}])"
    if comment in lines:
        return
    cpt = size.get("cpus_per_task", 1)
    for key, exe0 in rt0.binaries.items():
        prefix = f'mpirun -n "$SLURM_NTASKS" {exe0} '
        hits = [i for i, l in enumerate(lines) if l.startswith(prefix)]
        exe = rt.binaries.get(key, exe0)
        if not hits or (site.launcher == "mpirun" and not site.mpi_env and exe == exe0):
            continue
        x = exe if exe == exe0 else f'"{exe}"'
        for i in reversed(hits):
            rest = lines[i][len(prefix):]
            mpirun = f'mpirun -n "$SLURM_NTASKS" {x} {rest}'
            block = [comment] + [f"export {item}" for item in site.mpi_env]
            if site.launcher == "mpirun":
                block.append(mpirun)
            else:
                srun = ("srun" + (f" --mpi={site.srun_mpi}" if site.srun_mpi else "")
                        + (' -c "$SLURM_CPUS_PER_TASK"' if cpt > 1 else "") + f" {x} {rest}")
                block += ['if [ -n "$MACE_LOCAL_RUN" ] && [ -z "$SLURM_JOB_ID" ]; then', "  " + mpirun,
                          "else", "  " + srun, "fi"]
            lines[i:i + 1] = block
        changes.append(f"{rt.code} launch {site.launcher}"
                       + (f" --mpi={site.srun_mpi}" if site.launcher == "srun" and site.srun_mpi else ""))


def customize_generator_text(text: str, kind: str, site: Site, resolution: Optional[Resolution],
                             owned: Tuple[str, ...] = (), calc_type: Optional[str] = None,
                             auto: Optional[Dict[str, Any]] = None, *, code: str = TABLES_CODE
                             ) -> Tuple[str, List[str], List[str]]:
    """(text, changes, notes): the template ``text`` with this site's values
    in place of the default literals. Idempotent; a default literal that is
    missing (an edited template) is left alone with a note. ``owned`` names
    the job-size lines an editor wrote itself (``ntasks``, ``memory``,
    ``walltime``): they are left as written. ``calc_type`` (OPT, BAND, ...)
    adds its [resources.<TYPE>] table; ``auto`` a size-aware suggestion
    (resources_suggest.py) below the values someone set. ``code``: the code
    the generator belongs to; another code than CRYSTAL has its module,
    thread, job-size, walltime and launch lines from its backend
    (``code_job_lines``), the rest (account, partition, directives, purge,
    Python, scratch, queue limits) as CRYSTAL's."""
    lines = text.split("\n")
    changes: List[str] = []
    notes: List[str] = []
    backend = None if code == TABLES_CODE else code_backend(code)
    from mace.submission import scheduler
    slurm = scheduler.get("slurm")
    slurm.rewrite_directives(lines, kind=kind, site=site, node_features_on=backend is None, changes=changes,
                             notes=notes)
    # [resources]: the job size (the lines an editor wrote are its own)
    rset = site.resources_set(kind, calc_type, auto)
    lit = RESOURCE_LINES.get(kind, {}) if backend is None else {}
    if backend is not None:
        code_job_lines(lines, kind, site, backend, calc_type, owned, changes, notes)
    slurm.rewrite_job_size(lines, rset=rset, lit=lit, owned=owned, changes=changes)
    # [modules] purge = false
    if not site.module_purge:
        hits = [i for i, l in enumerate(lines) if l.rstrip() == PURGE_LINE]
        for i in hits:
            lines[i] = PURGE_COMMENT
        if hits:
            changes.append("no module purge")
    # [crystal] bin_dir without a module: no CRYSTAL module line
    if site.crystal_bin_dir and resolution is not None and not resolution.modules:
        hits = [i for i, l in enumerate(lines) if l.rstrip() == CRYSTAL_LINE]
        new = [f"# MACE: CRYSTAL from {site.crystal_bin_dir} ([crystal] bin_dir)"]
        if site.crystal_bin_dir.endswith("/bin") and len(site.crystal_bin_dir) > 4:
            new.append(f'export EBROOTCRYSTAL="{site.crystal_bin_dir[:-4]}"')
        for i in reversed(hits):
            lines[i:i + 1] = new
        if hits:
            changes.append(f"CRYSTAL from {site.crystal_bin_dir}")
    # CRYSTAL module
    if resolution is not None and resolution.modules and (
            resolution.modules != DEFAULTS["crystal"] or resolution.root_from_path
            or (resolution.source == "discovered" and resolution.note)):
        comment = "# MACE: " + resolution.note.replace("'", "") if resolution.source == "discovered" and resolution.note else None
        # a line already rewritten (its comment right above it) is left alone: rewriting is idempotent
        hits = [i for i, l in enumerate(lines) if l.rstrip() == CRYSTAL_LINE and not (i and comment and lines[i - 1] == comment)]
        if hits:
            new = []
            if comment:
                new.append(comment)
            new += [f"module load {m}" for m in resolution.modules]
            if resolution.root_from_path:
                new.append(ROOT_FROM_PATH_LINE)
            for i in reversed(hits):
                lines[i:i + 1] = new
            changes.append("CRYSTAL module " + " ".join(resolution.modules))
        elif not any(l.rstrip() == f"module load {resolution.module}" for l in lines) \
                and resolution.modules != DEFAULTS["crystal"]:
            notes.append(f"the {CRYSTAL_LINE} line was not found; left as written")
    # Python modules
    if site.python != DEFAULTS["python"]:
        idx = [i for i, l in enumerate(lines) if l.rstrip() in PYTHON_LINES]
        if idx:
            first = idx[0]
            for i in reversed(idx):
                del lines[i]
            for j, m in enumerate(site.python):
                lines.insert(first + j, f"module load {m}")
            changes.append("Python modules " + (" ".join(site.python) or "(none)"))
        elif not all(any(l.rstrip() == f"module load {m}" for l in lines) for m in site.python):
            notes.append("the Python module lines were not found; left as written")
    elif site.python_executable and SAFE_EXE_RE.fullmatch(site.python_executable):
        # the modules do not load here: the completion step's `python` is
        # the Python that runs MACE (resolve_python)
        func = PYTHON_FUNCTION.format(exe=site.python_executable)
        idx = [i for i, l in enumerate(lines) if l.rstrip() in PYTHON_LINES]
        if idx:
            first = idx[0]
            for i in reversed(idx):
                del lines[i]
            lines[first:first] = [PYTHON_COMMENT, func]
            changes.append(f"Python {site.python_executable}")
        elif func not in lines:
            notes.append("the Python module lines were not found; left as written")
    # [mpi] / [crystal] / cpus_per_task: how CRYSTAL is started
    block = launch_block(kind, site) if kind in LAUNCH_LINES and backend is None else None
    if block and LAUNCH_COMMENT not in lines:
        hits = [i for i, l in enumerate(lines) if l.rstrip() in (LAUNCH_LINES[kind], *OLDER_LAUNCH_LINES[kind])]
        for i in reversed(hits):
            lines[i:i + 1] = block
        if hits:
            changes.append(f"CRYSTAL launch {site.launcher}" + (f" --mpi={site.srun_mpi}" if site.launcher == "srun"
                                                                and site.srun_mpi else ""))
        else:
            notes.append("the CRYSTAL launch line was not found; left as written")
    # [paths] scratch: a candidate right after $SCRATCH
    if site.scratch:
        v = _scratch_shell(site.scratch)
        guard = [f'if [ -d "{v}" ]; then', f'  MACE_SCRATCH_TRY+=("$(readlink -f "{v}")$MACE_SCRATCH_SUFFIX")', "fi"]
        for i in range(len(lines) - 1):
            if lines[i].rstrip() == SCRATCH_LINES[0] and lines[i + 1].rstrip() == SCRATCH_LINES[1]:
                if lines[max(0, i - 3):i] != guard:
                    lines[i:i] = guard
                    changes.append(f"scratch {site.scratch}")
                break
    # [paths] scratch_fallback: another directory in the template's fallback guard, or ("") no fallback
    if site.scratch_fallback != DEFAULT_SCRATCH_FALLBACK:
        for i in range(len(lines) - 2):
            if lines[i].rstrip() == SCRATCH_LINES[0] and lines[i + 1].rstrip() == SCRATCH_LINES[1] \
                    and lines[i + 2].rstrip() == "fi":
                if site.scratch_fallback:
                    lines[i:i + 2] = fallback_guard(site.scratch_fallback)
                    changes.append(f"fallback scratch {site.scratch_fallback}")
                else:
                    lines[i:i + 3] = [NO_FALLBACK_LINE]
                    changes.append("no fallback scratch")
                # the template's comment list names, numbered from 1, the directories the written guard tries
                # (F456-134): the built-in directory's item names the one set in its place, or ("") goes and the
                # items after it move up (no apostrophe: the comment is inside the generator's echo '...')
                head = f"#   1. {DEFAULT_SCRATCH_FALLBACK} resolved"
                k = next((j for j in range(i) if lines[j].startswith(head)), None)
                if k is not None:
                    e = k + 1
                    while e < i and lines[e].startswith("#      "):
                        e += 1
                    if site.scratch_fallback:
                        lines[k:e] = [f"#   1. {site.scratch_fallback} resolved - the [paths] scratch_fallback "
                                      "directory of this site;"]
                    else:
                        del lines[k:e]
                        n = 1
                        for j in range(k, len(lines)):
                            if not lines[j].startswith("#"):
                                break
                            m = re.match(r"#   \d+\. ", lines[j])
                            if m:
                                lines[j] = f"#   {n}. " + lines[j][m.end():]
                                n += 1
                break
    # the default walltime someone set ([resources] walltime): written as set
    wl = WALLTIME_LINES.get(kind) if backend is None else None
    wall = site.walltime(kind, calc_type, auto)
    if wall and wl and "walltime" not in owned and walltime_seconds(wall) != wl[2]:
        for i in range(len(lines) - 1):
            if lines[i].rstrip() == wl[0] and lines[i + 1].rstrip() == wl[1]:
                lines[i], lines[i + 1] = f"time={wall}", "wall="        # timewall=$time$wall: as set
                changes.append(f"walltime {wall}")
                break
    # the default walltime, when the partition allows less (not one someone set)
    if not wall and site.walltime_cap and wl and site.walltime_cap < wl[2]:
        want = site.walltime_cap
        for i in range(len(lines) - 1):
            if lines[i].rstrip() == wl[0] and lines[i + 1].rstrip() == wl[1]:
                d, rest = walltime_text(want).split("-", 1)
                lines[i], lines[i + 1] = f"time={d}", f"wall=-{rest}"
                changes.append(f"walltime {walltime_text(want)}")
                break
    # the completion callback's queue limits
    queue = site.queue_text
    if queue != QUEUE_TEXT:
        hit = False
        for i, l in enumerate(lines):
            if QUEUE_TEXT in l:
                lines[i] = l.replace(QUEUE_TEXT, queue)
                hit = True
        if hit:
            changes.append(f"queue limits {queue}")
    # another backend's header (pbs: #PBS lines and the compatibility block), from the SLURM one written above
    sched = scheduler.render_backend(site)
    if sched.name != "slurm":
        sched.render_header(lines, kind=kind, site=site, changes=changes, notes=notes)
    return "\n".join(lines), changes, notes


PRELUDE_NAME = "prelude.sh"
PRELUDE_MARKER = "# MACE PRELUDE "
PRELUDE_SUB_RE = re.compile(r"@([A-Z_]+)@")


def prelude_path(generator=None, env: Optional[Dict[str, str]] = None) -> Path:
    """The shared prelude (contracts/QE.md Q14): next to ``generator``, else
    ``$MACE_HOME/mace/submission/prelude.sh``, else this install's."""
    env = os.environ if env is None else env
    candidates = [Path(generator).parent / PRELUDE_NAME] if generator else []
    if env.get("MACE_HOME"):
        candidates.append(Path(env["MACE_HOME"]) / "mace" / "submission" / PRELUDE_NAME)
    candidates.append(SUBMISSION_DIR / PRELUDE_NAME)
    return next((p for p in candidates if p.is_file()), candidates[-1])


def prelude_blocks(text: str) -> Dict[str, List[str]]:
    """The blocks of a prelude ``text``: name -> the lines between ``# BEGIN <name>`` and ``# END <name>``."""
    blocks: Dict[str, List[str]] = {}
    name = None
    for line in text.split("\n"):
        if name is None and line.startswith("# BEGIN "):
            name = line[len("# BEGIN "):].strip()
            blocks[name] = []
        elif name is not None and line == f"# END {name}":
            name = None
        elif name is not None:
            blocks[name].append(line)
    if name is not None:
        raise ValueError(f"the prelude block {name} has no # END {name} line")
    return blocks


def expand_prelude(text: str, generator=None, env: Optional[Dict[str, str]] = None) -> str:
    """The generator ``text`` with each ``# MACE PRELUDE <NAME> [KEY=value ...]`` line replaced by the
    prelude block NAME, each ``@KEY@`` in it by its value (contracts/QE.md Q14, X7). Done before the site
    settings are applied and before the generator runs; a text without marker lines (CRYSTAL's templates)
    comes back unchanged. Raises ValueError for an unknown block or a placeholder left without a value."""
    import shlex
    lines = text.split("\n")
    if not any(l.startswith(PRELUDE_MARKER) for l in lines):
        return text
    path = prelude_path(generator, env)
    try:
        blocks = prelude_blocks(path.read_text())
    except OSError as exc:
        raise ValueError(f"cannot read the job script prelude {path}: {exc}")
    out: List[str] = []
    for line in lines:
        if not line.startswith(PRELUDE_MARKER):
            out.append(line)
            continue
        words = shlex.split(line[len(PRELUDE_MARKER):])
        name, subs = words[0], dict(w.split("=", 1) for w in words[1:] if "=" in w)
        if name not in blocks:
            raise ValueError(f"{path} has no block {name}")
        block = [PRELUDE_SUB_RE.sub(lambda m: subs.get(m.group(1), m.group(0)), l) for l in blocks[name]]
        left = sorted({m for l in block for m in PRELUDE_SUB_RE.findall(l)})
        if left:
            raise ValueError(f"the prelude block {name} needs a value for {', '.join(left)}")
        out.extend(block)
    return "\n".join(out)


def is_shipped(path) -> Optional[str]:
    """'scf' / 'prop' when ``path`` is MACE's own template, else None."""
    try:
        real = Path(path).resolve()
    except OSError:
        return None
    for kind, t in TEMPLATES.items():
        if real == t.resolve():
            return kind
    return None


_SAID: set = set()


def say_once(text: str, out=print) -> None:
    """Print a site notice once per process (a batch generates many scripts)."""
    if text and text not in _SAID:
        _SAID.add(text)
        out(text)


def generator_for(path, kind: Optional[str] = None, work_dir=None, env: Optional[Dict[str, str]] = None,
                  parent_module: Optional[str] = None, out=print, calc_type: Optional[str] = None,
                  auto: Optional[Dict[str, Any]] = None):
    """(generator path, cleanup, resolution): ``path`` itself when it is not
    a shipped template or nothing changes; otherwise a rewritten copy
    ``.<stem>_site.<pid>.sh`` (``.<stem>_site_<type>.<pid>.sh`` for a
    calculation type with settings of its own, ``..._<type>_a<hash>...`` for
    a size-aware suggestion ``auto``; mode 0700) in ``work_dir``, removed by
    ``cleanup()``. Raises SiteConfigError on invalid settings."""
    path = Path(path)
    shipped = is_shipped(path)
    if shipped is None:
        return path, (lambda: None), None
    kind = kind or shipped
    env = dict(os.environ if env is None else env)
    site = load(env)
    res = crystal_module(env, site, parent_module)
    resolve(site, env, lambda t: out(f"  {t}"))
    text = path.read_text()
    new, changes, notes = customize_generator_text(text, kind, site, res, calc_type=calc_type, auto=auto)
    if res.source == "discovered" and res.note:
        say_once(f"  MACE: {res.note}", out)
    if new == text:
        return path, (lambda: None), res
    work = Path(work_dir) if work_dir else Path.cwd()
    ct = base_calc_type(calc_type)
    tag = f"_{re.sub(r'[^A-Za-z0-9]', '_', ct.lower())}" if ct and (ct in site.typed(kind) or auto) else ""
    if auto:
        tag += f"_a{auto_key(auto)}"
    target = work / f".{path.stem}_site{tag}.{os.getpid()}.sh"
    fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700)
    with os.fdopen(fd, "w") as fh:
        fh.write(new)

    def cleanup():
        try:
            target.unlink()
        except OSError:
            pass
    return target, cleanup, res


def customize_file_in_place(path, kind: str = "scf", env: Optional[Dict[str, str]] = None, out=print,
                            owned: Tuple[str, ...] = ("ntasks", "memory", "walltime"),
                            calc_type: Optional[str] = None, auto: Optional[Dict[str, Any]] = None):
    """Apply the site values to a temporary generator MACE wrote itself in
    this run (the ``-i``/walltime ``submitcrystal23_custom_<pid>.sh`` in its
    private temp folder): its location, and so its install pin, stay as
    they are. The ``owned`` lines
    (cores and memory) are the editor's: it already wrote the site's default
    or the user's answer there. Returns the resolution."""
    env = dict(os.environ if env is None else env)
    site = load(env)
    res = crystal_module(env, site)
    resolve(site, env, lambda t: out(f"  {t}"))
    p = Path(path)
    text = p.read_text()
    new, changes, notes = customize_generator_text(text, kind, site, res, owned=owned, calc_type=calc_type,
                                                   auto=auto)
    if res.source == "discovered" and res.note:
        say_once(f"  MACE: {res.note}", out)
    if new != text:
        p.write_text(new)
    return res


def invalid_account_hint(text: str, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """The one-line hint for sbatch's invalid-account error, else None."""
    if INVALID_ACCOUNT_TEXT.lower() not in (text or "").lower():
        return None
    path = config_path(env) or "~/.config/mace/site.toml"
    return (f"Set your cluster account in {path} ([slurm] account) or with MACE_SLURM_ACCOUNT; "
            "`mace site` shows what MACE uses.")


SBATCH_HINTS = (
    (("you must specify an account", "no default account"),
     "SLURM needs an account here: set [slurm] account in {path} or MACE_SLURM_ACCOUNT; `mace site` shows what "
     "MACE uses."),
    (("invalid qos specification", "job violates accounting/qos policy"),
     "Set the QOS your cluster expects with [slurm] qos in {path} (or MACE_SLURM_QOS); `mace site check` tests "
     "it."),
    (("requested node configuration is not available", "memory required by task is not available"),
     "The job asks for more than a node of this partition has: set [resources] ntasks and mem_per_cpu (or mem) "
     "in {path}; `mace site check` shows what fits."),
    (("invalid feature specification",),
     "Set [slurm] constraint in {path} to a feature the partition's nodes have (sinfo -o \"%P %f\")."),
    (("requested time limit is invalid",),
     "The walltime is above the partition's limit: use mace submit --walltime, or set [slurm] partition in "
     "{path} to one that allows it."),
)


def sbatch_hint(text: str, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """The one-line hint for an sbatch rejection MACE's settings can fix, else None."""
    hint = invalid_account_hint(text, env)
    if hint:
        return hint
    t = (text or "").lower()
    if "maxsubmit" in t:              # a submit-limit refusal: the queue manager waits, no setting is wrong
        return None
    path = config_path(env) or "~/.config/mace/site.toml"
    for needles, hint in SBATCH_HINTS:
        if any(n in t for n in needles):
            return hint.format(path=path)
    return None


def account(env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """The effective account (None: no -A line, SLURM's default account; also when the settings are
    invalid)."""
    try:
        site = load(env)
    except SiteConfigError:
        return None
    return resolve_account(site, env)[0]


def account_label(value: Optional[str], site: Optional[Site] = None, env: Optional[Dict[str, str]] = None) -> str:
    """How an account is shown: None is the SLURM default account, named when the record (or SLURM, where it is
    not determined yet) knows it for ``site`` (the caller's loaded one); on a PBS ``site`` None is the site's
    default, and a name carries its #PBS option when the directive is not -A."""
    if site is not None and pbs_site(site, env):
        if not value:
            return "(none: the PBS site's default)"
        d = site.scheduler_pbs_account_directive
        return value if d == "account" else f"{value} (#PBS {PBS_ACCOUNT_OPTIONS[d].strip()})"
    if site is not None and _backend_name(site, dict(os.environ if env is None else env)) == "none":
        # MACE's local queue runs the jobs on this machine and charges no account (FIX-P456h h1b item 1)
        return f"{value} (not used by MACE's local queue)" if value else "(none: MACE's local queue uses no account)"
    if value:
        return value
    entry = account_entry(site, env) if site is not None else None
    dflt = entry.get("default") if entry and entry.get("readable") else None
    return f"(your SLURM default account, {dflt})" if dflt else "(your SLURM default account)"


def account_shown(value: Optional[str], site: Optional[Site] = None, env: Optional[Dict[str, str]] = None) -> str:
    """A summary's Account words: account_label, and for no line on SLURM where the default is named, where it
    comes from: "(your SLURM default account, lab_q)  (detected 2026-11-19; mace site check updates it)"."""
    label = account_label(value, site, env)
    if value or site is None or _backend_name(site, dict(os.environ if env is None else env)) in ("pbs", "none"):
        return label
    words = account_source_words(account_entry(site, env))
    return f"{label}  ({words})" if words else label


def account_summary(env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """The account line a job script gets here and the note ``mace submit`` says about it (describe()'s account
    words without its other probes): {value, line, directive, note}; {error} for unreadable settings."""
    env = dict(os.environ if env is None else env)
    try:
        s = load(env)
    except SiteConfigError as exc:
        return {"error": str(exc)}
    acct, _status, note = resolve_account(s, env)
    on_pbs = pbs_site(s, env)
    return {"value": acct, "line": account_line(acct, s, on_pbs),
            "directive": s.scheduler_pbs_account_directive if on_pbs else None, "note": note or None}


def account_line(account: Optional[str], site: Site, on_pbs: bool) -> Optional[str]:
    """The header line that names ``account`` (None: no line): #PBS by the site's directive, else #SBATCH -A."""
    if not account:
        return None
    if on_pbs:
        return f"#PBS {PBS_ACCOUNT_OPTIONS[site.scheduler_pbs_account_directive]}{account}"
    return f"#SBATCH -A {account}"


def is_member(name: str, env: Optional[Dict[str, str]] = None, site: Optional[Site] = None) -> Optional[bool]:
    """``name`` is one of the user's SLURM accounts here (True / False), or None when that cannot be told (no
    SLURM, accounting unreadable, detection off: [slurm] detect_account). Names no account itself."""
    env = dict(os.environ if env is None else env)
    site = site if site is not None else safe_load(env)
    if not account_detection_applies(site, env):
        return None
    assoc = slurm_associations(env)
    return None if assoc is None else name in assoc["accounts"]


def set_account_line(lines: List[str], account: Optional[str]) -> Optional[str]:
    """A generator's account line set to ``account`` in place, for scripts MACE made itself (a workflow's copies,
    a plan's replay): every account line (LEGACY_ACCOUNT_RE: a 1.1.4-1.1.6 copy's or one written earlier) is
    replaced by ``account``'s (None: deleted), else it goes right after the marker. The change for the notes, or
    None when nothing changed; "not found" when there is no place for it."""
    want = f"echo '#SBATCH -A {account}' >> $1.sh" if account else None
    chosen_account(account)               # MACE's own for the scripts of this copy (say_script_account)
    hits = [i for i, l in enumerate(lines) if LEGACY_ACCOUNT_RE.match(l)]
    if [lines[i].rstrip() for i in hits] == ([want] if want else []):
        return None
    if hits:
        at, trail = hits[0], lines[hits[0]][len(lines[hits[0]].rstrip()):]
        for i in reversed(hits):
            del lines[i]
        if want:
            lines.insert(at, want + trail)
        return f"account {account}" if want else "no account (the SLURM default account)"
    marker = next((i for i, l in enumerate(lines) if l.rstrip() == ACCOUNT_MARKER), None)
    if marker is None:
        return "not found"
    lines.insert(marker + 1, want)
    return f"account {account}"


def plan_account(resources: Dict[str, Any], env: Optional[Dict[str, str]] = None, out=print) -> Optional[str]:
    """The account a workflow plan's step gets (brief section 8.4). A plan with ``account_source`` (1.2.0): "set"
    is its ``account``, "none" no line. A plan without it (1.1.4-1.1.6, legacy): no ``account`` key resolves now
    (resolve_account; inside a job legacy_account, never the parent's charge); None is no line; a name is written on SLURM when it is one of the user's accounts or that
    cannot be told here (1.1.6 kept a plan's account), dropped with a note when it is not one of them, and never
    on a PBS site (no built-in account there: round 131 A)."""
    src = resources.get("account_source")
    if src == "set":
        return resources.get("account") or None
    if src == "none":
        return None
    if "account" not in resources:
        if in_job(env):                   # a callback: never the parent's charge (round 206 "25 a1"; legacy_account)
            return legacy_account(safe_load(env), env)[0]
        return account(env)
    name = resources.get("account")
    if not name:
        return None
    s = safe_load(env)
    if pbs_site(s, env):
        say_once(f"MACE: this workflow plan (made before 1.2.0) names the account {name}; PBS job scripts carry "
                 "no account line unless one is set (mace site set slurm.account <name>).", out)
        return None
    if is_member(name, env, s) is False:
        say_once(f"MACE: this workflow plan (made before 1.2.0) names the SLURM account {name}, which is not one "
                 "of your accounts here, so its job scripts carry no #SBATCH -A (SLURM charges your default "
                 "account).", out)
        return None
    return name


def safe_load(env: Optional[Dict[str, str]] = None) -> Site:
    try:
        return load(env)
    except SiteConfigError:
        return Site()


def describe(env: Optional[Dict[str, str]] = None, check_account: bool = False, refresh: bool = False) -> Dict[str, Any]:
    """What ``mace site`` and the GUI show: each value as the job scripts get
    it (checked against this cluster, ``resolve``) and where it comes from."""
    env = dict(os.environ if env is None else env)
    out: Dict[str, Any] = {"errors": [], "warnings": []}
    try:
        site = load(env)
    except SiteConfigError as exc:
        out["errors"].append(str(exc))
        site = Site()
        site.path = config_path(env)
        site.exists = bool(site.path and site.path.is_file())
        site.sources = {k: "built-in" for k in ("account", "partition", "crystal", "python",
                                                 "gateway_message", "module_message", "max_jobs", "reserve")}
    out["warnings"] += site.warnings
    if refresh:
        forget_crystal_cache(env=env)
        forget_slurm_cache(env)
    resolve(site, env, out=lambda t: None)
    detected = account_entry(site, env) if site.account is None and not pbs_site(site, env) else None
    out["config"] = {"path": str(site.path) if site.path else None, "exists": site.exists,
                     "group": [{"path": str(g), "owner": site.group_owners.get(str(g))} for g in site.group_paths]}
    a_src = site.sources.get("account", "built-in")
    on_pbs = pbs_site(site, env)
    if on_pbs and site.checks.get("account") == "not written":
        a_src = "no account set"
    elif on_pbs and site.checks.get("account") == "pbs_account_default":
        a_src = f'[scheduler] pbs_account_default = "{site.scheduler_pbs_account_default}"'
    elif site.checks.get("account") == "job":
        a_src = "SLURM_JOB_ACCOUNT: the account this job is charged to"
    elif site.account is None and site.checks.get("account") == "unreadable":
        a_src = "no account set; SLURM accounting cannot be read here"
    elif site.account is None and site.checks.get("account") != "set" and detected:   # "set": account = ""
        a_src = account_source_words(detected)
    # the line the job scripts get: #PBS by the site's directive on PBS, else #SBATCH -A
    out["account"] = {"value": site.account, "source": a_src, "check": site.checks.get("account"),
                      "directive": site.scheduler_pbs_account_directive if on_pbs else None,
                      "line": account_line(site.account, site, on_pbs),
                      "label": account_label(site.account, site, env),
                      "detected": ({k: detected.get(k) for k in ("accounts", "default", "readable", "detected_at",
                                                                 "stored")} if detected else None),
                      # the list the GUI's chooser rows offer, and whether MACE asks (brief section 9)
                      "choice": account_choice(site, env, site.checks.get("account"))}
    out["account"]["origin"] = site.origins.get("account")
    out["partition"] = {"value": site.partition, "source": site.sources.get("partition", "built-in"),
                        "origin": site.origins.get("partition")}
    out["python"] = {"value": site.python, "source": site.sources.get("python", "built-in"),
                     "executable": site.python_executable, "check": site.checks.get("python")}
    out["queue"] = {"max_jobs": site.max_jobs, "reserve": site.reserve, "source": site.checks.get("queue")}
    out["walltime_cap"] = ({"value": walltime_text(site.walltime_cap), "partition": site.cap_partition}
                           if site.walltime_cap else None)
    out["notes"] = list(site.notes)
    if site.folder_path:
        # a project folder's mace-folder.toml [submit] (only when there is one)
        out["folder"] = {"path": str(site.folder_path),
                         "walltime": {k: walltime_text(v) for k, v in site.folder_walltime.items()},
                         "allow": list(site.folder_allow), "partitions": list(site.folder_partitions)}
    out["cluster"] = {"msu_hpcc": msu_hpcc(env), "host": host_names(env)[1]}
    out["messages"] = {k: {"value": site.message(k, env, reason="{reason}", module="{module}", host="{host}"),
                           "source": site.sources.get(k, "built-in")}
                       for k in ("gateway_message", "module_message")}
    res = crystal_module(env, site, refresh=refresh)
    out["crystal"] = {**res.record(), "preferred": site.crystal, "window": list(site.window),
                      "preferred_source": site.sources.get("crystal", "built-in"),
                      "module_system": envmodules.module_system(env)}
    # the scheduler the job scripts go to (mace site check's names; F456-47 N4)
    backend = _backend_name(site, env)
    setting = getattr(site, "scheduler", "auto") or "auto"
    on_slurm = slurm_in_use(site, env)
    # shown off SLURM, or when the setting names one: a SLURM site's mace site reads as before
    out["scheduler"] = {"backend": backend, "setting": setting, "label": scheduler_words(site, backend),
                        "shown": not on_slurm or setting != "auto"}
    # PBS keeps no account records MACE can read (its core does no check: the site does, at qsub); MACE's local
    # queue names no account: neither reads SLURM (F456-35)
    out["account_check"] = ({"status": "pbs"} if on_pbs else {"status": "local queue"} if not on_slurm
                            else check_account_membership(site.account, env) if check_account
                            else {"status": "not checked"})
    out["tables"] = describe_tables(site)
    out.update(describe_g(site, env, refresh=refresh))
    out["warnings"] += out.pop("g_warnings")
    try:
        from mace.cluster import config as _cc          # Area F's monitoring settings, when present
        out["monitoring_config"] = str(_cc.config_path())
    except Exception:
        out["monitoring_config"] = None
    return out


def describe_tables(site: Site) -> List[Dict[str, Any]]:
    """Every settings table MACE reads: KNOWN's, in its order, then the registered codes' own
    (``code_site_tables``: [qe], [lammps], their [modules] keys), with the sub-tables (SUB_TABLES; each code's
    [resources.<code>]; a [resources] level when a file writes one): [{table, keys: [{key, set, value, source,
    origin}]}], each key as the settings files write it, else built-in. No key is named here: a table's new
    key is listed as it is added."""
    out = []
    code = code_site_tables()
    sections: Dict[str, set] = {s: set(k) for s, k in KNOWN.items()}
    for s, k in code.items():
        sections.setdefault(s, set()).update(k)
    code_levels = sorted(code.get("resources", ()))
    for section, keys in sections.items():
        subs = dict(SUB_TABLES.get(section, {}))
        if section == "resources":
            levels = {k: TABLE_KEYS for k in ("properties",) + RESOURCE_TYPES}
            subs.update({k: v for k, v in levels.items() if f"resources.{k}" in site.written})
            subs.update({c: code_level_keys(c) for c in code_levels})
            plain = [k for k in keys if k not in levels and k not in code_levels]
        else:
            plain = [k for k in keys if k not in subs]
        tables = [(section, sorted(plain))] + [(f"{section}.{sub}", list(sub_keys)) for sub, sub_keys in subs.items()]
        for name, names in tables:
            written = site.written.get(name, {})
            out.append({"table": name, "keys": [
                {"key": k, "set": k in written, "value": written.get(k, {}).get("value"),
                 "source": written.get(k, {}).get("source", "built-in"), "origin": written.get(k, {}).get("origin")}
                for k in names]})
    return out


def _source(site: Site, *keys: str) -> Tuple[str, Optional[str]]:
    """(source, origin) of the first of ``keys`` someone set, else built-in."""
    for k in keys:
        if site.sources.get(k, "built-in") != "built-in":
            return site.sources[k], site.origins.get(k)
    return "built-in", None


def mem_mb(value: str) -> Optional[int]:
    m = MEM_RE.fullmatch(value or "")
    if not m:
        return None
    n = int(value.rstrip("KMGT"))
    unit = value[-1] if value[-1] in "KMGT" else "M"
    return {"K": max(1, n // 1024), "M": n, "G": n * 1024, "T": n * 1024 * 1024}[unit]


def node_shapes(partition: Optional[str], env: Optional[Dict[str, str]] = None,
                refresh: bool = False) -> Dict[str, Dict[str, Any]]:
    """{partition: {cores, max_cores, threads, mem_mb, max_mem_mb, nodes,
    features, gres}} from ``sinfo -N`` (cores = sockets x cores per socket,
    the physical ones; cached a day); {} without sinfo or an answer."""
    import shutil
    from collections import Counter
    env = dict(os.environ if env is None else env)
    exe = shutil.which("sinfo", path=env.get("PATH"))
    if not exe:
        return {}
    key = json.dumps(["SLURM-shape", partition or "", exe])
    if not refresh:
        if key in _SLURM_MEMO:
            return _SLURM_MEMO[key]
        hit = _slurm_cached(key, env)
        if hit and isinstance(hit.get("shapes"), dict):
            _SLURM_MEMO[key] = hit["shapes"]
            return hit["shapes"]
    argv = [exe, "-h", "-N"] + (["-p", partition] if partition else []) + ["-o", "%n|%T|%X|%Y|%Z|%c|%m|%f|%G|%P"]
    r = _slurm_run(argv, env)
    shapes: Dict[str, Dict[str, Any]] = {}
    if r is not None and r.returncode == 0:
        per: Dict[str, List[Tuple[int, int, int, str, str]]] = {}
        seen = set()
        for line in r.stdout.splitlines():
            f = line.strip().split("|")
            if len(f) < 10:
                continue
            try:
                cores = int(f[2]) * int(f[3])
                threads = int(f[4])
                mem = int(re.sub(r"[^0-9]", "", f[6]) or 0)
            except ValueError:
                continue
            part = f[9].rstrip("*")
            if (f[0], part) in seen:
                continue
            seen.add((f[0], part))
            per.setdefault(part, []).append((cores, threads, mem, f[7], f[8]))
        for part, rows in per.items():
            (cores, threads, mem), _ = Counter((c, t, m) for c, t, m, _, _ in rows).most_common(1)[0]
            feats = sorted({x for *_, fe, _ in rows for x in fe.split(",") if x and x != "(null)"})
            gres = sorted({g for *_, g in rows if g and g != "(null)"})
            shapes[part] = {"cores": cores, "max_cores": max(c for c, *_ in rows), "threads": threads,
                            "mem_mb": mem, "max_mem_mb": max(m for _, _, m, _, _ in rows), "nodes": len(rows),
                            "features": feats, "gres": gres}
        envmodules.cache_put(key, {"shapes": shapes, "name": "SLURM"}, env)
    _SLURM_MEMO[key] = shapes
    return shapes


def cached_node_cores(env: Optional[Dict[str, str]] = None) -> Optional[int]:
    """The most physical cores of a node in any cached ``node_shapes`` answer
    (a file read, never a SLURM call), or None."""
    best = None
    try:
        entries = envmodules._read_cache(os.environ if env is None else env)
    except Exception:
        return None
    for v in entries.values():
        if isinstance(v, dict) and isinstance(v.get("shapes"), dict):
            for sh in v["shapes"].values():
                if isinstance(sh, dict) and isinstance(sh.get("max_cores"), int):
                    best = max(best or 0, sh["max_cores"])
    return best


def default_partition(env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """The cluster's default partition (scontrol), or None."""
    import shutil
    env = dict(os.environ if env is None else env)
    exe = shutil.which("scontrol", path=env.get("PATH"))
    if not exe:
        return None
    key = json.dumps(["SLURM-default-partition", exe])
    if key in _SLURM_MEMO:
        return _SLURM_MEMO[key]
    found = None
    r = _slurm_run([exe, "show", "partition", "-a", "-o"], env)
    if r is not None and r.returncode == 0:
        for line in r.stdout.splitlines():
            if re.search(r"\bDefault=YES\b", line):
                m = re.search(r"\bPartitionName=(\S+)", line)
                if m:
                    found = m.group(1)
                    break
    _SLURM_MEMO[key] = found
    return found


def fit(site: Site, kind: str, env: Optional[Dict[str, str]] = None, refresh: bool = False) -> Optional[Dict[str, Any]]:
    """Does the ``kind`` job size fit a node of the partition it goes to?
    {ok, partition, node_cores, node_mem, request, suggest}, or None when
    SLURM does not say (no sinfo, an unknown partition)."""
    eff = site.effective_resources(kind)
    part = (site.partition or "").split(",")[0] or default_partition(env)
    if not part:
        return None
    shape = node_shapes(part, env, refresh).get(part)
    if not shape:
        return None
    per_node = -(-int(eff["ntasks"]) * int(eff["cpus_per_task"]) // max(1, int(eff["nodes"])))
    mb = mem_mb(eff["mem"]) or 0
    # --mem-per-cpu is per allocated CPU: every task's cpus_per_task CPUs count
    need_mem = mb * per_node if eff["mem_form"] == "mem_per_cpu" else mb
    ok = per_node <= shape["max_cores"] and (not shape["max_mem_mb"] or need_mem <= shape["max_mem_mb"])
    cores = shape["cores"] or 1
    return {"ok": ok, "partition": part, "node_cores": shape["max_cores"], "node_mem": shape["max_mem_mb"],
            "common_cores": shape["cores"], "common_mem": shape["mem_mb"],
            "request": {"cores_per_node": per_node, "mem_mb_per_node": need_mem},
            "suggest": {"ntasks": max(1, cores // max(1, int(eff["cpus_per_task"]))),
                        "mem_per_cpu": f"{int(0.95 * shape['mem_mb'] / cores)}M"}}


def describe_g(site: Site, env: Dict[str, str], refresh: bool = False, check_fit: bool = True) -> Dict[str, Any]:
    """The [resources] [mpi] [paths] [crystal] [slurm] qos/constraint/extra
    [modules] purge and [local_run] max_time part of describe()."""
    out: Dict[str, Any] = {}
    res = {}
    for kind in ("scf", "prop"):
        keys = [f"resources.{k}" for k in RESOURCE_KEYS]
        if kind == "prop":
            keys = [f"resources.properties.{k}" for k in RESOURCE_KEYS] + keys
        src, origin = _source(site, *keys)
        eff = site.effective_resources(kind)
        res[kind] = {"value": eff, "set": site.resources_set(kind), "source": src, "origin": origin,
                     "fit": fit(site, kind, env, refresh) if check_fit and slurm_here("sinfo", env) else None}
    out["resources"] = res
    walls = {}
    for kind in ("scf", "prop"):
        keys = ["resources.walltime"] + (["resources.properties.walltime"] if kind == "prop" else [])
        src, origin = _source(site, *reversed(keys))
        wall = site.walltime(kind)
        walls[kind] = {"value": wall or TEMPLATE_WALLTIME[kind], "set": wall is not None, "source": src,
                       "origin": origin}
    out["walltime"] = walls
    out["resources_by_type"] = {
        t: {"kind": type_kind(t), "value": site.effective_resources(type_kind(t), t),
            "walltime": site.walltime(type_kind(t), t) or TEMPLATE_WALLTIME[type_kind(t)],
            "set": type_sources(site, type_kind(t), t), "own": t in site.typed(type_kind(t))}
        for t in RESOURCE_TYPES}
    if site.auto_raw:                  # size-aware suggestions, only once someone set auto
        out["auto"] = {t: site.auto(type_kind(t), t) for t in RESOURCE_TYPES}
    src, origin = _source(site, "launcher", "srun_mpi", "mpi_env")
    out["mpi"] = {"launcher": site.launcher, "srun_mpi": site.srun_mpi, "env": list(site.mpi_env),
                  "source": src, "origin": origin}
    src, origin = _source(site, "scratch", "scratch_fallback")
    fsrc, forigin = _source(site, "scratch_fallback")
    out["scratch"] = {"value": site.scratch, "order": scratch_order(site), "source": src, "origin": origin,
                      "fallback": {"value": site.scratch_fallback, "source": fsrc, "origin": forigin}}
    src, origin = _source(site, "crystal_bin_dir", "crystal_exe.scf", "crystal_exe.prop")
    out["crystal_install"] = {"bin_dir": site.crystal_bin_dir, "scf": site.crystal_exe["scf"],
                              "properties": site.crystal_exe["prop"], "source": src, "origin": origin}
    out["slurm_extra"] = {k: {"value": v, "source": _source(site, k)[0], "origin": _source(site, k)[1]}
                          for k, v in (("qos", site.qos), ("constraint", site.constraint), ("extra", list(site.extra)))}
    src, origin = _source(site, "node_features")     # [crystal] node_features: the --constraint of CRYSTAL jobs
    out["node_features"] = {"value": site.node_features, "source": src, "origin": origin}
    src, origin = _source(site, "module_purge")
    out["modules_purge"] = {"value": site.module_purge, "source": src, "origin": origin}
    src, origin = _source(site, "run_max_time")
    out["local_run"] = {"max_time": site.run_max_time, "source": src, "origin": origin,
                        "msu_hpcc": msu_hpcc(env)}
    warns = []
    if any(site.effective_resources(k)["nodes"] > 1 for k in ("scf", "prop")):
        warns.append(MULTI_NODE_WARNING)
    if site.max_time:
        for level, wall in site.wall_raw.items():
            if walltime_seconds(wall) <= site.max_time:
                continue
            if level in site.folder_wall_levels:
                w = (f"{site.folder_path} ([submit]): walltime \"{wall}\" is above the "
                     f"{walltime_text(site.max_time)} that partition {site.cap_partition} allows; MACE asks "
                     f"for {walltime_text(site.max_time)}")
                if w not in warns:
                    warns.append(w)
            else:
                warns.append(f"{level_name(level)} walltime = \"{wall}\" is above the {walltime_text(site.max_time)} "
                             f"that partition {site.cap_partition} allows; SLURM will refuse those jobs")
    out["g_warnings"] = warns
    return out


def type_sources(site: Site, kind: str, calc_type: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """{key: {table, source, origin}} of the job-size keys and walltime someone
    set for a ``kind`` job of ``calc_type`` (memory as ``mem``), the level
    that wins for each."""
    out: Dict[str, Dict[str, Any]] = {}
    for level in site.levels(kind, calc_type):
        prefix = f"resources.{level + '.' if level else ''}"
        for k in LEVEL_KEYS:
            if site.sources.get(prefix + k, "built-in") != "built-in":
                out["mem" if k == "mem_per_cpu" else k] = {"table": level_name(level), "source": site.sources[prefix + k],
                                                           "origin": site.origins.get(prefix + k)}
    order = ("ntasks", "nodes", "cpus_per_task", "mem", "walltime")
    return {k: out[k] for k in order if k in out}


MULTI_NODE_WARNING = ("nodes > 1: the job needs a scratch directory shared by all nodes ([paths] scratch) and an "
                      "MPI launch that spans nodes; $TMPDIR is node-local")


def scratch_order(site: Site) -> List[str]:
    """Where a job script looks for its scratch directory, in order."""
    return (["$SCRATCH"] + ([site.scratch] if site.scratch else [])
            + ([site.scratch_fallback] if site.scratch_fallback else []) + ["the submit directory", "$TMPDIR"])


def forget_slurm_cache(env: Optional[Dict[str, str]] = None) -> int:
    """Drop the cached SLURM answers and Python module checks (mace site --refresh), and this cluster's and user's
    entry of the account record, so the next submit or mace site check detects again."""
    from mace.codes import versions
    key = account_record_key(env)
    _SLURM_MEMO.clear()
    n = envmodules.cache_forget(lambda k, v: isinstance(v, dict) and v.get("name") in ("SLURM", "PYTHON"), env)
    versions.store_section(ACCOUNTS_SECTION, key, None, env)
    return n


def check_account_membership(acct: Optional[str], env: Optional[Dict[str, str]] = None,
                             refresh: bool = False) -> Dict[str, Any]:
    """{status: member|not_member|default|unreadable|not checked, accounts}:
    the account against the user's SLURM associations (sacctmgr, cached a
    day); status default when no account is written (SLURM charges the
    default one), unreadable when none is written because the associations
    cannot be read here."""
    assoc = slurm_associations(env, refresh=refresh)
    if not assoc:                     # no SLURM accounting here, or none recorded for this user
        return {"status": "unreadable" if acct is None else "not checked", "accounts": []}
    if acct is None:
        return {"status": "default", "accounts": assoc["accounts"], "default": assoc.get("default")}
    return {"status": "member" if acct in assoc["accounts"] else "not_member", "accounts": assoc["accounts"]}


def init_file(env: Optional[Dict[str, str]] = None) -> Tuple[bool, Path]:
    """Write the all-commented site.toml (mode 0644) when it is absent: (written, path)."""
    path = config_path(env)
    if path is None:
        raise SiteConfigError("MACE_SITE_CONFIG=none: there is no site.toml to create")
    if path.exists():
        return False, path
    path.parent.mkdir(parents=True, exist_ok=True)
    text = INIT_TEXT + detected_text(env)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    return True, path


def detected_text(env: Optional[Dict[str, str]] = None) -> str:
    """What `mace site --init` found on this cluster, every line a comment
    (offered, never applied): the node shape of the default partition and a
    scratch directory that looks shared. Empty where SLURM does not answer."""
    env = dict(os.environ if env is None else env)
    out = []
    if slurm_here("sinfo", env):
        part = default_partition(env)
        shape = node_shapes(part, env).get(part) if part else None
        if shape:
            cores = shape["cores"] or 1
            out.append(f"# partition {part}: {shape['nodes']} nodes of {shape['cores']} cores and "
                       f"{shape['mem_mb'] // 1024}G (sinfo); a whole node would be:")
            out.append(f"# [resources] ntasks = {cores}, mem_per_cpu = \"{int(0.95 * shape['mem_mb'] / cores)}M\"")
    try:
        from mace.submission.site_check import scratch_suggestion
        hint = scratch_suggestion(env)
    except Exception:
        hint = None
    if hint:
        out.append(f'# scratch = "{hint}"   # found here; confirm with your admins that it is shared by all nodes')
    if not out:
        return ""
    return "\n# Detected on this cluster (suggestions only; MACE never applies them):\n" + "\n".join(out) + "\n"


# ------------------------------------------------------------------ workflows
def plan_resources(env: Optional[Dict[str, str]] = None, calc_type: Optional[str] = None) -> Dict[str, Any]:
    """The site values a workflow plan stores once, at plan time (on the
    login or dev node): account (None: no -A line), CRYSTAL module (resolved
    here), and the partition, Python modules or Python executable and queue
    limits when they are not the built-in ones. Every later step and callback
    uses these stored values. ``calc_type``: the step's type, whose
    [resources.<TYPE>] nodes and cpus_per_task the plan stores."""
    site = load(env)
    res = crystal_module(env, site)
    resolve(site, env)
    if site.account is None and _PENDING_ACCOUNT_NOTE:
        # the plan's steps get no account line (the plan stores "none"): the pending note is true of every job
        # script it will write, so it is said here, before anything is submitted (as before row 79)
        say_once(_PENDING_ACCOUNT_NOTE[0], _PENDING_ACCOUNT_NOTE[1] or print)
    # "set": a name the user set or chose (or the job's own); "none": no line (brief section 8.4)
    out: Dict[str, Any] = {"account": site.account, "account_source": "set" if site.account else "none"}
    if res.modules:                   # none: CRYSTAL from [crystal] bin_dir
        out["module"] = res.module
    if len(res.modules) > 1:
        out["modules"] = list(res.modules)
    if res.root_from_path:
        out["module_root_from_path"] = True
    if site.partition:
        out["partition"] = site.partition
    if site.python != DEFAULTS["python"]:
        out["python_modules"] = list(site.python)
    if site.python_executable:
        out["python_executable"] = site.python_executable
    if site.queue_text != QUEUE_TEXT:
        out["queue_limits"] = [site.max_jobs, site.reserve]
    out.update(plan_site_keys(site, calc_type))
    return out


def plan_site_keys(site: Site, calc_type: Optional[str] = None) -> Dict[str, Any]:
    """The [resources] (lines no workflow editor writes), [mpi], [paths],
    [crystal] (node_features too), [modules] purge, [slurm] qos/constraint/extra and [scheduler]
    backend, pbs_variant and pbs_account_directive values a plan stores; only those that differ from the
    built-in ones."""
    out: Dict[str, Any] = {}
    sr = {}
    for kind in ("scf", "prop"):
        rs = {k: v for k, v in site.resources_set(kind, calc_type).items() if k in ("nodes", "cpus_per_task")}
        if rs:
            sr[kind] = rs
    if sr:
        out["site_resources"] = sr
    if site.launcher != "mpirun" or site.mpi_env or site.srun_mpi:
        out["mpi"] = {"launcher": site.launcher, "srun_mpi": site.srun_mpi, "env": list(site.mpi_env)}
    if site.scratch:
        out["scratch"] = site.scratch
    if site.scratch_fallback != DEFAULT_SCRATCH_FALLBACK:
        out["scratch_fallback"] = site.scratch_fallback
    if site.crystal_bin_dir:
        out["crystal_bin_dir"] = site.crystal_bin_dir
    if site.binaries() != BINARIES:
        out["crystal_exe"] = dict(site.crystal_exe)
    if not site.module_purge:
        out["module_purge"] = False
    if site.qos:
        out["slurm_qos"] = site.qos
    if site.constraint:
        out["slurm_constraint"] = site.constraint
    if site.node_features:
        out["node_features"] = site.node_features
    if site.extra:
        out["slurm_extra"] = list(site.extra)
    if site.scheduler_pbs_account_directive != "account":
        out["pbs_account_directive"] = site.scheduler_pbs_account_directive
    # the scheduler the plan was made for (F456-104): a step is written for it, not for auto's pick where it runs
    if (getattr(site, "scheduler", "auto") or "auto") != "auto":
        out["scheduler_backend"] = site.scheduler
    if site.scheduler_pbs_variant != "auto":
        out["pbs_variant"] = site.scheduler_pbs_variant
    return out


def _replay_site_keys(site: Site, resources: Dict[str, Any]) -> None:
    """The plan's new site keys, validated as load() validates them: an
    invalid stored value (a plan file edited by hand) generates nothing."""
    src = "workflow plan:"
    sr = resources.get("site_resources")
    if sr is not None:
        if not isinstance(sr, dict):
            raise _bad(f"{src} site_resources", "table", sr)
        for kind, level in (("scf", ""), ("prop", "properties")):
            table = sr.get(kind) or {}
            if not isinstance(table, dict):
                raise _bad(f"{src} site_resources.{kind}", "table", table)
            for k, v in table.items():
                if k not in ("nodes", "cpus_per_task"):
                    raise _bad(f"{src} site_resources.{kind}", "key (nodes, cpus_per_task)", k)
                site.res_raw.setdefault(level, {})[k] = _valid_int(v, f"{src} site_resources.{kind}.{k}", k)
        # the scf numbers are the top level; prop's own override them, and an
        # scf-only key must not reach Pproperties jobs
        for k in list(site.res_raw[""]):
            if k not in site.res_raw["properties"]:
                site.res_raw["properties"][k] = TEMPLATE_RESOURCES["prop"][k]
    mpi = resources.get("mpi")
    if mpi is not None:
        if not isinstance(mpi, dict):
            raise _bad(f"{src} mpi", "table", mpi)
        site.launcher = _valid_launcher(mpi.get("launcher", "mpirun"), f"{src} mpi.launcher")
        if mpi.get("srun_mpi") is not None:
            site.srun_mpi = _valid_srun_mpi(mpi["srun_mpi"], f"{src} mpi.srun_mpi")
        env_items = mpi.get("env") or []
        for i, item in enumerate(env_items if isinstance(env_items, list) else [env_items]):
            _valid_env([item], f"{src} mpi.env[{i}]")
        site.mpi_env = _valid_env(env_items, f"{src} mpi.env")
    if resources.get("scratch") is not None:
        site.scratch = _valid_scratch(resources["scratch"], f"{src} scratch")
    fb = resources.get("scratch_fallback")
    if fb is not None:
        site.scratch_fallback = _valid_scratch(fb, f"{src} scratch_fallback") if fb != "" else ""
    if resources.get("crystal_bin_dir") is not None:
        site.crystal_bin_dir = _valid_bin_dir(resources["crystal_bin_dir"], f"{src} crystal_bin_dir")
    exe = resources.get("crystal_exe")
    if exe is not None:
        if not isinstance(exe, dict):
            raise _bad(f"{src} crystal_exe", "table", exe)
        for kind in ("scf", "prop"):
            if kind in exe:
                site.crystal_exe[kind] = _valid_exe(exe[kind], f"{src} crystal_exe.{kind}")
    if resources.get("module_purge") is not None:
        site.module_purge = _valid_bool(resources["module_purge"], f"{src} module_purge")
    if resources.get("slurm_qos") is not None:
        site.qos = _valid_qos(resources["slurm_qos"], f"{src} slurm_qos")
    if resources.get("slurm_constraint") is not None:
        site.constraint = _valid_constraint(resources["slurm_constraint"], f"{src} slurm_constraint")
    if resources.get("node_features") is not None:
        site.node_features = _valid_node_features(resources["node_features"], f"{src} node_features")
    if resources.get("slurm_extra") is not None:
        site.extra = _valid_extra(resources["slurm_extra"], f"{src} slurm_extra")
    if resources.get("pbs_account_directive") is not None:
        v = resources["pbs_account_directive"]
        if not isinstance(v, str) or v not in PBS_ACCOUNT_DIRECTIVES:
            raise _bad(f"{src} pbs_account_directive", "PBS account line (" + ", ".join(PBS_ACCOUNT_DIRECTIVES) + ")", v)
        site.scheduler_pbs_account_directive = v
    if resources.get("scheduler_backend") is not None:
        from mace.submission import scheduler
        v = resources["scheduler_backend"]
        if not isinstance(v, str) or v not in scheduler.choices():
            raise _bad(f"{src} scheduler_backend", "scheduler backend (" + ", ".join(scheduler.choices()) + ")", v)
        site.scheduler = v
    if resources.get("pbs_variant") is not None:
        from mace.submission.scheduler.pbs import CHOICES as PBS_CHOICES
        v = resources["pbs_variant"]
        if not isinstance(v, str) or v not in PBS_CHOICES:
            raise _bad(f"{src} pbs_variant", "PBS variant (" + ", ".join(PBS_CHOICES) + ")", v)
        site.scheduler_pbs_variant = v
    if site.node_features and site.constraint:
        # as load(): one --constraint per job
        raise SiteConfigError(
            f"{src} slurm_constraint = {site.constraint!r} and node_features = {site.node_features!r} are both set, "
            "and SLURM takes one --constraint per job: set only one of them; nothing was generated")


def customize_workflow_text(text: str, resources: Optional[Dict[str, Any]] = None) -> str:
    """A workflow script built from a shipped template, with the partition,
    CRYSTAL module and Python modules its plan stored (``plan_resources``).
    The account is the plan's own (already written by the caller). A plan
    without these keys (made before site settings existed, e.g. by 1.1.4)
    gives the text unchanged."""
    resources = resources or {}
    site = Site()                     # built-in values: only what the plan stored changes anything
    part = resources.get("partition")
    if isinstance(part, str) and PARTITION_RE.fullmatch(part):
        site.partition = part
    py = resources.get("python_modules")
    if isinstance(py, list) and all(isinstance(m, str) and MODULE_RE.fullmatch(m) for m in py) and len(py) <= 10:
        site.python = list(py)
    exe = resources.get("python_executable")
    if isinstance(exe, str) and SAFE_EXE_RE.fullmatch(exe):
        site.python_executable = exe
    q = resources.get("queue_limits")
    if isinstance(q, list) and len(q) == 2 and all(isinstance(n, int) and not isinstance(n, bool) for n in q) \
            and q[0] >= 1 and q[1] >= 0:
        site.max_jobs, site.reserve = q
    res = None
    mods = resources.get("modules")
    module = resources.get("module")
    if isinstance(mods, list) and mods and all(isinstance(m, str) and MODULE_RE.fullmatch(m) for m in mods):
        res = Resolution(list(mods), "plan", root_from_path=bool(resources.get("module_root_from_path")))
    elif isinstance(module, str) and MODULE_RE.fullmatch(module):
        res = Resolution([module], "plan", root_from_path=bool(resources.get("module_root_from_path")))
    kind = "prop" if "Pproperties" in text else "scf"
    # the keys added in 1.1.5 (G): validated, an invalid one raises
    _replay_site_keys(site, resources)
    if site.crystal_bin_dir and res is None:
        res = Resolution([], "plan")
    new, _, _ = customize_generator_text(text, kind, site, res)
    return new
