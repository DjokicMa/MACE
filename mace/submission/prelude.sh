#!/bin/bash
# MACE prelude: the blocks the job script generators of every code after CRYSTAL share
# (contracts/QE.md Q14, CODES section 14). A generator holds the line "# MACE PRELUDE <NAME>"
# (optionally followed by NAME=value substitutions); mace.submission.site.expand_prelude
# replaces it with the lines between "# BEGIN <NAME>" and "# END <NAME>" below, with each
# @NAME@ replaced by its value, before the site settings are applied and before the generator
# runs. Nothing sources this file at run time. CRYSTAL's templates (submitcrystal23.sh,
# submit_prop.sh) keep their own copies of these lines, byte for byte (CODES section 14 K1):
# INSTALL_PIN, LOCAL_RUN, CALLBACK and MARKER are lines 50-79, 485-492, 494-563 and 564-570
# of submitcrystal23.sh; SCRATCH_GUARD is lines 81-134 with .out as @OUT@ and the sentence of
# line 132 as @NOT_RUNNING@. CALLBACK ends with the generator echo still open: the generator
# closes it.
# BEGIN INSTALL_PIN
# MACE INSTALL PIN (evaluated when the job script is generated). The job runs
# under bash --login, which re-reads ~/.bashrc; a MACE_HOME/PYTHONPATH exported
# there would decide which MACE runs this job's completion callback (follow-up
# steps, recovery). The job is pinned to the install that generates it: the
# one this generator belongs to (<install>/mace/submission/), or - for a copy
# of it, such as a workflow's workflow_scripts/ template - the MACE_HOME of
# the MACE running the copy (MACE sets it to its own install).
MACE_PIN=""
MACE_GEN_DIR=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd)
if [ "${MACE_GEN_DIR##*/}" = "submission" ] && [ -f "$MACE_GEN_DIR/../queue/manager.py" ]; then
  MACE_PIN=$(cd "$MACE_GEN_DIR/../.." && pwd)
elif [ -n "$MACE_HOME" ] && [ -f "$MACE_HOME/mace/queue/manager.py" ]; then
  MACE_PIN=$(cd "$MACE_HOME" && pwd)
fi
case "$MACE_PIN" in *"'"*|*$'\n'*) MACE_PIN="" ;; esac
if [ -n "$MACE_PIN" ]; then
  echo "MACE_SUBMIT_HOME='$MACE_PIN'" >> $1.sh
  echo '# MACE INSTALL. bash --login has re-read ~/.bashrc, whose MACE_HOME and
# PYTHONPATH may name another MACE install; the completion callback below
# (follow-up steps, recovery) runs the install that generated this script.
if [ -f "$MACE_SUBMIT_HOME/mace/queue/manager.py" ]; then
  if [ -n "$MACE_HOME" ] && [ "$MACE_HOME" != "$MACE_SUBMIT_HOME" ]; then
    echo "mace: running the submitting install $MACE_SUBMIT_HOME (the login shell set MACE_HOME=$MACE_HOME)"
  fi
  export MACE_HOME="$MACE_SUBMIT_HOME"
  export PYTHONPATH="$MACE_SUBMIT_HOME${PYTHONPATH:+:$PYTHONPATH}"
else
  echo "mace: the submitting install $MACE_SUBMIT_HOME is not readable on $(hostname); the callback uses MACE_HOME=${MACE_HOME:-(unset)}"
fi' >> $1.sh
fi
# END INSTALL_PIN
# BEGIN SCRATCH_GUARD
# SCRATCH GUARD. $SCRATCH can be EMPTY inside a job, even under bash --login
# (seen on agx-000). scratch then became /crys23, mkdir was refused, INPUT was
# never written and CRYSTAL stopped with END OF DATA IN INPUT DECK. So the
# directory is checked before anything is staged in it, and when it cannot be
# used the first writable one of these is used instead, keeping the part of
# the path after $SCRATCH:
#   1. /mnt/scratch/$USER resolved - what /etc/profile.d/hpcc.sh sets $SCRATCH
#      to on MSU HPCC, so the same directory a healthy node uses (and the one
#      a recovery looks in for OPTINFO.DAT);
#   2. .mace_scratch under the submit directory (shared; removed after a run
#      that ended normally, see SCRATCH FALLBACK CLEANUP);
#   3. $TMPDIR (node-local and removed with the job - last resort).
# With none writable the job stops here rather than run CRYSTAL on an empty
# INPUT. The directory used is written to $DIR/.$JOB.scratch, where the
# recovery reads it back.
MACE_SCRATCH_WANTED=$scratch
if [ -n "$SCRATCH" ]; then MACE_SCRATCH_SUFFIX=${scratch#"$SCRATCH"}; else MACE_SCRATCH_SUFFIX=$scratch; fi
case "$MACE_SCRATCH_SUFFIX" in /*) ;; *) MACE_SCRATCH_SUFFIX=/$MACE_SCRATCH_SUFFIX ;; esac
MACE_USER=${USER:-$(id -un 2>/dev/null)}
MACE_SCRATCH_TRY=()
[ -n "$SCRATCH" ] && MACE_SCRATCH_TRY+=("$scratch")
if [ -n "$MACE_USER" ] && [ -d "/mnt/scratch/$MACE_USER" ]; then
  MACE_SCRATCH_TRY+=("$(readlink -f "/mnt/scratch/$MACE_USER")$MACE_SCRATCH_SUFFIX")
fi
[ -n "$DIR" ] && MACE_SCRATCH_TRY+=("$DIR/.mace_scratch$MACE_SCRATCH_SUFFIX")
[ -n "$TMPDIR" ] && MACE_SCRATCH_TRY+=("$TMPDIR$MACE_SCRATCH_SUFFIX")
[ -z "$SCRATCH" ] && echo "scratch: \$SCRATCH is empty on $(hostname)"
scratch=""
for MACE_D in "${MACE_SCRATCH_TRY[@]}"; do
  if mkdir -p "$MACE_D/$JOB" 2>/dev/null && touch "$MACE_D/$JOB/.mace_write_test" 2>/dev/null; then
    rm -f "$MACE_D/$JOB/.mace_write_test"
    scratch=$MACE_D
    break
  fi
  echo "scratch: cannot write to $MACE_D/$JOB"
done
if [ -z "$scratch" ]; then
  # $DIR/$JOB@OUT@ must hold only this error. Appended to the output of the
  # last run of this job, that run (finished, or failed on something else)
  # would be read as the result of this one. The old output is kept as
  # $JOB@OUT@.prev<N>; where it cannot be moved it is overwritten.
  if [ -f "$DIR/$JOB@OUT@" ]; then
    MACE_N=1
    while [ -e "$DIR/$JOB@OUT@.prev$MACE_N" ]; do MACE_N=$((MACE_N+1)); done
    if mv "$DIR/$JOB@OUT@" "$DIR/$JOB@OUT@.prev$MACE_N" 2>/dev/null; then
      echo "scratch: kept the previous output as $JOB@OUT@.prev$MACE_N"
    else
      echo "scratch: cannot move the previous $JOB@OUT@ aside - overwriting it"
    fi
  fi
  echo "ERROR: no writable scratch directory on $(hostname) (\$SCRATCH=\"$SCRATCH\"); tried: ${MACE_SCRATCH_TRY[*]}" | tee "$DIR/$JOB@OUT@"
  echo "  @NOT_RUNNING@" | tee -a "$DIR/$JOB@OUT@"
  exit 1
fi
# END SCRATCH_GUARD
# BEGIN LOCAL_RUN
# LOCAL RUN. mace run runs this script on the node it is on, without SLURM,
# and records the result itself. No completion callback: it would submit the
# follow-up jobs from that node. Never inside a SLURM job (sbatch exports the
# environment, and a MACE_LOCAL_RUN in it must not cost a job its callback).
if [ -n "$MACE_LOCAL_RUN" ] && [ -z "$SLURM_JOB_ID" ]; then
  echo "mace run: no completion callback (local run on $(hostname))"
  exit 0
fi
# END LOCAL_RUN
# BEGIN CALLBACK_MODULES
# CALLBACK MODULES. The completion callback below runs MACE under the Python
# modules. The modules of the code itself are purged first: their toolchain
# (another GCCcore) clashes with that of the Python modules.
module purge
module load Python/3.11.3-GCCcore-12.3.0
module load Python-bundle-PyPI/2023.06-GCCcore-12.3.0
module load SciPy-bundle/2023.07-gfbf-2023a
# END CALLBACK_MODULES
# BEGIN CALLBACK
# CALLBACK PRE-CHECK. The completion step below runs MACE, which imports
# numpy, under the Python modules this job loaded (site key [modules] python).
# Where numpy does not import, the step is skipped with a message, and the job
# ends as it does when no queue manager is found.
MACE_NO_CALLBACK=
if ! python -c "import numpy" 2>/dev/null; then
    echo "mace: the completion step cannot import numpy with the Python modules this job loaded (site key [modules] python; loaded: $LOADEDMODULES), so it is skipped. The files of the run are in place: the next completion step in this database records the run, or run mace manager --callback-mode completion in $DIR"
    MACE_NO_CALLBACK=1
fi
# First check if MACE_HOME is set and use it
if [ ! -z "$MACE_HOME" ]; then
    if [ -f "$MACE_HOME/mace/queue/manager.py" ]; then
        QUEUE_MANAGER="$MACE_HOME/mace/queue/manager.py"
    elif [ -f "$MACE_HOME/enhanced_queue_manager.py" ]; then
        QUEUE_MANAGER="$MACE_HOME/enhanced_queue_manager.py"
    fi
else
    # MACE_HOME not set, try to find in PATH or relative locations
    # Try using which to find mace_cli (which we know works)
    MACE_CLI=$(which mace_cli 2>/dev/null)
    if [ ! -z "$MACE_CLI" ]; then
        # Found mace_cli, derive MACE_HOME from it
        MACE_HOME=$(dirname "$MACE_CLI")
        if [ -f "$MACE_HOME/mace/queue/manager.py" ]; then
            QUEUE_MANAGER="$MACE_HOME/mace/queue/manager.py"
        fi
    fi
fi

# If still not found, check standard relative locations
if [ -z "$QUEUE_MANAGER" ]; then
    if [ -f "$DIR/mace/queue/manager.py" ]; then
        QUEUE_MANAGER="$DIR/mace/queue/manager.py"
    elif [ -f "$DIR/../../../../mace/queue/manager.py" ]; then
        QUEUE_MANAGER="$DIR/../../../../mace/queue/manager.py"
    elif [ -f "$DIR/../../../../../mace/queue/manager.py" ]; then
        QUEUE_MANAGER="$DIR/../../../../../mace/queue/manager.py"
    elif [ -f "$DIR/enhanced_queue_manager.py" ]; then
        QUEUE_MANAGER="$DIR/enhanced_queue_manager.py"
    elif [ -f "$DIR/../../../../enhanced_queue_manager.py" ]; then
        QUEUE_MANAGER="$DIR/../../../../enhanced_queue_manager.py"
    elif [ -f "$DIR/crystal_queue_manager.py" ]; then
        QUEUE_MANAGER="$DIR/crystal_queue_manager.py"
    elif [ -f "$DIR/../../../../crystal_queue_manager.py" ]; then
        QUEUE_MANAGER="$DIR/../../../../crystal_queue_manager.py"
    fi
fi

if [ -n "$MACE_NO_CALLBACK" ]; then
    :   # the pre-check above said why
elif [ ! -z "$QUEUE_MANAGER" ]; then
    echo "Found queue manager at: $QUEUE_MANAGER"
    # Check for workflow context database
    if [ ! -z "$MACE_CONTEXT_DIR" ] && [ -f "$MACE_CONTEXT_DIR/materials.db" ]; then
        echo "Using workflow context database: $MACE_CONTEXT_DIR/materials.db"
        python "$QUEUE_MANAGER" --max-jobs 950 --reserve 50 --max-submit 10 --callback-mode completion --max-recovery-attempts 3 --db-path "$MACE_CONTEXT_DIR/materials.db"
    elif [ -n "$MACE_DB_PATH" ] && [ -f "$MACE_DB_PATH" ]; then
        # the database the queue manager recorded this job in (set when the
        # job directory is not where that database is, e.g. --organize)
        echo "Using the database this job was recorded in: $MACE_DB_PATH"
        python "$QUEUE_MANAGER" --max-jobs 950 --reserve 50 --max-submit 10 --callback-mode completion --max-recovery-attempts 3 --db-path "$MACE_DB_PATH"
    else
        python "$QUEUE_MANAGER" --max-jobs 950 --reserve 50 --max-submit 10 --callback-mode completion --max-recovery-attempts 3
    fi
else
    echo "Warning: Queue manager not found. Checked:"
    echo "  - \$MACE_HOME/mace/queue/manager.py"
    echo "  - Various relative paths from $DIR"
    echo "  Workflow progression may not continue automatically"
fi
# END CALLBACK
# BEGIN MARKER
# MACE MARKER (evaluated when the job script is generated): the cksum of the
# job script written above. mace submit writes a script whose marker still
# matches again when resource options are given, and never replaces one that
# was edited (unless --overwrite-sh).
if command -v cksum >/dev/null 2>&1; then
  echo "# MACE-generated; cksum of the lines above: $(cksum < "$1.sh" | cut -d" " -f1-2)" >> "$1.sh"
fi
# END MARKER
