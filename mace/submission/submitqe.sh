#!/bin/bash --login
# This script auto-generates a SLURM batch file for Quantum ESPRESSO (pw.x) jobs, with queue management
# support (contracts/QE.md Q14). MACE runs it after mace.submission.site.expand_prelude has replaced each
# "# MACE PRELUDE <NAME>" line with the block of prelude.sh it names and the site settings are applied;
# it is never run as it is stored. The input is <job>.pwi, the output <job>.pwo.
#
# Generation-time inputs (environment of the generator, validated by MACE and baked into the job script
# as literals; the job itself never reads them):
#   MACE_QE_NK          pools, pw.x -nk (a whole number from 1; default 1)
#   MACE_QE_PSEUDO_SRC  the absolute folder the pseudopotential files are copied from (default: the
#                       pseudo folder of the submit directory)
#   MACE_QE_PSEUDO_RUN  the folder of the run directory they are copied to: the input's pseudo_dir
#                       when it is relative (default pseudo)
#   MACE_QE_OUTDIR      the input's outdir, relative to the run directory or absolute (default out)
#   MACE_QE_PREFIX      the input's prefix (default pwscf)
#   MACE_QE_STOP_AFTER  under mace run: seconds after which pw.x is asked to stop (its --timeout less a
#                       margin, at least 60 s); otherwise the walltime less max(10 %, 10 min)

# The job name becomes the SLURM job name, the file names and the JOB variable
# of the script: one with a space or a shell character cannot be written.
case "$1" in
  ""|*[[:space:]\'\"\`\$\\\(\)\<\>\|\&\;\*\?\[\]\{\}]*)
    echo "ERROR: \"$1\" cannot be a job name (no spaces or any of ' \" \` \$ \\ ( ) < > | & ; * ? [ ] { }); rename the input" >&2
    exit 1 ;;
esac
mace_bad() { echo "ERROR: $1=\"$2\" $3" >&2; exit 1; }
MACE_NK=${MACE_QE_NK:-1}
case "$MACE_NK" in ""|0*|*[!0-9]*) mace_bad MACE_QE_NK "$MACE_NK" "is not a whole number from 1" ;; esac
MACE_PSEUDO_SRC=${MACE_QE_PSEUDO_SRC:-}
case "$MACE_PSEUDO_SRC" in ""|/*) ;; *) mace_bad MACE_QE_PSEUDO_SRC "$MACE_PSEUDO_SRC" "is not an absolute folder" ;; esac
MACE_PSEUDO_RUN=${MACE_QE_PSEUDO_RUN:-pseudo}
case "$MACE_PSEUDO_RUN" in /*|*..*) mace_bad MACE_QE_PSEUDO_RUN "$MACE_PSEUDO_RUN" "is not a folder inside the run directory" ;; esac
MACE_OUTDIR=${MACE_QE_OUTDIR:-out}
case "$MACE_OUTDIR" in *..*) mace_bad MACE_QE_OUTDIR "$MACE_OUTDIR" "may not name a parent folder" ;; esac
MACE_PREFIX=${MACE_QE_PREFIX:-pwscf}
case "$MACE_PREFIX" in */*) mace_bad MACE_QE_PREFIX "$MACE_PREFIX" "is not a file name" ;; esac
for MACE_V in "$MACE_PSEUDO_SRC" "$MACE_PSEUDO_RUN" "$MACE_OUTDIR" "$MACE_PREFIX"; do
  case "$MACE_V" in *[!A-Za-z0-9._+@/-]*) mace_bad "a generation-time input" "$MACE_V" "has a character other than letters, digits and . _ + @ / -" ;; esac
done

echo '#!/bin/bash --login' > $1.sh
echo '#SBATCH -J '$1 >> $1.sh
out=$1
file=-%J.o
outfile=$out$file
echo '#SBATCH -o '$outfile >> $1.sh
echo '#SBATCH --cpus-per-task=1' >> $1.sh
echo '#SBATCH --ntasks=32' >> $1.sh
# MACE writes the account line here when an account is set (mace site)
echo '#SBATCH -N 1' >> $1.sh
time=1
wall=-00:00:00
timewall=$time$wall
echo '#SBATCH -t '$timewall >> $1.sh
echo '#SBATCH --mem-per-cpu=4G' >> $1.sh
echo 'export JOB='$1 >> $1.sh
echo 'export DIR=$SLURM_SUBMIT_DIR
export scratch=$SCRATCH/qe
# NO SUBMIT DIRECTORY. Everything below stages from and copies back to the
# submit directory, which SLURM always sets.
if [ -z "$DIR" ]; then
  echo "ERROR: SLURM_SUBMIT_DIR is not set - this script stages from and copies back to the"
  echo "  submit directory. Submit it with sbatch, or run it on this node with: mace run $JOB.pwi"
  exit 1
fi

echo "submit directory: "
echo "$SLURM_SUBMIT_DIR"

# QE MODULES. No Python module here: the Python modules load before the
# completion callback, after a module purge (CALLBACK MODULES below).
module purge
module load QuantumESPRESSO/7.4.1-foss-2023b
export OMP_NUM_THREADS=1
' >> $1.sh
# MACE PRELUDE INSTALL_PIN
echo '
# MACE PRELUDE SCRATCH_GUARD OUT=.pwo NOT_RUNNING="Not running pw.x: its input could not be staged."
' >> $1.sh
# GENERATION-TIME VALUES (evaluated when the job script is generated, see the top of this file).
if [ -n "$MACE_PSEUDO_SRC" ]; then
  echo "MACE_PSEUDO_SRC=$MACE_PSEUDO_SRC" >> $1.sh
else
  echo 'MACE_PSEUDO_SRC=$DIR/pseudo' >> $1.sh
fi
echo "MACE_PSEUDO_RUN=$MACE_PSEUDO_RUN
MACE_OUTDIR=$MACE_OUTDIR
MACE_PREFIX=$MACE_PREFIX
MACE_NK=$MACE_NK" >> $1.sh
# WATCHDOG TIME (evaluated when the job script is generated): under mace run the
# seconds MACE passes; otherwise the walltime above less max(walltime/10, 600 s),
# none when that is not positive (contracts/QE.md Q14 block 7).
if [ -n "$MACE_QE_STOP_AFTER" ]; then
  case "$MACE_QE_STOP_AFTER" in 0*|*[!0-9]*) mace_bad MACE_QE_STOP_AFTER "$MACE_QE_STOP_AFTER" "is not a whole number of seconds from 1" ;; esac
  MACE_STOP_AFTER=$MACE_QE_STOP_AFTER
else
  MACE_T=$timewall MACE_D=""
  case "$MACE_T" in *-*) MACE_D=${MACE_T%%-*}; MACE_T=${MACE_T#*-} ;; esac
  IFS=: read -r MACE_A MACE_B MACE_C <<< "$MACE_T"
  if [ -n "$MACE_D" ] || [ -n "$MACE_C" ]; then
    MACE_W=$(( 10#${MACE_D:-0} * 86400 + 10#${MACE_A:-0} * 3600 + 10#${MACE_B:-0} * 60 + 10#${MACE_C:-0} ))
  elif [ -n "$MACE_B" ]; then
    MACE_W=$(( 10#${MACE_A:-0} * 60 + 10#$MACE_B ))
  else
    MACE_W=$(( 10#${MACE_A:-0} * 60 ))
  fi
  MACE_M=$(( MACE_W / 10 ))
  [ "$MACE_M" -lt 600 ] && MACE_M=600
  MACE_STOP_AFTER=$(( MACE_W - MACE_M ))
  [ "$MACE_STOP_AFTER" -lt 0 ] && MACE_STOP_AFTER=0
fi
echo "MACE_STOP_AFTER=$MACE_STOP_AFTER" >> $1.sh
echo '# RUN DIRECTORY AND STAGING. Each run has a directory of its own under
# $scratch/$JOB, removed at the end of every run: a QE restart starts from a
# geometry, never from this directory, and the scratch file quota counts files.
MACE_RUN="$scratch/$JOB/run-${SLURM_JOB_ID:-local-$$}"
case "$MACE_OUTDIR" in /*) MACE_OUT=$MACE_OUTDIR ;; *) MACE_OUT=$MACE_RUN/$MACE_OUTDIR ;; esac
mkdir -p "$MACE_RUN" "$MACE_OUT" "$MACE_RUN/$MACE_PSEUDO_RUN"
echo "$MACE_RUN" > "$DIR/.$JOB.scratch"
cp "$DIR/$JOB.pwi" "$MACE_RUN/"
# The pseudopotential files listed in $JOB.pseudo.sha256 (written beside the
# input), copied from the folder MACE found them in and checked against the
# checksums recorded with the input. An empty list fails the check too.
while read -r MACE_SUM MACE_F; do
  [ -n "$MACE_F" ] && cp "$MACE_PSEUDO_SRC/${MACE_F#\*}" "$MACE_RUN/$MACE_PSEUDO_RUN/" 2>/dev/null
done < "$DIR/$JOB.pseudo.sha256"
if ! (cd "$MACE_RUN/$MACE_PSEUDO_RUN" && sha256sum -c --quiet "$DIR/$JOB.pseudo.sha256"); then
  echo "MACE: pseudopotential checksum mismatch in $MACE_PSEUDO_SRC: not running pw.x" > "$DIR/$JOB.pwo"
  rm -rf "$MACE_RUN"
  rmdir "$scratch/$JOB" 2>/dev/null
  exit 1
fi

# WATCHDOG. pw.x stops cleanly, writing its data, when the file <prefix>.EXIT
# appears in its outdir: created MACE_STOP_AFTER seconds after the start. Its
# errors are not the job log: stopping it ends its sleep with a signal.
MACE_WATCHDOG=""
if [ "$MACE_STOP_AFTER" -gt 0 ]; then
  ( sleep "$MACE_STOP_AFTER" && touch "$MACE_OUT/$MACE_PREFIX.EXIT" ) 2>/dev/null &
  MACE_WATCHDOG=$!
fi

# files this run writes are newer than this marker (dated two seconds back:
# file times can be coarser than the moment between it and a fast write)
cd "$MACE_RUN" || { echo "ERROR: cannot enter $MACE_RUN. Not running pw.x."; exit 1; }
touch -d "2 seconds ago" .mace_run_start 2>/dev/null || touch .mace_run_start

# POOLS. pw.x needs the pools to divide its MPI processes: with fewer cores
# than the job asked for (the MACE local queue grants what fits), they are
# lowered to the largest divisor of SLURM_NTASKS not above MACE_NK.
case "$SLURM_NTASKS" in ""|0*|*[!0-9]*) ;; *)
  MACE_K=$MACE_NK
  while [ "$MACE_K" -gt 1 ] && [ $(( SLURM_NTASKS % MACE_K )) -ne 0 ]; do MACE_K=$(( MACE_K - 1 )); done
  if [ "$MACE_K" != "$MACE_NK" ]; then
    echo "MACE: pw.x runs with $MACE_K pools (-nk), not $MACE_NK: the job has $SLURM_NTASKS MPI processes ([qe] pools sets the pools)"
    MACE_NK=$MACE_K
  fi ;;
esac

mpirun -n "$SLURM_NTASKS" pw.x -nk "$MACE_NK" -i "$JOB.pwi" > "$DIR/$JOB.pwo" 2>&1

# COPY BACK AND CLEANUP. The watchdog stops: its sleep first (by parent pid),
# then the subshell, so no sleep outlives the job; waiting for it keeps the
# shell from reporting it terminated in the job log. The XML this run wrote goes
# next to the output; the run directory is removed (the explicit path only).
if [ -n "$MACE_WATCHDOG" ]; then
  pkill -P "$MACE_WATCHDOG" 2>/dev/null; kill "$MACE_WATCHDOG" 2>/dev/null; wait "$MACE_WATCHDOG" 2>/dev/null
fi
MACE_XML="$MACE_OUT/$MACE_PREFIX.save/data-file-schema.xml"
[ -s "$MACE_XML" ] && [ "$MACE_XML" -nt .mace_run_start ] && cp "$MACE_XML" "$DIR/$JOB.xml"
echo "MACE: $(find "$MACE_RUN" | wc -l) files in $MACE_RUN" >> "$DIR/$JOB.pwo"
cd "$DIR" || echo "WARNING: cannot enter $DIR; the steps below use full paths"
rm -rf "$MACE_RUN"
rmdir "$scratch/$JOB" 2>/dev/null

# SCRATCH FALLBACK CLEANUP. When the scratch guard had to fall back, the output
# says where pw.x ran; the empty folders of the submit-directory fallback
# (.mace_scratch, on the shared file system) are removed.
if [ "$scratch" != "$MACE_SCRATCH_WANTED" ]; then
  MACE_NOTE="scratch: pw.x ran in $scratch/$JOB instead of $MACE_SCRATCH_WANTED/$JOB (on $(hostname))"
  if [ "$scratch" = "$DIR/.mace_scratch$MACE_SCRATCH_SUFFIX" ]; then
    MACE_D=$scratch
    while [ "$MACE_D" != "$DIR" ] && rmdir "$MACE_D" 2>/dev/null; do MACE_D=$(dirname "$MACE_D"); done
  fi
  echo "$MACE_NOTE"
  echo "$MACE_NOTE" >> "$DIR/$JOB.pwo"
fi
# END SCRATCH FALLBACK CLEANUP

# MACE PRELUDE LOCAL_RUN

# MACE PRELUDE CALLBACK_MODULES
# MACE PRELUDE CALLBACK
' >> $1.sh
# MACE PRELUDE MARKER
# NOTE: Job submission is handled by the calling script (mace submit / mace run).
