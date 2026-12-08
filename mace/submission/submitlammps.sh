#!/bin/bash --login
# This script auto-generates a SLURM batch file for LAMMPS jobs, with queue management support
# (contracts/LAMMPS.md L12 LK32, LC6, LC7). MACE runs it after mace.submission.site.expand_prelude has
# replaced each "# MACE PRELUDE <NAME>" line with the block of prelude.sh it names and the site settings
# are applied; it is never run as it is stored. The input is <job>.lmp with its data file <job>.data; the
# output is <job>.log (LAMMPS -log), the launcher's own output <job>.screen (LC6).
#
# Generation-time inputs (environment of the generator, validated by MACE and baked into the job script
# as literals; the job itself never reads them):
#   MACE_LAMMPS_GPUS            GPUs per job (a whole number; 0, the default, writes the CPU variant)
#   MACE_LAMMPS_GPU_DEVICE      the GPU a mace run uses, [lammps] gpu_device (a whole number; default 0)
#   MACE_LAMMPS_GPU_MODULES     the GPU variant's modules, [modules] lammps_gpu, separated by spaces
#                               (empty: no module, LAMMPS from [lammps] bin_dir)
#   MACE_LAMMPS_KOKKOS_THREADS  CPU variant: the KOKKOS threads per rank when [lammps] kokkos_cpu is
#                               true (0, the default: the plain styles, no KOKKOS flags)

# The job name becomes the SLURM job name, the file names and the JOB variable
# of the script: one with a space or a shell character cannot be written.
case "$1" in
  ""|*[[:space:]\'\"\`\$\\\(\)\<\>\|\&\;\*\?\[\]\{\}]*)
    echo "ERROR: \"$1\" cannot be a job name (no spaces or any of ' \" \` \$ \\ ( ) < > | & ; * ? [ ] { }); rename the input" >&2
    exit 1 ;;
esac
mace_bad() { echo "ERROR: $1=\"$2\" $3" >&2; exit 1; }
MACE_GPUS=${MACE_LAMMPS_GPUS:-0}
case "$MACE_GPUS" in ""|0?*|*[!0-9]*) mace_bad MACE_LAMMPS_GPUS "$MACE_GPUS" "is not a whole number from 0" ;; esac
MACE_GPU_DEVICE=${MACE_LAMMPS_GPU_DEVICE:-0}
case "$MACE_GPU_DEVICE" in ""|0?*|*[!0-9]*) mace_bad MACE_LAMMPS_GPU_DEVICE "$MACE_GPU_DEVICE" "is not a whole number from 0" ;; esac
MACE_KK_THREADS=${MACE_LAMMPS_KOKKOS_THREADS:-0}
case "$MACE_KK_THREADS" in ""|0?*|*[!0-9]*) mace_bad MACE_LAMMPS_KOKKOS_THREADS "$MACE_KK_THREADS" "is not a whole number from 0" ;; esac
MACE_GPU_MODULES=${MACE_LAMMPS_GPU_MODULES-LAMMPS/2Aug2023_update2-foss-2023a-kokkos-CUDA-12.1.1}
case "$MACE_GPU_MODULES" in *[!A-Za-z0-9._+/\ -]*) mace_bad MACE_LAMMPS_GPU_MODULES "$MACE_GPU_MODULES" "has a character other than letters, digits, spaces and . _ + / -" ;; esac

echo '#!/bin/bash --login' > $1.sh
echo '#SBATCH -J '$1 >> $1.sh
out=$1
file=-%J.o
outfile=$out$file
echo '#SBATCH -o '$outfile >> $1.sh
echo '#SBATCH --cpus-per-task=1' >> $1.sh
echo '#SBATCH --ntasks=8' >> $1.sh
# MACE writes the account line here when an account is set (mace site)
echo '#SBATCH -N 1' >> $1.sh
time=04
wall=:00:00
timewall=$time$wall
echo '#SBATCH -t '$timewall >> $1.sh
echo '#SBATCH --mem-per-cpu=2G' >> $1.sh
# GPU variant (evaluated when the job script is generated): the GPUs of the job, with
# the GPU type of [lammps] gpu_type when it is set (generation-time input MACE_LAMMPS_GPU_TYPE,
# letters, digits and . _ -; SLURM's --gpus=[type:]number): --gpus=<type>:<n>, else --gpus=<n>
MACE_GPU_TYPE=${MACE_LAMMPS_GPU_TYPE:-}
case "$MACE_GPU_TYPE" in *[!A-Za-z0-9._-]*) mace_bad MACE_LAMMPS_GPU_TYPE "$MACE_GPU_TYPE" "has a character other than letters, digits and . _ -" ;; esac
if [ "$MACE_GPUS" -gt 0 ]; then
  MACE_N=$MACE_GPUS; [ -n "$MACE_GPU_TYPE" ] && MACE_GPUS=$MACE_GPU_TYPE:$MACE_GPUS
  echo "#SBATCH --gpus=$MACE_GPUS" >> $1.sh
  MACE_GPUS=$MACE_N
fi
echo 'export JOB='$1 >> $1.sh
echo 'export DIR=$SLURM_SUBMIT_DIR
export scratch=$SCRATCH/lammps
# NO SUBMIT DIRECTORY. Everything below stages from and copies back to the
# submit directory, which SLURM always sets.
if [ -z "$DIR" ]; then
  echo "ERROR: SLURM_SUBMIT_DIR is not set - this script stages from and copies back to the"
  echo "  submit directory. Submit it with sbatch, or run it on this node with: mace run $JOB.lmp"
  exit 1
fi

echo "submit directory: "
echo "$SLURM_SUBMIT_DIR"

# LAMMPS MODULES. No Python module here: the Python modules load before the
# completion callback, after a module purge (CALLBACK MODULES below).
module purge
' >> $1.sh
# MODULES (evaluated when the job script is generated): the GPU variant loads
# [modules] lammps_gpu, the CPU variant [modules] lammps (the line below, in
# double quotes: the site layer may put a comment with a ' in its place).
if [ "$MACE_GPUS" -gt 0 ]; then
  if [ -n "${MACE_GPU_MODULES// /}" ]; then
    for MACE_M in $MACE_GPU_MODULES; do echo "module load $MACE_M" >> $1.sh; done
  else
    echo "# MACE: no lammps GPU module (lammps from the site's [lammps] bin_dir)" >> $1.sh
  fi
else
  echo "# CPU variant
module load LAMMPS/2Aug2023_update2-foss-2023a-kokkos
" >> $1.sh
fi
echo '# threads per rank ([lammps] threads)
export OMP_NUM_THREADS=1
' >> $1.sh
# MACE PRELUDE INSTALL_PIN
echo '
# IN PLACE (--no-scratch, which adds MACE_NO_SCRATCH=1 after the next line):
# LAMMPS runs in the submit directory, with no scratch guard, no run directory
# and no copy back.
MACE_NO_SCRATCH=""
if [ -z "$MACE_NO_SCRATCH" ]; then
# MACE PRELUDE SCRATCH_GUARD OUT=.log NOT_RUNNING="Not running LAMMPS: its input could not be staged."
fi
' >> $1.sh
# GENERATION-TIME VALUES (evaluated when the job script is generated, see the top
# of this file): LAMMPS's KOKKOS flags (doc Speed_kokkos), none for the plain styles.
if [ "$MACE_GPUS" -gt 0 ]; then
  MACE_FLAGS="-k on g $MACE_GPUS -sf kk"
elif [ "$MACE_KK_THREADS" -gt 0 ]; then
  MACE_FLAGS="-k on t $MACE_KK_THREADS -sf kk"
else
  MACE_FLAGS=""
fi
echo "MACE_LMP_FLAGS=\"$MACE_FLAGS\"" >> $1.sh
# GPU DEVICE (GPU variant only, evaluated when the job script is generated): the
# device of [lammps] gpu_device under mace run; under SLURM the scheduler assigns it.
if [ "$MACE_GPUS" -gt 0 ]; then
  echo '# GPU DEVICE. Under mace run the job uses the GPU of [lammps] gpu_device;
# under SLURM the scheduler assigns the GPUs of the job.' >> $1.sh
  echo 'if [ -n "${MACE_LOCAL_RUN:-}" ]; then export CUDA_VISIBLE_DEVICES='$MACE_GPU_DEVICE'; fi' >> $1.sh
fi
echo '# RUN DIRECTORY AND STAGING. Each run has a directory of its own under
# $scratch/$JOB: the input and its data file are copied in, the outputs copied
# back, and the directory removed at the end of the run. A run that does not
# reach the end (a walltime kill) leaves it there; $DIR/.$JOB.scratch names it.
# In place, the run directory is the submit directory: nothing is staged.
if [ -n "$MACE_NO_SCRATCH" ]; then
MACE_RUN=$DIR
else
MACE_RUN="$scratch/$JOB/run-${SLURM_JOB_ID:-local-$$}"
mkdir -p "$MACE_RUN"
echo "$MACE_RUN" > "$DIR/.$JOB.scratch"
if ! cp "$DIR/$JOB.lmp" "$DIR/$JOB.data" "$MACE_RUN/"; then
  echo "MACE: cannot copy $JOB.lmp and $JOB.data to $MACE_RUN: not running LAMMPS" > "$DIR/$JOB.screen"
  rm -rf "$MACE_RUN"
  exit 1
fi
fi

# files this run writes are newer than this marker (dated two seconds back:
# file times can be coarser than the moment between it and a fast write)
cd "$MACE_RUN" || { echo "ERROR: cannot enter $MACE_RUN. Not running LAMMPS."; exit 1; }
touch -d "2 seconds ago" .mace_run_start 2>/dev/null || touch .mace_run_start

mpirun -n "$SLURM_NTASKS" lmp $MACE_LMP_FLAGS -in "$JOB.lmp" -log "$JOB.log" > "$JOB.screen" 2>&1

# COPY BACK AND CLEANUP. The files this run wrote go to the submit directory:
# the log, the launcher output (errors of every rank, LC6), the trajectory and
# the final frame and data file; the run directory is removed (the explicit
# path only). MACE writes its own lines into the log only when LAMMPS wrote
# one in this run, else into the launcher output. In place, the outputs are
# already there: only the start marker is removed.
if [ -n "$MACE_NO_SCRATCH" ]; then
rm -f .mace_run_start
else
MACE_N=$(find "$MACE_RUN" | wc -l)
for MACE_F in "$JOB.log" "$JOB.screen" "$JOB.lammpstrj" "${JOB}_final.lammpstrj" "${JOB}_final.data"; do
  [ -f "$MACE_F" ] && [ "$MACE_F" -nt .mace_run_start ] && cp "$MACE_F" "$DIR/"
done
if [ -f "$JOB.log" ] && [ "$JOB.log" -nt .mace_run_start ]; then
  echo "MACE: $MACE_N files in $MACE_RUN" >> "$DIR/$JOB.log"
  MACE_LOG_TO="$DIR/$JOB.log"
else
  echo "MACE: $MACE_N files in $MACE_RUN (LAMMPS wrote no $JOB.log)" >> "$DIR/$JOB.screen"
  MACE_LOG_TO="$DIR/$JOB.screen"
fi
cd "$DIR" || echo "WARNING: cannot enter $DIR; the steps below use full paths"
rm -rf "$MACE_RUN"
rmdir "$scratch/$JOB" 2>/dev/null

# SCRATCH FALLBACK CLEANUP. When the scratch guard had to fall back, the log
# says where LAMMPS ran; the empty folders of the submit-directory fallback
# (.mace_scratch, on the shared file system) are removed.
if [ "$scratch" != "$MACE_SCRATCH_WANTED" ]; then
  MACE_NOTE="scratch: LAMMPS ran in $scratch/$JOB instead of $MACE_SCRATCH_WANTED/$JOB (on $(hostname))"
  if [ "$scratch" = "$DIR/.mace_scratch$MACE_SCRATCH_SUFFIX" ]; then
    MACE_D=$scratch
    while [ "$MACE_D" != "$DIR" ] && rmdir "$MACE_D" 2>/dev/null; do MACE_D=$(dirname "$MACE_D"); done
  fi
  echo "$MACE_NOTE"
  echo "$MACE_NOTE" >> "$MACE_LOG_TO"
fi
fi
# END SCRATCH FALLBACK CLEANUP

# MACE PRELUDE LOCAL_RUN

# MACE PRELUDE CALLBACK_MODULES
# MACE PRELUDE CALLBACK
' >> $1.sh
# MACE PRELUDE MARKER
# NOTE: Job submission is handled by the calling script (mace submit / mace run).
