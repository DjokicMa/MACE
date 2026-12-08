#!/bin/sh
# Installs the stub CRYSTAL into a test cluster image (run once at build time, as root, by the Dockerfiles and
# slurm.def). The stub itself is read at run time from the MACE checkout mounted read-only at /opt/mace.
#   /opt/crystal-stub/bin/{Pcrystal,Pproperties}   wrappers of /opt/mace/tests/docker/stub_crystal.py ($EBROOTCRYSTAL)
#   /usr/local/bin/mpirun                          runs the program once, without MPI (the stub is serial)
#   /etc/profile.d/mace-test-cluster.sh            the job environment (a MACE job script runs under bash --login)
# Outside an image (the local queue's live test): MACE_STUB_PREFIX names a folder that takes the place of /,
# MACE_STUB_SCRIPT the stub of the checkout in use, MACE_STUB_PYTHON the interpreter that runs it.
set -eu
PREFIX=${MACE_STUB_PREFIX:-}
STUB=${MACE_STUB_SCRIPT:-/opt/mace/tests/docker/stub_crystal.py}
PYTHON=${MACE_STUB_PYTHON:-python3}
mkdir -p "$PREFIX/opt/crystal-stub/bin" "$PREFIX/usr/local/bin" "$PREFIX/etc/profile.d"
# the image's mount points (the checkout and the shared volume)
[ -n "$PREFIX" ] || mkdir -p /opt/mace /shared
for prog in Pcrystal Pproperties; do
  printf '#!/bin/sh\nexec %s %s --program %s "$@"\n' "$PYTHON" "$STUB" "$prog" > "$PREFIX/opt/crystal-stub/bin/$prog"
  chmod 0755 "$PREFIX/opt/crystal-stub/bin/$prog"
done
cat > "$PREFIX/usr/local/bin/mpirun" <<'EOF'
#!/bin/sh
# The test clusters' mpirun: drops the launcher options (-n N, -np N, other -options) and runs the program once.
while [ $# -gt 0 ]; do
  case "$1" in
    -n|-np|-N|--np|-ppn|-host|-hosts|-machinefile) shift 2 ;;
    -*) shift ;;
    *) break ;;
  esac
done
exec "$@"
EOF
chmod 0755 "$PREFIX/usr/local/bin/mpirun"
cat > "$PREFIX/etc/profile.d/mace-test-cluster.sh" <<'EOF'
# The MACE test cluster's job environment: the Python with MACE's requirements, the stub CRYSTAL, scratch on the
# shared volume, the cluster's SLURM configuration.
case ":$PATH:" in *:/opt/venv/bin:*) ;; *) PATH=/opt/venv/bin:$PATH ;; esac
# a PBS job starts with pbs_mom's own PATH (/bin:/usr/bin), not the submitter's: the stub mpirun is in /usr/local/bin
case ":$PATH:" in *:/usr/local/bin:*) ;; *) PATH=$PATH:/usr/local/bin ;; esac
export PATH
export EBROOTCRYSTAL=/opt/crystal-stub
export SCRATCH=/shared/scratch
export PYTHONDONTWRITEBYTECODE=1
export SLURM_CONF=/shared/state/etc/slurm.conf
EOF
chmod 0644 "$PREFIX/etc/profile.d/mace-test-cluster.sh"
