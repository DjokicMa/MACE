#!/bin/bash
# The MACE SLURM test cluster's entrypoint: renders slurm.conf and slurmdbd.conf, starts the daemons of one node
# and stays up.
#   entrypoint.sh head         MariaDB, munged, slurmdbd, slurmctld
#   entrypoint.sh compute      munged (docker mode only), slurmd
#   entrypoint.sh render DIR   writes the two configuration files to DIR and exits
# MACE_CLUSTER_MODE (set by the image):
#   docker     root in its own container; hosts head and compute on the compose network, SLURM's ports
#              (6817-6819, MariaDB 6820), each container its own munged with the key made at build time
#   userspace  Singularity: every daemon runs as the user who started the instances, which share the host's
#              network (address 127.0.0.1, ports MACE_CLUSTER_PORT to +3, default 16817-16820) and one munged
#              (the head's; its key is made at the first start under the state folder, its socket in the
#              /run/munge both instances bind)
# MACE_CLUSTER_STATE (default /shared/state) holds the configuration, the database, the spools and the logs.
set -euo pipefail

MODE=${MACE_CLUSTER_MODE:-docker}
STATE=${MACE_CLUSTER_STATE:-/shared/state}
TEMPLATE=${MACE_CLUSTER_TEMPLATE:-/etc/mace-cluster/slurm.conf}
ME=$(id -un)
case "$MODE" in
  userspace)
    PORT=${MACE_CLUSTER_PORT:-16817}
    HEAD_ADDR=127.0.0.1 COMPUTE_ADDR=127.0.0.1
    # munge's default socket: SLURM 23.11's clients ignore AuthInfo=socket= on their connections to slurmdbd
    # (sacctmgr, sacct), so both instances bind one host folder at /run/munge (tests/docker/clusters.py)
    MUNGE_SOCKET=/run/munge/munge.socket.2
    AUTHINFO="" ;;
  docker)
    PORT=6817
    HEAD_ADDR=head COMPUTE_ADDR=compute
    MUNGE_SOCKET=/run/munge/munge.socket.2
    AUTHINFO="" ;;
  *) echo "entrypoint.sh: MACE_CLUSTER_MODE is \"$MODE\", not docker or userspace" >&2; exit 2 ;;
esac
CTLD_PORT=$PORT SLURMD_PORT=$((PORT + 1)) DBD_PORT=$((PORT + 2)) DB_PORT=$((PORT + 3))
export SLURM_CONF=$STATE/etc/slurm.conf

say() { echo "mace test cluster ($MODE, $(hostname)): $*"; }

wait_for() {   # wait_for WHAT SECONDS COMMAND...: run COMMAND every second until it succeeds
  local what=$1 seconds=$2 i
  shift 2
  for ((i = 0; i < seconds; i++)); do
    "$@" >/dev/null 2>&1 && return 0
    sleep 1
  done
  say "$what did not come up within $seconds s"
  tail -n 30 "$STATE"/log/*.log 2>/dev/null || true
  exit 1
}

render() {   # render DIR: slurm.conf from the template, slurmdbd.conf (mode 600, as slurmdbd requires)
  local dir=$1 pw
  mkdir -p "$dir" "$STATE"
  if [ ! -s "$STATE/db.password" ]; then
    (umask 077 && head -c 18 /dev/urandom | base64 | tr -d '/+=\n' > "$STATE/db.password")
  fi
  pw=$(cat "$STATE/db.password")
  sed -e "s|@SLURM_USER@|$ME|g" -e "s|@HEAD_ADDR@|$HEAD_ADDR|g" -e "s|@COMPUTE_ADDR@|$COMPUTE_ADDR|g" \
      -e "s|@CTLD_PORT@|$CTLD_PORT|g" -e "s|@SLURMD_PORT@|$SLURMD_PORT|g" -e "s|@DBD_PORT@|$DBD_PORT|g" \
      -e "s|@STATE@|$STATE|g" -e "s|@AUTHINFO@|$AUTHINFO|g" "$TEMPLATE" > "$dir/slurm.conf.new"
  mv "$dir/slurm.conf.new" "$dir/slurm.conf"
  (umask 077 && cat > "$dir/slurmdbd.conf" <<EOF
# The MACE SLURM test cluster's slurmdbd.conf (written by entrypoint.sh)
AuthType=auth/munge
$AUTHINFO
DbdHost=head
DbdAddr=$HEAD_ADDR
DbdPort=$DBD_PORT
SlurmUser=$ME
StorageType=accounting_storage/mysql
StorageHost=127.0.0.1
StoragePort=$DB_PORT
StorageUser=slurm
StoragePass=$pw
StorageLoc=slurm_acct_db
LogFile=$STATE/log/slurmdbd.log
PidFile=$STATE/run/slurmdbd.pid
EOF
  )
  chmod 0600 "$dir/slurmdbd.conf"
  # SLURM 23.11's slurmd loads a cgroup plugin even with proctrack/linuxproc and task/none, and 23.11 has no
  # CgroupPlugin=disabled. Its autodetect needs a cgroup filesystem (a Singularity instance has none) and, on a
  # cgroup v2 host, the system D-Bus (a container has none: "cannot connect to dbus system daemon", slurmd then
  # stops with "Unable to initialize cgroup plugin"); cgroup/v1 loads in both and nothing uses it
  echo "CgroupPlugin=cgroup/v1" > "$dir/cgroup.conf"
}

start_munge() {
  if [ "$MODE" = docker ]; then
    install -d -o munge -g munge -m 0755 /run/munge
    runuser -u munge -- munged
  else
    install -d -m 0700 "$STATE/munge"
    if [ ! -s "$STATE/munge/munge.key" ]; then
      (umask 077 && head -c 1024 /dev/urandom > "$STATE/munge/munge.key")
    fi
    munged --force --key-file="$STATE/munge/munge.key" --socket="$MUNGE_SOCKET" \
      --pid-file="$STATE/munge/munged.pid" --log-file="$STATE/munge/munged.log" --seed-file="$STATE/munge/munged.seed"
  fi
  wait_for "munged" 30 test -S "$MUNGE_SOCKET"
}

start_head() {
  mkdir -p "$STATE"/{etc,log,run,slurmctld,mysql}
  install -d -m 1777 /shared/job /shared/scratch
  render "$STATE/etc"
  start_munge
  if [ ! -d "$STATE/mysql/mysql" ]; then
    # user space: no --user, with which mariadb-install-db makes root own its PAM tool (and stops when it cannot);
    # the user's own socket account instead
    local owner=(--user="$ME")
    [ "$MODE" = userspace ] && owner=(--auth-root-socket-user="$ME")
    mariadb-install-db --no-defaults "${owner[@]}" --datadir="$STATE/mysql" \
      --auth-root-authentication-method=socket > "$STATE/log/mariadb-install.log" 2>&1
  fi
  mariadbd --no-defaults --user="$ME" --datadir="$STATE/mysql" --socket="$STATE/run/mysqld.sock" \
    --port="$DB_PORT" --bind-address=127.0.0.1 --pid-file="$STATE/run/mysqld.pid" \
    --log-error="$STATE/log/mariadb.log" &
  local sql=(mariadb --no-defaults --socket="$STATE/run/mysqld.sock" -u "$ME")
  wait_for "MariaDB" 120 "${sql[@]}" -e "SELECT 1"
  local pw
  pw=$(cat "$STATE/db.password")
  "${sql[@]}" <<EOF
CREATE DATABASE IF NOT EXISTS slurm_acct_db;
CREATE USER IF NOT EXISTS 'slurm'@'127.0.0.1' IDENTIFIED BY '$pw';
CREATE USER IF NOT EXISTS 'slurm'@'localhost' IDENTIFIED BY '$pw';
GRANT ALL ON slurm_acct_db.* TO 'slurm'@'127.0.0.1';
GRANT ALL ON slurm_acct_db.* TO 'slurm'@'localhost';
EOF
  slurmdbd
  wait_for "slurmdbd" 120 sacctmgr -n list cluster
  sacctmgr -i add cluster mace-test > /dev/null 2>&1 || true
  slurmctld
  wait_for "slurmctld" 120 scontrol ping
  say "head up (slurmctld port $CTLD_PORT, slurmdbd port $DBD_PORT)"
}

start_compute() {
  wait_for "the head's slurm.conf" 300 test -s "$SLURM_CONF"
  # SlurmdSpoolDir (slurm.conf's slurmd-%n): slurmd does not make it
  mkdir -p "$STATE/log" "$STATE/run" "$STATE/slurmd-$(hostname)"
  if [ "$MODE" = docker ]; then
    start_munge
  else
    wait_for "the head's munged" 300 test -S "$MUNGE_SOCKET"
  fi
  slurmd
  wait_for "slurmd" 60 pgrep -u "$ME" -x slurmd
  say "compute up (slurmd port $SLURMD_PORT)"
}

case "${1:-}" in
  render) render "${2:?render needs a folder}"; exit 0 ;;
  head) start_head ;;
  compute) start_compute ;;
  *) echo "usage: entrypoint.sh head|compute|render DIR" >&2; exit 2 ;;
esac
# the daemons run in the background; the container (or instance) lives as long as this
exec sleep infinity
