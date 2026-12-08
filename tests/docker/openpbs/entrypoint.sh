#!/bin/bash
# The MACE OpenPBS test cluster's entrypoint (Docker, as root): writes /etc/pbs.conf for one node, starts its PBS
# services and stays up.
#   entrypoint.sh head      pbs_server, pbs_sched, pbs_comm (and the data service); one execution node, compute
#   entrypoint.sh compute   pbs_mom, reporting to head
# The node is declared as large as a MACE CRYSTAL job script asks by default (32 CPUs, 5 GB per CPU).
set -euo pipefail

ROLE=${1:-}
PBS_HOME=/var/spool/pbs

say() { echo "mace test cluster (openpbs, $(hostname)): $*"; }

wait_for() {   # wait_for WHAT SECONDS COMMAND...: run COMMAND every second until it succeeds
  local what=$1 seconds=$2 i
  shift 2
  for ((i = 0; i < seconds; i++)); do
    "$@" >/dev/null 2>&1 && return 0
    sleep 1
  done
  say "$what did not come up within $seconds s"
  tail -n 30 "$PBS_HOME"/server_logs/* "$PBS_HOME"/mom_logs/* 2>/dev/null || true
  exit 1
}

start_pbs() {   # the node's PBS services (pbs_init.d start)
  # The head's first start also makes the data service's database; the image's pbs_db_utility waits until the data
  # service accepts connections before it creates it (Dockerfile, ds_wait.sh), so one start is enough.
  /opt/pbs/libexec/pbs_init.d start && return 0
  say "PBS did not start"
  tail -n 30 "$PBS_HOME"/spool/db_start.log "$PBS_HOME"/datastore/pg_log/* 2>/dev/null || true
  exit 1
}

write_conf() {   # write_conf SERVER MOM: 1 or 0 for the server-side services and for pbs_mom
  cat > /etc/pbs.conf <<EOF
PBS_SERVER=head
PBS_START_SERVER=$1
PBS_START_SCHED=$1
PBS_START_COMM=$1
PBS_START_MOM=$2
PBS_EXEC=/opt/pbs
PBS_HOME=$PBS_HOME
PBS_CORE_LIMIT=unlimited
PBS_SCP=/usr/bin/scp
EOF
}

case "$ROLE" in
  head)
    install -d -m 1777 /shared/job /shared/scratch
    write_conf 1 0
    start_pbs
    export PATH=/opt/pbs/bin:$PATH
    wait_for "pbs_server" 120 qstat -B
    qmgr -c "set server flatuid = true"
    qmgr -c "set server job_history_enable = true"
    qmgr -c "set server scheduling = true"
    qmgr -c "create node compute" || true
    qmgr -c "set node compute resources_available.ncpus = 32"
    qmgr -c "set node compute resources_available.mem = 192gb"
    say "head up"
    ;;
  compute)
    write_conf 0 1
    # job files on /shared are copied, not sent with scp
    printf '$clienthost head\n$usecp *:/shared/ /shared/\n' > "$PBS_HOME/mom_priv/config"
    start_pbs
    say "compute up"
    ;;
  *) echo "usage: entrypoint.sh head|compute" >&2; exit 2 ;;
esac
# the services run in the background; the container lives as long as this
exec sleep infinity
