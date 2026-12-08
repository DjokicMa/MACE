# The MACE SLURM test cluster (Docker): one image for the head and the compute container.
# Build context: the repository root (docker-compose.yml sets it), so requirements.txt can be copied.
# Fetched at build time, never committed: Ubuntu 24.04's slurm-wlm, slurmdbd, munge and MariaDB packages and
# MACE's Python requirements from PyPI.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends slurm-wlm slurmdbd munge mariadb-server mariadb-client \
      python3 python3-venv ca-certificates procps util-linux \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /opt/mace-build/requirements.txt
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir -r /opt/mace-build/requirements.txt

COPY tests/docker/stub_install.sh /opt/mace-build/stub_install.sh
RUN sh /opt/mace-build/stub_install.sh

# the munge key both containers share (one image): made here, at build time, and never committed
RUN rm -f /etc/munge/munge.key \
 && mungekey --create --keyfile=/etc/munge/munge.key \
 && chown munge:munge /etc/munge/munge.key \
 && chmod 0400 /etc/munge/munge.key

# the job user: `mace submit` runs as mace on the head, the job as mace on the compute node
RUN useradd --create-home --shell /bin/bash mace

COPY tests/docker/slurm/slurm.conf /etc/mace-cluster/slurm.conf
COPY tests/docker/slurm/entrypoint.sh /usr/local/bin/mace-cluster-entrypoint
RUN chmod 0755 /usr/local/bin/mace-cluster-entrypoint

ENV PATH=/opt/venv/bin:$PATH \
    MACE_CLUSTER_MODE=docker \
    SLURM_CONF=/shared/state/etc/slurm.conf \
    EBROOTCRYSTAL=/opt/crystal-stub \
    SCRATCH=/shared/scratch \
    PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/usr/local/bin/mace-cluster-entrypoint"]
