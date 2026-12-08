# The MACE OpenPBS test cluster (Docker only: pbs_server and pbs_mom run as root): one image for the head and the
# compute container. Build context: the repository root (docker-compose.yml sets it).
# Fetched at build time, never committed: Ubuntu 22.04's build tools and libraries, the OpenPBS release source
# (pinned version and sha256 below; AGPL-3.0), built and installed in the image, and MACE's Python requirements.
# Ubuntu 22.04, not the SLURM image's 24.04: OpenPBS 23.06.06 builds against the system Python, and it does not
# compile with 24.04's Python 3.12 ("pbs_python_external.c: fatal error: eval.h: No such file or directory");
# 22.04 has Python 3.10 for it, and Python 3.11 for MACE.
FROM ubuntu:22.04

# github.com/openpbs/openpbs/archive/refs/tags/v23.06.06.tar.gz, its sha256 taken when it was pinned (2026-11-14)
ARG OPENPBS_VERSION=23.06.06
ARG OPENPBS_SHA256=689df6caa101422237118d81f9cfb0e6cad432209c77a6b3b8021cf984a91a90
# parallel make jobs of the OpenPBS build (a small default: the build never takes every core of the host)
ARG OPENPBS_MAKE_JOBS=4

ENV DEBIAN_FRONTEND=noninteractive
# OpenPBS's INSTALL lists the Debian build and run packages; libncurses-dev is the ncurses-dev it names
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc g++ make libtool autoconf automake pkg-config \
      libhwloc-dev libx11-dev libxt-dev libedit-dev libical-dev libncurses-dev perl \
      postgresql postgresql-contrib postgresql-server-dev-all python3-dev tcl-dev tk-dev swig libexpat-dev \
      libssl-dev libxext-dev libxft-dev expat tcl tk curl ca-certificates \
      python3 python3.11 python3.11-venv procps hostname \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/openpbs.tar.gz \
      "https://github.com/openpbs/openpbs/archive/refs/tags/v${OPENPBS_VERSION}.tar.gz" \
 && echo "${OPENPBS_SHA256}  /tmp/openpbs.tar.gz" | sha256sum -c - \
 && tar -C /tmp -xzf /tmp/openpbs.tar.gz \
 && cd "/tmp/openpbs-${OPENPBS_VERSION}" \
 && ./autogen.sh \
 && ./configure --prefix=/opt/pbs \
 && make -j"${OPENPBS_MAKE_JOBS}" \
 && make install \
 && /opt/pbs/libexec/pbs_postinstall \
 && chmod 4755 /opt/pbs/sbin/pbs_iff /opt/pbs/sbin/pbs_rcp \
 && cd / \
 && rm -rf "/tmp/openpbs-${OPENPBS_VERSION}" /tmp/openpbs.tar.gz

COPY requirements.txt /opt/mace-build/requirements.txt
RUN python3.11 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir -r /opt/mace-build/requirements.txt

COPY tests/docker/stub_install.sh /opt/mace-build/stub_install.sh
RUN sh /opt/mace-build/stub_install.sh

# the job user: `mace submit` runs as mace on the head, the job as mace on the compute node
RUN useradd --create-home --shell /bin/bash mace

# The head's first start makes the data service's database (pbs_habitat, then pbs_db_utility), and OpenPBS starts
# PostgreSQL without waiting ("pg_ctl -W start") and checks only its process before createdb: ds_wait.sh goes in
# before that createdb and waits, at most 120 s, until the data service accepts connections (pg_isready). The build
# stops if the createdb line is not found.
COPY tests/docker/openpbs/ds_wait.sh /opt/mace-build/ds_wait.sh
RUN perl -0777 -i -pe 'BEGIN { local $/; open(my $f, "<", shift @ARGV) or die; $w = <$f> } s/(?=^\terr=`su \$\{user\} -c "\/bin\/sh -c \x27\$\{PGSQL_LIBSTR\} \$\{bin_dir\}\/createdb )/$w/m or die "pbs_db_utility: the createdb line was not found\n"' \
      /opt/mace-build/ds_wait.sh /opt/pbs/libexec/pbs_db_utility \
 && grep -q pg_isready /opt/pbs/libexec/pbs_db_utility

COPY tests/docker/openpbs/entrypoint.sh /usr/local/bin/mace-cluster-entrypoint
RUN chmod 0755 /usr/local/bin/mace-cluster-entrypoint

ENV PATH=/opt/venv/bin:/opt/pbs/bin:$PATH \
    EBROOTCRYSTAL=/opt/crystal-stub \
    SCRATCH=/shared/scratch \
    PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/usr/local/bin/mace-cluster-entrypoint"]
