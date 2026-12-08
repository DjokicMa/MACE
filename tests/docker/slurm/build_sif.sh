#!/bin/bash
# Builds the image of slurm.def where `singularity build --fakeroot` cannot run: a user with no /etc/subuid range
# on a setuid SingularityCE install ("could not use fakeroot: no mapping entry found in /etc/subuid"). It does what
# the build would do, without root: unpacks the definition's base image into a sandbox, copies its %files, runs its
# %post as root in a user namespace (`unshare -U -r`, the host's `fakeroot` for the package scripts' chown calls to
# users the namespace does not map),
# writes its %environment and %startscript, and packs the sandbox into the image.
#   tests/docker/slurm/build_sif.sh <image>.sif <work folder>
# Run it from the repository root (the %files sources are relative to it). The work folder must not exist; it holds
# the sandbox (about 2 GB) and is deleted at the end. Needs: singularity (or apptainer), unshare, fakeroot.
set -euo pipefail
# every file of the image is root's once packed: what the build makes must be readable by the user who runs it
umask 022

out=${1:?usage: build_sif.sh <image>.sif <work folder>}
work=${2:?usage: build_sif.sh <image>.sif <work folder>}
def=tests/docker/slurm/slurm.def
[ -f "$def" ] || { echo "build_sif.sh: run it from the repository root ($def not found)" >&2; exit 2; }
[ ! -e "$work" ] || { echo "build_sif.sh: $work exists; name a new folder" >&2; exit 2; }
exe=$(command -v singularity || command -v apptainer) ||
  { echo "build_sif.sh: no singularity or apptainer" >&2; exit 2; }
fakeroot=$(command -v fakeroot) || { echo "build_sif.sh: no fakeroot on PATH" >&2; exit 2; }

section() {   # section NAME: the body of the definition's %NAME section
  awk -v s="%$1" '/^%/ {on = ($1 == s); next} on' "$def"
}
header() {    # header KEY: a header line's value (Bootstrap, From)
  sed -n "s/^$1:[[:space:]]*//p" "$def" | head -n 1
}

[ "$(header Bootstrap)" = docker ] || { echo "build_sif.sh: $def does not bootstrap from docker" >&2; exit 2; }
mkdir -p "$work"
sb=$work/rootfs
trap 'chmod -R u+w "$work" 2>/dev/null; rm -rf "$work"' EXIT
"$exe" build --sandbox "$sb" "docker://$(header From)"

# %files: "source destination", sources relative to the repository root
section files | while read -r src dst; do
  [ -n "$src" ] || continue
  mkdir -p "$sb$(dirname "$dst")"
  cp "$src" "$sb$dst"
done

# the faked root inside the sandbox: fakeroot's preload library at the host's path (the package scripts run under
# it after chroot), the host's DNS, apt without its unprivileged sandbox user, no service started by a package
paths=$(sed -n 's/^PATHS=//p' "$fakeroot" | head -n 1)
for dir in ${paths//:/ }; do
  if [ -d "$dir" ]; then
    mkdir -p "$sb$dir"
    cp -a "$dir"/. "$sb$dir"/
  fi
done
cp --remove-destination /etc/resolv.conf "$sb/etc/resolv.conf"
printf 'APT::Sandbox::User "root";\n' > "$sb/etc/apt/apt.conf.d/00mace-build"
printf '#!/bin/sh\nexit 101\n' > "$sb/usr/sbin/policy-rc.d"
chmod 0755 "$sb/usr/sbin/policy-rc.d"
section post > "$sb/.mace-post.sh"

unshare -U -r -m -p -f --mount-proc bash -c '
  set -e
  sb=$1 fakeroot=$2
  mount --rbind /dev "$sb/dev"
  mount -t proc proc "$sb/proc"
  # only uid 0 is mapped: a real chown to another user fails with EINVAL, which fakeroot would pass on
  FAKEROOTDONTTRYCHOWN=1 "$fakeroot" -- chroot "$sb" /bin/sh -ex /.mace-post.sh
' build_sif "$sb" "$fakeroot"

rm -f "$sb/.mace-post.sh" "$sb/usr/sbin/policy-rc.d" "$sb/etc/apt/apt.conf.d/00mace-build" "$sb/etc/resolv.conf"
: > "$sb/etc/resolv.conf"
for dir in ${paths//:/ }; do
  case "$dir" in /usr/lib/*/libfakeroot | /usr/lib/libfakeroot | /usr/lib64/libfakeroot) rm -rf "$sb$dir" ;; esac
done

# %environment and %startscript where Singularity keeps them
section environment > "$sb/.singularity.d/env/90-environment.sh"
{ echo '#!/bin/sh'; section startscript; } > "$sb/.singularity.d/startscript"
chmod 0755 "$sb/.singularity.d/env/90-environment.sh" "$sb/.singularity.d/startscript"

"$exe" build "$out" "$sb"
