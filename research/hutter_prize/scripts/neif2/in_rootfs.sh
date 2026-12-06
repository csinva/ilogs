#!/bin/bash
# Run a command inside the unprivileged Ubuntu 24.04 tree made by make_rootfs.py (bwrap, no root:
# the caller's uid is kept, no network).  usage: in_rootfs.sh <host work dir> <command...>
# The work dir is mounted read-write at /work, which is also the cwd.
set -eu
ROOTFS="${NEIF2_ROOTFS:-/data20/chandan.singh/hutter/toolchain18/noble-rootfs}"
WORK="$(cd "$1" && pwd -P)"; shift
BWRAP="$(command -v bwrap || echo /data20/chandan.singh/hutter/toolchain18/bin/bwrap)"  # compute nodes have no bwrap: copy of the login node binary
exec "$BWRAP" --unshare-all --die-with-parent \
  --ro-bind "$ROOTFS" / --proc /proc --dev /dev --tmpfs /tmp \
  --bind "$WORK" /work --chdir /work \
  --clearenv --setenv PATH /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  --setenv HOME /work --setenv LC_ALL C --setenv LANG C --setenv TZ UTC \
  "$@"
