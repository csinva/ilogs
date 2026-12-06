#!/bin/bash
# Run a command inside the noble tree with /data20/chandan.singh/hutter bound read-write at the SAME path and the
# caller's cwd and environment kept (only PATH is replaced).  For tools that must run against glibc 2.39 (the plain
# neif2 dev builds need GLIBC_2.38; our hosts have 2.35) while the caller's scripts run on the host:
#   - as GATE of training/tf/2_package/build_package.sh (prefix of every coder run)
#   - behind the compiler shims in shims/ (clang++-18, clang-18 on the host PATH)
# The mount point /data20/chandan.singh/hutter exists as an empty directory inside the tree.
# usage: rootfs_exec.sh <command...>   (cwd must lie under /data20/chandan.singh/hutter)
set -eu
ROOTFS="${NEIF2_ROOTFS:-/data20/chandan.singh/hutter/toolchain18/noble-rootfs}"
BWRAP="$(command -v bwrap || echo /data20/chandan.singh/hutter/toolchain18/bin/bwrap)"
exec "$BWRAP" --unshare-net --die-with-parent \
  --ro-bind "$ROOTFS" / --proc /proc --dev /dev --tmpfs /tmp \
  --bind /data20/chandan.singh/hutter /data20/chandan.singh/hutter --chdir "$PWD" \
  --setenv PATH /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  "$@"
