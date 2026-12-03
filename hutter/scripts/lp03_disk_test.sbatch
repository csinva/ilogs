#!/usr/bin/env bash
# Is fx2-cmix-T's encode slowed by its mmap'd PPMd state (ppm.temp, ~15 GB) living on NFS? Two encodes of enwik9 side by
# side on one node, one core each, for 50 min: run dir on node-local disk (/tmp, /dev/vda1) vs on NFS (/data20).
# Compares the progress reached and cmix's own ETA. Killed at the end (no archive is produced).
#SBATCH --job-name=lp03-hutter-disktest
#SBATCH --partition=P4
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -uo pipefail
R=/data20/chandan.singh/hutter; C=$R/build/fx2-cmix-T/run/cmix
L=/tmp/$USER-hutter-disktest; N=$R/runs/disktest_nfs
rm -rf $L $N; mkdir -p $L $N; trap "rm -rf $L" EXIT
cp $R/enwik9/enwik9 $L/enwik9; ln -s $R/enwik9/enwik9 $N/enwik9
echo "host $(hostname); /tmp: $(df -h /tmp | tail -1)"
cpus=($(grep Cpus_allowed_list /proc/self/status | cut -f2 | tr ',-' '  '))
for d in $L $N; do cp $C $d/; done
(cd $L && exec taskset -c ${cpus[0]} timeout 3000 ./cmix -e enwik9 enwik9.comp > log 2>&1) &
(cd $N && exec taskset -c ${cpus[1]} timeout 3000 ./cmix -e enwik9 enwik9.comp > log 2>&1) &
wait
for d in $L $N; do echo "$d: $(tail -c 300 $d/log | tr '\r' '\n' | grep progress | tail -1)"; done
rm -rf $N
