#!/bin/bash
#SBATCH -p P4
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --job-name=ilhp01-cpu-cost
#SBATCH --cpus-per-task=1
#SBATCH --mem=14G
#SBATCH --time=07:00:00
#SBATCH --output=/data20/chandan.singh/hutter/build/neif2/cpu/logs/%x-%j.out
# Run a plain neif2 build (with the costdump patch) on enwik9 with "-e" and stop after STOP coder-stream bytes.
# usage: sbatch --export=ALL,BIN=<cmix>,TAG=<name>,STOP=<bytes>[,DUMP=1][,NEIF_KO=<mask>,NEIF_KO_FROM=<pos>][,TUNE=a:b:c:d] ilhp01_cpu_cost.sbatch
# Output in /data20/chandan.singh/hutter/build/neif2/cpu/runs/$TAG: enc.log (last line: total coder cost in bits
# and coder output bytes at STOP), cost.u8 / cost.f32 (per stream byte, if DUMP=1), time.txt
set -u
HERE=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2
BED=/data20/chandan.singh/hutter/build/neif2/trainwork/pkg_probe60/runs/bed
R=/data20/chandan.singh/hutter/build/neif2/cpu/runs/$TAG
mkdir -p "$R"; cd "$R"; rm -f cost.u8 cost.f32 out ppm.page weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
# A plain build carries no payload: like the packer stub, append the self-path mark (path, uint32 length,
# "B5C2SELFPATH_V1\0", self_extract.h) naming a copy of the release comp9; selfextract_comp() then reads hints, article
# order and weights from that file and decodes them with it ("-D"), as the release run does.
cp /data20/chandan.singh/hutter/build/neif2/ref/out/comp9 ./comp9_payload
python3 -c "import struct,sys; p=b'$R/comp9_payload'; open('cmix','wb').write(open('$BIN','rb').read()+p+struct.pack('<I',len(p))+b'B5C2SELFPATH_V1\0')"
chmod +x cmix
[ "${DUMP:-0}" = 1 ] && export NEIF_COSTDUMP=$R/cost
export NEIF_COSTSTOP=$STOP
[ -n "${TUNE:-}" ] && export NEIF_TUNE=${TUNE//:/,}   # sbatch --export splits on commas: pass TUNE=a:b:c:d
TZ=America/New_York date
/usr/bin/time -v -o time.txt "$HERE/rootfs_exec.sh" ./cmix -e /data20/chandan.singh/hutter/enwik9/enwik9 out > enc.log 2>&1
echo "rc=$?"; tr '\r' '\n' < enc.log | grep -v '^progress' | tail -3; grep -E "Elapsed|Maximum res" time.txt
rm -f ppm.page out .main .main_reordered .ready4cmix un1
TZ=America/New_York date
