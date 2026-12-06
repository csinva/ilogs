#!/bin/bash
#SBATCH -p P4
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --job-name=ilhp01-cpu-prof
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=05:00:00
#SBATCH --output=/data20/chandan.singh/hutter/build/neif2/cpu/logs/%x-%j.out
# Time profile of the release-flag neif2 build (make prof_use with the shipped PGO profile, LTO, + -g, unstripped,
# no packing, scripts/speed/pc_sampler.cpp linked in: one PC sample per 4 ms of CPU time).  Runs "-e enwik9" for
# SECS seconds (default 4 h), then SIGTERM (the sampler writes its samples on TERM).  The progress lines with their
# wall time go to prog.tsv, so samples can be cut by stream position.
set -u
HERE=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2
P=/data20/chandan.singh/hutter/build/neif2/cpu/prof
BED=/data20/chandan.singh/hutter/build/neif2/trainwork/pkg_probe60/runs/bed
cd $P
if [ ! -x cmix_dbg ]; then
  "$HERE/in_rootfs.sh" $P bash -c 'clang++-18 -O2 -c pc_sampler.cpp -o pc_sampler.oo && make CC="clang++-18 -g -gdwarf-4" CFLAGS_DEFINES="-DSEED=923 -DUPDATE_LIMIT=3000" STRIP_FLAG= prof_use -j8' > build.log 2>&1 || { tail -20 build.log; exit 1; }
  mv cmix cmix_dbg
fi
R=$P/run; mkdir -p $R; cd $R; rm -f ppm.page out samples.u64
# self-path mark naming a copy of the release comp9 (payload: hints, order, weights), see ilhp01_cpu_cost.sbatch
cp /data20/chandan.singh/hutter/build/neif2/ref/out/comp9 ./comp9_payload
python3 -c "import struct; p=b'$R/comp9_payload'; open('cmix','wb').write(open('$P/cmix_dbg','rb').read()+p+struct.pack('<I',len(p))+b'B5C2SELFPATH_V1\0')"
chmod +x cmix
export PC_SAMPLER_OUT=$R/samples.u64
T0=$(date +%s); TZ=America/New_York date
"$HERE/rootfs_exec.sh" timeout -s TERM ${SECS:-14400} ./cmix -e /data20/chandan.singh/hutter/enwik9/enwik9 out 2>&1 \
  | stdbuf -o0 tr '\r' '\n' | while IFS= read -r l; do echo -e "$(( $(date +%s) - T0 ))\t$l"; done > prog.tsv
sleep 5; ls -la samples.u64; tail -2 prog.tsv; rm -f ppm.page out .main .main_reordered .ready4cmix un1
TZ=America/New_York date
