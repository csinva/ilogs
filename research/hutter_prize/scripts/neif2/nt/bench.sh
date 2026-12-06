#!/bin/bash
# Throughput benchmarks of the neif2 trainer on one GPU (short runs that stop after N optimizer steps).
# usage: bench.sh <pkg dir> <tag>   -> runs bench_<tag>_* under /data20/chandan.singh/hutter/neif2/runs/, log.jsonl has steps_per_s
set -uo pipefail
HERE=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2/nt; P=$1; T=$2; N=${N:-48}
R=/data20/chandan.singh/hutter/neif2/runs
run() { local name=$1 base=$2 ov=$3; rm -rf "$R/bench_${T}_$name"; bash "$HERE/run_one.sh" "bench_${T}_$name" "$base" "$ov" "" "$P" > "$R/bench_${T}_$name.out" 2>&1;
  echo "$name $(tail -1 "$R/bench_${T}_$name/log.jsonl" 2>/dev/null)"; grep -E "Error|error" "$R/bench_${T}_$name/stdout.log" | tail -3; }
run bf16_m17 bf16_cont "{\"stop_step\": $N, \"log_every\": 16}"
TFT_MICRO_BATCH_TOKENS=262144 run bf16_m18 bf16_cont "{\"stop_step\": $N, \"log_every\": 16}"
TFT_MICRO_BATCH_TOKENS=524288 run bf16_m19 bf16_cont "{\"stop_step\": $N, \"log_every\": 16}"
run qat_eager_ckpt qat_cont "{\"stop_step\": 24, \"log_every\": 8}"
run qat_eager qat_cont "{\"stop_step\": 24, \"log_every\": 8, \"overrides.gradient_checkpointing\": false}"
run qat_comp qat_cont "{\"stop_step\": 24, \"log_every\": 8, \"overrides.gradient_checkpointing\": false, \"compile_qat\": true}"
TFT_MICRO_BATCH_TOKENS=262144 run qat_comp_m18 qat_cont "{\"stop_step\": 24, \"log_every\": 8, \"overrides.gradient_checkpointing\": false, \"compile_qat\": true}"
