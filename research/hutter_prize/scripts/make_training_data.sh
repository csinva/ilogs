#!/usr/bin/env bash
# fx2-cmix-T training data (upstream make_training_data.sh, minus its rebuild): run the built compressor in --ppmd-only mode
# over enwik9 and save PPMd's byte stream, its fp16 next-byte probabilities and the article boundaries. CPU, 1 core.
set -euo pipefail
R=${HUTTER_ROOT:-/data20/chandan.singh/hutter}
D=$R/train_data; W=$D/ppmd_run
mkdir -p "$W"; cd "$W"
cp "$R/build/fx2-cmix-T/run/cmix" .
echo "start $(TZ=America/New_York date) on $(hostname)"
/usr/bin/time -v -o "$D/ppmd_only.time" ./cmix -e "$R/enwik9/enwik9" enwik9.comp --ppmd-only \
  --save-ppmd-bytes "$D/ppmd-bytes.uint8" --save-ppmd-probs "$D/ppmd-probs.float16" \
  --save-article-boundaries "$D/article-boundaries.int32" > "$D/ppmd_only.log" 2>&1
echo "end $(TZ=America/New_York date)"
ls -l "$D"
