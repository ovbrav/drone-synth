#!/usr/bin/env bash
# Render COUNT scenes with JOBS Blender processes in parallel, then composite them into a YOLO dataset.
#   BLENDER=/Applications/Blender.app/Contents/MacOS/Blender COUNT=5000 JOBS=4 scripts/render_all.sh
# Re-running resumes: scenes that already have a .json are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
BLENDER=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
COUNT=${COUNT:-5000}
JOBS=${JOBS:-4}
ENGINE=${ENGINE:-EEVEE}
SAMPLES=${SAMPLES:-32}
SEED=${SEED:-0}
OUT=${OUT:-renders}
PER=$(( (COUNT + JOBS - 1) / JOBS ))
mkdir -p "$OUT" logs
for j in $(seq 0 $((JOBS - 1))); do
  start=$((j * PER)); n=$(( start + PER > COUNT ? COUNT - start : PER ))
  [ "$n" -le 0 ] && continue
  "$BLENDER" -b --factory-startup -P synth/render.py -- --out "$OUT" --start "$start" --count "$n" \
    --seed "$SEED" --engine "$ENGINE" --samples "$SAMPLES" > "logs/render_$j.log" 2>&1 &
done
wait
echo "rendered $(ls "$OUT"/*.json | wc -l) scenes into $OUT"
