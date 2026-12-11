#!/usr/bin/env bash
# Train and score every model in the comparison. Run from the drone-synth folder after render_all.sh
# and compose.py. Uses drone-detector's own training and evaluation code, so the numbers are directly
# comparable with its v1/v2 results.
#   DD=~/path/to/drone-detector PY=~/path/to/drone-detector/.venv/bin/python scripts/run_experiments.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DS=$(pwd)
DD=${DD:?set DD to the drone-detector folder}
PY=${PY:-$DD/.venv/bin/python}
REAL=${REAL:-$DD/data/subset}          # the split v2 was trained on (train/ includes drone-free photos)
SYN=${SYN:-$DS/dataset/synth}
V2=${V2:-$DD/models/drone-yolo26n-v2.pt}
NEG=${NEG:-$DD/data/negatives}         # 1,050 drone-free TEST photos
SYN_N=${SYN_N:-5000}
LOW_N=${LOW_N:-1000}
ONLY=${ONLY:-}                         # e.g. ONLY="low_real low_real_synth" to run a subset
S=${SUFFIX:-}                          # e.g. SUFFIX=_v2 SYN=dataset/synth_v2: a second pass of the synthetic runs
                                       # under new names; the real-only runs (low_real, full_cont) are reused

"$PY" scripts/make_mix.py --real "$REAL" --synth "$SYN" --real-count 0 --out "mixes/synth_only$S"
"$PY" scripts/make_mix.py --real "$REAL" --synth "$SYN" --real-count "$LOW_N" --synth-count "$SYN_N" --out "mixes/low_real_synth$S"
"$PY" scripts/make_mix.py --real "$REAL" --synth "$SYN" --synth-count "$SYN_N" --out "mixes/full_synth$S"
if [ -z "$S" ]; then
  "$PY" scripts/make_mix.py --real "$REAL" --real-count "$LOW_N" --out mixes/low_real
  "$PY" scripts/make_mix.py --real "$REAL" --out mixes/full_cont
fi

run() {  # name start_weights epochs
  local name=$1 model=$2 epochs=$3
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $name "* ]]; then return; fi
  if [ ! -f "models/$name.pt" ]; then
    (cd "$DD" && "$PY" -m dronedet.train --data "$DS/mixes/$name/data.yaml" --model "$model" --epochs "$epochs" \
      --out "$DS/models/$name.pt" --project "$DS/runs" --name "$name")
  fi
  if [ ! -f "results/$name/metrics.json" ]; then
    (cd "$DD" && "$PY" -m dronedet.evaluate --weights "$DS/models/$name.pt" --data "$REAL/data.yaml" \
      --out "$DS/results/$name" --negatives "$NEG")
  fi
}

# 1. Can a model trained ONLY on synthetic images find real drones? (measures the sim-to-real gap)
run "synth_only$S" yolo26n.pt 30
# 2. Little real data: 1,000 real images, with and without 5,000 synthetic ones
if [ -z "$S" ]; then run low_real yolo26n.pt 40; fi
run "low_real_synth$S" yolo26n.pt 40
# 3. Full data: keep fine-tuning v2 for 10 more epochs, with and without synthetic images.
#    The "cont" run is the fair control: it gets the same extra training, just no synthetic data.
if [ -z "$S" ]; then run full_cont "$V2" 10; fi
run "full_synth$S" "$V2" 10

"$PY" scripts/summarize.py results --baseline v2="$DD/results_v2/metrics.json" --out results/summary.md
