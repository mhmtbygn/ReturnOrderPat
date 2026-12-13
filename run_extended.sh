#!/usr/bin/env bash
# Extended analyses. Reads the outputs of run_all_base.sh in OUT and adds new files only.
# Usage: bash run_extended.sh DATASET_DIR OUTPUT_DIR
set -euo pipefail
DATA=${1:?dataset folder}
OUT=${2:?output folder}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
mkdir -p logs
TIMES="logs/timings_extended_$(basename "$OUT").tsv"
printf "step\tseconds\n" > "$TIMES"
step () {
  local name=$1; shift
  local t0=$SECONDS
  "$@" > "logs/$(basename "$OUT")_${name}.log" 2>&1
  printf "%s\t%s\n" "$name" $((SECONDS - t0)) >> "$TIMES"
}
step run_extended_eeg        python3 run_extended_eeg.py "$DATA" --original "$OUT" --output "$OUT"
step run_classifier_hub    python3 run_classifier_hub.py "$DATA" --original "$OUT" --output "$OUT"
step run_motif_comparator  python3 run_motif_comparator.py "$DATA" --original "$OUT" --output "$OUT"
echo "done: $OUT"
