#!/usr/bin/env bash
# Full reproduction of the base analysis and its additional checks into one folder.
# Usage: bash run_all_base.sh DATASET_DIR OUTPUT_DIR
set -euo pipefail
DATA=${1:?dataset folder}
OUT=${2:?output folder}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
mkdir -p "$OUT" logs
TIMES="logs/timings_$(basename "$OUT").tsv"
printf "step\tseconds\n" > "$TIMES"
step () {
  local name=$1; shift
  local t0=$SECONDS
  "$@" > "logs/$(basename "$OUT")_${name}.log" 2>&1
  printf "%s\t%s\n" "$name" $((SECONDS - t0)) >> "$TIMES"
}
# base scripts (their outputs feed the scale/boundary/surrogate/XAI scripts)
step run_experiments  python3 run_experiments.py "$DATA" --output "$OUT"
step run_sensitivity  python3 run_sensitivity.py "$DATA" --output "$OUT"
# additional analyses
step run_moment_checks        python3 run_moment_checks.py "$DATA" --original "$OUT" --output "$OUT"
step run_power                python3 run_power.py --output "$OUT"
step run_exact                python3 run_exact.py --output "$OUT"
step run_eeg_scale            python3 run_eeg_scale.py "$DATA" --original "$OUT" --output "$OUT"
step run_boundary             python3 run_boundary.py "$DATA" --original "$OUT" --output "$OUT"
step run_fourier_surrogate    python3 run_fourier_surrogate.py "$DATA" --original "$OUT" --output "$OUT"
step run_xai_trace            python3 run_xai_trace.py "$DATA" --original "$OUT" --output "$OUT"
step check_xai_trace          python3 check_xai_trace.py --results "$OUT" --original "$OUT"
step run_classifier_ablation  python3 run_classifier_ablation.py "$DATA" --original "$OUT" --output "$OUT"
step run_brain_collective_link python3 run_brain_collective_link.py "$DATA" --original "$OUT" --output "$OUT"
echo "done: $OUT"
