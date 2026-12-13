#!/usr/bin/env bash
# Rebuild the engine analyses. Raw EEG is required for full mode.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:---full}" in
  --verify)
    python3 -m unittest -v test_returnorder test_extended test_moments
    python3 audit/check_theory_audit.py
    python3 audit/exact_checks.py
    python3 -I engine/make_numbers_engine.py
    python3 -I ext/make_numbers_ext.py
    ;;
  --full)
    : "${RETURNORDER_DATA:?Set RETURNORDER_DATA to the extracted artifact EEG archive; use --verify without raw data}"
    test -d "$RETURNORDER_DATA" || { echo "RETURNORDER_DATA is not a directory" >&2; exit 2; }
    for s in check_theory theory2 check_props multimark physics_sims run_ms analyze_ms run_features run_eeg_baselines run_xai3 run_class3; do
      echo "== $s"; python3 -I "engine/$s.py"
    done
    [ "${SKIP_BENCH:-0}" = 1 ] || python3 -I engine/bench.py
    python3 -I engine/make_figures_main.py
    python3 audit/exact_checks.py
    python3 -I engine/make_numbers_engine.py
    python3 -I ext/make_numbers_ext.py
    python3 -I engine/make_supp.py
    ;;
  *) echo 'Usage: bash run_all_engine.sh [--verify|--full]' >&2; exit 2;;
esac
