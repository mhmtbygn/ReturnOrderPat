# MANIFEST: ReturnOrderPat

Environment: Python 3.13.18, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1,
matplotlib 3.11.2, gcc (C99, `-O3`), Linux, 2 CPU cores, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Byte identity of the Brain Collective benchmark across machines requires `OPENBLAS_CORETYPE=SkylakeX` (README, Determinism).
Dataset: the 2,498 `.mat` files of `ArtefactDataset5Sec.rar` (archive SHA-256
8ce612ccad7f79477301ec5f882f2a68d75161ba5a2afd02a2320c9fa64b035b), read-only. Every signal is checked
against the SHA-256 in `<--original>/inventory.csv` before use (`eeg_common.load_signals`).
Base seed `SEED = 7612026`. Runtimes are wall-clock seconds of run 1 / run 2
(`logs/timings_results.tsv`, `logs/timings_results_run2.tsv`; the two runs partly overlapped on the two cores).

## Source code that ran

| Code | Role | Origin |
| --- | --- | --- |
| `returnorder.c`, `returnorder.py` | operator, block permutation test (SplitMix64 shuffle), EEG encoder, Brain Collective port | base |
| `run_experiments.py`, `run_sensitivity.py`, `make_figures.py`, `test_returnorder.py` | original analyses, figures 1-4, tables, tests | base |
| `returnorder_ext.c` | `#include "returnorder.c"` + `rox_stat`, `rox_test_full` (same permutation stream as `rop_test`, plus the analytic-Z statistic), `rox_pair_perm` (per-pair route permutation) | extension |
| `returnorder_moments.py` | route categories (complete non-empty, complete empty, incomplete prefix/suffix, no visit) with raw indices; kernels f+, f-; exact block-permutation mean/covariance; order-1 closed form from route-type counts; Z with zero-support/zero-variance flags; analytic E[T_all] | extension |
| `returnorder_boundary.py` | `encode_eeg_reflect` (128-sample whole-sample reflection, band mask on 896 samples, trim to 640) | extension |
| `eeg_common.py` | verified EEG cache (`.cache/eeg_signals.npy`, not part of results), CSV helpers, Wilson interval | extension |
| `matlab/returnorder_moments.m`, `matlab/test_returnorder_moments.m` | MATLAB mirror of `pair_moments`/`tall_null_mean` and its tests | extension; run under GNU Octave (`octave-cli`): passed, 146 Python reference rows, max abs difference 0 |
| `make_matlab_reference.py` | writes `matlab/moment_reference.csv`, `matlab/moment_reference_words.txt` (default_rng(2026)) | extension |

The shared EEG symbolizer is defined in this package. It is not a reproduction of BioTWavePat, DRLobish,
CodonPat or MotifMiner. The archived extractors are run from their own MATLAB code in `ext/baselines/`.
`brain_collective_pat.m` is ported as `returnorder.brain_collective` and tested.

## Tests

| Command | Result | Runtime |
| --- | --- | --- |
| `python test_returnorder.py --dataset DATA` | 7 tests OK; exact symbolic reversal verified for all 2,498 segments | 5.5 s |
| `python test_moments.py --eeg-results results` | 13 tests OK (log: `logs/test_moments.log`) | 7 s |
| `octave-cli --eval test_returnorder_moments` (in `matlab/`) | passed | < 1 min |
| `python check_xai_trace.py --results results` | 8/8 PASS (log: `logs/results_check_xai_trace.log`) | < 1 s |

## Scripts, seeds and outputs (all written to `results/` and, in an identical second run, `results_run2/`)

| Script and command | Seeds | Runtime (s) | Outputs |
| --- | --- | --- | --- |
| `run_experiments.py DATA --output OUT` | 7612026 (EEG tests), +1 (bootstrap), +2 (synthetic) | 30 / 32 | audit.json, inventory.csv, eeg_null_tests.csv, eeg_null_summary.csv, synthetic_tests.csv, synthetic_summary.csv, group_classifier.csv, group_predictions.csv, classifier_contrasts.csv, confusion_matrices.json, sensor_order_example.csv |
| `run_sensitivity.py DATA --output OUT` | 7612026+3 | 9 / 9 | alpha_hop_tests.csv, alpha_hop_sensitivity.csv |
| `run_moment_checks.py DATA --original OUT --output OUT` | none (analytic) | 37 / 38 | null_mean_check.csv (24,980 rows: analytic E[T_all] vs Monte Carlo null_mean_all), null_mean_check_summary.csv, eeg_pair_moments_alpha.csv (per segment x order x pair: D+, D-, H+, H-, E, Var, Cov, Z, R*, null SD of R*, status), eeg_pair_moments_alpha_status.json |
| `run_power.py --output OUT` | original scenarios: default_rng(7612028) replayed exactly; new process: default_rng([7612126, condition, length]) | 292 / 308 | power_original_scenarios/ (byte copy produced by `run_experiments.simulate`), power_original_scenarios_trials.csv, power_original_scenarios_summary.csv, power_trials.csv (36,000 tests), power_summary.csv (with Wilson CIs, MC SE, routes, degeneracy, circulation, entropy production), power_thermodynamics.csv, power_ngram_empirical.csv, power_ngram_check.csv, power_process.json (exact rational stationary law and n-gram laws) |
| `run_exact.py --output OUT` | default_rng(7612226) | 2 / 2 | exact_pvalues.csv, exact_mc_repeats.csv, exact_mc_summary.csv, exact_pvalues_summary.json |
| `run_eeg_scale.py DATA --original OUT --output OUT` | none (reuses stored p-values) | 62 / 62 | eeg_scale_segments.csv, eeg_scale_contingency.csv, eeg_scale_summary.csv, eeg_scale_association.csv, eeg_band_descriptors.csv, eeg_band_descriptor_summary.csv |
| `run_boundary.py DATA --original OUT --output OUT` | default_rng(7612326), order file -> hop -> order | 30 / 32 | boundary_tests.csv, boundary_summary.csv, boundary_agreement.csv, boundary_agreement_summary.csv, boundary_meta.json |
| `run_fourier_surrogate.py DATA --original OUT --output OUT` | default_rng([7612426, segment index]) | 347 / 328 | fourier_surrogate_tests.csv, fourier_surrogate_summary.csv, fourier_surrogate_meta.json (assumptions and max spectral errors) |
| `run_xai_trace.py DATA --original OUT --output OUT` | per-pair permutation: 7612526 + 10*band + anchor, B = 9,999 | 2 / 2 | xai_cells.csv (300 cells), xai_routes_FL_alpha.csv, xai_pair_comparisons_FR_OL.csv, xai_trace_meta.json |
| `check_xai_trace.py --results OUT --original OUT` | none | 0 / 0 | log only (PASS/FAIL lines) |
| `run_classifier_ablation.py DATA --original OUT --output OUT` | bootstrap default_rng(7612027) | 69 / 63 | classifier_ablation.csv, classifier_ablation_contrasts.csv, classifier_ablation_predictions.csv, classifier_diagnostics.csv, classifier_reproduction.csv, classifier_ablation_meta.json (incl. SHA-256 of ABLATION_SPEC.md) |
| `run_brain_collective_link.py DATA --original OUT --output OUT` | default_rng(7612626) | 23 / 20 | brain_collective_link.csv, brain_collective_link_cells.csv, brain_collective_link_meta.json |
| `compare_runs.py results results_run2 --reference REF/results` | none | < 5 | comparison report |
| `make_figures.py` | none | ~10 | figures/fig1-fig4 (.pdf, .png), results/table_*.tex |
| `make_figures_base.py` | none | ~10 | figures/fig5_power, fig6_eeg_scale, fig7_xai_trace (.pdf + 600-dpi .png; Liberation Serif, metric-compatible with Times New Roman) |

`bash run_all_base.sh DATA OUT` runs every row from `run_experiments.py` to `run_brain_collective_link.py`
in that order and writes `logs/OUT_<step>.log` and `logs/timings_OUT.tsv`.

## Which source code ran in each experiment
- Original reproduction, power study (both parts), exact p-values, boundary tests: permutation tests by `returnorder.c` (`rop_test`, directly or through `returnorder_ext.c`, which includes it).
- Analytic moments, Z scores, null-mean check, XAI moments: `returnorder_moments.py` (validated against `returnorder.c` statistics and exhaustive enumeration).
- EEG words: `returnorder.encode_eeg` (circular) or `returnorder_boundary.encode_eeg_reflect`.
- Classification: `run_experiments.fold_features`/`metrics` with scikit-learn 5-NN; Brain Collective features from `returnorder.brain_collective` (port of `brain_collective_pat.m`).

## Extended artifact-archive analyses
Command: `bash run_extended.sh /path/to/dataset results` (and again with `results_run2`); about 5 minutes per run on one core.
Requires the outputs of `run_all_base.sh` in the same output folder.

| Script | Outputs | Seeds | Source code that ran |
| --- | --- | --- | --- |
| `run_extended_eeg.py` | `eeg_statistic_split.csv`, `eeg_persistence.csv`, `eeg_persistence_summary.csv`, `eeg_alpha_circulation.csv`, `eeg_order2_offset.csv` | replays the stored per-test seeds | ReturnOrderPat package (Python/C) |
| `run_classifier_hub.py` | `classifier_hub_zero.csv` | none (deterministic) | ReturnOrderPat package, sklearn 5-NN |
| `run_motif_comparator.py` | `motif_comparator_summary.csv`, `motif_comparator_trials.csv`, `motif_comparator_eeg.csv`, `motif_comparator_eeg_summary.csv`, `euler_class_summary.csv`, `euler_class_trials.csv` | replays power-study and EEG seeds (asserted); Euler shuffle `default_rng([7612726, condition, length])` | ReturnOrderPat package; `returnorder_extended.py` |

All 12 files are byte-identical between two executions.


## Engine, extension and audit analyses

| Path | Content |
|---|---|
| `run_all_engine.sh` | master script for `engine/` |
| `REPRODUCE.md` | step-by-step reproduction and the outputs of each stage |
| `engine/*.py`, `engine/*.c` | theory checks, simulators, EEG multiscale, baselines, classification, explanation, benchmark, figures, numbers, supplement, workbook, public-EEG protocol |
| `ext/*.py`, `ext/*.c` | STEW and MAT, larger systems, extensions, certificates, replication, original extractors |
| `audit/*.py` | grouped-classification audit, permutations, label-permutation nulls, stability and size checks |
| `results_engine/`, `results_ext/`, `audit/results/` | result files; no raw EEG |
| `figures_main/` | manuscript figures, PDF and 600-dpi PNG |
| `../SHA256SUMS.txt` | checksums of every file in this archive |

| `audit/exact_checks.py` | `python audit/exact_checks.py`; exhaustive lag covariance, endpoint probability and normalized deletion checks; seed 20261212; outputs `audit/results/cross_lag.csv`, `normalized_deletion.csv`, `exact_checks.txt` |
| `audit/ising_pilot.py` | `python audit/ising_pilot.py`; 16 independent 64/128 Ising pilot trajectories, seed family 20261213; outputs `audit/results/ising_pilot*.csv` |
