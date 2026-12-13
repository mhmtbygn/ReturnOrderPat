# Reproducing the analyses

Requirements: Linux or macOS, Python 3.12 or later with the packages in `requirements.txt`, a C99 compiler (gcc), and, for the Octave timing only, GNU Octave. Two CPU cores were used; all scripts set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.

## 1. Data

Extract the EEG archive (`ArtefactDataset5Sec.rar`, SHA-256 `8ce612ccad7f79477301ec5f882f2a68d75161ba5a2afd02a2320c9fa64b035b`) and point the scripts to it:

```bash
python3 extract_rar_linux.py /path/to/ArtefactDataset5Sec.rar dataset
export RETURNORDER_DATA=$PWD/dataset
```

The first EEG step builds a verified cache in `.cache/` and checks every signal against the SHA-256 values in `results/inventory.csv`. Treat the dataset folder as data only; run Python with `-I`.

## 2. Engine analyses (theory, simulations, EEG, classification, figures, numbers)

```bash
bash run_all_engine.sh --full     # requires extracted raw artifact EEG; legacy stages may take substantial time
```

Stages and outputs (all in `results_engine/`):

| Script | Output |
|---|---|
| `engine/check_theory.py` | `theory_enumeration.csv`, `theory_orderr.csv` (Theorems 2-4) |
| `engine/theory2.py` | `theoryB_rank.csv`, `theoryC_*.csv`, `theoryD_bounds.csv`, `theoryE_separation.csv`, `theoryF_*.csv` |
| `engine/check_props.py` | `check_props.csv` (projection moments, DET identity, support-aware score) |
| `engine/multimark.py` | `multimark_trials.csv`, `multimark_summary.csv` |
| `engine/physics_sims.py` | `physics_{asep,ising,brownian}_{trials,summary}.csv` |
| `engine/run_ms.py`, `engine/analyze_ms.py` | `ms_tests.csv`, `ms_cells.npz`, `ms_condition_summary.csv`, `ms_categories.csv`, `ms_pairwise.csv`, `ms_holm.csv` |
| `engine/run_features.py` | `features_engine.npz`, `bc_stream_tests.csv` |
| `engine/run_eeg_baselines.py` | `baselines_eeg.csv`, `baselines_synthetic.csv` |
| `engine/run_xai3.py` | `xai_examples.csv`, `xai_example_routes.csv`, `xai_examples.json` |
| `engine/run_class3.py` | `class_results.csv`, `class_contrasts.csv`, `class_confusion.json` |
| `engine/bench.py` | `bench_*.csv`, `bench_hardware.json` |
| `engine/make_figures_main.py` | `figures_main/fig1`-`fig8` (PDF and 600-dpi PNG) |
| `engine/make_numbers_engine.py` | `../paper/numbers.json`, `../paper/NUMBER_TRACE.csv` |
| `engine/make_supp.py` | `../paper/supplement_src.tex` |

## 3. Manuscript and numerical trace

The manuscript and supplement DOCX files are supplied separately and are not rebuilt by these scripts. The `../paper/NUMBER_TRACE.csv` and `numbers.json` files are regenerated from the archived results by `engine/make_numbers_engine.py` and `ext/make_numbers_ext.py`; they trace the original numerical keys, not every sentence or value in the DOCX. `../paper/supplement_src.tex` is a partial generated table source, not the full supplement. The exact checks and the Ising pilot have their own CSV and TXT sources under `audit/results/`.

## 4. Determinism

`compare_runs.py` and `results_engine/reproducibility_check.csv` document a second execution from a clean copy. Wall-clock columns (`seconds`, `*_s`) differ between runs and are excluded from the comparison.

## 5. Artifact-archive analyses

`run_all_base.sh DATA results` and `run_extended.sh DATA results` regenerate the artifact-archive results in `results/`; MANIFEST.md lists every step with seeds and runtimes.

## 6. STEW, MAT, physics scans, extensions, certificates, original extractors

```bash
export STEW_DATA=/path/to/STEW_Dataset_Segmented MAT_DATA=/path/to/MAT_Dataset_Segmented RETURNORDER_DATA=/path/to/artifact/dataset
gcc -O3 -march=native -shared -fPIC -o ext/physics_large.so ext/physics_large.c -lm
python3 -I ext/public_eeg.py load tests lengths features      # segment, recording-length and feature files
python3 -I ext/replication.py                                  # cross-participant replication, class comparisons
python3 -I ext/certificates.py                                 # relation certificates (needs RETURNORDER_DATA)
python3 -I ext/class_public.py                                 # subject-wise nested LOSO
python3 -I ext/export_windows.py && python3 -I ext/window_features.py
(cd ext/baselines && bash run_all.sh)                          # biomarkerpat, BioTWavePat (Octave + signal package)
(cd ext/baselines && octave --eval "extract_sub('STEW',5,3)" && octave --eval "extract_sub('MAT',5,3)")   # CodonPat subsample
SKIP_SUB=1 python3 -I ext/class_baselines.py && PART=sub python3 -I ext/class_baselines.py
python3 -I ext/physics_scale.py asep ising
python3 -I ext/extensions.py check power eeg
python3 -I ext/logistic_check.py
python3 -I engine/multimark.py                                    # multi-mark trials with the row-symmetric adaptive statistic
python3 -I engine/run_class3.py                                   # archive classification with deterministic ties
python3 -I ext/make_figures_ext.py
python3 -I engine/make_numbers_engine.py && python3 -I ext/make_numbers_ext.py
```

The analysis plan for STEW and MAT, with its three addenda written before the affected results were computed, is ext/PUBLIC_EEG_SPEC.md. The derived feature chunks of the archived extractors are in ext/baselines/feat_*; raw EEG is not included.

## 7. Audit, permutation and null analyses

See README.md, section "Quick verification without raw EEG". All outputs are in `audit/results/`; `audit/environment.txt` lists the package versions.

## 8. Exact checks and Ising pilot (no raw EEG required)

```bash
bash run_all_engine.sh --verify
python audit/ising_pilot.py
```
The exact audit checks the lag covariance, endpoint edge-set probabilities, and normalized support-preserving deletions against exhaustive enumerations. The Ising pilot uses 16 independent runs; it is not a finite-size scaling experiment. Weighted MAT label-permutation nulls are described in `analyses/README.md`.
