# Audit analyses

Run from `code/` with the single-thread settings and the package versions in `audit/environment.txt`. The scripts read the derived features in `results_ext/` and write to `audit/results/`.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python audit/check_theory_audit.py
    python audit/audit_classifiers.py --include-svm
    python audit/permutation.py
    python audit/weighted.py
    python audit/checks.py
    python audit/nested.py
    python audit/matched.py
    python audit/pairs.py
    python audit/null_weighted.py balanced_LR 0 24
    python audit/null_weighted.py balanced_SVM 0 24
    python audit/null_summary.py

`check_theory_audit.py` runs 394 exact and identity checks (fixed seed 173). `audit_classifiers.py --include-svm` fits the participant-weighted logistic and SVM models with nested threshold selection (Tables S33 and S35); without the flag only the logistic model is written. Tables S32 and S34 use `archived_metrics.csv` and `cluster_rejection_intervals.csv`. `permutation.py` runs the aggregated ridge analysis with 9,999 restricted label permutations (Table S36); the first row of each permutation file is the observed value, and p counts rows at least as large, the first included (tolerance 1e-12). `weighted.py` checks the variance formula under local imbalance (Table S37).

`checks.py` verifies exact signs and minimum deletions, writes derived row hashes and fits size models. `nested.py` writes the observed segment-level accuracy first, followed by 199 restricted permutations (Table S38); neighbours are ordered on distances rounded to 1e-9 with ties broken by training index, so the output does not depend on the library version. `matched.py` checks all available CodonPat indices against every third five-second window before participant aggregation and 9,999 randomizations (Table S39). `pairs.py` fits 260 fixed-C models and reports participant margins.

`null_weighted.py` refits a weighted MAT classifier after permuting the participant labels with the 10/26 split kept, repeating the full nested procedure; permutation k uses `numpy.random.default_rng([20261212, k])`. `null_summary.py` writes `null_summary.csv` (Table S42).

STEW condition labels are treated as binary archive codes because their mapping to acquisition conditions is not verified. Raw EEG is required only for the feature extraction steps in REPRODUCE.md.
