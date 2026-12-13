# Additional analyses

Analyses that read the archived derived data in this repository. No raw EEG is included.

| Script | Output | Manuscript object |
|---|---|---|
| `scripts/eeg_route_matched.py` (seed 20261214) | `results/eeg_route_matched.csv` | Section 3.6, Table S47 (STEW, MAT) |
| `scripts/artifact_route_matched.py` (seed 20261214, segment bootstrap) | `results/artifact_route_matched.csv` | Section 3.6, Table S47 (artifact archive) |
| `scripts/mat_between.py` (seed 20261213, 9,999 label permutations) | `results/mat_between_group_cells.csv` | Section 3.7, Table S48 |
| `scripts/synthetic_spaces.py` (seed `default_rng([20261219, ci])`) | `results/synthetic_spaces_*.csv` | Section 3.5, Table S46 |
| `scripts/null_more.py`, `scripts/null_list.py` (permutation k uses `default_rng([20261212, k])`) | `results/null_weighted_LR.csv`, `results/null_weighted_SVM.csv` | Section 3.8, Table S42 |
| `scripts/nullstats.py` | `results/null_stats.json` | Table S42 summary |

The weighted-classifier null CSVs have the columns model, k and balanced accuracy. Permutations 0, 1 and 12–23 are stored in `audit/results/null_balanced_*`; together the files give 185 logistic and 56 SVM permutations. Input and output paths at the top of each script may need to be adjusted to the local checkout.
