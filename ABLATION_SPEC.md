# Predefined classification ablation (written before the ablation was run)

Date written: 2026-12-11, before `run_classifier_ablation.py` was executed for the first time.
The script refuses to run if this file is missing, and copies its SHA-256 into
`classifier_ablation_meta.json`.

## Fixed evaluation (unchanged from the original benchmark)
- Data: the 1,249 artifact segments; clean segments (filename group 0) are excluded.
- Split: leave-one-filename-group-out over groups 1-7 (filename groups are archive codes, not participants).
- Preprocessing: `run_experiments.fold_features` (per-feature mean/SD fitted on the training groups only,
  constant training columns dropped, values clipped to [-5, 5], block scaling by sqrt(#columns)).
- Model: `KNeighborsClassifier(n_neighbors=5, metric="euclidean", algorithm="brute")`.
- Metrics: pooled confusion matrix over the seven held-out groups; macro-F1 as in `run_experiments.metrics`.
- Uncertainty: 2,000 paired group-bootstrap resamples drawn with `numpy.random.default_rng(7612027)`
  (identical to the original benchmark), percentile 95% intervals.
- Reproduction gate: before the ablation, all twelve original models are re-evaluated and compared
  with the original `group_classifier.csv` (headline: Power + covariance 45.60%, + return 36.76%).

## The single ablation
Raw return-order score R* versus the analytic-variance-standardized score Z.
- "Returns" block (original): R*_a(i,j) for the 5 bands x 60 cells (a, i<j, a not in {i,j}), hop 4.
- "Return Z" block (new): for the same cells, Z_a(i,j) = (D+_ij + D-_ij - E)/sqrt(Var(D+_ij + D-_ij)),
  with E and Var the exact moments under the order-1 permutation of anchor a's own complete routes
  (E = 0 at order 1; Var from the closed form validated in `test_moments.py`).
- Undefined Z (zero support or zero permutation variance) is set to 0, the null expectation. This is a
  fixed rule that uses no labels and no data from other segments; it is not a fitted transform.
- No other transform or threshold is applied; all scaling is done inside `fold_features` on training groups.
- A support-weighted variant is NOT run.

Compared models (same folds, same bootstrap indices):
1. Primary: "Power + covariance + return" (Band power, Log covariance, Returns, Adjacent returns)
   vs "Power + covariance + return Z" (Band power, Log covariance, Return Z, Adjacent returns).
2. Secondary: "Returns" alone vs "Return Z" alone.
Reported: accuracy, balanced accuracy, macro-F1, bootstrap intervals, paired bootstrap differences,
and predicted-class counts. No decision rule; the outcome is reported whatever its direction.

## Diagnostics of constant-class predictions (descriptive, no model choice depends on them)
For the blocks Returns, Adjacent returns, Return Z, Band power and Power + covariance, per held-out group:
fraction of zero-support cells, number of training columns kept after the constant-column filter,
per-feature training variance summary, predicted-class counts, the label distribution of the 5 nearest
training neighbours of the test segments, distance concentration (mean ratio of the nearest to the
farthest training distance), and hubness (k-occurrence of training points among the test queries'
5 nearest neighbours: maximum, skewness, share of neighbour slots taken by the top 1% of training points).
