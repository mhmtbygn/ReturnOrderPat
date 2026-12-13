# ReturnOrderPat: code and derived results

This package accompanies *ReturnOrderPat: Exact permutation statistics, stochastic area limits and excursion organization in symbolic dynamics* (prepared for Physica A; submission status not verified). It contains the operator, the permutation tests, the theory checks, the simulators, the EEG pipelines, the included derived result files and the figures. Raw EEG is not included.

## Layout

| Path | Content |
| --- | --- |
| `returnorder.c`, `returnorder.py` | operator, block-permutation test (SplitMix64 shuffle), EEG encoder, Brain Collective port |
| `returnorder_ext.c`, `returnorder_ext2.c`, `returnorder_moments.py`, `returnorder_boundary.py`, `returnorder_extended.py` | exact moments, analytic Z scores, extension statistics, reflection-padding encoder, local-motif comparator |
| `run_*.py`, `run_all_base.sh`, `run_extended.sh` | artifact-archive analyses; outputs in `results/`, figures in `figures/` |
| `engine/` | route-level permutation engine, order-r theory, multi-mark processes, physical simulators, multiscale EEG, classification, explanation, benchmark, figures; outputs in `results_engine/`, figures in `figures_main/` |
| `ext/` | STEW and MAT, larger physical systems, extension statistics, logistic and weighted-limit checks, certificates, replication, original extractors (`ext/baselines/`); outputs in `results_ext/` |
| `audit/` | grouped-classification audit, permutation and null analyses, stability and size checks; outputs in `audit/results/` |
| `matlab/` | MATLAB reference functions and tests |
| `test_returnorder.py`, `test_moments.py`, `test_extended.py` | unit and exhaustive tests |
| `REPRODUCE.md`, `MANIFEST.md` | full reproduction sequence; every script with command, seeds, runtime and outputs |
| `../SHA256SUMS.txt` | checksum of every file |

## Quick verification without raw EEG

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v test_returnorder test_extended test_moments
python audit/check_theory_audit.py           # 394 exact and identity checks
python audit/audit_classifiers.py --include-svm
python audit/permutation.py
python audit/weighted.py
python audit/checks.py
python audit/nested.py                       # deterministic nested kNN, 199 restricted permutations
python audit/matched.py
python audit/pairs.py
python audit/null_weighted.py balanced_LR 0 24
python audit/null_weighted.py balanced_SVM 0 24
python audit/null_summary.py
```

These scripts read the derived feature files in `results_ext/` and write to `audit/results/`. Run them with the script folder on the import path (plain `python`, not `python -I`), because `pairs.py` imports `audit_classifiers.py`.

## Apply the operator to an existing encoder

Pass the ordered symbols before histogram pooling. In Python the word uses zero-based integer labels. Use one label dictionary for all trajectories if tensor entries are to be compared.

```python
import numpy as np
from returnorder import ReturnOrder

op = ReturnOrder(".build")
word = np.array([0, 1, 0, 2, 0])  # A B A C A
score, support, adjacent = op.features(word, k=3)
print(score[0, 1, 2])               # 1.0
stat, anchor, blocks = op.test(word, order=1, draws=199, seed=42, k=3)
print(min(1, 2 * stat[:, 1].min()))  # two-scale Bonferroni p
```

The three axes are anchor, first symbol and second symbol. A zero with support zero means the pair had no comparison. The two rows of the statistical array are all pairs and adjacent pairs; each row holds the observed statistic, the unadjusted Monte Carlo p-value, the surrogate mean and the surrogate variance. Order 1 keeps directed transitions fixed and order 2 keeps trigrams fixed; both retain the boundary pieces and all complete blocks.

## MATLAB

```matlab
addpath('matlab')
test_returnorderpat
s = load(fullfile('dataset','0_0_101.mat'));
words = returnorder_eeg(s.data.');
[R,H,L] = returnorderpat(words(3,:),6);
test = returnorder_test(words(3,:),6,2,199,7612026);
```

MATLAB uses one-based symbol indices and its own seeded random stream, so Monte Carlo draws need not match the Python/C draws. The MATLAB functions cover symbolization, the operator, block shuffling and the single-trajectory conditional test, and `matlab/test_returnorder_moments.m` reproduces 146 Python reference moments exactly under GNU Octave. The statistical experiments use the Python/C implementation.

## Data and provenance

STEW and MAT are public datasets; their segmented copies are read from paths given in `STEW_DATA` and `MAT_DATA`. The artifact archive (`ArtefactDataset5Sec.rar`, SHA-256 `8ce612ccad7f79477301ec5f882f2a68d75161ba5a2afd02a2320c9fa64b035b`) is described in Tuncer et al., DOI 10.1016/j.knosys.2024.112555, and a later publication describes its recordings as motion trials from one individual (Ince et al., DOI 10.1007/s11571-026-10421-7). Its filename groups are archive-level codes, not participant identifiers. STEW labels are treated as binary archive codes because their mapping to acquisition conditions is not verified. The archived biomarkerpat extractor is a DRLobish-family comparator, not full DRLobish. The shared EEG symbolizer of this package is not a reproduction of BioTWavePat, DRLobish, CodonPat or MotifMiner.

## Determinism

Features are ranked on scores rounded to ten decimals with ties broken by feature index. Nearest neighbours in `audit/nested.py` are ordered on distances rounded to 1e-9 with ties broken by training index. Two executions from a clean copy were identical in every compared column (`results_engine/reproducibility_check.csv`). Across machines, one near-tie prediction of the standalone Brain Collective benchmark (`4_4_2_8.mat`) depends on the OpenBLAS kernel chosen at run time (macro-F1 0.311743 or 0.311695); `export OPENBLAS_CORETYPE=SkylakeX` fixes the kernel. No other number is affected.

## Validation without raw EEG

`bash run_all_engine.sh --verify` runs the raw-data-free core and the exact audits, and generates the trace files. `python audit/ising_pilot.py` regenerates the exploratory 64/128-side pilot. Full raw EEG reproduction still requires the original archives. See REPRODUCE.md.
