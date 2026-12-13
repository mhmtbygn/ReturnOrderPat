# Independent validation on STEW and MAT: predefined analysis

Written after the structure of the two archives was inspected (file names, array shapes, sampling rate, channel identity, segment contiguity) and before any return-order statistic, test or classifier was computed on them.

## Data

| | STEW | MAT |
|---|---|---|
| Archive | STEW_Dataset_Segmented.rar | MAT_Dataset_Segmented.rar |
| Files | 3,552 = 48 participants x 2 classes x 37 segments | 1,594 segments, 36 participants |
| Array | 14 x 512 (Emotiv order AF3 ... AF4), 128 Hz | 20 x 2,000, 500 Hz |
| Labels (author-supplied) | 0 low, 1 high mental performance; both classes in every participant | 0 low, 1 high mental performance; one class per participant (10 low, 26 high) |
| File name | label_participant_segment.mat | label_participant_segment.mat |

Checks behind the table: in both archives consecutive segments do not overlap and the absolute step across a segment boundary is no larger than the median step between neighbouring samples, so the segments of one participant and class are treated as one continuous recording (STEW 148 s, MAT up to 188 s). MAT has a notch at exactly 50 Hz when read at 500 Hz. MAT channel 20 is negatively correlated with the scalp average (r = -0.14 in participant 1) and is identified as the A2-A1 reference; channels 1-19 are taken in the PhysioNet eegmat header order Fp1, Fp2, F3, F4, F7, F8, T3, T4, C3, C4, T5, T6, P3, P4, O1, O2, Fz, Cz, Pz, which agrees with the matching statistics of homologous left-right pairs.

## Encoder (identical to the manuscript reference scale)

MAT is resampled from 500 to 128 Hz (scipy resample_poly, up 32, down 125) and channel 20 is dropped. Circular Fourier band masks for delta, theta, alpha, beta, gamma; squared amplitude averaged over blocks of 4 samples (31.25 ms) and over six regions; symbol = region of largest energy. Regions: STEW uses the archive atlas FL {AF3, F7, F3, FC5}, FR {FC6, F4, F8, AF4}, TL {T7}, TR {T8}, OL {P7, O1}, OR {O2, P8}. MAT uses FL {Fp1, F3, F7}, FR {Fp2, F4, F8}, TL {T3, T5}, TR {T4, T6}, OL {P3, O1}, OR {P4, O2}; C3, C4 and the midline channels are not used for symbols.

## Analyses

1. Segment tests: alpha words of every native 4-s segment at block lengths 2, 4 and 8 samples; order-1 route permutation with B = 199; combined, all-pairs, adjacent and joint tests. Rates with Wilson intervals by dataset, class and block length. Participant-level comparison of rejection rates between classes: STEW paired (sign-flip test over 48 participants), MAT unpaired (label permutation over participants).
2. Recording length: non-overlapping windows of 1, 5, 10, 15, 30 and 60 s cut from the continuous recordings, block length 4; rejection rate, median number of routes and fraction of degenerate ensembles.
3. Cross-participant replication: for each of the 60 anchor-pair cells, the mean R* over a participant's supported 4-s segments; sign-flip test of the mean over participants with Holm correction over cells, by dataset and class; for STEW also the paired class difference. Cross-dataset sign agreement with the clean segments of the artifact archive is reported as exploratory.
4. Classification, subject-wise nested LOSO: outer folds hold out one participant; the scaler, hyperparameters and models are fitted on the training participants only. Inner 5-fold GroupKFold over training participants selects k for kNN (1, 5, 9, 15) and C for logistic regression (0.01, 0.1, 1) by balanced accuracy; SVM (RBF, C = 1, gamma = scale) and LDA (lsqr, automatic shrinkage) are fixed. Feature sets: PC (log band power and log-covariance), RO (R* of 60 cells in 5 bands), SA (w(H) R*, w = H/(H+16)), PC+RO, PC+SA. No feature selection, so no selection ties arise. Metrics: segment balanced accuracy and AUROC; participant-level accuracy (STEW: per participant; MAT: majority vote of segments). Intervals by 2,000 participant bootstrap draws; contrasts PC+RO - PC and PC+SA - PC paired by participant.

Seeds: tests use seed = 20261212 + segment index; bootstrap seed 20261213.

## Addendum (written before any baseline feature was classified)

5. Comparison with the archived original extractors (ReturnOrderPat_Archived_Baseline_Sources.zip, checksums verified). The MATLAB sources run unchanged in GNU Octave 8.4 with the signal package. One compatibility function was added on the path: `compat/movmean.m`, because Octave rejects a window of one sample, which MATLAB accepts and returns unchanged; for longer windows it equals Octave's own movmean (maximum difference 0). biomarkerpat infers fs = 128 Hz only for 640-sample inputs and BioTWavePat infers fs = N/15, so both receive non-overlapping 5-s and 15-s windows cut from the continuous recordings; CodonPat receives the 5-s windows with fs = 128 passed explicitly. ReturnOrderPat, PC and SA features are computed on the same windows. biomarkerpat is the archived five-rhythm extractor of the DRLobish family, not a standalone DRLobish decoder; the recovered MotifMiner is a Python explanation tool tied to QuadRhythmPat checkpoints and is not a feature extractor, so it is not part of the classification comparison. Classifiers: kNN (inner-tuned k), SVM (RBF, C = 1) and LDA (shrinkage); logistic regression is omitted here because of the feature dimension. Same nested LOSO, participant bootstrap and contrasts as analysis 4.

## Addendum 2 (written before any CodonPat feature was classified)

CodonPat costs 2-5 s per 5-s window in Octave. It is therefore evaluated on a fixed subsample of the 5-s windows, every third window in file order (indices 1, 4, 7, ...; 928 STEW and 425 MAT windows), and PC, RO and biomarkerpat are re-evaluated on the same subsample so that all CodonPat contrasts are matched. biomarkerpat and BioTWavePat are also evaluated on all windows.

## Addendum 3 (written before any LDA result on feature sets above 2,000 dimensions)

Shrinkage LDA scales with the cube of the feature dimension. It is evaluated only for feature sets with at most 2,000 dimensions; kNN and SVM are evaluated for every feature set.
