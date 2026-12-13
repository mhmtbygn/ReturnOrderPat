"""Summarise the participant-label permutation nulls of the weighted MAT classifiers (audit/null_weighted.py)."""
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
obs = pd.read_csv(R / "balanced_mat_participant_metrics.csv")
rows = []
for kind in ("balanced_LR", "balanced_SVM"):
    v = pd.concat([pd.read_csv(f) for f in sorted(R.glob(f"null_{kind}_*.csv"))]).sort_values("perm").participant_bacc.to_numpy()
    o = float(obs.loc[obs.classifier == kind, "bacc"].iloc[0]) if "classifier" in obs else np.nan
    tol = 1e-9
    rows.append(dict(classifier=kind, permutations=len(v), observed=o, null_mean=v.mean(), null_sd=v.std(ddof=1),
                     null_median=np.median(v), null_min=v.min(), null_max=v.max(),
                     n_below_half=int((v < 0.5 - tol).sum()), n_at_or_below_observed=int((v <= o + tol).sum()),
                     p_upper=(1 + (v >= o - tol).sum()) / (len(v) + 1),
                     p_lower=(1 + (v <= o + tol).sum()) / (len(v) + 1)))
d = pd.DataFrame(rows)
d.to_csv(R / "null_summary.csv", index=False)
print(d.to_string(index=False))
