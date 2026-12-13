"""MAT between-group replication test : participant-label permutation of the 60 alpha anchor-pair cell means,
10/26 split kept, two-sided difference of group means, Holm over 60 cells. Same participant means as ext/replication.py."""
import numpy as np, pandas as pd, csv
from pathlib import Path
ROOT = Path('/home/user/w/code/code'); OUT = Path('/home/user/w/new')
K = 6
CELLS = [(a, i, j) for a in range(K) for i in range(K) for j in range(i + 1, K) if a not in (i, j)]
REG = ("FL", "FR", "TL", "TR", "OL", "OR")
ALPHA = slice(2 * len(CELLS), 3 * len(CELLS))
def holm(p):
    p = np.where(np.isfinite(p), p, 1.0); o = np.argsort(p); out = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); out[i] = min(1.0, run)
    return out
z = np.load(ROOT / 'results_ext/features_MAT.npz')
R, H, y, g = z['R'][:, ALPHA], z['H'][:, ALPHA], z['label'], z['subject']
subs = np.unique(g); M = np.full((len(subs), len(CELLS)), np.nan)
for k, s in enumerate(subs):
    m = g == s; r, h = R[m], H[m]
    with np.errstate(invalid='ignore'):
        M[k] = np.where((h > 0).sum(0) > 0, np.nansum(np.where(h > 0, r, 0), 0) / (h > 0).sum(0), np.nan)
lab = np.array([y[g == s][0] for s in subs]); print('groups', np.bincount(lab))
def stat(L):
    with np.errstate(invalid='ignore'):
        return np.nanmean(M[L == 1], 0) - np.nanmean(M[L == 0], 0)
obs = stat(lab); B = 9999; rng = np.random.default_rng(20261213)
cnt = np.ones(len(CELLS)); maxcnt = 1
null_max = []
for b in range(B):
    d = stat(rng.permutation(lab)); cnt += np.abs(d) >= np.abs(obs) - 1e-12
p = cnt / (B + 1); ph = holm(p)
rows = [dict(anchor=REG[a], first=REG[i], second=REG[j], n0=int(np.isfinite(M[lab == 0, c]).sum()), n1=int(np.isfinite(M[lab == 1, c]).sum()),
             mean0=np.nanmean(M[lab == 0, c]), mean1=np.nanmean(M[lab == 1, c]), diff=obs[c], p_perm=p[c], p_holm=ph[c]) for c, (a, i, j) in enumerate(CELLS)]
df = pd.DataFrame(rows); df.to_csv(OUT / 'mat_between_group_cells.csv', index=False)
print('min p', p.min(), 'min holm', ph.min(), 'uncorrected<=.05', (p <= .05).sum(), 'holm<=.05', (ph <= .05).sum())
print(df.sort_values('p_perm').head(5).to_string())
print('max |diff|', np.abs(obs).max(), 'median n0,n1', df.n0.median(), df.n1.median())
rng2 = np.random.default_rng(7); D = np.array([stat(rng2.permutation(lab)) for _ in range(2000)])
sd = D.std(0); from scipy.stats import norm
zc = norm.ppf(1 - 0.05 / 120)
print('null SD of diff: median', np.median(sd), 'range', sd.min(), sd.max(), 'z_holm_first', zc, 'approx detectable diff median', zc * np.median(sd))
# injection power: add delta to group-1 means of one cell at a time (10 cells), estimate Holm-level detection with the observed null
