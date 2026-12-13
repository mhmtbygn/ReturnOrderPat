"""Route-count-matched block-length effect in the artifact archive (conditions 0, 2, 4: circular projection,
dominant-region rule, offset 0). The archive has no participant identifiers, so the bootstrap resamples segments
(2,000 draws, seed 20261214) and ignores participant clustering; its intervals are optimistic."""
import numpy as np, pandas as pd
d = pd.read_csv('/home/user/w/code/code/results_engine/ms_tests.csv')
d = d[(d.family == 'scale') & (d.offset == 0) & (d.hop.isin([2, 4, 8]))].copy()
d['rej'] = (d.p_comb <= .05).astype(int)
files = np.array(sorted(d.file.unique())); fi = {f: i for i, f in enumerate(files)}; d['fi'] = d.file.map(fi)
rng = np.random.default_rng(20261214)
def tables(h, w):
    x = d[d.hop == h]; wt = w[x.fi.values]; R = x.routes.values.max() + 1
    return np.bincount(x.routes, wt * x.rej, minlength=200), np.bincount(x.routes, wt, minlength=200)
def mh(h1, h2, w):
    s1, n1 = tables(h1, w); s2, n2 = tables(h2, w); k = (n1 > 0) & (n2 > 0)
    A, B, C, D = s1[k], n1[k] - s1[k], s2[k], n2[k] - s2[k]; N = n1[k] + n2[k]
    num = (A * D / N).sum(); den = (B * C / N).sum(); ww = N / N.sum()
    return (num / den if den > 0 else np.nan), int(k.sum()), int(n1[k].sum()), int(n2[k].sum()), (ww * A / n1[k]).sum(), (ww * C / n2[k]).sum()
rows = []
for h1, h2 in ((2, 4), (4, 8)):
    o, ns, a1, a2, r1, r2 = mh(h1, h2, np.ones(len(files)))
    bs = [mh(h1, h2, np.bincount(rng.integers(0, len(files), len(files)), minlength=len(files)).astype(float))[0] for _ in range(2000)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    rows.append(dict(dataset='Artifact', h_short=h1, h_long=h2, matched_route_counts=ns, segments_short=a1, segments_long=a2,
                     std_rate_short=100 * r1, std_rate_long=100 * r2, mh_or=o, lo=lo, hi=hi)); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('/home/user/w/new/artifact_route_matched.csv', index=False)
