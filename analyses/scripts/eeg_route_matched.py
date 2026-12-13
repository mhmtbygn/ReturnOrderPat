"""Reviewer 4.6: block-length effect on EEG rejection at matched route counts. Mantel-Haenszel odds ratio of rejection
between adjacent block lengths, stratified by the exact number of complete routes; participant-cluster bootstrap (2,000 draws)."""
import numpy as np, pandas as pd
d = pd.read_csv('/home/user/w/code/code/results_ext/segment_tests.csv'); d['rej'] = (d.p_comb <= .05).astype(int)
rng = np.random.default_rng(20261214)
def mh(x, h1, h2):
    a = x[x.hop == h1]; b = x[x.hop == h2]
    ta = a.groupby('routes').rej.agg(['sum', 'count']); tb = b.groupby('routes').rej.agg(['sum', 'count'])
    t = ta.join(tb, lsuffix='1', rsuffix='2', how='inner'); t = t[(t.count1 > 0) & (t.count2 > 0)]
    A = t.sum1; B = t.count1 - t.sum1; C = t.sum2; D = t.count2 - t.sum2; N = t.count1 + t.count2
    num = (A * D / N).sum(); den = (B * C / N).sum()
    r1 = (t.sum1).sum() / t.count1.sum(); r2 = t.sum2.sum() / t.count2.sum()
    # rates standardized to the pooled matched route-count distribution
    w = N / N.sum(); s1 = (w * t.sum1 / t.count1).sum(); s2 = (w * t.sum2 / t.count2).sum()
    return num / den if den > 0 else np.nan, len(t), int(t.count1.sum()), int(t.count2.sum()), s1, s2
rows = []
for ds in ('STEW', 'MAT'):
    x = d[d.dataset == ds]; subs = x.subject.unique(); grp = {s: g for s, g in x.groupby('subject')}
    for h1, h2 in ((2, 4), (4, 8)):
        o, ns, n1, n2, s1, s2 = mh(x, h1, h2)
        bs = []
        for _ in range(2000):
            xb = pd.concat([grp[s] for s in rng.choice(subs, len(subs))]); bs.append(mh(xb, h1, h2)[0])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        rows.append(dict(dataset=ds, h_short=h1, h_long=h2, matched_route_counts=ns, segments_short=n1, segments_long=n2,
                         std_rate_short=100 * s1, std_rate_long=100 * s2, mh_or=o, lo=lo, hi=hi))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('/home/user/w/new/eeg_route_matched.csv', index=False)
