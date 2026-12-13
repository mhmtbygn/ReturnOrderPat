"""Reviewer 3.3: the same statistics calibrated in two permutation spaces on the stochastic return process.
Omega_1: uniform order-1 block permutation (cut after every anchor visit; empty routes are movable blocks).
Route-slot: uniform permutation of the complete routes among their own slots; anchor runs (empty routes) stay in place.
Under the generator (iid marks, run lengths independent of marks) the route-slot space is exact for every statistic;
Omega_1 is exact only for functions of the complete-route sequence."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/user/w/code/code/engine'); sys.path.insert(0, '/home/user/w/code/code')
import core, baselines as bl, run_power as rp
from run_eeg_baselines import ngram_chi
K, B = 4, 199
def anchor_pos(w, a): return np.flatnonzero(w == a)
def omega1(w, a, rng):
    t = anchor_pos(w, a); pre = w[:t[0] + 1]; suf = w[t[-1] + 1:]
    blocks = [w[t[k] + 1:t[k + 1] + 1] for k in range(len(t) - 1)]
    o = rng.permutation(len(blocks)); return np.concatenate([pre] + [blocks[i] for i in o] + [suf]).astype(np.uint8)
def routeslot(w, a, rng):
    t = anchor_pos(w, a); segs = []; kinds = []
    segs.append(w[:t[0] + 1])
    routes = [(t[k] + 1, t[k + 1]) for k in range(len(t) - 1) if t[k + 1] - t[k] > 1]
    o = rng.permutation(len(routes)); out = [w[:t[0] + 1]]; ri = 0; last = t[0] + 1
    for k in range(len(t) - 1):
        s, e = t[k] + 1, t[k + 1]
        if e > s: r = routes[o[ri]]; out.append(w[r[0]:r[1]]); ri += 1
        out.append(w[e:e + 1])
    out.append(w[t[-1] + 1:]); return np.concatenate(out).astype(np.uint8)
def battery(words, a):
    st = {k: [] for k in ('lr', 'det2', 'all', 'adj')}
    for w in words:
        st['lr'].append(bl.lr_fast(w, K)); st['det2'].append(bl.det_fast(w, K, 2))
        dep, arr = core.route_marks(w, a); Dp, Dm, Jp, Jm = core.route_perm(dep, arr, K, 0, 0)
        s = core.stats_from_rows(Dp, Dm, Jp, Jm, dep, arr, K); st['all'].append(s['all'][0]); st['adj'].append(s['adj'][0])
    st['ngram4'] = ngram_chi(words, 4, K)
    p = {k: core.upper_p(np.asarray(v, float)) for k, v in st.items()}
    p['comb'] = min(1.0, 2 * min(p['all'], p['adj'])); return p
rows = []
trials = int(sys.argv[1]) if len(sys.argv) > 1 else 300
for delta, ci in ((0.0, 0), (0.2, 2)):
    chain = rp.stationary_float(rp.CONDITIONS[ci]); rng = np.random.default_rng([20261219, ci])
    for tr in range(trials):
        w = rp.simulate_word(rng, 160, chain).astype(np.uint8); a = core.test_anchor(w, K)
        for space, f in (('omega1', omega1), ('routeslot', routeslot)):
            words = [w] + [f(w, a, rng) for _ in range(B)]
            # sanity: route multiset preserved
            p = battery(words, a); p.update(delta=delta, trial=tr, space=space); rows.append(p)
df = pd.DataFrame(rows); df.to_csv('/home/user/w/new/synthetic_spaces_trials.csv', index=False)
s = df.groupby(['delta', 'space'])[['lr', 'ngram4', 'det2', 'all', 'adj', 'comb']].apply(lambda x: (x <= .05).mean() * 100).round(1)
s['n'] = df.groupby(['delta', 'space']).size(); print(s); s.to_csv('/home/user/w/new/synthetic_spaces_summary.csv')
# example word
chain = rp.stationary_float(rp.CONDITIONS[0]); w = rp.simulate_word(np.random.default_rng(1), 40, chain)
print('example', ''.join('ABCD'[i] for i in w))
