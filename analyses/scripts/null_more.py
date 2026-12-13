"""Extend audit/null_weighted.py: identical procedure, permutation k uses default_rng([20261212, k]); appends one row per permutation."""
import sys, runpy, os
from pathlib import Path
code = Path('/home/user/w/code/code/audit/null_weighted.py').read_text()
head = code.split('z = np.load')[0]
kind, ks, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = ['x', kind, '0', '0']
ns = {'__file__': '/home/user/w/code/code/audit/null_weighted.py'}
exec(compile(head, 'nw', 'exec'), ns)
np, R = ns['np'], ns['R']
z = np.load(R / 'features_MAT.npz'); y0, g = z['label'], z['subject']; X = z['R']
subs = np.unique(g); lab = np.array([y0[g == s][0] for s in subs])
a, b, step = map(int, ks.split(':'))
for k in range(a, b, step):
    rng = np.random.default_rng([20261212, k])
    perm = rng.permutation(lab); m = dict(zip(subs, perm)); y = np.array([m[s] for s in g])
    v = ns['run'](X, y, g)
    with open(out, 'a') as fh: fh.write(f'{kind},{k},{v!r}\n')
