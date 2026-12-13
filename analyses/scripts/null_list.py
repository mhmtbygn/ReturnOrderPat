"""Same as null_more.py but takes an explicit list of permutation indices from a file and a worker slice."""
import sys
from pathlib import Path
kind, listfile, wid, nw, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
ks = [int(x) for x in Path(listfile).read_text().split()][wid::nw]
code = Path('/home/user/w/code/code/audit/null_weighted.py').read_text()
head = code.split('z = np.load')[0]
sys.argv = ['x', kind, '0', '0']
ns = {'__file__': '/home/user/w/code/code/audit/null_weighted.py'}
exec(compile(head, 'nw', 'exec'), ns)
np, R = ns['np'], ns['R']
z = np.load(R / 'features_MAT.npz'); y0, g = z['label'], z['subject']; X = z['R']
subs = np.unique(g); lab = np.array([y0[g == s][0] for s in subs])
for k in ks:
    rng = np.random.default_rng([20261212, k])
    perm = rng.permutation(lab); m = dict(zip(subs, perm)); y = np.array([m[s] for s in g])
    v = ns['run'](X, y, g)
    with open(out, 'a') as fh: fh.write(f'{kind},{k},{v!r}\n')
