"""Independent exact checks of the revised M10 decomposition and Gepner identity."""
import itertools as it
import numpy as np
from pathlib import Path
rng=np.random.default_rng(173)
phi=np.array([[0,1,-1],[-1,0,1],[1,-1,0]])
checks=0
for counts in [(2,2,2),(3,2,1),(1,3,2)]:
 typ=np.repeat(np.arange(3),counts); n=np.array(counts); r=phi@n
 for _ in range(100):
  u=rng.random(len(typ)); i,j=np.triu_indices(len(typ),1); f=phi[typ[i],typ[j]]; h=np.sign(u[j]-u[i]); g=1-2*u
  D=np.sum(f*h); P=np.sum(r[typ]*g); Q=np.sum(f*(h-g[i]+g[j])); assert abs(D-P-Q)<1e-10; checks+=1
 vals=[]
 for perm in it.permutations(range(len(typ))):
  w=typ[list(perm)]; vals.append(sum(phi[w[i],w[j]] for i,j in it.combinations(range(len(w)),2)))
 pred=(np.sum(n*r*r)+sum(n[a]*n[b]*phi[a,b]**2 for a,b in it.combinations(range(3),2)))/3
 assert abs(np.var(vals)-pred)<1e-10; checks+=1
for w in set(it.permutations([0,0,1,1,2,2])):
 D=sum(phi[w[i],w[j]] for i,j in it.combinations(range(len(w)),2)); G=sum(tuple(w[t] for t in ijk) in [(0,1,2),(1,2,0),(2,0,1)] for ijk in it.combinations(range(len(w)),3)); assert 2*G-8==2*D; checks+=1
# Reversible hidden chain absorption and entropy example
P=np.array([[.5,.25,.25,0],[.25,.5,0,.25],[.25,0,.75,0],[0,.25,0,.75]])
assert np.allclose(P,P.T) and np.allclose(P.sum(1),1)
absorb=np.linalg.solve(np.eye(2)-P[:2,:2],P[:2,2:]); assert np.allclose(absorb,[[2/3,1/3],[1/3,2/3]]); checks+=1
msg=f'{checks} exact/identity checks passed (fixed seed 173). No claim of new large-sample validation.\n'
print(msg); (Path(__file__).resolve().parent/'results'/'theory_checks.txt').write_text(msg)
