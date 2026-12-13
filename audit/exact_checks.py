"""Exact cross-lag covariance and normalized-score deletion audit.
Run from any directory: python audit/exact_checks.py. No raw EEG required.
"""
from pathlib import Path
from fractions import Fraction
from itertools import permutations, combinations, product
import math
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'results'
ROOT=OUT.parents[1]

def cross_lag_cov(F,G,h,k):
    F,G=np.asarray(F),np.asarray(G); m=len(F)
    if min(h,k)<1: raise ValueError('lags must be positive')
    if h>=m or k>=m: return 0.
    S=np.sum(F*G)/2; Q=np.dot(F.sum(1),G.sum(1))
    equal=(m-h) if h==k else 0
    shared= (2*min(m-h,m-k) if h!=k else 0)-2*max(m-h-k,0)
    return equal*2*S/(m*(m-1))+(shared*(Q-2*S)/(m*(m-1)*(m-2)) if m>=3 else 0.)

def marks(pairs,a,b):
    return [tuple(int(t==v) for t in pair for v in (a,b)) for pair in pairs]

def counts_score(z):
    i=j=l=m=d=e=0
    for a,b,c,f in z:
        d+=i*b-j*a; e+=l*f-m*c; i+=a;j+=b;l+=c;m+=f
    H=i*j; J=l*m
    return (d,e,H,J,(Fraction(d,H) if H else Fraction(0))/2+(Fraction(e,J) if J else Fraction(0))/2)

def exact_deletion(z, support='total'):
    """Min deletions with s R'<=0. total: H+ + H->0; both: retain initially supported sides.
    Exact Pareto DP; irrelevant routes can always be retained. Returns (witness, score, H+, H-), or None.
    """
    _,_,H0,J0,R0=counts_score(z)
    if not R0: raise ValueError('initial normalized score must be nonzero')
    sign=1 if R0>0 else -1
    states={(0,0,0,0):{(0,0):()}}
    for t,(a,b,c,f) in enumerate(z,1):
        if not any((a,b,c,f)): continue
        nxt={}
        for (i,j,l,m),front in states.items():
            for (d,e),path in front.items():
                for key,score,w in [((i,j,l,m),(d,e),path+(t,)),((i+a,j+b,l+c,m+f),(d+sign*(i*b-j*a),e+sign*(l*f-m*c)),path)]:
                    sub=nxt.setdefault(key,{})
                    if score not in sub or (len(w),w)<(len(sub[score]),sub[score]):sub[score]=w
        states={}
        for key,front in nxt.items():
            # same counts imply same number retained? paired marks can overlap, so deletion count matters too.
            # Keep Pareto states in (signed D+, signed D-, deletion count).
            # Equal score: choose smallest deletion count, then lexicographic witness.
            items=sorted(front.items(),key=lambda kv:(kv[0][0],kv[0][1],len(kv[1]),kv[1]))
            best_by_len={}; keep={}
            for (d,e),path in items:
                n=len(path)
                if any(k<=n and v<=e for k,v in best_by_len.items()): continue
                best_by_len[n]=min(e,best_by_len.get(n,float('inf')));keep[d,e]=path
            states[key]=keep
    best=None
    for (i,j,l,m),front in states.items():
        H=i*j;J=l*m
        if support=='total' and not H+J: continue
        if support=='both' and ((H0 and not H) or (J0 and not J)):continue
        for (d,e),path in front.items():
            R=(Fraction(d,H) if H else Fraction(0))/2+(Fraction(e,J) if J else Fraction(0))/2
            if R<=0 and (best is None or (len(path),path)<(len(best[0]),best[0])):
                best=(path,sign*R,H,J)
    return best

def brute(z, support):
    _,_,h0,j0,r0=counts_score(z)
    for n in range(len(z)+1):
        for w in combinations(range(1,len(z)+1),n):
            _,_,h,j,r=counts_score([x for t,x in enumerate(z,1) if t not in w])
            if support=='total' and not h+j:continue
            if support=='both' and ((h0 and not h) or (j0 and not j)):continue
            if r*r0<=0:return n
    return None

def feasible_edge_probability(m,edges):
    """Fixed endpoints P=-1, S=m. Exact probability for an arbitrary edge set."""
    P=-1; S=m; E=set(edges)
    if not E:return Fraction(1)
    if m==0:return Fraction(int(E=={(P,S)}))
    if any(a==S or b==P or a==b or a not in range(-1,m) or b not in range(m+1) for a,b in E):return Fraction(0)
    if (P,S) in E:return Fraction(0)
    if len({a for a,b in E})!=len(E) or len({b for a,b in E})!=len(E):return Fraction(0)
    nxt=dict(E)
    for a in nxt:
        seen=set(); x=a
        while x in nxt:
            if x in seen:return Fraction(0)
            seen.add(x); x=nxt[x]
    x=P; traversed=0
    while x in nxt:x=nxt[x];traversed+=1
    if x==S:return Fraction(1,math.factorial(m)) if traversed==m+1 else Fraction(0)
    e=len(E)
    return Fraction(math.factorial(m-e),math.factorial(m)) if e<=m else Fraction(0)

def main():
    rng=np.random.default_rng(20261212); rows=[]
    for m in range(2,8):
        for rep in range(5):
            X=rng.integers(-3,4,(m,m));F=X-X.T;X=rng.integers(-3,4,(m,m));G=X-X.T
            p=np.array(list(permutations(range(m))))
            V=[F[p[:,:m-h],p[:,h:]].sum(1) for h in range(1,m)]
            W=[G[p[:,:m-h],p[:,h:]].sum(1) for h in range(1,m)]
            for h,k in product(range(1,m),repeat=2):
                empirical=np.mean(V[h-1]*W[k-1]); theory=cross_lag_cov(F,G,h,k)
                assert abs(empirical-theory)<1e-10
                rows.append((m,rep,h,k,empirical,theory,abs(empirical-theory)))
    pd.DataFrame(rows,columns='m replicate h k enumerated exact absolute_error'.split()).to_csv(OUT/'cross_lag.csv',index=False)
    n=0
    for m in range(6):
        from collections import Counter
        c=Counter()
        for p in permutations(range(m)):
            path=(-1,)+p+(m,); E=list(zip(path,path[1:]))
            for h in range(len(E)+1):
                for sub in combinations(E,h): c[frozenset(sub)]+=1
        for E,k in c.items():assert feasible_edge_probability(m,E)==Fraction(k,math.factorial(m)); n+=1
        for _ in range(100):
            allE=[(a,b) for a in range(-1,m) for b in range(m+1) if a!=b]; E=frozenset(allE[i] for i in rng.choice(len(allE),size=min(len(allE),int(rng.integers(0,7))),replace=False))
            assert feasible_edge_probability(m,E)==Fraction(c[E],math.factorial(m));n+=1
    tested=0
    for _ in range(150):
        z=marks(rng.integers(0,3,(int(rng.integers(3,10)),2)),0,1)
        if not counts_score(z)[-1]:continue
        for s in ['total','both']:
            a=exact_deletion(z,s); b=brute(z,s);assert (len(a[0]) if a else None)==b; tested+=1
    A=pd.read_csv(ROOT/'results_engine/xai_example_routes.csv'); X=pd.read_csv(ROOT/'results_engine/xai_examples.csv'); out=[]
    for j,(_,u) in enumerate(A.groupby((A.route==1).cumsum())):
        e=X.iloc[j];z=marks(u[['departure','arrival']].values,e['first'],e['second']);d,dd,h,hh,r=counts_score(z)
        assert abs(float(r)-e.score)<1e-8
        if not r:continue
        for mode in ['none','total','both']:
            a=exact_deletion(z,mode)
            if a:
                w,rr,hs,js=a; assert counts_score([x for t,x in enumerate(z,1) if t not in w])[-1]==rr
            else:w,rr,hs,js=None,None,None,None
            out.append(dict(case=j+1,routes=len(z),initial_R=float(r),constraint=mode,min_deletions=len(w) if w is not None else None,witness=';'.join(map(str,w)) if w is not None else '',final_R=float(rr) if rr is not None else None,H_plus=hs,H_minus=js))
    df=pd.DataFrame(out);df.to_csv(OUT/'normalized_deletion.csv',index=False)
    print(df.to_string(index=False)); print(f'Cross-lag: {len(rows)} comparisons, max error {max(r[-1] for r in rows):.3g}; edge sets: {n}; deletion vs brute-force: {tested}')
    (OUT/'exact_checks.txt').write_text(f'Cross-lag comparisons: {len(rows)}; maximum absolute error: {max(r[-1] for r in rows):.12g}\nEdge-set probability checks: {n}\nNormalized deletion vs brute force: {tested}\n')
if __name__=='__main__':main()
