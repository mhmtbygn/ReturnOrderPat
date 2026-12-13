"""Exploratory large-lattice diagnostic; not a scaling-law fit."""
import sys,subprocess,concurrent.futures
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'ext'))
if __name__=='__main__':subprocess.run(['gcc','-O3','-shared','-fPIC','-o',str(ROOT/'ext/physics_large.so'),str(ROOT/'ext/physics_large.c'),'-lm'],check=True)
import physics_scale as p

def ess(x):
    x=np.asarray(x,float);x=x-x.mean(); n=len(x); var=np.dot(x,x)
    if var==0:return np.nan
    ac=np.correlate(x,x,'full')[n-1:]/var; tau=1.
    for k in range(1,n-1,2):
        pair=ac[k]+ac[k+1]
        if pair<=0:break
        tau+=2*pair
    return n/max(tau,1.)

def trial(args):
    L,start,i=args; rng=np.random.default_rng([20261213,L,start,i]); T=1000; burn=2000
    out=np.empty(2*T);p.LIB.ising_glauber4(L,1/2.5,burn,T,1,start,int(rng.integers(2**63)),out)
    ab=out.reshape(T,2);m=ab.sum(1)/L**2;word=((ab[:,0]<0)*2+(ab[:,1]<0)).astype(np.uint8);r=p.test(word,4,int(rng.integers(2**63)))
    return dict(L=L,start='ordered' if start else 'random',trial=i,T=2.5,burn=burn,samples=T,mean_abs_m=np.mean(abs(m)),first_half_abs_m=np.mean(abs(m[:500])),last_half_abs_m=np.mean(abs(m[500:])),ess_m=ess(m),**r)
if __name__=='__main__':
    args=[(L,s,i) for L in [64,128] for s in [0,1] for i in range(4)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(trial,args))
    a=pd.DataFrame(rows);a.to_csv(ROOT/'audit/results/ising_pilot.csv',index=False)
    a['tested']=a.p_comb.notna();a['reject']=a.p_comb.le(.05)
    b=a.groupby(['L','start']).agg(n=('trial','size'),tested=('tested','sum'),reject=('reject','sum'),mean_routes=('routes','mean'),mean_abs_m=('mean_abs_m','mean'),first_abs_m=('first_half_abs_m','mean'),last_abs_m=('last_half_abs_m','mean'),median_ess=('ess_m','median')).reset_index()
    b.to_csv(ROOT/'audit/results/ising_pilot_summary.csv',index=False);print(b.to_string(index=False))
