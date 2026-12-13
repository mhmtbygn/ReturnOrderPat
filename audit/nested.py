"""Segment-level nested LOSO. Cache label-independent neighbors only."""
import numpy as np,pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
root=Path(__file__).resolve().parent
rng=np.random.default_rng(537)
ks=[1,5,9,15]
for ds in ['MAT','STEW']:
 z=np.load(root.parent/'results_ext'/('features_'+ds+'.npz'))
 y,g=z['label'],z['subject']; subjects,ix=np.unique(g,return_inverse=True)
 yy=np.tile(y.astype(np.int8),(200,1))
 if ds=='MAT':
  labels=np.array([y[g==s][0] for s in subjects])
  for v in yy[1:]:v[:]=rng.permutation(labels)[ix]
 else:yy[1:]^=rng.integers(2,size=(199,len(subjects)),dtype=np.int8)[:,ix]
 def preds(a,b):
  sc=StandardScaler().fit(X[a])
  A=sc.transform(X[a]);B=sc.transform(X[b])
  D=(B*B).sum(1)[:,None]+(A*A).sum(1)-2*(B@A.T)
  # deterministic neighbour order: distances rounded to 1e-9, ties broken by lower training index
  idx=np.argsort(np.round(D,9),axis=1,kind="stable")[:,:15]
  idx=a[idx]
  votes=np.zeros((len(b),len(yy)),np.int8)
  out=[]
  for k in range(15):
   votes+=yt[idx[:,k]]
   if k+1 in ks:out.append(votes.T>k//2)
  return np.array(out)
 def ba(pred,b):
  truth=yy[:,b]
  return np.nanmean([np.divide(((pred==t)&(truth==t)).sum(-1),(truth==t).sum(-1),out=np.full(pred.shape[:-1],np.nan),where=(truth==t).sum(-1)>0) for t in [0,1]],axis=0)
 yt=yy.T.copy()
 pc=np.c_[z['power'],z['logcov']];ro=z['R'];sa=ro*z['H']/(z['H']+16.)
 results={}
 for name,X in [('RO',ro),('PC',pc),('PC+RO',np.c_[pc,ro]),('SA',sa),('PC+SA',np.c_[pc,sa])]:
  pred=np.zeros_like(yy)
  for s in subjects:
   a=np.flatnonzero(g!=s);b=np.flatnonzero(g==s)
   scores=np.mean([ba(preds(a[i],a[j]),a[j]) for i,j in GroupKFold(5).split(X[a],groups=g[a])],axis=0)
   choice=np.argmax(np.round(scores,12),axis=0)
   pred[:,b]=preds(a,b)[choice,np.arange(len(yy))]
  v=ba(pred,np.arange(len(y)));results[name]=v
  print(ds,name,v[0],np.mean(v>=v[0]-1e-12),flush=True)
  pd.DataFrame(results).to_csv(root/'results'/(ds+'_nested.csv'),index=False)
