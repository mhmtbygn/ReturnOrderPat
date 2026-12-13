"""Fixed ridge LOSO. The linear prediction map applies the full refit to each label column."""
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
rng=np.random.default_rng(173)
for ds in ['MAT','STEW']:
 z=np.load(root.parent/'results_ext'/('features_'+ds+'.npz'))
 g,y=z['subject'],z['label']
 keys=np.unique(np.c_[g,y],axis=0)
 groups,labels=keys.T
 ids=[(g==s)&(y==t) for s,t in keys]
 Y=np.tile(2*labels.astype(float)-1,(10000,1))
 if ds=='MAT':
  for row in Y[1:]:rng.shuffle(row)
 else:
  assert np.all(labels.reshape(-1,2)==[0,1])
  Y[1:]*=rng.choice([-1,1],(9999,len(keys)//2)).repeat(2,axis=1)
 def evaluate(X):
  X=np.array([X[i].mean(axis=0) for i in ids])
  scores=np.zeros_like(Y)
  for s in np.unique(groups):
   tr=groups!=s
   a=X[tr]; sd=a.std(0); sd[sd==0]=1
   b=(X[~tr]-a.mean(0))/sd; a=(a-a.mean(0))/sd
   W=np.linalg.solve(a@a.T+X.shape[1]*np.eye(len(a)),a@b.T)
   v=Y[:,tr]; m=v.mean(1,keepdims=True)
   scores[:,~tr]=(v-m)@W+m
  return sum(((scores>=0)==(Y>0))[Y==t].reshape(len(Y),-1).mean(1)/2 for t in [-1,1])
 pc=np.c_[z['power'],z['logcov']]
 p,r,u=map(evaluate,[pc,z['R'],np.c_[pc,z['R']]])
 A=np.c_[p,r,u,u-p]
 np.savetxt(root/'results'/(ds+'_permutation.csv'),A,delimiter=',',header='PC,RO,PC_RO,delta',comments='')
 print(ds,A[0],(A>=A[0]-1e-12).mean(0))
