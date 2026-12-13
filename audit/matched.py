"""Fixed ridge LOSO. The linear prediction map applies the full refit to each label column."""
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
rng=np.random.default_rng(173)
import glob
from scipy.io import loadmat
OUT=root.parent/'results_ext'
BASE=root.parent/'ext/baselines'
def chunks(ds, method, L):
    fs = sorted(glob.glob(str(BASE / f"feat_{ds}_{method}_{L}s" / "chunk_*.mat")))
    return np.vstack([loadmat(f)["F"] for f in fs]) if fs else None


def sets(ds, L, sub=None):
    z = np.load(OUT / f"wfeat_{ds}_{L}s.npz")
    idx = np.arange(len(z["label"])) if sub is None else np.arange(0, len(z["label"]), sub)
    R, H = z["R"][idx], z["H"][idx]
    PC = np.hstack([z["power"], z["logcov"]])[idx]; SA = R * H / (H + 16.0)
    out = {"PC": PC, "RO": R, "SA": SA, "PC+RO": np.hstack([PC, R])}
    if L == 5:
        names = ("biomarkerpat",) if sub is None else ("biomarkerpat", "CodonPat")
    else:
        names = ("BioTWavePat",)
    for m in names:
        if m == "CodonPat":
            fs = sorted(glob.glob(str(BASE / f"feat_{ds}_CodonPat_{L}s_s{sub}" / "chunk_*.mat")))
            F = np.vstack([loadmat(f)["F"] for f in fs]) if fs else None
            I = np.concatenate([loadmat(f)["I"].ravel() for f in fs]) - 1 if fs else None
            if F is None or len(F) != len(idx) or not np.array_equal(I, idx):
                raise SystemExit(f"missing or incomplete CodonPat features: {ds}")
        else:
            F = chunks(ds, m, L)
            if F is None or len(F) != len(z["label"]):
                raise SystemExit(f"missing or incomplete features: {ds} {m} {L}s")
            F = F[idx]
        F = np.nan_to_num(F)
        out[m] = F; out[m + "+RO"] = np.hstack([F, R])
    return out,z['label'][idx],z['subject'][idx]
for ds in ['MAT','STEW']:
 import sys
 sys.path.insert(0,str(root.parent/'ext'))

 sets5,y,g=sets(ds,5,3)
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

 names=['PC','RO','biomarkerpat','CodonPat','CodonPat+RO']
 A=np.column_stack([evaluate(sets5[n].astype(float)) for n in names])
 np.savetxt(root/'results'/(ds+'_matched.csv'),A,delimiter=',',header=','.join(names),comments='')
 print(ds,len(g),len(keys),A[0],(A>=A[0]-1e-12).mean(0))
