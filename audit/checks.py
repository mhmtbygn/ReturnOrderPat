import pandas as pd,numpy as np, hashlib
from pathlib import Path
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import norm
root=Path(__file__).resolve().parent
r=root.parent/'results_ext'; out=root/'results'; src=root.parent/'results_engine'
a=pd.read_csv(src/'xai_example_routes.csv')
x=pd.read_csv(src/'xai_examples.csv')
rows=[]
for k,(_,u) in enumerate(a.groupby((a.route==1).cumsum())):
 e=x.iloc[k]; assert len(u)==e.routes
 z=[tuple(int(t==v) for t in pair for v in (e['first'],e['second'])) for pair in u[['departure','arrival']].values]
 def D(w):
  return sum(i[0]*j[1]-i[1]*j[0]+i[2]*j[3]-i[3]*j[2] for t,i in enumerate(w) for j in w[t+1:])
 d=D(z);assert d==e.D_plus+e.D_minus
 if not d:continue
 s=int(np.sign(d));states={(0,0,0,0,0):(0,())}
 for t,h in enumerate(z):
  nxt={}
  for (i,j,l,m,n),(v,path) in states.items():
   for key,candidate in [((i,j,l,m,n),(v,path+(t+1,))),((i+h[0],j+h[1],l+h[2],m+h[3],n+1),(v+s*(i*h[1]-j*h[0]+l*h[3]-m*h[2]),path))]:
    if key not in nxt or candidate<nxt[key]:nxt[key]=candidate
  states=nxt
 def best(support):
  return min(((len(p),p) for (i,j,l,m,n),(v,p) in states.items() if v<=0 and (not support or i*j+l*m)),default=(None,()))
 w=z.copy();steps=0
 while s*D(w)>0:
  w=min([w[:i]+w[i+1:] for i in range(len(w))],key=lambda b:s*D(b));steps+=1
 delta=[d-D(z[:i]+z[i+1:]) for i in range(len(z))]
 assert sum(delta)==2*d
 rows.append([k+1,d,len(z),np.mean(s*(d-np.array(delta))>0),steps,*best(False),*best(True)])
b=pd.DataFrame(rows,columns='case D routes stability greedy exact deletions retained_support witness'.split());b.to_csv(out/'exact.csv',index=False);print(b.to_string(index=False))
c=pd.read_csv(r/'certificates.csv');print(c.groupby('dataset')[['loo_keep','noise_keep','reversal_exact']].mean());c.groupby('dataset').agg(n=('subject','size'),loo=('loo_keep','mean'),noise=('noise_keep','mean'),reverse=('reversal_exact','mean')).to_csv(out/'stability.csv')
for ds in ['STEW','MAT']:
 z=dict(np.load(r/f'features_{ds}.npz'))
 a=pd.DataFrame({k:z[k] for k in ['subject','label','index']});assert not a.duplicated().any()
 a['derived_sha256']=[hashlib.sha256(b''.join(z[k][i].astype('<f8').tobytes() for k in ['R','H','power','logcov'])).hexdigest() for i in a.index]
 a.to_csv(out/(ds+'_manifest.csv'),index=False);print(ds,a.derived_sha256.duplicated().sum(),a.groupby(['subject','label']).size().describe())
a=pd.read_csv(r/'scale_ising_trials.csv');rows=[]
for step in [1,4]:
 b=a[(a.temperature==2.5)&(a.every_sweeps==step)&a.p_comb.notna()]
 for adjust in [0,1]:
  X=np.c_[np.ones(len(b)),np.log2(b.L/8),np.log1p(b.routes)][:,:2+adjust];y=(b.p_comb<=.05).to_numpy(float)
  res=minimize(lambda v:np.sum(np.logaddexp(0,X@v)-y*(X@v)),np.zeros(X.shape[1]),jac=lambda v:X.T@(expit(X@v)-y),method='BFGS')
  assert np.max(abs(res.jac))<1e-4
  p=expit(X@res.x);se=np.sqrt(np.linalg.inv(X.T@((p*(1-p))[:,None]*X))[1,1]);v=res.x[1]
  rows.append([step,adjust,len(y),int(y.sum()),*np.exp(v+np.array([0,-1.96,1.96])*se),2*norm.sf(abs(v/se))])
b=pd.DataFrame(rows,columns='step adjusted n rejected OR low high p'.split());print(b);b.to_csv(out/'size.csv',index=False)
