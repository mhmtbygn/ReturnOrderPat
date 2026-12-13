import numpy as np
from pathlib import Path
rng=np.random.default_rng(173)
f=np.array([[0,3,-2],[-3,0,1],[2,-1,0]])
rows=[]
for m in (150,600,2400):
 for d in (0,round(np.sqrt(m)),round(m**.75)):
  n=m//6*np.arange(1,4)+[d,0,-d]
  x=np.repeat(np.arange(3),n)
  scores=[]
  for _ in range(50):
   a=rng.permuted(np.tile(x,(100,1)),axis=1)
   scores.extend(sum((np.cumsum(a==i,1)*f[i,a]).sum(1) for i in range(3))/m)
  v=(n@(f@n)**2+n@(f**2)@n/2)/(3*m*m)
  rows.append([m,d,v,np.var(scores),np.mean(np.cos(np.array(scores)/np.sqrt(v)))])
np.savetxt(Path(__file__).parent/'results/weighted.csv',rows,delimiter=',',header='m,d,variance,observed,cosine',comments='')
print(np.round(rows,4))
