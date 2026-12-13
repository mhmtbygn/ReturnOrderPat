"""Hold out one person from each class. Fixed C, training-only weights and scale."""
from audit_classifiers import fit,predict,R,O
import numpy as np,pandas as pd
z=dict(np.load(R/'features_MAT.npz'));X,y,g=z['R'],z['label'],z['subject']
rows=[]
for i in np.unique(g[y==0]):
 for j in np.unique(g[y==1]):
  mask=(g!=i)&(g!=j)
  model=fit(X[mask],y[mask],g[mask],'balanced_SVM',1.)
  a,b=[predict(model,X[g==s]).mean() for s in (i,j)]
  rows.append((i,j,a,b,float(b>a)+.5*(a==b)))
d=pd.DataFrame(rows,columns=['negative','positive','negative_score','positive_score','concordance'])
d.to_csv(O/'pairs.csv',index=False)
print(d.concordance.mean(),d.concordance.sum(),(d.negative_score<0).mean(),(d.positive_score>=0).mean())
