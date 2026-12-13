"""Post-hoc audit of archived data, without claiming raw EEG reconstruction."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score as ba,matthews_corrcoef,f1_score,average_precision_score,confusion_matrix,roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
R=Path(__file__).resolve().parents[1]/'results_ext'; O=Path(__file__).resolve().parent/'results'; O.mkdir(exist_ok=True)
def summarize(df):
 out=[]
 for key,d in df.groupby(['dataset','features','classifier']):
  y,p,s=d.label,d.predicted,d.score; tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel(); out.append(dict(zip(['dataset','features','classifier'],key),bacc=ba(y,p),macro_f1=f1_score(y,p,average='macro'),mcc=matthews_corrcoef(y,p),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),average_precision=average_precision_score(y,s),auroc=roc_auc_score(y,s),tn=tn,fp=fp,fn=fn,tp=tp))
 return pd.DataFrame(out)
def audit():
 summarize(pd.read_csv(R/'class_predictions.csv')).to_csv(O/'archived_metrics.csv',index=False)
 a=pd.read_csv(R/'scale_asep_summary.csv'); a['absolute_current_error']=(a.mean_j_obs-a.mean_j_exact).abs(); a.to_csv(O/'asep_cell_audit.csv',index=False)
 b=pd.read_csv(R/'scale_ising_trials.csv'); b['persistence_difference']=b.persistence-b.persistence_null; b['route_bin']=pd.cut(b.routes,[-1,3,15,31,63,127,255,np.inf]); b['reject']=b.p_comb.le(.05); b['testable']=b.p_comb.notna(); b.groupby(['L','temperature','every_sweeps','route_bin'],observed=True).agg(n=('routes','size'),testable=('testable','sum'),reject=('reject','sum'),mean_persistence_difference=('persistence_difference','mean')).reset_index().to_csv(O/'ising_route_strata.csv',index=False)
 rng=np.random.default_rng(173); rows=[]
 for name,grp in [('segment_tests','hop'),('length_tests','seconds')]:
  x=pd.read_csv(R/f'{name}.csv'); x['reject']=x.p_comb.le(.05)
  # Match original window/segment-level any-anchor combined rejection, not anchor rows.
  ids=['dataset','subject','label',grp,'segment' if name=='segment_tests' else 'window']; x=x.groupby(ids).reject.any().reset_index()
  for (ds,h),g in x.groupby(['dataset',grp]):
   v=g.groupby('subject').reject.agg(['sum','count']).to_numpy(); idx=rng.integers(0,len(v),(2000,len(v))); b=v[idx].sum(axis=1); q=np.percentile(b[:,0]/b[:,1],[2.5,97.5]); rows.append(dict(source=name,dataset=ds,scale=h,participants=len(v),rate=v[:,0].sum()/v[:,1].sum(),lo=q[0],hi=q[1]))
 pd.DataFrame(rows).to_csv(O/'cluster_rejection_intervals.csv',index=False)
def fit(X,y,g,kind,C):
 w=np.array([1/np.sum(g==s) for s in g]); w=w/np.array([w[y==c].sum() for c in y]); w=w/w.mean(); est=LogisticRegression(C=C,max_iter=1000,solver='liblinear') if kind=='balanced_LR' else SVC(C=C,gamma='scale'); sc=StandardScaler().fit(X,sample_weight=w); est.fit(sc.transform(X),y,sample_weight=w); return sc,est
def predict(m,X):return m[1].decision_function(m[0].transform(X))
def run_mat():
 z=np.load(R/'features_MAT.npz'); y,g=z['label'],z['subject']; X=z['R']; rows=[]
 for kind in (['balanced_LR','balanced_SVM'] if '--include-svm' in sys.argv else ['balanced_LR']):
  for s in np.unique(g):
   tr=g!=s; te=~tr; a,b,c=X[tr],y[tr],g[tr]; best=(-np.inf,None,None)
   for C in [.1,1.]:
    oof=np.empty(len(b)); sp=StratifiedGroupKFold(3,shuffle=True,random_state=173)
    for i,j in sp.split(a,b,c):oof[j]=predict(fit(a[i],b[i],c[i],kind,C),a[j])
    sv=pd.DataFrame({'g':c,'y':b,'score':oof}).groupby('g').agg({'y':'first','score':'mean'}); thresholds=np.unique(np.r_[0,np.quantile(sv.score,np.linspace(0,1,11))]);
    for t in thresholds:
     v=ba(sv.y,sv.score>=t)
     if v>best[0]+1e-12:best=(v,C,float(t))
   _,C,t=best; scores=predict(fit(a,b,c,kind,C),X[te])-t
   for j,score in zip(np.flatnonzero(te),scores):rows.append(dict(dataset='MAT',features='RO',classifier=kind,subject=int(s),segment=int(z['index'][j]),label=int(y[j]),predicted=int(score>=0),score=score,C=C,threshold=t))
  d=pd.DataFrame(rows); d.to_csv(O/'balanced_mat_predictions.csv',index=False); summarize(d).to_csv(O/'balanced_mat_metrics.csv',index=False); subj=d.groupby(['dataset','features','classifier','subject']).agg(label=('label','first'),score=('score','mean')).reset_index(); subj['predicted']=(subj.score>=0).astype(int); summarize(subj).to_csv(O/'balanced_mat_participant_metrics.csv',index=False); print(kind,flush=True)
if __name__=='__main__':audit();run_mat()
