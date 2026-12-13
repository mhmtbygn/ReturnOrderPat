import csv,glob,numpy as np,json
A='/home/user/w/code/code/audit/results/'
def load(kind):
    v={}
    for f in glob.glob(A+f'null_balanced_{kind}_*.csv')+glob.glob(f'/home/user/w/new/null_{kind}_*.csv'):
        for r in csv.reader(open(f)):
            try: v[int(r[1])]=float(r[2])
            except: pass
    return np.array([v[k] for k in sorted(v)])
out={}
for kind,obs in (('LR',0.5038461538461538),('SVM',0.28846153846153844)):
    x=load(kind); n=len(x)
    out[kind]=dict(min=100*x.min(),max=100*x.max(),n=n,mean=100*x.mean(),sd=100*x.std(ddof=1),below=int((x<0.5).sum()),
        pu=(1+(x>=obs-1e-12).sum())/(n+1), pl=(1+(x<=obs+1e-12).sum())/(n+1))
print(json.dumps(out,indent=1)); json.dump(out,open('/home/user/w/new/null_stats.json','w'))
