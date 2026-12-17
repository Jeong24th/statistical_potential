"""Generic 80-digit rankings for the changed identities and nearest contest."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from pathlib import Path
import mpmath as m
from decimal import Decimal
import json
from deep import load_plan
m.mp.dps=80
temps,plan=load_plan()
def ranking(name,t,j):
    path,n,factor=plan[name]
    X=np.memmap(path,dtype='<f8',mode='r',shape=(25,1800,n,2))[t,j]
    ta=temps[t]*factor
    h=2*m.sinh(1/m.mpf(str(ta)))
    Z=[(m.mpf(float(x)),m.mpf(float(y))) for x,y in X]
    K=m.eye(n)
    weights={}
    for i,(x,y) in enumerate(Z):
        for k in range(i):
            d2=(x-Z[k][0])**2+(y-Z[k][1])**2
            K[k,i]=K[i,k]=m.exp(-d2/h)
            weights[k,i]=K[k,i]*m.sqrt(d2)
    inverse=m.inverse(K)
    ranking=sorted([(p,inverse[p]*w) for p,w in weights.items()],key=lambda a:-abs(a[1]))
    def row(q):
        return dict(pair=list(q[0]),signed_weight=m.nstr(q[1],70),attractive=bool(q[1]>0))
    top,second=ranking[:2]
    opposite=next(p for p in ranking if m.sign(p[1])!=m.sign(top[1]))
    x=abs(top[1])
    bp=[float(temps[t]),float(temps[t])*float(factor)]
    r2=np.sum((X[:,None,:]-X[None,:,:])**2,axis=2)
    H=np.exp(-r2/(2*np.sinh(1/bp[1])))
    w=np.sqrt(r2)*H*np.linalg.inv(H)
    i,k=np.triu_indices(n,1)
    ix=np.argsort(-np.abs(w[i,k]))
    return dict(variant=name,temperature=float(temps[t]),assigned=str(ta),run="ABC"[j//600],shot=j%600,
                winner=row(top),second=row(second),best_opposite=row(opposite),
                relative_pair_margin=m.nstr(1-abs(second[1])/x,42),
                relative_sign_margin=m.nstr(1-abs(opposite[1])/x,42),
                binary64_2norm_condition_estimate=float(np.linalg.cond(H)),
                double_first_two=[row(((int(i[q]),int(k[q])),m.mpf(float(w[i[q],k[q]])))) for q in ix[:2]])
cases=[ranking(*q) for q in [('Tx0.8',1,1252),('noise015_06',1,1420),('noise015_06',2,1589)]]
Path('cases_80.json').write_text(json.dumps(cases,indent=2)+'\n',encoding='utf8')
for q in cases:print(q['variant'],q['shot'],q['winner'],q['relative_pair_margin'])
