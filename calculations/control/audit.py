"""Audit the fast screen by changing the linear solver at low temperatures."""
from control import HERE,TEMPS,SEED,IU,sample,classify,screen
from refine import gap_fixed
from scipy.linalg.lapack import dpotrf,dpotri
from scipy.spatial.distance import cdist
import numpy as np
import csv,json


def cholesky_sign(P,T):
    d2 = cdist(P,P,metric="sqeuclidean")
    K = np.exp(-d2/(2.*np.sinh(1./T)))
    L,info = dpotrf(K,lower=False)
    if info: return -1
    B,info = dpotri(L,lower=False)
    if info: return -1
    score = (B*K*np.sqrt(d2))[IU]
    return int(score.max()>-score.min())


def audit(index):
    T = TEMPS[index]
    out = []
    P = None
    for label in ("control","control_noise"):
        with open(HERE/(label+".csv"),encoding="ascii") as f:
            row = list(csv.DictReader(f))[index]
        shots = int(row["shots"])
        if P is None:
            P,_ = sample(T,index,shots)
        else:
            noise = np.random.default_rng(np.random.SeedSequence([SEED,index,1]))
            P = P + noise.normal(0.,.15,size=P.shape)
        gaps,conds = np.concatenate([np.stack(classify(P[i:i+96],T))
                                      for i in range(0,shots,96)],axis=1)
        mask = screen(gaps,conds)
        signs = (gaps>0).astype(int)
        checked = np.array([cholesky_sign(p,T) for p in P])
        changed = np.flatnonzero((checked!=signs)&~mask)
        extra = [int(k) for k in changed if int(gap_fixed(P[k],T)>0)!=signs[k]]
        result = dict(label=label,T=T,shots=shots,disagreements_or_failures=int(np.sum(checked!=signs)),
                      outside_screen=len(changed),extra_corrections=extra)
        print(result,flush=True)
        out.append(result)
    return out


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for pair in pool.map(audit,range(3)) for row in pair]
    (HERE/"audit.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="ascii")
